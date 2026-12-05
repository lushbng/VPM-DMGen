""" CLIP Model

Adapted from https://github.com/openai/CLIP. Originally MIT License, Copyright (c) 2021 OpenAI.
"""
import copy
import logging
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from functools import partial

from .hf_model import HFTextEncoder
from .modified_resnet import ModifiedResNet
from .timm_model import TimmModel
from .transformer1 import LayerNormFp32, LayerNorm, QuickGELU, Attention, VisionTransformer, TextTransformer,\
    text_global_pool
from .utils import to_2tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.nn import TransformerEncoder, TransformerEncoderLayer
import torch.distributed as dist

class DownsampleBlock(nn.Module):
    def __init__(self, C, D, scale=2, use_residual=True):
        """
        :param C: 输入通道数
        :param D: 输出通道数
        :param scale: 下采样倍数 (2, 4, 8)
        :param use_residual: 是否使用残差连接
        """
        super(DownsampleBlock, self).__init__()

        self.use_residual = use_residual

        # 卷积下采样分支
        self.conv_branch = nn.Sequential(
            nn.Conv2d(C, D, kernel_size=3, stride=scale, padding=1),
            nn.BatchNorm2d(D),
            nn.ReLU(inplace=True),
        )

        # 最大池化下采样分支
        self.pool_branch = nn.Sequential(
            nn.MaxPool2d(kernel_size=scale, stride=scale),
        )

    def forward(self, x):
        # 卷积分支输出
        conv_out = self.conv_branch(x)

        # 最大池化分支输出
        pool_out = self.pool_branch(x)

        # 残差连接控制
        if self.use_residual:
            # 将卷积分支与池化分支的输出相加
            out = conv_out + pool_out
        else:
            out = conv_out

        return out

class MLPBlock(nn.Module):
    def __init__(self, dim, inter_dim, dropout_ratio,out_dim=None):
        super().__init__()
        if out_dim==None:
            out_dim=dim
        self.ff = nn.Sequential(
            nn.Linear(dim, inter_dim),
            nn.GELU(),
            nn.Dropout(dropout_ratio),
            nn.Linear(inter_dim, out_dim),
            nn.Dropout(dropout_ratio)
        )

    def forward(self, x):
        return self.ff(x)


class MixerLayer(nn.Module):
    def __init__(self, 
                 hidden_dim, 
                 hidden_inter_dim, 
                 token_dim, 
                 token_inter_dim, 
                 dropout_ratio):
        super().__init__()
        
        self.layernorm1 = nn.LayerNorm(hidden_dim)
        self.MLP_token = MLPBlock(token_dim, token_inter_dim, dropout_ratio)
        self.layernorm2 = nn.LayerNorm(hidden_dim)
        self.MLP_channel = MLPBlock(hidden_dim, hidden_inter_dim, dropout_ratio)

    def forward(self, x):
        y = self.layernorm1(x)
        y = y.transpose(2, 1)
        y = self.MLP_token(y)
        y = y.transpose(2, 1)
        z = self.layernorm2(x + y)
        z = self.MLP_channel(z)
        out = x + y + z
        return out

class FCBlock(nn.Module):
    def __init__(self, dim, out_dim):
        super().__init__()

        self.ff = nn.Sequential(
            nn.Linear(dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.ff(x)
class SemanticCodebookVQVAE_V4(nn.Module):
    def __init__(self, 
                 token_dim=1024, 
                 num_tokens=1024, 
                 text_dim=768, 
                 image_dim=1024, 
                 use_soft_label=False,
                 use_ema=False,
                 train=True,
                 stage='stage1',
                 pretrained_path=None):
        super().__init__()
        self.use_soft_label = use_soft_label
        self.token_dim = token_dim
        self.num_tokens = num_tokens
        self.use_ema = use_ema
        self.Training = train
        self.stage = stage  # 'stage1' or 'stage2'

        self.down_radio=1#2
        self.final_img_tokens=256#64
        print("num_tokens=",num_tokens)
        #stage1
        if train:
            self.image_proj=DownsampleBlock(C=image_dim,D=token_dim,scale=self.down_radio,use_residual=False)
        # self.image_proj=nn.MaxPool2d(kernel_size=self.down_radio, stride=self.down_radio) 
        # self.image_proj  = nn.Sequential(
        #                         nn.Linear(image_dim, token_dim),
        #                         # nn.LayerNorm(token_dim)
        #                     )
        if use_ema:
            # 初始化 codebook + 缓存
            self.mu=0.99
            self.register_buffer('codebook', torch.zeros(self.num_tokens, self.token_dim))
            nn.init.normal_(self.codebook)
            self.register_buffer('code_sum', torch.zeros(self.num_tokens, self.token_dim))
            self.register_buffer('code_count', torch.ones(self.num_tokens))
        else:
            self.codebook= nn.Parameter(torch.randn(num_tokens, token_dim))
            nn.init.xavier_uniform_(self.codebook)

        #stage2
        if stage=='stage2' or train==False:
            self.middle_dim=2048
            #64是可以设置的，也可以设置成128
            self.text_proj0=nn.Sequential(MLPBlock(768,768*4,0,out_dim=256))#b,77,128

            self.text_proj = nn.Sequential(
                        nn.Linear(77 * 256, self.middle_dim),
                        nn.ReLU(inplace=True),
                        nn.Linear(self.middle_dim, self.final_img_tokens * 64),
                        nn.LayerNorm(self.final_img_tokens * 64),
                        nn.ReLU(inplace=True)
                    )
            self.mixer_head = nn.ModuleList(
                [MixerLayer(64, 64*4,self.final_img_tokens,
                    self.final_img_tokens*2,  
                    0) for _ in range(4)])
            self.mixer_norm_layer = FCBlock(
                64, 64)

            self.classifier = nn.Linear(64, num_tokens)
        

        if pretrained_path:
            self.load_pretrained(pretrained_path)
        
        if self.stage=='stage2':
            self._freeze_model(self.image_proj,'image_proj')
            if use_ema:
                self.codebook.requires_grad_(False)
                print("🧊 冻结 buffer codebook")
                self.code_sum.requires_grad_(False)
                print("🧊 冻结 buffer code_sum")
                self.code_count.requires_grad_(False)
                print("🧊 冻结 buffer code_count")
            else:
                self._freeze_model(self.codebook,'codebook')
        if train==False:
            self._freeze_all()
     

    def _freeze_model(self, obj, name=''):
        """冻结模型参数或 tensor，无论 EMA 与否"""
        if isinstance(obj, torch.nn.Module):
            for param_name, param in obj.named_parameters():
                if param.requires_grad:
                    param.requires_grad = False
                    print(f"🧊 冻结参数: {name}.{param_name}" if name else f"🧊 冻结参数: {param_name}")
            for buf_name, buf in obj.named_buffers():
                if hasattr(buf, 'requires_grad') and buf.requires_grad:
                    buf.requires_grad = False
                    print(f"🧊 冻结 buffer: {name}.{buf_name}" if name else f"🧊 冻结 buffer: {buf_name}")
        elif isinstance(obj, (torch.nn.Parameter, torch.Tensor)):
            if hasattr(obj, 'requires_grad') and obj.requires_grad:
                obj.requires_grad = False
                print(f"🧊 冻结参数/张量: {name}" if name else "🧊 冻结一个参数/张量")
        else:
            print(f"⚠️ 未识别对象类型: {type(obj)}")

    def _freeze_all(self):
        # 冻结所有 nn.Parameter
        for param in self.parameters():
            param.requires_grad = False
        
        # 冻结所有 buffer（比如 EMA 的 ema_w, ema_cluster_size）
        for name, buf in self.named_buffers():
            buf.requires_grad = False  # 虽然 buffer 默认不参与梯度，但这样更明确
            # print(f"🧊 冻结 buffer: {name}")
        
        print(f"🧊 冻结整个 SemanticCodebookVQVAE_V4 模型，包括所有参数和 buffer")


    def load_pretrained(self, path, prefix='', strict=False):
        state_dict = torch.load(path, map_location='cpu')
        if 'state_dict' in state_dict:
            state_dict = state_dict['state_dict']

        prefix = 'module.CB.'
        cb_state_dict = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
        load_result = self.load_state_dict(cb_state_dict, strict=strict)
        print(f"✅ 成功加载 CB 模块预训练权重")

        if "codebook" in cb_state_dict:
            cb_state_dict["codebook"] = cb_state_dict["codebook"].data
            

    # 加载EMA buffers - 使用处理过的cb_state_dict而不是原始state_dict
        ema_buffers = ['code_sum', 'code_count', 'codebook']
        for buf_name in ema_buffers:
            # 检查处理过的cb_state_dict而不是原始state_dict
            if buf_name in cb_state_dict:
                if hasattr(self, buf_name):
                    target_buf = getattr(self, buf_name)
                    # 复制buffer数据
                    try:
                        if isinstance(target_buf, torch.nn.Parameter):
                            target_buf.data.copy_(cb_state_dict[buf_name].data)
                        else:
                            target_buf.copy_(cb_state_dict[buf_name])
                        print(f"🔹 成功加载 EMA buffer: {buf_name}")
                    except Exception as e:
                        print(f"❌ 加载 EMA buffer {buf_name} 失败: {str(e)}")
                else:
                    print(f"⚠️ 模型中没有 {buf_name} 属性，无法加载")
            else:
                # 额外检查原始state_dict中是否有带前缀的版本
                prefixed_name = f"{prefix}{buf_name}"
                if prefixed_name in state_dict:
                    print(f"⚠️ 找到带前缀的buffer: {prefixed_name}，但未处理")
                else:
                    print(f"⚠️ 未找到 buffer: {buf_name}")
        if not strict:
            if load_result.missing_keys:
                print(f"⚠️ 缺失参数: {load_result.missing_keys}")
            if load_result.unexpected_keys:
                print(f"⚠️ 多余参数: {load_result.unexpected_keys}")

    def _compute_accuracy(self, logits, labels):
        pred = logits.argmax(dim=-1)
        if labels.ndim == 2:  # one-hot
            labels = labels.argmax(dim=-1)
        correct = (pred == labels).float()
        return correct.mean()

    def _update_ema(self, x, code_idx):
        """
        完全仿照 QuantizeEMAReset.update_codebook
        x: [N, D]
        code_idx: [N]
        """
        device = x.device

        # one-hot [K, N]
        code_onehot = torch.zeros(self.num_tokens, x.shape[0], device=device)
        code_onehot.scatter_(0, code_idx.view(1, -1), 1)

        code_sum = torch.matmul(code_onehot, x)  # [K, D]
        code_count = code_onehot.sum(dim=-1)     # [K]

        # 随机初始化备选
        std = 0.01 / np.sqrt(self.token_dim)
        code_rand = x[torch.randint(0, x.shape[0], (self.num_tokens,), device=device)]
        code_rand = code_rand + torch.randn_like(code_rand) * std

        # EMA 更新
        self.code_sum = self.mu * self.code_sum + (1 - self.mu) * code_sum
        self.code_count = self.mu * self.code_count + (1 - self.mu) * code_count

        # 避免除零
        code_update = self.code_sum / (self.code_count.unsqueeze(1) + 1e-6)

        # 如果某个 token 使用率太低（<1），就随机重置
        usage = (self.code_count >= 1.0).float().unsqueeze(1)
        self.codebook = usage * code_update + (1 - usage) * code_rand

        # perplexity
        prob = code_count / torch.sum(code_count)
        perplexity = torch.exp(-torch.sum(prob * torch.log(prob + 1e-7)))
        return perplexity
    def forward(self, text_features=None, image_feat=None, sampling_temperature=0.1):
        if self.Training and self.stage == "stage1":
            # with torch.cuda.amp.autocast(enabled=False):
            B, T, D = image_feat.size()
            z_e_image = self.image_proj(image_feat.permute(0,2,1).reshape(B,D,16,16))
            z_e_image=z_e_image.reshape(B,self.token_dim,-1).permute(0,2,1)  # B x 64 x token_dim
            b,t,d=z_e_image.size()

            sim = torch.sum(z_e_image.reshape(-1,d)**2, dim=1, keepdim=True) \
                + torch.sum(self.codebook**2, dim=1) \
                - 2 * torch.matmul(z_e_image.reshape(-1,d), self.codebook.t())#B*257X2048

            indices = sim.argmin(dim=-1)  # B x 257
            encodings = torch.zeros(
                indices.shape[0], self.num_tokens, device=z_e_image.device)#encoding_indices:b*257，num_tokens
            encodings.scatter_(1, indices.unsqueeze(1), 1)
            unique = indices.unique()
            used_tokens_count = unique.numel()  # 已使用的 token 数量
            z_q=  torch.matmul(encodings, self.codebook).view(z_e_image.shape)
            mse_loss= torch.mean((z_q.detach()-z_e_image)**2) + 0.25*torch.mean((z_q - z_e_image.detach()) ** 2)
            z_q = z_e_image + (z_q - z_e_image).detach()

            soft_assign = F.softmax(-sim / sampling_temperature, dim=1)  # (B*T, num_tokens)
            # 平均 token 使用概率（频率）
            token_usage_frequency = torch.mean(soft_assign, dim=0)  # (num_tokens,)
            # 信息熵（鼓励均匀使用）
            entropy = -torch.sum(token_usage_frequency * torch.log(token_usage_frequency + 1e-6))
            max_entropy = math.log(self.num_tokens)
            normalized_entropy = entropy / max_entropy  # [0, 1]
            entropy_loss = 1.0 - normalized_entropy

            
            e_mean = torch.mean(encodings, dim=0)
            perplexity = torch.exp(-torch.sum(e_mean * torch.log(e_mean + 1e-10)))
            if self.use_ema:
                perplexity = self._update_ema(z_e_image.detach().reshape(-1, d), indices)
            return  {
            "perplexity":perplexity.detach(),#0.01
            "z_q_image": z_q,
            "z_e_image": z_e_image,
            "entropy_loss":1*perplexity.detach(),#6
            "mse_loss": mse_loss,
            "total_loss": mse_loss,#6
            "indices": indices,
            "used_tokens":used_tokens_count
                }


        elif self.Training and self.stage == "stage2":
            # ➤ Stage 2: 文本 → z_q_image，监督来自 image_feat
            # with torch.cuda.amp.autocast(enabled=False):
            B = text_features.size(0)
            z_e_text = self.text_proj0(text_features)
            z_e_text = self.text_proj(z_e_text.reshape(B,-1))
            cls_feat=z_e_text.reshape(B,self.final_img_tokens,-1)
            for mixer_layer in self.mixer_head:
                cls_feat = mixer_layer(cls_feat)#b,imgtoknes,64
            cls_feat = self.mixer_norm_layer(cls_feat)#b,34,64
            cls_logits = self.classifier(cls_feat)
            cls_logits=cls_logits / sampling_temperature
            cls_logits_soft = F.softmax(cls_logits , dim=-1)
            B, T, D = image_feat.size()
            z_e_image = self.image_proj(image_feat.permute(0,2,1).reshape(B,D,16,-1)).reshape(B,D,-1).permute(0,2,1) 
            b, t, d = z_e_image.size()
            part_token_feat = torch.matmul(cls_logits_soft, self.codebook).view(B, t, -1)
            mse_loss = F.mse_loss(part_token_feat.detach(), z_e_image.detach())
            if self.use_soft_label:#soft
                # 原始 z_e_image 与 codebook 相似度（sim）计算保持不变
                sim = torch.sum(z_e_image.reshape(-1,self.token_dim)**2, dim=1, keepdim=True) \
                    + torch.sum(self.codebook**2, dim=1) \
                    - 2 * torch.matmul(z_e_image.reshape(-1,self.token_dim), self.codebook.t())  # (B*T, num_tokens)
                # soft target labels
                soft_targets = F.softmax(-sim / 0.1, dim=-1)  # 注意 sim 越小越相似，加负号变最大相似度越大
                indices = soft_targets.argmax(dim=-1)  # shape: [B, T]
                # log prob from classifier
                log_probs = F.log_softmax(cls_logits.view(-1, self.num_tokens), dim=-1)
                # KL散度
                cls_loss = F.kl_div(log_probs, soft_targets, reduction='batchmean')
            else:
                sim = torch.sum(z_e_image.reshape(-1,self.token_dim)**2, dim=1, keepdim=True) \
                    + torch.sum(self.codebook**2, dim=1) \
                    - 2 * torch.matmul(z_e_image.reshape(-1,self.token_dim), self.codebook.t())#B*257X2048
                indices = sim.argmin(dim=-1)  # B*257X2048
                cls_loss = F.cross_entropy(cls_logits.reshape(-1, self.num_tokens), indices)

            unique = indices.unique()
            used_tokens_count = unique.numel()  # 已使用的 token 数量

            return {
                    "z_q_image": part_token_feat,
                    "z_e_image": z_e_image,
                    "mse_loss": mse_loss,
                    "cls_loss": cls_loss,
                    "total_loss":cls_loss,
                    "used_tokens":used_tokens_count,
                    "cls_acc": self._compute_accuracy(cls_logits.reshape(-1, self.num_tokens), indices.reshape(-1))
                }


        elif not self.Training:
            # ➤ 推理：文本 → z_q_image
            with torch.no_grad():
                # with torch.cuda.amp.autocast(enabled=False):
                B = text_features.size(0)
                z_e_text = self.text_proj0(text_features)
                z_e_text = self.text_proj(z_e_text.reshape(B,-1))
                cls_feat=z_e_text.reshape(B,self.final_img_tokens,-1)
                for mixer_layer in self.mixer_head:
                    cls_feat = mixer_layer(cls_feat)#b,imgtoknes,64
                cls_feat = self.mixer_norm_layer(cls_feat)#b,34,64
                cls_logits = self.classifier(cls_feat)
                cls_logits = F.softmax(cls_logits / sampling_temperature, dim=-1)
                if self.use_soft_label:#建议推理选这个，训练设为fALSE
                    # weights = F.softmax(cls_logits / sampling_temperature, dim=-1)
                    z_q_t2i = torch.matmul(cls_logits, self.codebook).reshape(B, self.final_img_tokens, -1)
                    indices=cls_logits
                else:
                    indices = cls_logits.argmax(dim=-1)
                    encodings = torch.zeros(
                        indices.shape[0], self.num_tokens, device=text_features.device)#encoding_indices:b*257，num_tokens
                    encodings.scatter_(1, indices.unsqueeze(1), 1)
                    unique = indices.unique()
                    used_tokens_count = unique.numel()  # 已使用的 token 数量
                    z_q_t2i=  torch.matmul(encodings, self.codebook).view(B,self.final_img_tokens,-1)
                    unique = indices.unique()
                    used_tokens_count = unique.numel()  # 已使用的 token 数量

                return {
                    "z_q_image": z_q_t2i,
                    "indices": indices,
                }
@dataclass
class CLIPVisionCfg:
    layers: Union[Tuple[int, int, int, int], int] = 12
    width: int = 768
    head_width: int = 64
    mlp_ratio: float = 4.0
    patch_size: int = 16
    image_size: Union[Tuple[int, int], int] = 224

    ls_init_value: Optional[float] = None  # layer scale initial value
    patch_dropout: float = 0.  # what fraction of patches to dropout during training (0 would mean disabled and no patches dropped) - 0.5 to 0.75 recommended in the paper for optimal results
    attentional_pool: bool = False  # whether to use attentional pooler in the last embedding layer (overrides pool_type)
    attn_pooler_queries: int = 256  # n_queries for attentional pooler
    attn_pooler_heads: int = 8  # n heads for attentional_pooling
    no_ln_pre: bool = False  # disable pre transformer LayerNorm
    pos_embed_type: str = 'learnable'
    final_ln_after_pool: bool = False  # apply final LayerNorm after pooling
    pool_type: str = 'tok'
    output_tokens: bool = False
    act_kwargs: Optional[dict] = None
    norm_kwargs: Optional[dict] = None

    timm_model_name: Optional[str] = None  # a valid model name overrides layers, width, patch_size
    timm_model_pretrained: bool = False  # use (imagenet) pretrained weights for named model
    timm_pool: str = 'avg'  # feature pooling for timm model ('abs_attn', 'rot_attn', 'avg', '')
    timm_proj: str = 'linear'  # linear projection for timm model output ('linear', 'mlp', '')
    timm_proj_bias: bool = False  # enable bias final projection
    timm_drop: float = 0.  # head dropout
    timm_drop_path: Optional[float] = None  # backbone stochastic depth


@dataclass
class CLIPTextCfg:
    context_length: int = 77
    vocab_size: int = 49408
    hf_tokenizer_name: Optional[str] = None
    tokenizer_kwargs: Optional[dict] = None

    width: int = 512
    heads: int = 8
    layers: int = 12
    mlp_ratio: float = 4.0
    ls_init_value: Optional[float] = None  # layer scale initial value
    embed_cls: bool = False
    pad_id: int = 0
    no_causal_mask: bool = False  # disable causal masking
    final_ln_after_pool: bool = False  # apply final LayerNorm after pooling
    pool_type: str = 'argmax'
    proj_bias: bool = False
    proj_type: str = 'linear'  # control final text projection, 'none' forces no projection
    output_tokens: bool = False
    act_kwargs: dict = None
    norm_kwargs: dict = None

    # HuggingFace specific text tower config
    hf_model_name: Optional[str] = None
    hf_model_pretrained: bool = True
    hf_proj_type: str = 'mlp'
    hf_pooler_type: str = 'mean_pooler'  # attentional pooling for HF models


def get_cast_dtype(precision: str):
    cast_dtype = None
    if precision == 'bf16':
        cast_dtype = torch.bfloat16
    elif precision == 'fp16':
        cast_dtype = torch.float16
    return cast_dtype


def get_input_dtype(precision: str):
    input_dtype = None
    if precision in ('bf16', 'pure_bf16'):
        input_dtype = torch.bfloat16
    elif precision in ('fp16', 'pure_fp16'):
        input_dtype = torch.float16
    return input_dtype


def _build_vision_tower(
        embed_dim: int,
        vision_cfg: CLIPVisionCfg,
        quick_gelu: bool = False,
        cast_dtype: Optional[torch.dtype] = None
):
    if isinstance(vision_cfg, dict):
        vision_cfg = CLIPVisionCfg(**vision_cfg)

    # OpenAI models are pretrained w/ QuickGELU but native nn.GELU is both faster and more
    # memory efficient in recent PyTorch releases (>= 1.10).
    # NOTE: timm models always use native GELU regardless of quick_gelu flag.
    act_layer = QuickGELU if quick_gelu else nn.GELU

    if vision_cfg.timm_model_name:
        visual = TimmModel(
            vision_cfg.timm_model_name,
            pretrained=vision_cfg.timm_model_pretrained,
            pool=vision_cfg.timm_pool,
            proj=vision_cfg.timm_proj,
            proj_bias=vision_cfg.timm_proj_bias,
            drop=vision_cfg.timm_drop,
            drop_path=vision_cfg.timm_drop_path,
            patch_drop=vision_cfg.patch_dropout if vision_cfg.patch_dropout > 0 else None,
            embed_dim=embed_dim,
            image_size=vision_cfg.image_size,
        )
    elif isinstance(vision_cfg.layers, (tuple, list)):
        vision_heads = vision_cfg.width * 32 // vision_cfg.head_width
        visual = ModifiedResNet(
            layers=vision_cfg.layers,
            output_dim=embed_dim,
            heads=vision_heads,
            image_size=vision_cfg.image_size,
            width=vision_cfg.width,
        )
    else:
        vision_heads = vision_cfg.width // vision_cfg.head_width
        norm_layer = LayerNormFp32 if cast_dtype in (torch.float16, torch.bfloat16) else LayerNorm
        if vision_cfg.norm_kwargs:
            norm_layer = partial(norm_layer, **vision_cfg.norm_kwargs)
        if vision_cfg.act_kwargs is not None:
            act_layer = partial(act_layer, **vision_cfg.act_kwargs)

        visual = VisionTransformer(
            image_size=vision_cfg.image_size,
            patch_size=vision_cfg.patch_size,
            width=vision_cfg.width,
            layers=vision_cfg.layers,
            heads=vision_heads,
            mlp_ratio=vision_cfg.mlp_ratio,
            ls_init_value=vision_cfg.ls_init_value,
            patch_dropout=vision_cfg.patch_dropout,
            attentional_pool=vision_cfg.attentional_pool,
            attn_pooler_queries=vision_cfg.attn_pooler_queries,
            attn_pooler_heads=vision_cfg.attn_pooler_heads,
            pos_embed_type=vision_cfg.pos_embed_type,
            no_ln_pre=vision_cfg.no_ln_pre,
            final_ln_after_pool=vision_cfg.final_ln_after_pool,
            pool_type=vision_cfg.pool_type,
            output_tokens=vision_cfg.output_tokens,
            output_dim=embed_dim,
            act_layer=act_layer,
            norm_layer=norm_layer,
        )

    return visual


def _build_text_tower(
        embed_dim: int,
        text_cfg: CLIPTextCfg,
        quick_gelu: bool = False,
        cast_dtype: Optional[torch.dtype] = None,
):
    if isinstance(text_cfg, dict):
        text_cfg = CLIPTextCfg(**text_cfg)

    if text_cfg.hf_model_name:
        text = HFTextEncoder(
            text_cfg.hf_model_name,
            output_dim=embed_dim,
            proj_type=text_cfg.hf_proj_type,
            pooler_type=text_cfg.hf_pooler_type,
            pretrained=text_cfg.hf_model_pretrained,
            output_tokens=text_cfg.output_tokens,
        )
    else:
        act_layer = QuickGELU if quick_gelu else nn.GELU
        norm_layer = LayerNormFp32 if cast_dtype in (torch.float16, torch.bfloat16) else LayerNorm
        if text_cfg.norm_kwargs:
            norm_layer = partial(norm_layer, **text_cfg.norm_kwargs)
        if text_cfg.act_kwargs is not None:
            act_layer = partial(act_layer, **text_cfg.act_kwargs)

        text = TextTransformer(
            context_length=text_cfg.context_length,
            vocab_size=text_cfg.vocab_size,
            width=text_cfg.width,
            heads=text_cfg.heads,
            layers=text_cfg.layers,
            mlp_ratio=text_cfg.mlp_ratio,
            ls_init_value=text_cfg.ls_init_value,
            output_dim=embed_dim,
            embed_cls=text_cfg.embed_cls,
            no_causal_mask=text_cfg.no_causal_mask,
            pad_id=text_cfg.pad_id,
            pool_type=text_cfg.pool_type,
            proj_type=text_cfg.proj_type,
            proj_bias=text_cfg.proj_bias,
            output_tokens=text_cfg.output_tokens,
            act_layer=act_layer,
            norm_layer=norm_layer,
        )
    return text


class CLIP(nn.Module):
    output_dict: torch.jit.Final[bool]

    def __init__(
            self,
            embed_dim: int,
            vision_cfg: CLIPVisionCfg,
            text_cfg: CLIPTextCfg,
            quick_gelu: bool = False,
            init_logit_scale: float = np.log(1 / 0.07),
            init_logit_bias: Optional[float] = None,
            nonscalar_logit_scale: bool = False,
            cast_dtype: Optional[torch.dtype] = None,
            output_dict: bool = False,
    ):
        super().__init__()
        self.output_dict = output_dict
        from transformers import T5Tokenizer, T5EncoderModel, CLIPTokenizer, CLIPTextModel,CLIPVisionModel
        self.tokenizer1 = CLIPTokenizer.from_pretrained("../openai/clip-vit-large-patch14")
        self.transformer1 = CLIPTextModel.from_pretrained("../openai/clip-vit-large-patch14")#transformers版本问题，降版本 
        self.vision_encoder1 = CLIPVisionModel.from_pretrained("../openai/clip-vit-large-patch14")
        self._freeze_model(self.transformer1)
        self._freeze_model(self.vision_encoder1)
        print(f"🧊 冻结整个CLIP模型")
        self.visual = _build_vision_tower(embed_dim, vision_cfg, quick_gelu, cast_dtype)

        text = _build_text_tower(embed_dim, text_cfg, quick_gelu, cast_dtype)
        self.transformer = text.transformer
        self.context_length = text.context_length
        self.vocab_size = text.vocab_size
        self.token_embedding = text.token_embedding
        self.positional_embedding = text.positional_embedding
        self.ln_final = text.ln_final
        self.text_projection = text.text_projection
        self.text_pool_type = text.pool_type
        self.register_buffer('attn_mask', text.attn_mask, persistent=False)

        lshape = [1] if nonscalar_logit_scale else []
        self.logit_scale = nn.Parameter(torch.ones(lshape) * init_logit_scale)
        if init_logit_bias is not None:
            self.logit_bias = nn.Parameter(torch.ones(lshape) * init_logit_bias)
        else:
            self.logit_bias = None
        #stage1
        # self.CB=SemanticCodebookVQVAE_V4(train=True,stage='stage1',use_ema=True)
        #stage2
        self.CB=SemanticCodebookVQVAE_V4(train=True,stage='stage2',pretrained_path='logs/2025_10_11-16_02_46-model_ViT-B-32-lr_0.001-b_256-j_8-p_amp/epoch_best.pt',use_ema=True)
        #stage3
        # self.CB=SemanticCodebookVQVAE_V4(train=False,use_soft_label=True,use_ema=True)

    def _freeze_model(self, model):
        """冻结模型的所有参数"""
        for param in model.parameters():
            param.requires_grad = False
    def lock_image_tower(self, unlocked_groups=0, freeze_bn_stats=False):
        # lock image tower as per LiT - https://arxiv.org/abs/2111.07991
        self.visual.lock(unlocked_groups=unlocked_groups, freeze_bn_stats=freeze_bn_stats)


    @torch.jit.ignore
    def set_grad_checkpointing(self, enable=True):
        self.visual.set_grad_checkpointing(enable)
        self.transformer.grad_checkpointing = enable

    @torch.jit.ignore
    def no_weight_decay(self):
        # for timm optimizers, 1d params like logit_scale, logit_bias, ln/bn scale, biases are excluded by default
        no_wd = {'positional_embedding'}
        if hasattr(self.visual, 'no_weight_decay'):
            for n in self.visual.no_weight_decay():
                no_wd.add('visual.' + n)
        return no_wd
    def encode_image_my(self,image):
        return self.vision_encoder1(image).last_hidden_state[:,1:,:]
    def encode_text_my(self,encode_tex):
         return self.transformer1(input_ids=encode_tex.squeeze(1), output_hidden_states=False).last_hidden_state

    def encode_image(self, image, normalize: bool = False):
        features = self.visual(image)
        return F.normalize(features, dim=-1) if normalize else features

    def encode_text(self, text, normalize: bool = False):
        cast_dtype = self.transformer.get_cast_dtype()

        x = self.token_embedding(text).to(cast_dtype)  # [batch_size, n_ctx, d_model] 128,77,512

        x = x + self.positional_embedding.to(cast_dtype)
        x = self.transformer(x, attn_mask=self.attn_mask)
        x = self.ln_final(x)  # [batch_size, n_ctx, transformer.width]
        x = text_global_pool(x, text, self.text_pool_type)
        if self.text_projection is not None:
            if isinstance(self.text_projection, nn.Linear):
                x = self.text_projection(x)
            else:
                x = x @ self.text_projection

        return F.normalize(x, dim=-1) if normalize else x

    def get_logits(self, image, text):
        image_features = self.encode_image(image, normalize=True)
        text_features = self.encode_text(text, normalize=True)
        image_logits = self.logit_scale.exp() * image_features @ text_features.T
        if self.logit_bias is not None:
            image_logits += self.logit_bias
        text_logits = image_logits.T
        return image_logits, text_logits

    def forward_intermediates(
            self,
            image: Optional[torch.Tensor] = None,
            text: Optional[torch.Tensor] = None,
            image_indices: Optional[Union[int, List[int]]] = None,
            text_indices: Optional[Union[int, List[int]]] = None,
            stop_early: bool = False,
            normalize: bool = True,
            normalize_intermediates: bool = False,
            intermediates_only: bool = False,
            image_output_fmt: str = 'NCHW',
            image_output_extra_tokens: bool = False,
            text_output_fmt: str = 'NLC',
            text_output_extra_tokens: bool = False,
            output_logits: bool = False,
            output_logit_scale_bias: bool = False,
    ) -> Dict[str, Union[torch.Tensor, List[torch.Tensor]]]:
        """ Forward features that returns intermediates.

        Args:
            image: Input image tensor
            text: Input text tensor
            image_indices: For image tower, Take last n blocks if int, all if None, select matching indices if sequence
            text_indices: Take last n blocks if int, all if None, select matching indices if sequence
            stop_early: Stop iterating over blocks when last desired intermediate hit
            normalize_intermediates: Apply final norm layer to all intermediates
            normalize: L2 Normalize final features
            intermediates_only: Only return intermediate features, do not return final features
            image_output_fmt: Shape of intermediate image feature outputs
            image_output_extra_tokens: Return both prefix and spatial intermediate tokens
            text_output_fmt: Shape of intermediate text feature outputs (ignored for this model)
            text_output_extra_tokens: Return both prefix and spatial intermediate tokens (ignored for this model)
            output_logits: Include logits in output
            output_logit_scale_bias: Include the logit scale bias in the output
        Returns:

        """
        output = {}
        if intermediates_only:
            # intermediates only disables final feature normalization, and include logits
            normalize = False
            output_logits = False
        if output_logits:
            assert image is not None and text is not None, 'Both image and text inputs are required to compute logits'

        if image is not None:
            image_output = self.visual.forward_intermediates(
                image,
                indices=image_indices,
                stop_early=stop_early,
                normalize_intermediates=normalize_intermediates,
                intermediates_only=intermediates_only,
                output_fmt=image_output_fmt,
                output_extra_tokens=image_output_extra_tokens,
            )
            if normalize and "image_features" in image_output:
                image_output["image_features"] = F.normalize(image_output["image_features"], dim=-1)
            output.update(image_output)

        if text is not None:
            cast_dtype = self.transformer.get_cast_dtype()
            x = self.token_embedding(text).to(cast_dtype)  # [batch_size, n_ctx, d_model]
            x = x + self.positional_embedding.to(cast_dtype)
            x, intermediates = self.transformer.forward_intermediates(
                x,
                attn_mask=self.attn_mask,
                indices=text_indices
            )
            if normalize_intermediates:
                intermediates = [self.ln_final(xi) for xi in intermediates]

            # NOTE this model doesn't support cls embed in text transformer, no need for extra intermediate tokens
            output["text_intermediates"] = intermediates

            if not intermediates_only:
                x = self.ln_final(x)  # [batch_size, n_ctx, transformer.width]
                x = text_global_pool(x, text, self.text_pool_type)
                if self.text_projection is not None:
                    if isinstance(self.text_projection, nn.Linear):
                        x = self.text_projection(x)
                    else:
                        x = x @ self.text_projection
                if normalize:
                    x = F.normalize(x, dim=-1)
                output["text_features"] = x

        logit_scale_exp = self.logit_scale.exp() if output_logits or output_logit_scale_bias else None

        if output_logits:
            image_logits = logit_scale_exp * output["image_features"] @ output["text_features"].T
            if self.logit_bias is not None:
                image_logits += self.logit_bias
            text_logits = image_logits.T
            output["image_logits"] = image_logits
            output["text_logits"] = text_logits

        if output_logit_scale_bias:
            output["logit_scale"] = logit_scale_exp
            if self.logit_bias is not None:
                output['logit_bias'] = self.logit_bias

        return output

    def forward(
            self,
            image: Optional[torch.Tensor] = None,
            text: Optional[torch.Tensor] = None,
            txts=None,
            encode_tex=None,
        
    ):
        s_image_features = self.encode_image(image, normalize=True) if image is not None else None
        s_text_features = self.encode_text(text, normalize=True) if text is not None else None#128,512
        with torch.no_grad():
            image_features= self.encode_image_my(image).detach()
            # text_features_tokens1=self.tokenizer1(['shadow_play, a red dress with a red scarf and a red belt'], truncation=True, max_length=77, return_length=True,
            #                                 return_overflowing_tokens=False, padding="max_length", return_tensors="pt")
            # text_features_tokens1 = text_features_tokens1["input_ids"].to(image.device)
            # text_features1 = self.transformer1(input_ids=text_features_tokens1, output_hidden_states=False)
            # text_features1=text_features1.last_hidden_state.detach()
            # text_features_tokens = encode_tex["input_ids"].squeeze(1)
            text_features = self.encode_text_my(encode_tex).detach()

        if self.CB is not None and image_features is not None:
            out_all = self.CB(text_features=text_features,image_feat=image_features)
            # text_features=out_all['text_features']

            # print(out_all['cls_acc'])
            # image_features=out_all['z_e_image']
        else:
            text_features = self.encode_text(text, normalize=True) if text is not None else None#128,512


        if self.output_dict:
            out_dict = {
                "image_features": s_image_features,
                "text_features": s_text_features,
                "logit_scale": self.logit_scale.exp()
            }
            if self.logit_bias is not None:
                out_dict['logit_bias'] = self.logit_bias
            if self.CB is None:
                return out_dict,None
            else:
                return  out_dict,out_all


        if self.logit_bias is not None and self.CB is None:
            return s_image_features, s_text_features, self.logit_scale.exp(), self.logit_bias
        elif self.logit_bias is not None and self.CB is not None:
            return s_image_features, s_text_features, self.logit_scale.exp(), self.logit_bias,out_all
        elif self.CB is None:
            return s_image_features, s_text_features, self.logit_scale.exp()
        elif self.CB is not None:
            return s_image_features, s_text_features, self.logit_scale.exp(),out_all


class CustomTextCLIP(nn.Module):
    output_dict: torch.jit.Final[bool]

    def __init__(
            self,
            embed_dim: int,
            vision_cfg: CLIPVisionCfg,
            text_cfg: CLIPTextCfg,
            quick_gelu: bool = False,
            init_logit_scale: float = np.log(1 / 0.07),
            init_logit_bias: Optional[float] = None,
            nonscalar_logit_scale: bool = False,
            cast_dtype: Optional[torch.dtype] = None,
            output_dict: bool = False,
    ):
        super().__init__()
        self.output_dict = output_dict
        self.visual = _build_vision_tower(embed_dim, vision_cfg, quick_gelu, cast_dtype)
        self.text = _build_text_tower(embed_dim, text_cfg, quick_gelu, cast_dtype)
        self.context_length = self.text.context_length
        self.vocab_size = self.text.vocab_size

        lshape = [1] if nonscalar_logit_scale else []
        self.logit_scale = nn.Parameter(torch.ones(lshape) * init_logit_scale)
        if init_logit_bias is not None:
            self.logit_bias = nn.Parameter(torch.ones(lshape) * init_logit_bias)
        else:
            self.logit_bias = None

    def lock_image_tower(self, unlocked_groups=0, freeze_bn_stats=False):
        # lock image tower as per LiT - https://arxiv.org/abs/2111.07991
        self.visual.lock(unlocked_groups=unlocked_groups, freeze_bn_stats=freeze_bn_stats)

    def lock_text_tower(self, unlocked_layers: int = 0, freeze_layer_norm: bool = True):
        self.text.lock(unlocked_layers, freeze_layer_norm)

    @torch.jit.ignore
    def set_grad_checkpointing(self, enable=True):
        self.visual.set_grad_checkpointing(enable)
        self.text.set_grad_checkpointing(enable)

    @torch.jit.ignore
    def no_weight_decay(self):
        # for timm optimizers, 1d params like logit_scale, logit_bias, ln/bn scale, biases are excluded by default
        no_wd = set()
        if hasattr(self.visual, 'no_weight_decay'):
            for n in self.visual.no_weight_decay():
                no_wd.add('visual.' + n)
        if hasattr(self.text, 'no_weight_decay'):
            for n in self.text.no_weight_decay():
                no_wd.add('text.' + n)
        return no_wd

    def encode_image(self, image, normalize: bool = False):
        features = self.visual(image)
        return F.normalize(features, dim=-1) if normalize else features

    def encode_text(self, text, normalize: bool = False):
        features = self.text(text)
        return F.normalize(features, dim=-1) if normalize else features

    def get_logits(self, image, text):
        image_features = self.encode_image(image, normalize=True)
        text_features = self.encode_text(text, normalize=True)
        image_logits = self.logit_scale.exp() * image_features @ text_features.T
        if self.logit_bias is not None:
            image_logits += self.logit_bias
        text_logits = image_logits.T
        return image_logits, text_logits

    def forward_intermediates(
            self,
            image: Optional[torch.Tensor] = None,
            text: Optional[torch.Tensor] = None,
            image_indices: Optional[Union[int, List[int]]] = None,
            text_indices: Optional[Union[int, List[int]]] = None,
            stop_early: bool = False,
            normalize: bool = True,
            normalize_intermediates: bool = False,
            intermediates_only: bool = False,
            image_output_fmt: str = 'NCHW',
            image_output_extra_tokens: bool = False,
            text_output_fmt: str = 'NLC',
            text_output_extra_tokens: bool = False,
            output_logits: bool = False,
            output_logit_scale_bias: bool = False,
    ) -> Dict[str, Union[torch.Tensor, List[torch.Tensor]]]:
        """ Forward features that returns intermediates.

        Args:
            image: Input image tensor
            text: Input text tensor
            image_indices: For image tower, Take last n blocks if int, all if None, select matching indices if sequence
            text_indices: Take last n blocks if int, all if None, select matching indices if sequence
            stop_early: Stop iterating over blocks when last desired intermediate hit
            normalize: L2 Normalize final image and text features (if present)
            normalize_intermediates: Apply final encoder norm layer to all intermediates (if possible)
            intermediates_only: Only return intermediate features, do not return final features
            image_output_fmt: Shape of intermediate image feature outputs
            image_output_extra_tokens: Return both prefix and spatial intermediate tokens
            text_output_fmt: Shape of intermediate text feature outputs
            text_output_extra_tokens: Return both prefix and spatial intermediate tokens
            output_logits: Include logits in output
            output_logit_scale_bias: Include the logit scale bias in the output
        Returns:

        """
        output = {}
        if intermediates_only:
            # intermediates only disables final feature normalization, and include logits
            normalize = False
            output_logits = False
        if output_logits:
            assert image is not None and text is not None, 'Both image and text inputs are required to compute logits'

        if image is not None:
            image_output = self.visual.forward_intermediates(
                image,
                indices=image_indices,
                stop_early=stop_early,
                normalize_intermediates=normalize_intermediates,
                intermediates_only=intermediates_only,
                output_fmt=image_output_fmt,
                output_extra_tokens=image_output_extra_tokens,
            )
            if normalize and "image_features" in image_output:
                image_output["image_features"] = F.normalize(image_output["image_features"], dim=-1)
            output.update(image_output)

        if text is not None:
            text_output = self.text.forward_intermediates(
                text,
                indices=text_indices,
                stop_early=stop_early,
                normalize_intermediates=normalize_intermediates,
                intermediates_only=intermediates_only,
                output_fmt=text_output_fmt,
                output_extra_tokens=text_output_extra_tokens,
            )
            if normalize and "text_features" in text_output:
                text_output["text_features"] = F.normalize(text_output["text_features"], dim=-1)
            output.update(text_output)

        logit_scale_exp = self.logit_scale.exp() if output_logits or output_logit_scale_bias else None

        if output_logits:
            image_logits = logit_scale_exp * output["image_features"] @ output["text_features"].T
            if self.logit_bias is not None:
                image_logits += self.logit_bias
            text_logits = image_logits.T
            output["image_logits"] = image_logits
            output["text_logits"] = text_logits

        if output_logit_scale_bias:
            output["logit_scale"] = logit_scale_exp
            if self.logit_bias is not None:
                output['logit_bias'] = self.logit_bias

        return output

    def forward(
            self,
            image: Optional[torch.Tensor] = None,
            text: Optional[torch.Tensor] = None,
    ):
        image_features = self.encode_image(image, normalize=True) if image is not None else None
        text_features = self.encode_text(text, normalize=True) if text is not None else None

        if self.output_dict:
            out_dict = {
                "image_features": image_features,
                "text_features": text_features,
                "logit_scale": self.logit_scale.exp()
            }
            if self.logit_bias is not None:
                out_dict['logit_bias'] = self.logit_bias
            return out_dict

        if self.logit_bias is not None:
            return image_features, text_features, self.logit_scale.exp(), self.logit_bias
        return image_features, text_features, self.logit_scale.exp()


def convert_weights_to_lp(model: nn.Module, dtype=torch.float16):
    """Convert applicable model parameters to low-precision (bf16 or fp16)"""

    def _convert_weights(l):
        if isinstance(l, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            l.weight.data = l.weight.data.to(dtype)
            if l.bias is not None:
                l.bias.data = l.bias.data.to(dtype)

        if isinstance(l, (nn.MultiheadAttention, Attention)):
            for attr in [*[f"{s}_proj_weight" for s in ["in", "q", "k", "v"]], "in_proj_bias", "bias_k", "bias_v"]:
                tensor = getattr(l, attr)
                if tensor is not None:
                    tensor.data = tensor.data.to(dtype)

        if isinstance(l, (CLIP, TextTransformer)):
            # convert text nn.Parameter projections
            attr = getattr(l, "text_projection", None)
            if attr is not None:
                attr.data = attr.data.to(dtype)

        if isinstance(l, VisionTransformer):
            # convert vision nn.Parameter projections
            attr = getattr(l, "proj", None)
            if attr is not None:
                attr.data = attr.data.to(dtype)

    model.apply(_convert_weights)


convert_weights_to_fp16 = convert_weights_to_lp  # backwards compat


# used to maintain checkpoint compatibility
def convert_to_custom_text_state_dict(state_dict: dict):
    if 'text_projection' in state_dict:
        # old format state_dict, move text tower -> .text
        new_state_dict = {}
        for k, v in state_dict.items():
            if any(k.startswith(p) for p in (
                'text_projection',
                'positional_embedding',
                'token_embedding',
                'transformer',
                'ln_final',
            )):
                k = 'text.' + k
            new_state_dict[k] = v
        return new_state_dict
    return state_dict


def build_model_from_openai_state_dict(
        state_dict: dict,
        quick_gelu=True,
        cast_dtype=torch.float16,
):
    vit = "visual.proj" in state_dict

    if vit:
        vision_width = state_dict["visual.conv1.weight"].shape[0]
        vision_layers = len(
            [k for k in state_dict.keys() if k.startswith("visual.") and k.endswith(".attn.in_proj_weight")])
        vision_patch_size = state_dict["visual.conv1.weight"].shape[-1]
        grid_size = round((state_dict["visual.positional_embedding"].shape[0] - 1) ** 0.5)
        image_size = vision_patch_size * grid_size
    else:
        counts: list = [
            len(set(k.split(".")[2] for k in state_dict if k.startswith(f"visual.layer{b}"))) for b in [1, 2, 3, 4]]
        vision_layers = tuple(counts)
        vision_width = state_dict["visual.layer1.0.conv1.weight"].shape[0]
        output_width = round((state_dict["visual.attnpool.positional_embedding"].shape[0] - 1) ** 0.5)
        vision_patch_size = None
        assert output_width ** 2 + 1 == state_dict["visual.attnpool.positional_embedding"].shape[0]
        image_size = output_width * 32

    embed_dim = state_dict["text_projection"].shape[1]
    context_length = state_dict["positional_embedding"].shape[0]
    vocab_size = state_dict["token_embedding.weight"].shape[0]
    transformer_width = state_dict["ln_final.weight"].shape[0]
    transformer_heads = transformer_width // 64
    transformer_layers = len(set(k.split(".")[2] for k in state_dict if k.startswith(f"transformer.resblocks")))

    vision_cfg = CLIPVisionCfg(
        layers=vision_layers,
        width=vision_width,
        patch_size=vision_patch_size,
        image_size=image_size,
    )
    text_cfg = CLIPTextCfg(
        context_length=context_length,
        vocab_size=vocab_size,
        width=transformer_width,
        heads=transformer_heads,
        layers=transformer_layers,
    )
    model = CLIP(
        embed_dim,
        vision_cfg=vision_cfg,
        text_cfg=text_cfg,
        quick_gelu=quick_gelu,  # OpenAI models were trained with QuickGELU
        cast_dtype=cast_dtype,
    )

    for key in ["input_resolution", "context_length", "vocab_size"]:
        state_dict.pop(key, None)
    convert_weights_to_fp16(model)  # OpenAI state dicts are partially converted to float16
    model.load_state_dict(state_dict)
    return model.eval()


def trace_model(model, batch_size=256, device=torch.device('cpu')):
    model.eval()
    image_size = model.visual.image_size
    example_images = torch.ones((batch_size, 3, image_size, image_size), device=device)
    example_text = torch.zeros((batch_size, model.context_length), dtype=torch.int, device=device)
    model = torch.jit.trace_module(
        model,
        inputs=dict(
            forward=(example_images, example_text),
            encode_text=(example_text,),
            encode_image=(example_images,)
        ))
    model.visual.image_size = image_size
    return model


def resize_pos_embed(state_dict, model, interpolation: str = 'bicubic', antialias: bool = True):
    # Rescale the grid of position embeddings when loading from state_dict
    old_pos_embed = state_dict.get('visual.positional_embedding', None)
    if old_pos_embed is None or not hasattr(model.visual, 'grid_size'):
        return
    grid_size = to_2tuple(model.visual.grid_size)
    extra_tokens = 1  # FIXME detect different token configs (ie no class token, or more)
    new_seq_len = grid_size[0] * grid_size[1] + extra_tokens
    if new_seq_len == old_pos_embed.shape[0]:
        return

    if extra_tokens:
        pos_emb_tok, pos_emb_img = old_pos_embed[:extra_tokens], old_pos_embed[extra_tokens:]
    else:
        pos_emb_tok, pos_emb_img = None, old_pos_embed
    old_grid_size = to_2tuple(int(math.sqrt(len(pos_emb_img))))

    logging.info('Resizing position embedding grid-size from %s to %s', old_grid_size, grid_size)
    pos_emb_img = pos_emb_img.reshape(1, old_grid_size[0], old_grid_size[1], -1).permute(0, 3, 1, 2)
    pos_emb_img = F.interpolate(
        pos_emb_img,
        size=grid_size,
        mode=interpolation,
        antialias=antialias,
        align_corners=False,
    )
    pos_emb_img = pos_emb_img.permute(0, 2, 3, 1).reshape(1, grid_size[0] * grid_size[1], -1)[0]
    if pos_emb_tok is not None:
        new_pos_embed = torch.cat([pos_emb_tok, pos_emb_img], dim=0)
    else:
        new_pos_embed = pos_emb_img
    state_dict['visual.positional_embedding'] = new_pos_embed


def resize_text_pos_embed(state_dict, model, interpolation: str = 'linear', antialias: bool = False):
    pos_embed_key = 'positional_embedding' if 'positional_embedding' in state_dict else 'text.positional_embedding'
    old_pos_embed = state_dict.get(pos_embed_key, None)
    if old_pos_embed is None:
        return
    # FIXME add support for text cls_token
    model_pos_embed = getattr(model, 'positional_embedding', None)
    if model_pos_embed is None:
        model_pos_embed = getattr(model.text, 'positional_embedding', None)

    old_num_pos = old_pos_embed.shape[0]
    old_width = old_pos_embed.shape[1]
    num_pos = model_pos_embed.shape[0]
    width = model_pos_embed.shape[1]
    assert old_width == width, 'text pos_embed width changed!'
    if old_num_pos == num_pos:
        return

    logging.info('Resizing text position embedding num_pos from %s to %s', old_num_pos, num_pos)
    old_pos_embed = old_pos_embed.reshape(1, old_num_pos, old_width).permute(0, 2, 1)
    old_pos_embed = F.interpolate(
        old_pos_embed,
        size=num_pos,
        mode=interpolation,
        antialias=antialias,
        align_corners=False,
    )
    old_pos_embed = old_pos_embed.permute(0, 2, 1)[0]
    new_pos_embed = old_pos_embed

    state_dict[pos_embed_key] = new_pos_embed


def get_model_preprocess_cfg(model):
    module = getattr(model, 'visual', model)
    preprocess_cfg = getattr(module, 'preprocess_cfg', {})
    if not preprocess_cfg:
        # use separate legacy attributes if preprocess_cfg dict not found
        size = getattr(module, 'image_size')
        if size is not None:
            preprocess_cfg['size'] = size
        mean = getattr(module, 'image_mean', None)
        if mean is not None:
            preprocess_cfg['mean'] = mean
        std = getattr(module, 'image_std', None)
        if std is not None:
            preprocess_cfg['std'] = std
    return preprocess_cfg


def set_model_preprocess_cfg(model, preprocess_cfg: Dict[str, Any]):
    module = getattr(model, 'visual', model)
    module.image_mean = preprocess_cfg['mean']  # legacy attribute, keeping for bwd compat
    module.image_std = preprocess_cfg['std']  # legacy attribute, keeping for bwd compat
    module.preprocess_cfg = copy.deepcopy(preprocess_cfg)  # new attr, package all pp cfg as dict


def get_model_tokenize_cfg(model):
    module = getattr(model, 'text', model)
    cfg = {}
    context_length = getattr(module, 'context_length', None)
    if context_length is not None:
        cfg['context_length'] = context_length
    vocab_size = getattr(module, 'vocab_size', None)
    if vocab_size is not None:
        cfg['vocab_size'] = vocab_size
    return cfg