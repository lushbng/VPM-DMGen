# VPM-DMGen

<!-- 徽章区：仓库改名后把 <user>/<repo> 全量替换即可 -->
![Python](https://img.shields.io/badge/Python-3.8.5-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-1.13.0-ee4c2c)
![License](https://img.shields.io/badge/License-Apache--2.0-green)
[![Paper](https://img.shields.io/badge/Paper-ArXiv-orange)](https://doi.org/10.48550/arXiv.2507.20083)
<!-- ![Downloads](https://img.shields.io/github/downloads/<user>/<repo>/total) -->

Official implementation of **VPM-DMGen: Visual Prior Modulation and Dynamic Pose Masking for Human Image Generation**.
<!-- ↑ 标题请替换为论文正式标题 -->

<!-- 放一张 teaser 图：assets/teaser.png，建议宽度 800 -->
<p align="center">
  <img src="assets/overview.png" width="85%">
</p>

> TODO：VPM-DMGen combines global visual priors and dynamic masking for accurate pose-guided human text-to-image generation.

## News

- **[2026.12]** Code and pretrained checkpoints are released.
- **[2025.07]** Paper released on arXiv. <!-- 按实际情况替换 -->

## TODO List

- [x] Release inference code
- [x] Release pretrained checkpoints (Human-Art / LAION-Human†)
- [x] Release training logs
- [x] Release training code (full pipeline)
- [x] Release evaluation scripts

## Installation

```bash
conda create -n vpmdmgen python=3.8 -y
conda activate vpmdmgen

pip install torch==1.13 torchvision==0.14.0 --index-url https://download.pytorch.org/whl/cu117

pip install -r requirements.txt
```


## Data Preparation

我们使用两个数据集：

**Human-Art** — 按官方划分下载，放置为：

```
data/
└── human_art/
    ├── train/
    │   ├── images/
    │   └── annotations/
    └── val/
        ├── images/
        └── annotations/
```

**LAION-Human†** — 我们从中随机抽取的子集（复现实验用），划分文件见 `data/LaionHuman`。

## Model Zoo

| Model | Backbone  | AP (Human-Art) | AP (LAION-Human†) |Checkpoint  |Codebook Checkpoint step1| |Codebook Checkpoint step2|
|---|---|---|---|---|---|---|
| VPM-DMGen (Human-Art) | SD 1.5 | 53.47 | — | [download](https://github.com/<user>/<repo>/releases/download/v1.0/vpm_dmgen_humanart.safetensors)  |[download](https://github.com/<user>/<repo>/releases/download/v1.0/vpm_dmgen_humanart.safetensors)  |[download](https://github.com/<user>/<repo>/releases/download/v1.0/vpm_dmgen_humanart.safetensors)  |
| VPM-DMGen (LAION-Human†) | SD 1.5 | — | 60.34  |[download](https://github.com/<user>/<repo>/releases/download/v1.0/vpm_dmgen_laionhuman.safetensors) |[download](https://github.com/<user>/<repo>/releases/download/v1.0/vpm_dmgen_humanart.safetensors)  |[download](https://github.com/<user>/<repo>/releases/download/v1.0/vpm_dmgen_humanart.safetensors)  |


## Evaluation

```bash
CUDA_VISIBLE_DEVICES=0,1 python eval_pose.py  --config_model configs/stable_pose/humanart/laion.yaml --ckpt  xxx/final.pth --scale 7.5 &

CUDA_VISIBLE_DEVICES=0,1  python eval_quality.py
```

## Results

与基线方法在 Human-Art 与 LAION-Human† 上的对比

### Human-Art

| Method | AP (%) ↑ | CAP (%) ↑ | PCE ↓ | FID ↓ | KID ↓ | CLIP (%) ↑ |
|---|---:|---:|---:|---:|---:|---:|
| SD* [30] | 0.24 | 55.71 | 2.30 | 11.53 | 3.36 | 33.33 |
| T2I-Adapter [24] | 27.22 | 65.65 | 1.75 | 11.92 | 2.73 | 33.27 |
| ControlNet [41] | 39.52 | 69.19 | 1.54 | 11.01 | 2.23 | 32.65 |
| Uni-ControlNet [44] | 41.94 | 69.32 | 1.48 | 14.63 | 2.30 | 32.51 |
| GLIGEN [19] | 18.24 | 69.15 | 1.46 | − | − | 32.52 |
| HumanSD [14] | 44.57 | 69.68 | 1.37 | 10.03 | 2.70 | 32.24 |
| GRPose [40] | 49.50 | 70.84 | 1.43 | 13.76 | 2.53 | 32.31 |
| MultiHuman [42] | 51.25 | 70.97 | 1.40 | 10.41 | 2.34 | 33.31 |
| Stable-Pose [36] | 48.88 | 70.83 | 1.50 | 11.12 | 2.35 | 32.60 |
| **VPM-DMGen (Ours)** | **53.47** | **72.33** | 1.56 | 10.54 | 2.54 | 32.43 |

### LAION-Human†

| Method | AP (%) ↑ | CAP (%) ↑ | PCE ↓ | FID ↓ | KID ↓ | CLIP (%) ↑ |
|---|---:|---:|---:|---:|---:|---:|
| GRPoseᴿ [40] | 58.00 | 66.39 | 1.24 | 8.26 | 4.02 | 32.31 |
| Stable-Poseᴿ [36] | 56.76 | 66.00 | 1.26 | 9.18 | 3.52 | 32.21 |
| **VPM-DMGen (Ours)** | **60.34** | **66.94** | **1.19** | 9.99 | **3.48** | 31.98 |

† 从 LAION-Human [14] 随机抽取的子集；ᴿ 表示我们复现的结果。



## Citation

```bibtex
@article{liu2025kb,
  title={KB-DMGen: Knowledge-Based Global Guidance and Dynamic Pose Masking for Human Image Generation},
  author={Liu, Shibang and Xie, Xuemei and Shi, Guangming},
  journal={arXiv preprint arXiv:2507.20083},
  year={2025}
}
```

## Acknowledgement

本仓库的代码基于 [Stable Diffusion](https://github.com/CompVis/stable-diffusion)、[Stable-Pose](https://github.com/ai-med/StablePose)、[OpenCLIP](https://github.com/mlfoundations/open_clip) 与 [mmpose](https://github.com/open-mmlab/mmpose) 构建，感谢原作者的开源工作。

