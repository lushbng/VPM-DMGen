#!/bin/bash

eval "$(conda shell.bash hook)"

# while pgrep -f "python.*train" > /dev/null; do
#     echo "Training is still running, waiting..."
#     sleep 3  # 每 5 分钟检查一次
# done
# echo "All training processes finished! Running new_script.sh..."

conda activate clip 

cd /home/lsb/asdb_NewRoom/aaa_px_and_a100/lsb/work4_t2i/StablePose-main1/open_clip_main
pip install -v -e .  -i  https://mirrors.aliyun.com/pypi/simple

CUDA_VISIBLE_DEVICES=0,1,2,3,4 torchrun --nproc_per_node=5  src/open_clip_train/main.py \
    --save-frequency 1 \
    --log-every-n-steps 3 \
    --delete-previous-checkpoint \
    --report-to tensorboard \
    --train-data="label/train_data.csv"  \
    --val-data="label/val_data.csv"  \
    --csv-img-key filepath \
    --csv-caption-key title \
    --warmup 80 \
    --batch-size=128 \
    --lr=1e-3 \
    --wd=0.1 \
    --epochs=30 \
    --workers=8 \
    --model="ViT-B-32"\
    --pretrained="ViT-B-32.pt"

    # 总batch size 在256左右即可

       