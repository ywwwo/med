#!/bin/bash
set -e

# 普通单卡 A10 服务器启动脚本，不依赖 Slurm/srun。
# 冻结 ResNet/BERT 主体，只训练投影层和 RAD 融合模块，降低显存占用。
# 使用方式：在 RAD-main 目录下运行 `bash skin.sh`。

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 冻结 ResNet/BERT 主体，只训练投影层和 RAD 融合模块，降低显存占用。
python main_rad.py \
  --config ./configs/skin.yaml \
  --dataset skin \
  --output_dir ./outputs/skin50-rad-freeze-a10 \
  --loss_ratio 0.1 \
  --bert_model_name ./models/ClinicalBERT \
  --guideline_path ./guideline/qwen_maxtoken2k_skincap50_4sources.jsonl \
  --max_length 512 \
  --embed_dim 768 \
  --contrast_ratio_text 0.1 \
  --contrast_ratio_vision 0.001 \
  --freeze_image_backbone \
  --freeze_text_backbone
  
# 冻结 BERT 主体，只训练ResNet、投影层和 RAD 融合模块，降低显存占用。
python main_rad.py \
  --config ./configs/skin.yaml \
  --dataset skin \
  --output_dir ./outputs/skin50-rad-freeze-text-only \
  --loss_ratio 0.1 \
  --bert_model_name ./models/ClinicalBERT \
  --guideline_path ./guideline/qwen_maxtoken2k_skincap50_4sources.jsonl \
  --max_length 512 \
  --embed_dim 768 \
  --contrast_ratio_text 0.1 \
  --contrast_ratio_vision 0.001 \
  --freeze_text_backbone
