#!/bin/bash

train_datasets=(/path/to/your/train/dataset)
eval_datasets=(/path/to/your/eval/dataset)

MODEL="HCF"
export CUDA_VISIBLE_DEVICES=2

for train_dataset in "${train_datasets[@]}" 
do
    for eval_dataset in "${eval_datasets[@]}" 
    do
        current_time=$(date +"%Y%m%d_%H%M%S")
        OUTPUT_PATH="results/$MODEL/$current_time"
        mkdir -p $OUTPUT_PATH

        python main_finetune.py \
            --input_size 256 \
            --transform_mode 'crop' \
            --model $MODEL \
            --fusion_type concat \
            --data_path "$train_dataset" \
            --eval_data_path "$eval_dataset" \
            --save_ckpt_freq 1 \
            --batch_size 128 \
            --blr 1e-2 \
            --weight_decay 0.001 \
            --warmup_epochs 1 \
            --epochs 2 \
            --num_workers 16 \
            --output_dir $OUTPUT_PATH \
            --data_ratio 1 \
            --eval_ratio 1 \
            --temperature 0.25 \
            --seed 42 \
        2>&1 | tee -a $OUTPUT_PATH/log_train.txt

    done
done 