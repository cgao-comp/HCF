
MODEL="HCF"
RESUME_PATH=""
export CUDA_VISIBLE_DEVICES=2
eval_datasets=(/path/to/your/eval/dataset)
for eval_dataset in "${eval_datasets[@]}"
do
    python main_finetune.py \
        --input_size 256 \
        --transform_mode 'crop' \
        --model $MODEL \
        --eval_data_path $eval_dataset \
        --batch_size 64 \
        --num_workers 8 \
        --output_dir $RESUME_PATH \
        --resume $RESUME_PATH/checkpoint-best.pth \
        --eval True
done