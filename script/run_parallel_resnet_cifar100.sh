#!/bin/bash

dataset="cifar100"
load_path="res/weight/resnet-cifar100.pt"
num_classes=100
input_size="32 3 32 32"

declare -A gnn_models=(
    ["GraphGCN"]="none"
    ["GraphEWGCN"]="none"
    ["GraphSAGE"]="lstm"
    ["GraphEWSAGE"]="lstm"
    ["DGCNN"]="none"
    ["DGraphSAGE"]="lstm"
)

GPUS=(1 4 5)

# 构建任务列表
tasks=()
for gnn in "${!gnn_models[@]}"; do
    aggr=${gnn_models[$gnn]}
    tasks+=("$gnn,$aggr,1,1")
done

# 每批 3 个任务，每张卡跑 1 个，一批跑完再跑下一批
batch_size=${#GPUS[@]}
for ((i = 0; i < ${#tasks[@]}; i += batch_size)); do
    echo "=== Batch $((i / batch_size + 1)) ==="
    pids=()
    for ((j = 0; j < batch_size && i + j < ${#tasks[@]}; j++)); do
        IFS=',' read -r gnn aggr dim mark <<< "${tasks[$i + j]}"
        gpu=${GPUS[$j]}
        echo "  GPU $gpu: $gnn aggr=$aggr mark=$mark dim=$dim"
        CUDA_VISIBLE_DEVICES=$gpu python train_gnn.py \
            --dataset $dataset \
            --load-path $load_path \
            --gnn $gnn \
            --aggr $aggr \
            --dim $dim \
            --mark $mark \
            --input-size $input_size \
            --backbone resnet \
            --num-classes $num_classes \
            --loss-func ce \
            --optim adam \
            --lr 0.001 \
            --batch-size 512 \
            --epochs 500 \
            --topk 1 \
            --patience 30 &
        pids+=($!)
    done
    # 等这一批全部跑完再启动下一批
    for pid in "${pids[@]}"; do
        wait $pid
    done
    echo "=== Batch $((i / batch_size + 1)) done ==="
done

echo "All tasks done."