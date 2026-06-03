#!/bin/bash

dataset="cifar10"
load_path="res/weight/resnet-cifar10.pt"
num_classes=10
input_size="32 3 32 32"

declare -A gnn_models=(
    ["GraphGCN"]="none"
    ["GraphEWGCN"]="none"
    ["GraphSAGE"]="lstm"
    ["GraphEWSAGE"]="lstm"
    ["DGCNN"]="none"
    ["DGraphSAGE"]="lstm"
)

# 构建任务列表
tasks=()
for gnn in "${!gnn_models[@]}"; do
    aggr=${gnn_models[$gnn]}
    for mark in 1; do
        dim=1
        tasks+=("$gnn,$aggr,$dim,$mark")
    done
done

# 串行跑每个任务，每个任务分配两张卡
for task in "${tasks[@]}"; do
    IFS=',' read -r gnn aggr dim mark <<< "$task"
    echo "=== $gnn aggr=$aggr mark=$mark dim=$dim ==="
    CUDA_VISIBLE_DEVICES=1,4 python train_gnn.py \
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
        --patience 30
    echo "=== $gnn done ==="
done

echo "All tasks done."