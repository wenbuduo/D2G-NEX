#!/bin/bash

dataset="cifar100"
load_path="res/weight/vgg-cifar100.pt"
num_classes=100
input_size="32 3 32 32"

# 定义所有GNN模型与对应聚合方式
declare -A gnn_models=(
    ["GraphGCN"]="none"
    ["GraphEWGCN"]="none"
    ["GraphSAGE"]="lstm"
    ["GraphEWSAGE"]="lstm"
    ["DGCNN"]="none"
    ["DGraphSAGE"]="lstm"
)

# 构建完整任务列表：所有模型 + mark1/mark4 组合
tasks=()
for gnn in "${!gnn_models[@]}"; do
    aggr=${gnn_models[$gnn]}
    for mark in 1 4; do
        dim=1
        [ "$mark" -eq 4 ] && dim=27
        tasks+=("$gnn,$aggr,$dim,$mark")
    done
done

# 逐任务串行执行：固定使用 0,1 双卡，一次只跑一个任务
for task in "${tasks[@]}"; do
    IFS=',' read -r gnn aggr dim mark <<< "$task"
    echo "============================================="
    echo "开始运行任务: $gnn | aggr=$aggr | mark=$mark | dim=$dim"
    echo "使用显卡: 0,1"
    echo "============================================="

    CUDA_VISIBLE_DEVICES=1 python train_gnn.py \
        --dataset $dataset \
        --load-path $load_path \
        --gnn $gnn \
        --aggr $aggr \
        --dim $dim \
        --mark $mark \
        --input-size $input_size \
        --backbone vgg \
        --num-classes $num_classes \
        --loss-func ce \
        --optim adam \
        --lr 0.001 \
        --batch-size 128 \
        --epochs 50 \
        --topk 1 \
        --patience 30

    echo "✅ 任务完成: $gnn aggr=$aggr mark=$mark"
    echo ""
done

echo "🎉 所有实验任务全部执行完成！"