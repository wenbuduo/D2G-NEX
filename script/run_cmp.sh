#!/bin/bash

# 定义数据集和相应的权重文件路径
declare -A datasets
datasets["mnist"]="res/weight/lenet-mnist.pt"
datasets["fmnist"]="res/weight/lenet-fmnist.pt"
datasets["kmnist"]="res/weight/lenet-kmnist.pt"

# 定义攻击类型
attacks=("fgsm" "fgm" "pgd" "cw")

# 遍历数据集和攻击类型
for dataset in "${!datasets[@]}"; do
    weight_path=${datasets[$dataset]}
    for attack in "${attacks[@]}"; do
        echo "Testing $dataset dataset with $attack attack"
        echo  "python attack.py --dataset $dataset --input-size 32 1 28 28 --load-path $weight_path -at $attack"
        python attack.py --dataset $dataset --input-size 32 1 28 28 --load-path $weight_path -at $attack
    done
done
