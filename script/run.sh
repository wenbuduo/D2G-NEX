#!/bin/bash


# Define variables
backbone="lenet"
epoch=500
batch_size=1024
optim="adam"
lr=0.001
loss_func="ce"
input_size="32 1 28 28"

# Define datasets and corresponding weight paths
declare -A datasets=(
    ["mnist"]="res/weight/lenet-mnist.pt"
    ["kmnist"]="res/weight/lenet-kmnist.pt"
    ["fmnist"]="res/weight/lenet-fmnist.pt"
)

# Define GNN models and their respective aggregation functions if applicable
declare -A gnn_models=(
    # ["GraphGCN"]="none"
    ["GraphEWGCN"]="none"
    # ["GraphSAGE"]="lstm mean gcn pool"
    # ["GraphSAGE"]="lstm"
    ["GraphEWSAGE"]="lstm mean gcn pool"
    # ["DGCNN"]="none"
    # ["DGraphSAGE"]="lstm mean gcn pool"
    # ["DGraphSAGE"]="lstm "
    # ["GraphAT"]="lstm mean gcn pool"
)

# Function to run training
run_training() {
    local dataset=$1
    local load_path=$2
    local gnn=$3
    local aggr=$4
    local mark=$5

    # Set dimension based on mark
    local dim="none"
    if [ "$mark" -eq 1 ]; then
        dim="1"
    elif [ "$mark" -eq 4 ]; then
        dim="27"
    fi

    python train_gnn.py \
        --dataset $dataset \
        --load-path $load_path \
        --gnn $gnn \
        --aggr $aggr \
        --dim $dim \
        --mark $mark \
        --input-size $input_size \
        --backbone $backbone \
        --loss-func $loss_func \
        --optim $optim \
        --lr $lr \
        --batch-size $batch_size \
        --epoch $epoch\
        --topk 1\
        --patience 30
}

# Iterate over datasets
for dataset in "${!datasets[@]}"; do
    load_path="${datasets[$dataset]}"

    # Iterate over models and their aggregation functions
    for gnn in "${!gnn_models[@]}"; do
        aggr_funcs=${gnn_models[$gnn]}

        if [ "$aggr_funcs" == "none" ]; then
            # Run without specifying aggregation function
            run_training $dataset $load_path $gnn "none" 1
            run_training $dataset $load_path $gnn "none" 4
        else
            # Run for each aggregation function
            for aggr in $aggr_funcs; do
                run_training $dataset $load_path $gnn $aggr 1
                run_training $dataset $load_path $gnn $aggr 4
            done
        fi
    done
done

echo "All training sessions completed."
