
#!/bin/bash

# Define base command and parameters
backbone="lenet"
gnn="GraphEWSAGE"
ag="lstm"
batch_size=1024
input_size="32 1 28 28"

# Array of datasets with their respective load paths
declare -A datasets=(
    ["mnist"]="res/weight/lenet-mnist-Ensemble.pt"
    ["fmnist"]="res/weight/lenet-fmnist-Ensemble.pt"
    ["kmnist"]="res/weight/lenet-kmnist-Ensemble.pt"
)

# Array of attack types
attacks=(
    # "cw" "pgd" "fgsm"
    "fgm"
)

# Array of epsilon values
epsilons=(0.1 0.2 0.3 0.4 0.5)

# Loop through each dataset
for dataset in "${!datasets[@]}"; do
    load_path=${datasets[$dataset]}
    
    # Loop through each attack type
    for attack in "${attacks[@]}"; do
        
        # Loop through each epsilon value
        for eps in "${epsilons[@]}"; do
            echo "Running $attack attack on $dataset with epsilon $eps"
            
            # Construct and run the command
            python tune.py --input-size $input_size --backbone $backbone --gnn $gnn -ag $ag --dataset $dataset --dim 27 --batch-size $batch_size --load-path $load_path --mode 5 -at $attack --eps $eps
        done
    done
done
