#!/bin/bash

# Wait for 15 minutes (900 seconds)
# sleep 1

# Run the Python training command
# python train_cnn.py --input-size 32 3 32 32 --dataset CIFAR10  -lr 0.01 --epoch 100 --model TinyVGG --batch-size 1024
# python train_cnn.py --input-size 32 3 32 32 --dataset STL10  -lr 0.01 --epoch 100 --model TinyVGG --batch-size 1024

# python train_gnn.py --input-size 32 1 28 28 --dataset MNIST  --model LeNet --backbone LeNet --load-path res/LeNet-MNIST.pth --topk 0.3 -lr 0.001 --batch-size 1024 --epoch 500 --gnn GraphSAGE -ag mean
# python train_gnn.py --input-size 32 1 28 28 --dataset KMNIST  --model LeNet --backbone LeNet --load-path res/LeNet-KMNIST.pth --topk 0.3 -lr 0.001 --batch-size 1024 --epoch 500 --gnn GraphSAGE -ag mean
# python train_gnn.py --input-size 32 1 28 28 --dataset FMNIST  --model LeNet --backbone LeNet --load-path res/LeNet-FMNIST.pth --topk 0.3 -lr 0.001 --batch-size 1024 --epoch 500 --gnn GraphSAGE -ag mean

# python train_gnn.py --input-size 32 3 32 32 --dataset STL10    --model TinyVGG --backbone TinyVGG --load-path res/TinyVGG-STL10.pth  --topk 0.3  -lr 0.001 --batch-size 512 --epoch 500 --gnn GraphSAGE -ag mean
# python train_gnn.py --input-size 32 3 32 32 --dataset CIFAR10  --model TinyVGG --backbone TinyVGG --load-path res/TinyVGG-CIFAR10.pth --topk 0.3 -lr 0.001 --batch-size 512 --epoch 500 --gnn GraphSAGE -ag mean



# python predictablity.py --backbone LeNet --dataset MNIST --topk 0.3  --gnn DGCNN --load-path res/LeNet-MNIST/DGCNN-None-T30.pth
# python predictablity.py --backbone LeNet --dataset MNIST --topk 0.5  --gnn DGCNN --load-path res/LeNet-MNIST/DGCNN-None-T50.pth
# python predictablity.py --backbone LeNet --dataset MNIST --topk 1.0  --gnn DGCNN --load-path res/LeNet-MNIST/DGCNN-None-T100.pth

# python predictablity.py --backbone LeNet --dataset FMNIST --topk 0.3  --gnn DGCNN --load-path res/LeNet-FMNIST/DGCNN-None-T30.pth
# python predictablity.py --backbone LeNet --dataset FMNIST --topk 0.5  --gnn DGCNN --load-path res/LeNet-FMNIST/DGCNN-None-T50.pth
# python predictablity.py --backbone LeNet --dataset FMNIST --topk 1.0  --gnn DGCNN --load-path res/LeNet-FMNIST/DGCNN-None-T100.pth

# python predictablity.py --backbone LeNet --dataset KMNIST --topk 0.3  --gnn DGCNN --load-path res/LeNet-FMNIST/DGCNN-None-T30.pth
# python predictablity.py --backbone LeNet --dataset KMNIST --topk 0.5  --gnn DGCNN --load-path res/LeNet-FMNIST/DGCNN-None-T50.pth
# python predictablity.py --backbone LeNet --dataset KMNIST --topk 1.0  --gnn DGCNN --load-path res/LeNet-FMNIST/DGCNN-None-T100.pth



# python predictablity.py --backbone LeNet --dataset MNIST --topk 0.3  --gnn GraphSAGE -ag gcn  --load-path res/LeNet-MNIST/GraphSAGE-gcn-T30.pth
# python predictablity.py --backbone LeNet --dataset MNIST --topk 0.5  --gnn GraphSAGE -ag gcn  --load-path res/LeNet-MNIST/GraphSAGE-gcn-T50.pth
# python predictablity.py --backbone LeNet --dataset MNIST --topk 1.0  --gnn GraphSAGE -ag gcn  --load-path res/LeNet-MNIST/GraphSAGE-gcn-T100.pth

# python predictablity.py --backbone LeNet --dataset KMNIST --topk 0.3  --gnn  GraphSAGE -ag gcn --load-path res/LeNet-FMNIST/GraphSAGE-gcn-T30.pth
# python predictablity.py --backbone LeNet --dataset KMNIST --topk 0.5  --gnn  GraphSAGE -ag gcn --load-path res/LeNet-FMNIST/GraphSAGE-gcn-T50.pth
# python predictablity.py --backbone LeNet --dataset KMNIST --topk 1.0  --gnn  GraphSAGE -ag gcn --load-path res/LeNet-FMNIST/GraphSAGE-gcn-T100.pth

# python predictablity.py --backbone LeNet --dataset FMNIST --topk 0.3  --gnn  GraphSAGE -ag gcn --load-path res/LeNet-FMNIST/GraphSAGE-gcn-T30.pth
# python predictablity.py --backbone LeNet --dataset FMNIST --topk 0.5  --gnn  GraphSAGE -ag gcn --load-path res/LeNet-FMNIST/GraphSAGE-gcn-T50.pth
# python predictablity.py --backbone LeNet --dataset FMNIST --topk 1.0  --gnn  GraphSAGE -ag gcn --load-path res/LeNet-FMNIST/GraphSAGE-gcn-T100.pth


# python predictablity.py --backbone LeNet --dataset MNIST --topk 0.3  --gnn GraphSAGE -ag mean  --load-path res/LeNet-MNIST/GraphSAGE-mean-T30.pth
# python predictablity.py --backbone LeNet --dataset MNIST --topk 0.5  --gnn GraphSAGE -ag mean  --load-path res/LeNet-MNIST/GraphSAGE-mean-T50.pth
# python predictablity.py --backbone LeNet --dataset MNIST --topk 1.0  --gnn GraphSAGE -ag mean  --load-path res/LeNet-MNIST/GraphSAGE-mean-T100.pth

# python predictablity.py --backbone LeNet --dataset FMNIST --topk 0.3  --gnn  GraphSAGE -ag mean --load-path res/LeNet-FMNIST/GraphSAGE-mean-T30.pth
# python predictablity.py --backbone LeNet --dataset FMNIST --topk 0.5  --gnn  GraphSAGE -ag mean --load-path res/LeNet-FMNIST/GraphSAGE-mean-T50.pth
# python predictablity.py --backbone LeNet --dataset FMNIST --topk 1.0  --gnn  GraphSAGE -ag mean --load-path res/LeNet-FMNIST/GraphSAGE-mean-T100.pth

# python predictablity.py --backbone LeNet --dataset KMNIST --topk 0.3  --gnn  GraphSAGE -ag mean --load-path res/LeNet-FMNIST/GraphSAGE-mean-T30.pth
# python predictablity.py --backbone LeNet --dataset KMNIST --topk 0.5  --gnn  GraphSAGE -ag mean --load-path res/LeNet-FMNIST/GraphSAGE-mean-T50.pth
# python predictablity.py --backbone LeNet --dataset KMNIST --topk 1.0  --gnn  GraphSAGE -ag mean --load-path res/LeNet-FMNIST/GraphSAGE-mean-T100.pth

# python predictablity.py --backbone LeNet --dataset MNIST --topk 0.3  --gnn GraphSAGE -ag pool  --load-path res/LeNet-MNIST/GraphSAGE-pool-T30.pth
# python predictablity.py --backbone LeNet --dataset MNIST --topk 0.5  --gnn GraphSAGE -ag pool  --load-path res/LeNet-MNIST/GraphSAGE-pool-T50.pth
# python predictablity.py --backbone LeNet --dataset MNIST --topk 1.0  --gnn GraphSAGE -ag pool  --load-path res/LeNet-MNIST/GraphSAGE-pool-T100.pth

# python predictablity.py --backbone LeNet --dataset FMNIST --topk 0.3  --gnn  GraphSAGE -ag pool --load-path res/LeNet-FMNIST/GraphSAGE-pool-T30.pth
# python predictablity.py --backbone LeNet --dataset FMNIST --topk 0.5  --gnn  GraphSAGE -ag pool --load-path res/LeNet-FMNIST/GraphSAGE-pool-T50.pth
# python predictablity.py --backbone LeNet --dataset FMNIST --topk 1.0  --gnn  GraphSAGE -ag pool --load-path res/LeNet-FMNIST/GraphSAGE-pool-T100.pth

# python predictablity.py --backbone LeNet --dataset KMNIST --topk 0.3  --gnn  GraphSAGE -ag pool --load-path res/LeNet-FMNIST/GraphSAGE-pool-T30.pth
# python predictablity.py --backbone LeNet --dataset KMNIST --topk 0.5  --gnn  GraphSAGE -ag pool --load-path res/LeNet-FMNIST/GraphSAGE-pool-T50.pth
# python predictablity.py --backbone LeNet --dataset KMNIST --topk 1.0  --gnn  GraphSAGE -ag pool --load-path res/LeNet-FMNIST/GraphSAGE-pool-T100.pth

# python predictablity.py --backbone LeNet --dataset MNIST --topk 0.3  --gnn GraphSAGE -ag lstm  --load-path res/LeNet-MNIST/GraphSAGE-lstm-T30.pth
# python predictablity.py --backbone LeNet --dataset MNIST --topk 0.5  --gnn GraphSAGE -ag lstm  --load-path res/LeNet-MNIST/GraphSAGE-lstm-T50.pth
# python predictablity.py --backbone LeNet --dataset MNIST --topk 1.0  --gnn GraphSAGE -ag lstm  --load-path res/LeNet-MNIST/GraphSAGE-lstm-T100.pth


# python predictablity.py --backbone LeNet --dataset KMNIST --topk 0.3  --gnn  GraphSAGE -ag lstm --load-path res/LeNet-FMNIST/GraphSAGE-lstm-T30.pth
# python predictablity.py --backbone LeNet --dataset KMNIST --topk 0.5  --gnn  GraphSAGE -ag lstm --load-path res/LeNet-FMNIST/GraphSAGE-lstm-T50.pth
# python predictablity.py --backbone LeNet --dataset KMNIST --topk 1.0  --gnn  GraphSAGE -ag lstm --load-path res/LeNet-FMNIST/GraphSAGE-lstm-T100.pth

# python predictablity.py --backbone LeNet --dataset FMNIST --topk 0.3  --gnn  GraphSAGE -ag lstm --load-path res/LeNet-FMNIST/GraphSAGE-lstm-T30.pth
# python predictablity.py --backbone LeNet --dataset FMNIST --topk 0.5  --gnn  GraphSAGE -ag lstm --load-path res/LeNet-FMNIST/GraphSAGE-lstm-T50.pth
# python predictablity.py --backbone LeNet --dataset FMNIST --topk 1.0  --gnn  GraphSAGE -ag lstm --load-path res/LeNet-FMNIST/GraphSAGE-lstm-T100.pth

python train_cnnST.py --model lenet    --input-size 32 1 28 28 --batch-size 2048 --num-classes 10 --dataset mnist --epoch 10  --mode 5
python train_cnnST.py --model lenet    --input-size 32 1 28 28 --batch-size 2048 --num-classes 10 --dataset kmnist --epoch 10  --mode 5
python train_cnnST.py --model lenet    --input-size 32 1 28 28 --batch-size 2048 --num-classes 10 --dataset fmnist --epoch 10  --mode 5