python tune.py --input-size 32 1 28 28 --backbone lenet --gnn GraphEWSAGE -ag lstm --dataset kmnist --dim 27 --epoch 5 --batch-size 1024 --load-path res/weight/lenet-kmnist-GraphEWSAGE.pt
python tune.py --input-size 32 1 28 28 --backbone lenet --gnn GraphEWSAGE -ag lstm --dataset fmnist --dim 27 --epoch 5 --batch-size 1024 --load-path res/weight/lenet-fmnist-GraphEWSAGE.pt
python tune.py --input-size 32 1 28 28 --backbone lenet --gnn GraphEWSAGE -ag lstm --dataset mnist --dim 27 --epoch 5 --batch-size 1024 --load-path res/weight/lenet-mnist-GraphEWSAGE.pt

# python train_gnn.py --input-size 32 1 28 28 --dataset mnist --backbone lenet --load-path res/weight/lenet-mnist.pt -lr 0.001 --batch-size 1024 --epoch 500 --gnn GraphSAGE -ag lstm --mode 10   --dim 27
# python train_gnn.py --input-size 32 1 28 28 --dataset kmnist --backbone lenet --load-path res/weight/lenet-mnist.pt -lr 0.001 --batch-size 1024 --epoch 500 --gnn GraphSAGE -ag lstm --mode 10  --dim 27
# python train_gnn.py --input-size 32 1 28 28 --dataset fmnist --backbone lenet --load-path res/weight/lenet-mnist.pt -lr 0.001 --batch-size 1024 --epoch 500 --gnn GraphSAGE -ag lstm --mode 10  --dim 27


# python train_gnn.py --input-size 32 1 28 28 --dataset mnist --backbone lenet --load-path res/weight/lenet-mnist.pt -lr 0.001 --batch-size 1024 --epoch 500 --gnn GraphEWSAGE -ag lstm --mode 10   --dim 27
# python train_gnn.py --input-size 32 1 28 28 --dataset kmnist --backbone lenet --load-path res/weight/lenet-mnist.pt -lr 0.001 --batch-size 1024 --epoch 500 --gnn GraphEWSAGE -ag lstm --mode 10  --dim 27
# python train_gnn.py --input-size 32 1 28 28 --dataset fmnist --backbone lenet --load-path res/weight/lenet-mnist.pt -lr 0.001 --batch-size 1024 --epoch 500 --gnn GraphEWSAGE -ag lstm --mode 10  --dim 27


# python train_gnn.py --input-size 32 1 28 28 --dataset mnist --backbone lenet --load-path res/weight/lenet-mnist.pt -lr 0.001 --batch-size 1024 --epoch 500 --gnn GraphEWSAGE -ag lstm --mode 10
# python train_gnn.py --input-size 32 1 28 28 --dataset kmnist --backbone lenet --load-path res/weight/lenet-mnist.pt -lr 0.001 --batch-size 1024 --epoch 500 --gnn GraphEWSAGE -ag lstm --mode 10
# python train_gnn.py --input-size 32 1 28 28 --dataset fmnist --backbone lenet --load-path res/weight/lenet-mnist.pt -lr 0.001 --batch-size 1024 --epoch 500 --gnn GraphEWSAGE -ag lstm --mode 10


# python train_gnn.py --input-size 32 1 28 28 --dataset mnist --backbone lenet --load-path res/weight/lenet-mnist.pt -lr 0.001 --batch-size 1024 --epoch 500 --gnn DGraphSAGE -ag lstm --mode 10
# python train_gnn.py --input-size 32 1 28 28 --dataset kmnist --backbone lenet --load-path res/weight/lenet-mnist.pt -lr 0.001 --batch-size 1024 --epoch 500 --gnn DGraphSAGE -ag lstm --mode 10
# python train_gnn.py --input-size 32 1 28 28 --dataset fmnist --backbone lenet --load-path res/weight/lenet-mnist.pt -lr 0.001 --batch-size 1024 --epoch 500 --gnn DGraphSAGE -ag lstm --mode 10


# python tune.py --input-size 32 1 28 28 --backbone lenet --gnn GraphEWSAGE -ag lstm --dataset mnist --dim 27 --epoch 3 --batch-size 1024 --load-path res/weight/lenet-mnist-Ensemble.pt --mode 5 -at pgd --eps 0.5