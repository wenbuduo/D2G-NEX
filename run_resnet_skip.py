#!/usr/bin/env python
"""
批量运行 ResNet + Skip Connection 跨层边实验

用法:
  python run_resnet_skip.py --dataset cifar10 --epochs 500
  python run_resnet_skip.py --dataset cifar100 --epochs 500
  python run_resnet_skip.py --all --epochs 500
"""

import subprocess
import argparse


def run_single(dataset, gnn, aggr, mark, epochs, rounds):
    num_classes = 10 if dataset == "cifar10" else 100
    dim = 1 if mark == 1 else 27

    cmd = [
        "python", "train_resnet_skip.py",
        "--dataset", dataset,
        "--load-path", f"res/weight/resnet-{dataset}.pt",
        "--gnn", gnn,
        "--aggr", aggr,
        "--dim", str(dim),
        "--mark", str(mark),
        "--input-size", "32", "3", "32", "32",
        "--num-classes", str(num_classes),
        "--loss-func", "ce",
        "--optim", "adam",
        "--lr", "0.001",
        "--batch-size", "128",
        "--epochs", str(epochs),
        "--topk", "1",
        "--patience", "30",
        "--rounds", str(rounds),
        "--num-workers", "4"
    ]

    print(f"\n{'='*80}")
    print(f"ResNet-Skip | {dataset} | {gnn} | aggr={aggr} | v{mark}")
    print(f"{'='*80}\n")

    try:
        subprocess.run(cmd, check=True)
        print(f"\nCompleted: {dataset} {gnn} v{mark}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\nFailed: {dataset} {gnn} v{mark} - {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description='Run ResNet skip-connection experiments')
    parser.add_argument('--dataset', default='cifar10', choices=['cifar10', 'cifar100'])
    parser.add_argument('--gnn', default='GraphSAGE',
                       choices=['GraphGCN', 'GraphEWGCN', 'GraphSAGE', 'GraphEWSAGE', 'DGCNN', 'DGraphSAGE'])
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--all', action='store_true', help='Run all GNN models x both datasets')
    args = parser.parse_args()

    gnn_configs = [
        ('GraphGCN', 'none'),
        ('GraphEWGCN', 'none'),
        ('GraphSAGE', 'lstm'),
        ('GraphEWSAGE', 'lstm'),
        ('DGCNN', 'none'),
        ('DGraphSAGE', 'lstm'),
    ]
    marks = [1, 4]

    if args.all:
        datasets = ['cifar10', 'cifar100']
        success = total = 0
        for dataset in datasets:
            for gnn, aggr in gnn_configs:
                for mark in marks:
                    total += 1
                    if run_single(dataset, gnn, aggr, mark, args.epochs, args.rounds):
                        success += 1
        print(f"\nSummary: {success}/{total} completed")
    else:
        aggr = 'none' if args.gnn in ['GraphGCN', 'GraphEWGCN', 'DGCNN'] else 'lstm'
        run_single(args.dataset, args.gnn, aggr, mark=1, epochs=args.epochs, rounds=args.rounds)


if __name__ == '__main__':
    main()
