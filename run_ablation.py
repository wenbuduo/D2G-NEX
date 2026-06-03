#!/usr/bin/env python
"""
批量运行消融实验脚本
Batch Ablation Study Script

用法:
  python run_ablation.py --dataset cifar10 --backbone resnet --epochs 50
  python run_ablation.py --dataset cifar10 --backbone resnet --all --epochs 50
"""

import subprocess
import sys
import argparse


def run_ablation_single(dataset, backbone, ablation, gnn, mark, epochs, aggr='none', rounds=3):
    """
    运行单个消融实验
    """
    num_classes = 10 if dataset == "cifar10" else 100
    dim = 1 if mark == 1 else 27

    if ablation == 'flatten':
        # 平向量基线不需要GNN
        cmd = [
            "python", "train_ablation.py",
            "--dataset", dataset,
            "--load-path", f"res/weight/{backbone}-{dataset}.pt",
            "--ablation", ablation,
            "--dim", str(dim),
            "--mark", str(mark),
            "--input-size", "32", "3", "32", "32",
            "--backbone", backbone,
            "--num-classes", str(num_classes),
            "--loss-func", "ce",
            "--optim", "adam",
            "--lr", "0.001",
            "--batch-size", "128",
            "--epochs", str(epochs),
            "--patience", "30",
            "--rounds", str(rounds),
            "--num-workers", "4"
        ]
    else:
        # 图消融实验
        cmd = [
            "python", "train_ablation.py",
            "--dataset", dataset,
            "--load-path", f"res/weight/{backbone}-{dataset}.pt",
            "--ablation", ablation,
            "--gnn", gnn,
            "--aggr", aggr,
            "--dim", str(dim),
            "--mark", str(mark),
            "--input-size", "32", "3", "32", "32",
            "--backbone", backbone,
            "--num-classes", str(num_classes),
            "--loss-func", "ce",
            "--optim", "adam",
            "--lr", "0.001",
            "--batch-size", "128",
            "--epochs", str(epochs),
            "--topk", "1.0",
            "--patience", "30",
            "--rounds", str(rounds),
            "--num-workers", "4"
        ]

    print(f"\n{'='*80}")
    print(f"Ablation: {ablation} | {backbone} | {dataset} | {gnn if ablation != 'flatten' else 'FlattenMLP'} | v{mark}")
    print(f"{'='*80}\n")

    try:
        result = subprocess.run(cmd, check=True)
        print(f"\n✓ Completed: {ablation} - {gnn if ablation != 'flatten' else 'FlattenMLP'} v{mark}\n")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Failed: {ablation} - {gnn if ablation != 'flatten' else 'FlattenMLP'} v{mark}")
        print(f"Error: {e}\n")
        return False


def main():
    parser = argparse.ArgumentParser(description='Run ablation studies')
    parser.add_argument('--dataset', default='cifar10', choices=['cifar10', 'cifar100'])
    parser.add_argument('--backbone', default='resnet', choices=['tinyvgg', 'resnet'])
    parser.add_argument('--gnn', default='GraphGCN',
                       choices=['GraphGCN', 'GraphEWGCN', 'GraphSAGE', 'GraphEWSAGE', 'DGCNN', 'DGraphSAGE'])
    parser.add_argument('--ablation', default='all',
                       choices=['all', 'shuffle_layer', 'shuffle_edge', 'flatten'],
                       help='Ablation type')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--rounds', type=int, default=3, help='Number of random seeds')
    parser.add_argument('--all', action='store_true', help='Run all GNN models with all ablations')
    args = parser.parse_args()

    success_count = 0
    total_count = 0

    if args.all:
        # 运行所有消融实验配置
        print("\n" + "="*80)
        print("RUNNING COMPREHENSIVE ABLATION STUDY")
        print("="*80)

        gnn_configs = [
            ('GraphGCN', 'none'),
            ('GraphEWGCN', 'none'),
            ('GraphSAGE', 'lstm'),
            ('GraphEWSAGE', 'lstm'),
            ('DGCNN', 'none'),
            ('DGraphSAGE', 'lstm'),
        ]

        ablation_types = ['shuffle_layer', 'shuffle_edge', 'flatten']
        marks = [1, 4]

        for ablation in ablation_types:
            if ablation == 'flatten':
                # 平向量基线对每个mark运行一次即可（不依赖GNN）
                for mark in marks:
                    total_count += 1
                    if run_ablation_single(args.dataset, args.backbone, ablation, 'None', mark, args.epochs, rounds=args.rounds):
                        success_count += 1
            else:
                # 图消融实验对每个GNN和mark组合运行
                for gnn_model, aggr in gnn_configs:
                    for mark in marks:
                        total_count += 1
                        if run_ablation_single(args.dataset, args.backbone, ablation, gnn_model, mark, args.epochs, aggr, rounds=args.rounds):
                            success_count += 1

        print(f"\n{'='*80}")
        print(f"ABLATION STUDY SUMMARY: {success_count}/{total_count} experiments completed successfully")
        print(f"{'='*80}\n")

    elif args.ablation == 'all':
        # 运行指定GNN的所有消融实验
        ablation_types = ['shuffle_layer', 'shuffle_edge', 'flatten']
        marks = [1, 4]
        aggr = 'none' if args.gnn in ['GraphGCN', 'GraphEWGCN', 'DGCNN'] else 'lstm'

        for ablation in ablation_types:
            for mark in marks:
                total_count += 1
                if run_ablation_single(args.dataset, args.backbone, ablation, args.gnn, mark, args.epochs, aggr, rounds=args.rounds):
                    success_count += 1

        print(f"\n{'='*80}")
        print(f"Summary: {success_count}/{total_count} ablation experiments completed")
        print(f"{'='*80}\n")

    else:
        # 运行单个消融实验
        aggr = 'none' if args.gnn in ['GraphGCN', 'GraphEWGCN', 'DGCNN'] else 'lstm'
        mark = 1  # 默认使用v1
        run_ablation_single(args.dataset, args.backbone, args.ablation, args.gnn, mark, args.epochs, aggr, rounds=args.rounds)


if __name__ == '__main__':
    main()
