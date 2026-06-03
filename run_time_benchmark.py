"""
各网络 Decision2Graph 实际运行时间测量
测量 TinyVGG / VGG / ResNet 在 CIFAR-10/100 上的 graphify 耗时

用法:
  python run_time_benchmark.py
  python run_time_benchmark.py --dataset cifar100
  python run_time_benchmark.py --batch-size 64 --rounds 5
"""

import time
import torch
import torch.nn as nn
import numpy as np
import models

from graphify import graphify_v1Topk, graphify_v4PE
from graphify_resnet_skip import graphify_v1Topk_ResNetSkip, graphify_v4PE_ResNetSkip
from TaoistTorchKit.dataset import ImageToyData
from TaoistTorchKit.utils import seed_everything


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def measure_graphify(backbone, graphify_fn, loader, rounds=3, warmup=1):
    """测量 graphify 函数的实际耗时"""
    # 取一个 batch
    for images, _ in loader:
        images = images.to(DEVICE)
        break

    # warmup
    for _ in range(warmup):
        with torch.no_grad():
            graphify_fn(backbone.features, backbone.layer_feats, images)

    # 正式测量
    times = []
    for _ in range(rounds):
        if DEVICE.type == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            graphify_fn(backbone.features, backbone.layer_feats, images)
        if DEVICE.type == 'cuda':
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        times.append(elapsed)

    return np.mean(times), np.std(times)


def measure_forward(backbone, loader, rounds=3, warmup=1):
    """测量 backbone 前向传播耗时"""
    for images, _ in loader:
        images = images.to(DEVICE)
        break

    for _ in range(warmup):
        with torch.no_grad():
            backbone.features(images)

    times = []
    for _ in range(rounds):
        if DEVICE.type == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            backbone.features(images)
        if DEVICE.type == 'cuda':
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        times.append(elapsed)

    return np.mean(times), np.std(times)


def count_params(backbone):
    """统计 backbone 参数量"""
    return sum(p.numel() for p in backbone.parameters())


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='cifar10', choices=['cifar10', 'cifar100'])
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--rounds', type=int, default=5)
    parser.add_argument('--input-size', nargs='+', type=int, default=[32, 3, 32, 32])
    args = parser.parse_args()

    num_classes = 10 if args.dataset == 'cifar10' else 100
    input_size = tuple(args.input_size)

    # 加载数据
    dataM = ImageToyData(
        dataset=args.dataset, input_size=input_size,
        batch_size=args.batch_size, valid_split=0, test_split=0.2
    )

    backbones = {
        'TinyVGG': models.pickConvNet('tinyvgg', input_size, num_classes).to(DEVICE),
        'VGG':    models.pickConvNet('vgg', input_size, num_classes).to(DEVICE),
        'ResNet': models.pickConvNet('resnet', input_size, num_classes).to(DEVICE),
    }

    # 设置为 eval 模式
    for backbone in backbones.values():
        backbone.eval()

    graphify_fns = {
        'v1Topk': graphify_v1Topk,
        'v4PE':   graphify_v4PE,
        'v1Topk+Skip': graphify_v1Topk_ResNetSkip,
        'v4PE+Skip':   graphify_v4PE_ResNetSkip,
    }

    print(f"\n{'='*90}")
    print(f"  Decision2Graph Runtime Benchmark | {args.dataset} | batch_size={args.batch_size} | device={DEVICE}")
    print(f"{'='*90}\n")

    # ---- 表1: Backbone 基本信息 ----
    print(f"{'Backbone':<12} {'Params':>10} {'layer_feats':<25} {'Forward (ms)':>14}")
    print("-" * 65)
    for name, backbone in backbones.items():
        params = count_params(backbone)
        fwd_mean, fwd_std = measure_forward(backbone, dataM.train_loader, rounds=args.rounds)
        print(f"{name:<12} {params:>10,} {str(backbone.layer_feats):<25} {fwd_mean*1000:>10.2f} ± {fwd_std*1000:.2f}")

    # ---- 表2: Decision2Graph 耗时 ----
    print(f"\n{'Backbone':<12} {'Graphify':<14} {'Time (ms)':>14} {'Time (s/batch)':>16}")
    print("-" * 60)

    results = []
    for bb_name, backbone in backbones.items():
        for gf_name, gf_fn in graphify_fns.items():
            # ResNet+Skip 只在 ResNet 上测
            if 'Skip' in gf_name and bb_name != 'ResNet':
                continue
            # 非 Skip 版本在 ResNet 上也测（作为 baseline 对比）
            if 'Skip' not in gf_name and bb_name == 'ResNet':
                label = gf_name
            elif 'Skip' in gf_name:
                label = gf_name
            else:
                label = gf_name

            mean_t, std_t = measure_graphify(backbone, gf_fn, dataM.train_loader, rounds=args.rounds)
            print(f"{bb_name:<12} {label:<14} {mean_t*1000:>10.2f} ± {std_t*1000:.2f} {mean_t:>14.4f}")
            results.append({
                'backbone': bb_name,
                'graphify': label,
                'time_ms': f'{mean_t*1000:.2f} ± {std_t*1000:.2f}',
                'time_s': f'{mean_t:.4f}'
            })

    # ---- 保存 CSV ----
    import pandas as pd
    import os
    csv_path = './res/csv/runtime_benchmark.csv'
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    # 添加元信息
    for r in results:
        r['dataset'] = args.dataset
        r['batch_size'] = args.batch_size
        r['device'] = str(DEVICE)

    df = pd.DataFrame(results)
    df.to_csv(csv_path, mode='a', header=not os.path.exists(csv_path), index=False)
    print(f"\nResults saved to {csv_path}")

    # ---- 表3: 论文用的汇总表 ----
    print(f"\n{'='*70}")
    print(f"  Paper-ready Table: Decision2Graph Runtime (ms)")
    print(f"{'='*70}")
    print(f"{'Network':<12} {'v1Topk':>12} {'v4PE':>12} {'v1Topk+Skip':>14} {'v4PE+Skip':>14}")
    print("-" * 70)

    for bb_name in backbones:
        row = f"{bb_name:<12}"
        for gf_name in ['v1Topk', 'v4PE', 'v1Topk+Skip', 'v4PE+Skip']:
            found = [r for r in results if r['backbone'] == bb_name and r['graphify'] == gf_name]
            if found:
                row += f" {found[0]['time_ms']:>13}"
            else:
                row += f" {'N/A':>13}"
        print(row)

    print()


if __name__ == '__main__':
    main()
