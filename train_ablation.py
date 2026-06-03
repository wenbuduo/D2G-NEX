"""
消融实验训练脚本 (Ablation Study Training Script)

支持三种消融实验模式：
1. shuffle_layer: 打乱层级顺序
2. shuffle_edge: 打乱边权重
3. flatten: 平向量基线（无图）

用法:
python train_ablation.py --dataset cifar10 --backbone resnet --ablation shuffle_layer --gnn GraphGCN --mark 1
python train_ablation.py --dataset cifar10 --backbone resnet --ablation shuffle_edge --gnn GraphGCN --mark 1
python train_ablation.py --dataset cifar10 --backbone resnet --ablation flatten --mark 1
"""

import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', message='.*datapipes.*')

import torch
import torch.nn as nn
import dgl
import collections
import numpy as np
import pandas as pd
import os
import pickle

from tqdm import tqdm
from graphify_ablation import (
    graphify_v1Topk_ShuffleLayer,
    graphify_v1Topk_ShuffleEdge,
    graphify_v4PE_ShuffleLayer,
    graphify_v4PE_ShuffleEdge,
    extract_flatten_features
)

import models
import extractor
from models.FlattenMLP import FlattenMLP, FlattenMLPDeep

from TaoistTorchKit.light import Classifier
from TaoistTorchKit.dataset import ImageToyData
from TaoistTorchKit.utils import (
    ArgParser, Logger, Tracker,
    seed_everything
)

# Auto-detect device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

LOGBASE = 50


def Decision2GraphAblation(args, backbone: nn.Module, images_dataset, graphify, **kw):
    """
    消融实验的图化函数（支持shuffle模式）
    """
    dataset_dir = kw.get('dataset_dir', 'res/NeDG_ablation')
    if not os.path.exists(dataset_dir):
        os.makedirs(dataset_dir)

    ablation_type = kw.get('ablation', 'shuffle_layer')
    mark = kw.get('mark', 'STD')

    # 根据graphify函数生成不同的文件名
    graphify_name = graphify.__name__
    if graphify in (graphify_v1Topk_ShuffleLayer, graphify_v1Topk_ShuffleEdge):
        dataset_path = os.path.join(dataset_dir, f'{args.backbone}-{args.dataset}-v1-{graphify_name}-{mark}{int(args.topk * 100)}.pkl')
    elif graphify in (graphify_v4PE_ShuffleLayer, graphify_v4PE_ShuffleEdge):
        dataset_path = os.path.join(dataset_dir, f'{args.backbone}-{args.dataset}-v4-{graphify_name}-{mark}.pkl')

    if os.path.exists(dataset_path):
        print(f"Ablation dataset exists! Loading from {dataset_path}.")
        with open(dataset_path, 'rb') as f:
            dataset = pickle.load(f)
        return dataset

    # 构建数据集
    def make_dataset_helper(loader):
        dataset = []
        progress_bar = tqdm(loader, desc=f'Ablation ({ablation_type}) Dataset constructing')
        for images, labels in progress_bar:
            with torch.no_grad():
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                if hasattr(args, 'topk'):
                    graphs = graphify(backbone.features, backbone.layer_feats, images, topk=args.topk)
                else:
                    graphs = graphify(backbone.features, backbone.layer_feats, images)
                dataset += [(dgl.batch(graphs), labels)]
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return dataset

    tset = make_dataset_helper(images_dataset.train_loader)
    eset = make_dataset_helper(images_dataset.test_loader)

    dataset = {'Train': tset, 'Test': eset}
    with open(dataset_path, 'wb') as f:
        pickle.dump(dataset, f)

    return dataset


def Decision2FlattenVector(args, backbone: nn.Module, images_dataset, **kw):
    """
    平向量基线：提取拼接特征
    """
    dataset_dir = kw.get('dataset_dir', 'res/NeDG_ablation')
    if not os.path.exists(dataset_dir):
        os.makedirs(dataset_dir)

    dataset_path = os.path.join(dataset_dir, f'{args.backbone}-{args.dataset}-flatten.pkl')
    expected_feats = sum(backbone.layer_feats)

    if os.path.exists(dataset_path):
        print(f"Flatten dataset exists! Loading from {dataset_path}.")
        with open(dataset_path, 'rb') as f:
            dataset = pickle.load(f)
        try:
            sample_feats, _ = dataset['Train'][0]
            if sample_feats.shape[1] == expected_feats:
                return dataset
            print(f"Cached flatten dataset has feature dim {sample_feats.shape[1]}, expected {expected_feats}. Rebuilding cache.")
        except (KeyError, IndexError, TypeError):
            print("Cached flatten dataset is invalid. Rebuilding cache.")

    def make_dataset_helper(loader):
        dataset = []
        progress_bar = tqdm(loader, desc='Flatten Vector Dataset constructing')
        for images, labels in progress_bar:
            with torch.no_grad():
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                flatten_feats = extract_flatten_features(backbone.features, backbone.layer_feats, images)
                dataset.append((flatten_feats, labels))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return dataset

    tset = make_dataset_helper(images_dataset.train_loader)
    eset = make_dataset_helper(images_dataset.test_loader)

    dataset = {'Train': tset, 'Test': eset}
    with open(dataset_path, 'wb') as f:
        pickle.dump(dataset, f)

    return dataset


class DataLoaderManager:
    def __init__(self, train_loader, test_loader):
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.valid_loader = test_loader


def setup_experiment_ablation(args, graphify_fn=None):
    """
    设置消融实验
    """
    assert args.load_path is not None

    checkpoint = torch.load(args.load_path, map_location=DEVICE)
    backbone = models.pickConvNet(args.backbone, args.input_size, args.num_classes).to(DEVICE)

    if isinstance(checkpoint, list):
        checkpoint = checkpoint[0]
    state_dict = checkpoint['best_model_state']
    if list(state_dict.keys())[0].startswith('model.'):
        state_dict = {k.replace('model.', ''): v for k, v in state_dict.items()}

    backbone.load_state_dict(state_dict)
    backbone.eval()

    image_dataset = ImageToyData(dataset=args.dataset,
                                 input_size=args.input_size,
                                 batch_size=args.batch_size,
                                 num_workers=args.num_workers,
                                 valid_split=0,
                                 test_split=0.2)

    # 根据消融类型选择数据处理方式
    if args.ablation == 'flatten':
        # 平向量基线
        dataset = Decision2FlattenVector(args, backbone=backbone, images_dataset=image_dataset)
        train_loader = dataset['Train']
        test_loader = dataset['Test']

        # 计算特征维度
        in_feats = sum(backbone.layer_feats)
        print(f'Flatten baseline - Total features: {in_feats}')

        # 使用MLP模型
        model = FlattenMLPDeep(in_feats=in_feats, num_classes=args.num_classes, h_feats=128).to(DEVICE)
        dataM = DataLoaderManager(train_loader, test_loader)

        return Classifier(model=model,
                         dataModule=dataM,
                         data_parser=lambda batch: (batch,)).configure_opt(args)

    else:
        # 图消融实验（shuffle_layer 或 shuffle_edge）
        dataset = Decision2GraphAblation(args, backbone=backbone,
                                        images_dataset=image_dataset,
                                        graphify=graphify_fn,
                                        ablation=args.ablation,
                                        topk=args.topk)

        train_loader = dataset['Train']
        test_loader = dataset['Test']

        # 使用GNN模型
        model = extractor.pickGraphNN(args, in_feats=args.dim).to(DEVICE)
        dataM = DataLoaderManager(train_loader, test_loader)

        return Classifier(model=model,
                         dataModule=dataM,
                         data_parser=lambda g: (g, g.ndata['v_w'])).configure_opt(args)


def run_once(args, runID, graphify_fn=None):
    seed_everything(args.seed + runID)
    model = setup_experiment_ablation(args, graphify_fn=graphify_fn)
    track = Tracker(args.patience, model=model, task='multiclass-hard', num_classes=args.num_classes)

    for epoch in range(args.epochs):
        epoch_loss, time_cost = model.train_one_epoch(track)
        val_loss, preds, reals = model.valid_one_epoch()

        valid_results = track.check_one_epoch(epoch, epoch_loss, preds, reals)

        if (epoch + 1) % LOGBASE == 0:
            logger.print_epoch_results(runID, track, valid_results, time_cost, epoch, args.epochs, val_loss)

        if track.should_early_stop():
            logger.logger.info(f'Early stopping triggered at epoch {epoch + 1}')
            break

    val_loss, preds, reals = track.best_model.test_one_epoch()
    valid_results = track.compute(preds, reals)

    # 保存模型
    ablation_suffix = f'-{args.ablation}'
    if args.ablation == 'flatten':
        track.checkpoints(f'{args.backbone}-{args.dataset}-FlattenMLP{ablation_suffix}')
    else:
        track.checkpoints(f'{args.backbone}-{args.dataset}-{args.gnn}-v{args.mark}{ablation_suffix}')

    logger.print_results(runID, track, valid_results, time_cost)

    return valid_results


def run_experiments(args, logger, graphify_fn=None):
    logger.info('*' * 20 + f' Ablation Experiment ({args.ablation}) Start ' + '*' * 20)
    logger.info(args)

    metrics = collections.defaultdict(list)
    for runID in range(args.rounds):
        results = run_once(args, runID, graphify_fn=graphify_fn)
        for k, v in results.items():
            metrics[k].append(v.item())

    logger.info('*' * 20 + ' Experiment Results: ' + '*' * 20)

    csv_data = {
        'model': f'{args.gnn if args.ablation != "flatten" else "FlattenMLP"}',
        'dataset': f'{args.dataset}',
        'backbone': f'{args.backbone}',
        'ablation': f'{args.ablation}'
    }

    for k, v in metrics.items():
        mean_v, std_v = np.mean(v), np.std(v)
        logger.info(f'{k:<5}: {mean_v:.4f} ± {std_v:.4f}')
        csv_data[k] = f'{mean_v * 100:.2f} ± {std_v * 100:.2f}'

    logger.info('*' * 20 + ' Experiment Success ' + '*' * 20)

    # 保存到单独的CSV
    csv_path = './res/csv/ablation_results.csv'
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    pd.DataFrame([csv_data]).to_csv(csv_path, mode='a', header=not os.path.exists(csv_path), index=False)

    return metrics


if __name__ == '__main__':
    import sys

    # 添加 --ablation 参数到命令行
    if '--ablation' not in sys.argv:
        print("Error: --ablation is required (shuffle_layer, shuffle_edge, or flatten)")
        sys.exit(1)

    ablation_idx = sys.argv.index('--ablation')
    ablation_value = sys.argv[ablation_idx + 1]

    # 移除 --ablation 参数，让 ArgParser 正常解析其他参数
    sys.argv.pop(ablation_idx)
    sys.argv.pop(ablation_idx)

    args = ArgParser().parse_args()
    args.ablation = ablation_value

    # 验证消融类型
    if args.ablation not in ['shuffle_layer', 'shuffle_edge', 'flatten']:
        raise ValueError("Invalid ablation type. Choose: shuffle_layer, shuffle_edge, or flatten")

    # 设置logger
    log_suffix = f'-{args.ablation}'
    if args.ablation == 'flatten':
        log_file = f'{args.backbone}-{args.dataset}-FlattenMLP{log_suffix}'
    else:
        log_file = f'{args.backbone}-{args.dataset}-{args.gnn}-v{args.mark}{log_suffix}'

    logger = Logger(log_file=log_file, task_type='multiclass-hard')

    # 选择图化函数
    if args.ablation == 'flatten':
        graphify_fn = None
    elif args.ablation == 'shuffle_layer':
        graphify_fns = {
            1: graphify_v1Topk_ShuffleLayer,
            4: graphify_v4PE_ShuffleLayer
        }
        graphify_fn = graphify_fns.get(args.mark)
    elif args.ablation == 'shuffle_edge':
        graphify_fns = {
            1: graphify_v1Topk_ShuffleEdge,
            4: graphify_v4PE_ShuffleEdge
        }
        graphify_fn = graphify_fns.get(args.mark)

    metrics = run_experiments(args, logger, graphify_fn=graphify_fn)
