"""
ResNet + Skip Connection 跨层边的 GNN 训练脚本
基于 train_gnn.py，使用 graphify_resnet_skip 中的跨层边版本

用法:
  python train_resnet_skip.py --dataset cifar10 --gnn GraphSAGE --epochs 500
  python train_resnet_skip.py --dataset cifar100 --gnn GraphSAGE --epochs 500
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
import os, pickle

from tqdm import tqdm
from graphify_resnet_skip import (
    graphify_v1Topk_ResNetSkip,
    graphify_v4PE_ResNetSkip
)

import models
import extractor

from TaoistTorchKit.light import Classifier
from TaoistTorchKit.dataset import ImageToyData
from TaoistTorchKit.utils import (
    ArgParser, Logger, Tracker,
    seed_everything
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

LOGBASE = 50


def Decision2Graph_ResNetSkip(args, backbone, images_dataset, graphify, **kw):
    """构建含跨层边的 NeDG 数据集"""
    dataset_dir = kw.get('dataset_dir', 'res/NeDG_resnet_skip')
    if not os.path.exists(dataset_dir):
        os.makedirs(dataset_dir)

    mark = kw.get('mark', 'STD')
    graphify_name = graphify.__name__
    dataset_path = os.path.join(
        dataset_dir,
        f'{args.backbone}-{args.dataset}-{graphify_name}-{mark}{int(args.topk * 100)}.pkl'
    )

    if os.path.exists(dataset_path):
        print(f"Dataset exists! Loading from {dataset_path}.")
        with open(dataset_path, 'rb') as f:
            return pickle.load(f)

    def make_dataset_helper(loader):
        dataset = []
        progress_bar = tqdm(loader, desc='ResNet-Skip Dataset constructing')
        for images, labels in progress_bar:
            with torch.no_grad():
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                graphs = graphify(backbone.features, backbone.layer_feats, images, topk=args.topk)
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


class DataLoaderManager:
    def __init__(self, train_loader, test_loader):
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.valid_loader = test_loader


def dataset_stats(train_set, test_set):
    train_size = sum(labels.shape[0] for _, labels in train_set)
    test_size = sum(labels.shape[0] for _, labels in test_set)
    g, _ = train_set[0]
    avg_nodes = g.num_nodes() / g.batch_size
    avg_edges = g.num_edges() / g.batch_size
    return train_size, test_size, avg_nodes, avg_edges


def setup_experiment(args, graphify_fn):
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

    image_dataset = ImageToyData(
        dataset=args.dataset, input_size=args.input_size,
        batch_size=args.batch_size, num_workers=args.num_workers,
        valid_split=0, test_split=0.2
    )

    dataset = Decision2Graph_ResNetSkip(
        args, backbone=backbone, images_dataset=image_dataset,
        graphify=graphify_fn, mark=args.mark, topk=args.topk
    )

    train_loader = dataset['Train']
    test_loader = dataset['Test']

    ts, es, an, ae = dataset_stats(train_loader, test_loader)
    print(f'Training samples {ts}, Test samples: {es}, Avg node: {an:.1f}, Avg edge: {ae:.1f}')

    sample_graph, _ = next(iter(train_loader))
    actual_in_feats = sample_graph.ndata['v_w'].shape[-1]
    print(f'Actual input feature dimension: {actual_in_feats}')

    model = extractor.pickGraphNN(args, in_feats=actual_in_feats, h_feats=100).to(DEVICE)
    dataM = DataLoaderManager(train_loader, test_loader)

    return Classifier(
        model=model, dataModule=dataM,
        data_parser=lambda g: (g, g.ndata['v_w'])
    ).configure_opt(args)


def run_once(args, runID, graphify_fn):
    seed_everything(args.seed + runID)
    model = setup_experiment(args, graphify_fn=graphify_fn)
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
    track.checkpoints(f'{args.backbone}-{args.dataset}-{args.gnn}-v{args.mark}-ResNetSkip')
    logger.print_results(runID, track, valid_results, time_cost)

    return valid_results


def run_experiments(args, logger, graphify_fn):
    logger.info('*' * 20 + ' ResNet-Skip Experiment Start ' + '*' * 20)
    logger.info(args)

    metrics = collections.defaultdict(list)
    for runID in range(args.rounds):
        results = run_once(args, runID, graphify_fn=graphify_fn)
        for k, v in results.items():
            metrics[k].append(v.item())

    logger.info('*' * 20 + ' Experiment Results: ' + '*' * 20)

    csv_data = {
        'model': f'{args.gnn}-{args.aggr}',
        'dataset': f'{args.dataset}',
        'backbone': f'{args.backbone}',
        'variant': 'ResNetSkip'
    }
    for k, v in metrics.items():
        mean_v, std_v = np.mean(v), np.std(v)
        logger.info(f'{k:<5}: {mean_v:.4f} ± {std_v:.4f}')
        csv_data[k] = f'{mean_v * 100:.2f} ± {std_v * 100:.2f}'

    logger.info('*' * 20 + ' Experiment Success ' + '*' * 20)

    csv_path = './res/csv/resnet_skip_results.csv'
    pd.DataFrame([csv_data]).to_csv(csv_path, mode='a', header=not os.path.exists(csv_path), index=False)

    return metrics


if __name__ == '__main__':
    args = ArgParser().parse_args()

    # 强制使用 resnet backbone
    args.backbone = 'resnet'

    logger = Logger(
        log_file=f'resnet-{args.dataset}-{args.gnn}-v{args.mark}-ResNetSkip',
        task_type='multiclass-hard'
    )

    graphify_fns = {
        1: graphify_v1Topk_ResNetSkip,
        4: graphify_v4PE_ResNetSkip
    }

    metrics = run_experiments(args, logger, graphify_fn=graphify_fns[args.mark])
