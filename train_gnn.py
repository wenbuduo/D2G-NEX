import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', message='.*datapipes.*')

import torch
import torch.nn as nn
import torch.optim as optim
import dgl
import collections

import numpy as np
import pandas as pd

# Auto-detect device (CPU or CUDA)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")


import models
import extractor
import os, pickle, random

from tqdm import tqdm
from graphify import (
    graphify_v1Topk,  graphify_v2Norm, 
    graphify_v3Pos,   graphify_v4PE
)

from TaoistTorchKit.light import Classifier
from TaoistTorchKit.dataset import ImageToyData
from TaoistTorchKit.utils import (
    ArgParser, Logger, Tracker, 
    seed_everything
)



LOGBASE = 50


'''
param {*} args            所有超参数构成的命名空间
param {*} backbone        用于生成图的卷积神经网络模型
param {*} loader          用于生成训练集的目录
param {*} dataset_dir     生成数据集的存储目录
param {*} dataset_name    生成数据集的名字
description:              这个函数用于将模型的决策过程生成 graph 数据集
'''
def Decision2Graph(args, backbone: nn.Module, images_dataset, graphify, **kw):
    dataset_dir = kw.get('dataset_dir', 'res/NeDG')
    if not os.path.exists(dataset_dir):
        os.makedirs(dataset_dir)

    mark = kw.get('mark', 'STD')
    
    if graphify == graphify_v1Topk:
        topk = kw.get('topk') or 1
        dataset_path = os.path.join(dataset_dir, f'{args.backbone}-{args.dataset}-v1-{mark}{int(topk * 100)}.pkl')
    elif graphify == graphify_v2Norm:
        dataset_path = os.path.join(dataset_dir, f'{args.backbone}-{args.dataset}-v2-{mark}.pkl')
    elif graphify == graphify_v3Pos:
        dataset_path = os.path.join(dataset_dir, f'{args.backbone}-{args.dataset}-v3-{mark}.pkl')
    elif graphify == graphify_v4PE:
        dataset_path = os.path.join(dataset_dir, f'{args.backbone}-{args.dataset}-v4-{mark}.pkl')
    
    # 如果数据集已经存在，直接读取并反序列化数据集
    if os.path.exists(dataset_path):
        print(f"Dataset have been created! Loading from {dataset_path}.")
        with open(dataset_path, 'rb') as f:
            dataset = pickle.load(f)
        return dataset

    def make_dataset_helper(loader):
        dataset = []
        progress_bar = tqdm(loader, desc = f'Dataset is constructing, Backbone: {args.backbone}, Dataset: {args.dataset}.')
        for images, labels in progress_bar:
            with torch.no_grad():    # 禁用梯度计算
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                graphs = graphify(backbone.features, backbone.layer_feats, images, topk = args.topk)
                dataset += [(dgl.batch(graphs), labels)]
            if torch.cuda.is_available():
                torch.cuda.empty_cache()  # 清理未使用的缓存
        return dataset 
    
    
    tset = images_dataset.train_loader
    tset = make_dataset_helper(tset)

    eset = images_dataset.test_loader
    eset = make_dataset_helper(eset)
    
    dataset = {'Train': tset, 'Test': eset}
    with open(dataset_path, 'wb') as f:
        pickle.dump(dataset, f)
        
    return dataset


# 计算给定数据集的统计信息，返回训练图数量、测试图数量、平均节点数、平均边数。
def dataset_stats(tset, eset):
    def calculate_stats(dataset):
        total_graphs, total_nodes, total_edges = 0, 0, 0
        for batch_graph, _ in dataset:
            batch_nodes = batch_graph.batch_num_nodes()
            batch_edges = batch_graph.batch_num_edges()
            total_graphs += len(batch_nodes)
            total_nodes += batch_nodes.sum().item()
            total_edges += batch_edges.sum().item()
        return total_graphs, total_nodes, total_edges

    # 计算统计信息
    train_stats = calculate_stats(tset)
    test_stats = calculate_stats(eset)
    
    total_graphs = train_stats[0] + test_stats[0]
    total_nodes = train_stats[1] + test_stats[1]
    total_edges = train_stats[2] + test_stats[2]
    
    avg_nodes = total_nodes / total_graphs
    avg_edges = total_edges / total_graphs
    
    return train_stats[0], test_stats[0], avg_nodes, avg_edges



# 以下为实验管理相关辅助类和函数
class DataLoaderManager:
    def __init__(self, train_loader, test_loader):
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.valid_loader = test_loader


def setup_experprepare(args, graphify_fn):
    assert args.load_path is not None

    # Use auto-detected device
    checkpoint = torch.load(args.load_path, map_location=DEVICE)

    backbone = models.pickConvNet(args.backbone, args.input_size, args.num_classes).to(DEVICE)

    # Load state dict, removing 'model.' prefix if present
    if isinstance(checkpoint, list):
        checkpoint = checkpoint[0]  # Take the latest checkpoint
    state_dict = checkpoint['best_model_state']
    if list(state_dict.keys())[0].startswith('model.'):
        state_dict = {k.replace('model.', ''): v for k, v in state_dict.items()}

    backbone.load_state_dict(state_dict, strict=False)
    backbone.eval()

    # 初始化数据集
    image_dataset = ImageToyData(dataset=args.dataset,
                                 input_size=args.input_size,
                                 batch_size=args.batch_size,
                                 num_workers=args.num_workers,
                                 valid_split=0,
                                 test_split=0.2)

    # 转换为图形数据
    dataset = Decision2Graph(args, backbone=backbone,
                                  images_dataset=image_dataset,
                                  graphify=graphify_fn,
                                  remark='STD',
                                  topk=args.topk)

    # 获取数据加载器
    train_loader = dataset['Train']
    test_loader = dataset['Test']
    
    # 获取数据集统计信息
    ts, es, an, ae = dataset_stats(train_loader, test_loader)
    print(f'Training samples {ts}, Test samples: {es}, Avg node: {an}, Avg edge: {ae}.')

    # 获取实际的输入特征维度
    sample_graph, _ = next(iter(train_loader))
    actual_in_feats = sample_graph.ndata['v_w'].shape[-1]
    print(f'Actual input feature dimension: {actual_in_feats}')

    # 初始化图网络模型
    model = extractor.pickGraphNN(args, in_feats=actual_in_feats, h_feats=100).to(DEVICE)
    # 封装数据加载器到对象中
    dataM = DataLoaderManager(train_loader, test_loader)
    
    return Classifier(model = model, 
                      dataModule = dataM, 
                      data_parser = lambda g: (g, g.ndata['v_w'])).configure_opt(args)

 

# 运行一次实验
def run_once(args, runID, graphify_fn):
    seed_everything(args.seed + runID)
    model = setup_experprepare(args, graphify_fn = graphify_fn)  
    track = Tracker(args.patience, model = model, task = 'multiclass-hard', num_classes = args.num_classes) 
        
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

    track.checkpoints(f'{args.backbone}-{args.dataset}-{args.gnn}-v{args.mark}')
    logger.print_results(runID, track, valid_results, time_cost)
    
    return valid_results


# 运行多次实验取均值和标准差
def run_experiments(args, logger, graphify_fn):
    logger.info('*' * 20 + ' Experiment Start ' + '*' * 20)
    logger.info(args)

    metrics = collections.defaultdict(list)
    for runID in range(args.rounds):
        results = run_once(args, runID, graphify_fn = graphify_fn)
        for k, v in results.items():
            metrics[k].append(v.item())
    
    logger.info('*' * 20 + ' Experiment Results: ' + '*' * 20)
    
    # 同时将所有数据写入 csv 文件之中
    csv_data = {'model':   f'{args.gnn}-{args.aggr}', 
                'dataset':  f'{args.dataset}'}
    for k, v in metrics.items():
        mean_v, std_v = np.mean(v), np.std(v)
        logger.info(f'{k:<5}: {mean_v:.4f} ± {std_v:.4f}')
        csv_data[k] = f'{mean_v * 100:.2f} ± {std_v * 100:.2f}'
    
    logger.info('*' * 20 + ' Experiment Success ' + '*' * 20)
    
    # 实验完成之后，数据直接打表写入 csv 以便存储
    pd.DataFrame([csv_data]).to_csv('./res/csv/more.csv', mode='a', 
                                         header = False, 
                                         index = False)
    
    
    return metrics

if __name__ == '__main__':
    args = ArgParser().parse_args()
    logger = Logger(log_file = f'{args.backbone}-{args.dataset}-{args.gnn}-v{args.mark}', task_type = 'multiclass-hard')
    
    graphify_fns = {
        1: graphify_v1Topk,
        2: graphify_v2Norm,
        3: graphify_v3Pos,
        4: graphify_v4PE
    }
    
    metrics = run_experiments(args, logger, graphify_fn = graphify_fns[args.mark])

   