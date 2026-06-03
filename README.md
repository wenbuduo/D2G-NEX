# Graphify: CNN 决策过程图形化与 GNN 分类

将 CNN 的内部决策过程建模为有向图（节点 = 通道，边 = 激活关系），再用 GNN 进行分类，以提升模型可解释性与鲁棒性。

## 工作流程

```
图像数据 → 预训练CNN → 图形化算法(graphify) → DGL图数据 → GNN → 分类结果
```

## 项目结构

```
├── models/                 # CNN 模型 (LeNet, VGG, ResNet, CustomConv2d, StackingEnsemble, FlattenMLP)
├── extractor/              # GNN 模型 (DGCNN, GraphSAGE, GraphEWSAGE, GraphGCN, GraphEWGCN, GraphAT, DGraphSAGE)
├── TaoistTorchKit/         # 工具库 (数据集加载, 日志, 指标追踪, 参数解析)
├── graphify.py             # 核心: 4种图形化算法 (v1Topk / v2Norm / v3Pos / v4PE)
├── graphify_ablation.py    # 消融实验: 打乱层级 / 打乱边权 / 平向量特征提取
├── graphify_resnet_skip.py # ResNet skip connection 跨层边支持
├── train_cnnst.py          # CNN 标准训练
├── train_cnnAT.py          # CNN 对抗训练 (MadryAT / ALP / TRADES)
├── train_gnn.py            # GNN 训练 (主实验入口)
├── train_ablation.py       # 消融实验训练
├── train_resnet_skip.py    # ResNet 跨层边实验训练
├── train_utils.py          # 对抗攻击封装 / 损失函数 / 测试工具
├── attack.py               # 对抗攻击成功率测试 (FGSM / FGM / PGD / CW)
├── tune.py                 # CNN+GNN 集成 (StackingEnsemble) 训练与鲁棒性测试
├── roc.py                  # ROC 曲线绘制
├── time_complex.py         # 图形化算法时间复杂度测量
├── time_complex_plot.py    # 时间复杂度绘图
├── run_time_benchmark.py   # 各网络实际 graphify 耗时对比
├── run_cifar_simple.py     # CIFAR 批量实验脚本
├── run_ablation.py         # 消融实验批量脚本
├── run_resnet_skip.py      # ResNet 跨层边实验批量脚本
└── script/                 # Shell 脚本集合
```

## 环境安装

```bash
conda create -n graphify python=3.8 && conda activate graphify
pip install torch torchvision dgl networkx foolbox torchmetrics tqdm pandas scikit-learn
```

> 完整依赖见 `requirements.txt`

## 快速开始

### 1. 训练 CNN 基础模型

```bash
python train_cnnst.py --model lenet --input-size 32 1 28 28 --batch-size 512 \
    --num-classes 10 --dataset mnist --epoch 50
```

### 2. 训练 GNN 分类器

```bash
# v1Topk + DGCNN
python train_gnn.py --dataset mnist --load-path res/weight/lenet-mnist.pt \
    --gnn DGCNN --aggr none --dim 1 --mark 1 --input-size 32 1 28 28 \
    --backbone lenet --loss-func ce --optim adam --lr 0.001 \
    --batch-size 1024 --epoch 500 --topk 1 --patience 30

# v4PE + GraphSAGE
python train_gnn.py --dataset mnist --load-path res/weight/lenet-mnist.pt \
    --gnn GraphSAGE --aggr lstm --dim 27 --mark 4 --input-size 32 1 28 28 \
    --backbone lenet --loss-func ce --optim adam --lr 0.001 \
    --batch-size 1024 --epoch 500 --topk 1 --patience 30
```

### 3. 对抗训练

```bash
python train_cnnAT.py --model lenet --input-size 32 1 28 28 --batch-size 512 \
    --num-classes 10 --dataset mnist --epoch 10 \
    --load-path ./res/weight/lenet-mnist.pt --train-remark AT
```

## 关键参数

| 参数 | 说明 | 取值 |
|------|------|------|
| `--mark` | 图形化版本 | `1`=TopK, `2`=Norm, `3`=Pos, `4`=PE |
| `--gnn` | GNN 模型 | `DGCNN`, `GraphSAGE`, `GraphEWSAGE`, `GraphGCN`, `GraphEWGCN`, `DGraphSAGE`, `GraphAT` |
| `--aggr` | 聚合函数 | `mean`, `lstm`, `gcn`, `pool`, `none` |
| `--dim` | 节点特征维度 | `1`(仅权重) / `27`(权重+one-hot位置编码) |
| `--topk` | Top-K 保留比例 | 仅 `mark=1` 时生效 |

## 图形化算法

| 版本 | 节点选择 | 节点特征 | 说明 |
|------|----------|----------|------|
| v1Topk | Top-K 权重 | `[weight]` | 速度快，适合大规模实验 |
| v2Norm | 归一化≥0.5 | `[weight]` | 自适应阈值 |
| v3Pos | 归一化≥0.5 | `[weight, layer_idx, node_idx]` | 加入位置信息 |
| v4PE | 归一化≥0.5 | `[weight] + layer_one_hot + node_one_hot` | 完整位置编码，通常性能最佳 |

## 消融实验

```bash
# 打乱图的层级结构
python train_ablation.py --dataset cifar10 --backbone resnet --ablation shuffle_layer \
    --gnn GraphGCN --mark 1

# 打乱边权重
python train_ablation.py --dataset cifar10 --backbone resnet --ablation shuffle_edge \
    --gnn GraphGCN --mark 1

# 平向量基线 (无图结构)
python train_ablation.py --dataset cifar10 --backbone resnet --ablation flatten --mark 1

# 批量运行全部消融实验
python run_ablation.py --dataset cifar10 --backbone resnet --all --epochs 50
```

## 输出

- **模型权重**: `res/weight/`
- **图数据集缓存**: `res/NeDG/` (`.pkl` 格式，删除可重新生成)
- **训练日志**: `res/log/`
- **实验结果 CSV**: `res/csv/`

## 注意事项

1. 首次运行 GNN 训练前，必须先训练并保存对应的 CNN 模型
2. 图形化过程内存开销较大，建议根据显存调整 `--batch-size`
3. 设备自动检测 (CUDA/CPU)，无需手动修改
