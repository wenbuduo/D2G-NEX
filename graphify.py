import dgl
import torch
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx
import math

from functools import wraps
from models.CustomConv2d import CustomConv2d
from models.ResNet import ResBlock


# Define without_grad decorator locally to avoid importing train_utils (which has foolbox dependency)
def without_grad(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        with torch.no_grad():
            return func(*args, **kwargs)

    return wrapper


GPU = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
CPU = torch.device("cpu")


def normalize(tensor):
    tensor = torch.Tensor(tensor)
    if tensor.numel() == 1:
        return tensor
    mean = tensor.mean()
    std = tensor.std()
    normalized_tensor = (tensor - mean) / std
    minv, maxv = normalized_tensor.min(), normalized_tensor.max()
    return (normalized_tensor - minv) / (maxv - minv)


'''
param X: 输入图像，形状为 (B, C, H, W)
param K: 卷积核，形状为  (C, h, w)，每个通道有一个卷积核切面
return: 卷积结果，形状为 (B, C, H_out, W_out)
description: 自定义卷积操作，每个卷积核切面仅对单独一个输入特征图进行卷积操作。
'''


def interConv2d(X: torch.Tensor, K: torch.Tensor, stride: int = 1, padding: int = 0):
    # 获取输入的通道数
    C = X.shape[1]
    # 扩展K的形状以匹配conv2d的期望输入：(out_channels, in_channels/groups, h, w)
    K_expanded = K.unsqueeze(1)
    return F.conv2d(X, K_expanded, groups=C, stride=stride, padding=padding)


# 输入每一层(包含输入层)通道数，对每个通道进行编号
def nodes_indexing(layer_feats: list):
    start_idx, nodes_idx = 0, []
    for Li in layer_feats:
        nodes_idx.append(list(range(start_idx, start_idx + Li)))
        start_idx += Li
    return nodes_idx, start_idx


'''
param {nn.Sequential}   submodel       模型的主干部分
param {list}            layer_feats    每层的特征图通道数（含输入层）
param {torch.Tensor}    x              输入模型的一批数据 [B, C, H, W]
description: Top-K 策略的图形化算法，每层只保留权重最高的前 k% 节点
'''


@without_grad
def graphify_v1Topk(submodel: nn.Sequential, layer_feats: list, x: torch.Tensor, topk=1, **kw):
    global_max = nn.AdaptiveMaxPool2d(output_size=(1, 1))
    batchs, layers = x.shape[0], len(layer_feats)

    v_W0 = global_max(x).squeeze(-1).squeeze(-1)

    vertices = [[[v_W0[batch_idx][k].item() if L == 0 else 0
                  for k in range(Li)]
                 for Li, L in zip(layer_feats, range(layers))]
                for batch_idx in range(batchs)]
    edges = [[[[0 for _ in range(layer_feats[i - 1])] for _ in range(layer_feats[i])]
              for i in range(1, layers)]
             for _ in range(batchs)]

    # 构建带权的顶点与连边
    prev_fmaps = x
    for i, module in enumerate(submodel):
        kernels, stride, padding = None, None, None

        # 解析不同类型的模块，提取代表性的卷积层用于计算特征连边
        if isinstance(module, CustomConv2d):
            kernels, stride, padding = module.params().values()
        elif isinstance(module, nn.Conv2d):
            kernels, stride, padding = module.weight.data, module.stride, module.padding
        elif isinstance(module, nn.Sequential) and len(module) > 0:
            if isinstance(module[0], nn.Conv2d):
                kernels, stride, padding = module[0].weight.data, module[0].stride, module[0].padding
            elif isinstance(module[0], ResBlock):
                first_conv = module[0].conv1
                kernels, stride, padding = first_conv.weight.data, first_conv.stride, first_conv.padding
        elif isinstance(module, ResBlock):
            first_conv = module.conv1
            kernels, stride, padding = first_conv.weight.data, first_conv.stride, first_conv.padding

        # 跳过非卷积层或无法提取权重的层（如池化层、展平层），仅做前向传播
        if kernels is None:
            prev_fmaps = module(prev_fmaps)
            continue

        for k, kernel in enumerate(kernels):
            Y = interConv2d(prev_fmaps, kernel, stride, padding)
            Y_sum = Y.sum(axis=1, keepdim=True)

            e_W = global_max(Y).squeeze(-1).squeeze(-1)
            v_W = global_max(Y_sum).squeeze(-1).squeeze(-1)

            # 维护顶点与连边
            for batch_idx in range(batchs):
                vertices[batch_idx][i + 1][k] = v_W[batch_idx].item()
                # 由于 layer_feats 使用了输入层占位，前一层的特征图数量就是 layer_feats[i]
                for p in range(layer_feats[i]):
                    edges[batch_idx][i][k][p] = e_W[batch_idx][p].item()
        prev_fmaps = module(prev_fmaps)
    nodes_idx, nodes_tot = nodes_indexing(layer_feats)
    graphs = [nx.DiGraph() for _ in range(batchs)]

    for batch_idx in range(batchs):
        weighted_nodes = [(v, {'v_w': [weight]})
                          for L, Layer in enumerate(nodes_idx)
                          for v, weight in sorted(
                [(v, vertices[batch_idx][L][i]) for i, v in enumerate(Layer)],
                key=lambda x: x[1],
                reverse=True
            )[: math.ceil(len(Layer) * topk)]  # 只保留 topk 部分的顶点
                          ]

        remain_nodes = dict(weighted_nodes).keys()
        weighted_edges = [(u, v, {'e_w': [edges[batch_idx][L][k][p]]})
                          for L, Layer in enumerate(nodes_idx) if L + 1 < len(nodes_idx)
                          for p, u in enumerate(Layer) if u in remain_nodes
                          for k, v in enumerate(nodes_idx[L + 1]) if
                          v in remain_nodes and edges[batch_idx][L][k][p] != 0]

        graphs[batch_idx].add_nodes_from(weighted_nodes)
        graphs[batch_idx].add_edges_from(weighted_edges)

    return [dgl.from_networkx(G, node_attrs=['v_w'], edge_attrs=['e_w']).add_self_loop().to(GPU) for G in graphs]


@without_grad
def graphify_v2Norm(submodel: nn.Sequential, layer_feats: list, x: torch.Tensor, **kw):
    global_max = nn.AdaptiveMaxPool2d(output_size=(1, 1))
    batchs, layers = x.shape[0], len(layer_feats)

    v_W0 = global_max(x).squeeze(-1).squeeze(-1)

    vertices = [[[v_W0[batch_idx][k].item() if L == 0 else 0
                  for k in range(Li)]
                 for Li, L in zip(layer_feats, range(layers))]
                for batch_idx in range(batchs)]
    edges = [[[[0 for _ in range(layer_feats[i - 1])] for _ in range(layer_feats[i])]
              for i in range(1, layers)]
             for _ in range(batchs)]

    prev_fmaps = x
    for i, module in enumerate(submodel):
        kernels, stride, padding = None, None, None

        if isinstance(module, CustomConv2d):
            kernels, stride, padding = module.params().values()
        elif isinstance(module, nn.Conv2d):
            kernels, stride, padding = module.weight.data, module.stride, module.padding
        elif isinstance(module, nn.Sequential) and len(module) > 0:
            if isinstance(module[0], nn.Conv2d):
                kernels, stride, padding = module[0].weight.data, module[0].stride, module[0].padding
            elif isinstance(module[0], ResBlock):
                first_conv = module[0].conv1
                kernels, stride, padding = first_conv.weight.data, first_conv.stride, first_conv.padding
        elif isinstance(module, ResBlock):
            first_conv = module.conv1
            kernels, stride, padding = first_conv.weight.data, first_conv.stride, first_conv.padding

        if kernels is None:
            prev_fmaps = module(prev_fmaps)
            continue

        for k, kernel in enumerate(kernels):
            Y = interConv2d(prev_fmaps, kernel, stride, padding)
            Y_sum = Y.sum(axis=1, keepdim=True)

            e_W = global_max(Y).squeeze(-1).squeeze(-1)
            v_W = global_max(Y_sum).squeeze(-1).squeeze(-1)

            for batch_idx in range(batchs):
                vertices[batch_idx][i + 1][k] = v_W[batch_idx].item()
                for p in range(layer_feats[i]):
                    edges[batch_idx][i][k][p] = e_W[batch_idx][p].item()

        prev_fmaps = module(prev_fmaps)

    nodes_idx, nodes_tot = nodes_indexing(layer_feats)
    graphs = [nx.DiGraph() for _ in range(batchs)]
    for batch_idx in range(batchs):
        weighted_nodes = [
            (v, {'v_w': [vertices[batch_idx][L][i]]})
            for L, Layer in enumerate(nodes_idx)
            for i, v in enumerate(Layer)
        ]

        v2w = {wno[0]: wno[1]['v_w'][0] for wno in weighted_nodes}
        remain_flag = [normalize([v2w[node] for node in layer]) >= 0.5 for layer in nodes_idx]
        remain_nodes = [idx for (t1, t2) in zip(nodes_idx, remain_flag) for idx, fg in zip(t1, t2) if fg]

        weighted_nodes = [(v, attrs) for v, attrs in weighted_nodes if v in remain_nodes]
        weighted_edges = [(u, v, {'e_w': [edges[batch_idx][L][k][p]]})
                          for L, Layer in enumerate(nodes_idx) if L + 1 < len(nodes_idx)
                          for p, u in enumerate(Layer) if u in remain_nodes
                          for k, v in enumerate(nodes_idx[L + 1]) if
                          v in remain_nodes and edges[batch_idx][L][k][p] != 0]

        graphs[batch_idx].add_nodes_from(weighted_nodes)
        graphs[batch_idx].add_edges_from(weighted_edges)

    return [dgl.from_networkx(G, node_attrs=['v_w'], edge_attrs=['e_w']).add_self_loop().to(GPU) for G in graphs]


@without_grad
def graphify_v3Pos(submodel: nn.Sequential, layer_feats: list, x: torch.Tensor, **kw):
    global_max = nn.AdaptiveMaxPool2d(output_size=(1, 1))
    batchs, layers = x.shape[0], len(layer_feats)

    v_W0 = global_max(x).squeeze(-1).squeeze(-1)

    vertices = [[[v_W0[batch_idx][k].item() if L == 0 else 0
                  for k in range(Li)]
                 for Li, L in zip(layer_feats, range(layers))]
                for batch_idx in range(batchs)]
    edges = [[[[0 for _ in range(layer_feats[i - 1])] for _ in range(layer_feats[i])]
              for i in range(1, layers)]
             for _ in range(batchs)]

    prev_fmaps = x
    for i, module in enumerate(submodel):
        kernels, stride, padding = None, None, None

        if isinstance(module, CustomConv2d):
            kernels, stride, padding = module.params().values()
        elif isinstance(module, nn.Conv2d):
            kernels, stride, padding = module.weight.data, module.stride, module.padding
        elif isinstance(module, nn.Sequential) and len(module) > 0:
            if isinstance(module[0], nn.Conv2d):
                kernels, stride, padding = module[0].weight.data, module[0].stride, module[0].padding
            elif isinstance(module[0], ResBlock):
                first_conv = module[0].conv1
                kernels, stride, padding = first_conv.weight.data, first_conv.stride, first_conv.padding
        elif isinstance(module, ResBlock):
            first_conv = module.conv1
            kernels, stride, padding = first_conv.weight.data, first_conv.stride, first_conv.padding

        if kernels is None:
            prev_fmaps = module(prev_fmaps)
            continue

        for k, kernel in enumerate(kernels):
            Y = interConv2d(prev_fmaps, kernel, stride, padding)
            Y_sum = Y.sum(axis=1, keepdim=True)

            e_W = global_max(Y).squeeze(-1).squeeze(-1)
            v_W = global_max(Y_sum).squeeze(-1).squeeze(-1)

            for batch_idx in range(batchs):
                vertices[batch_idx][i + 1][k] = v_W[batch_idx].item()
                for p in range(layer_feats[i]):
                    edges[batch_idx][i][k][p] = e_W[batch_idx][p].item()

        prev_fmaps = module(prev_fmaps)

    nodes_idx, nodes_tot = nodes_indexing(layer_feats)
    graphs = [nx.DiGraph() for _ in range(batchs)]
    for batch_idx in range(batchs):
        weighted_nodes = [
            (v, {'v_w': [vertices[batch_idx][L][i], L, i]})
            for L, Layer in enumerate(nodes_idx)
            for i, v in enumerate(Layer)
        ]

        v2w = {wno[0]: wno[1]['v_w'][0] for wno in weighted_nodes}
        remain_flag = [normalize([v2w[node] for node in layer]) >= 0.5 for layer in nodes_idx]
        remain_nodes = [idx for (t1, t2) in zip(nodes_idx, remain_flag) for idx, fg in zip(t1, t2) if fg]

        weighted_nodes = [(v, attrs) for v, attrs in weighted_nodes if v in remain_nodes]
        weighted_edges = [(u, v, {'e_w': [edges[batch_idx][L][k][p]]})
                          for L, Layer in enumerate(nodes_idx) if L + 1 < len(nodes_idx)
                          for p, u in enumerate(Layer) if u in remain_nodes
                          for k, v in enumerate(nodes_idx[L + 1]) if
                          v in remain_nodes and edges[batch_idx][L][k][p] != 0]

        graphs[batch_idx].add_nodes_from(weighted_nodes)
        graphs[batch_idx].add_edges_from(weighted_edges)

    return [dgl.from_networkx(G, node_attrs=['v_w'], edge_attrs=['e_w']).add_self_loop().to(GPU) for G in graphs]


def DAGPosEnc(w, nodes_idx, nodes_tot, L, v):
    layers_tot = len(nodes_idx)

    # 创建该顶点的层和索引的 one-hot 编码
    layer_one_hot = F.one_hot(torch.tensor(L), num_classes=layers_tot).float()
    vertex_one_hot = F.one_hot(torch.tensor(v), num_classes=nodes_tot).float()

    # 拼接顶点权重和位置编码
    return torch.cat([torch.tensor([w]), layer_one_hot, vertex_one_hot])


@without_grad
def graphify_v4PE(submodel: nn.Sequential, layer_feats: list, x: torch.Tensor, **kw):
    global_max = nn.AdaptiveMaxPool2d(output_size=(1, 1))
    batchs, layers = x.shape[0], len(layer_feats)

    v_W0 = global_max(x).squeeze(-1).squeeze(-1)

    vertices = [[[v_W0[batch_idx][k].item() if L == 0 else 0
                  for k in range(Li)]
                 for Li, L in zip(layer_feats, range(layers))]
                for batch_idx in range(batchs)]
    edges = [[[[0 for _ in range(layer_feats[i - 1])] for _ in range(layer_feats[i])]
              for i in range(1, layers)]
             for _ in range(batchs)]

    prev_fmaps = x
    for i, module in enumerate(submodel):
        kernels, stride, padding = None, None, None

        if isinstance(module, CustomConv2d):
            kernels, stride, padding = module.params().values()
        elif isinstance(module, nn.Conv2d):
            kernels, stride, padding = module.weight.data, module.stride, module.padding
        elif isinstance(module, nn.Sequential) and len(module) > 0:
            if isinstance(module[0], nn.Conv2d):
                kernels, stride, padding = module[0].weight.data, module[0].stride, module[0].padding
            elif isinstance(module[0], ResBlock):
                first_conv = module[0].conv1
                kernels, stride, padding = first_conv.weight.data, first_conv.stride, first_conv.padding
        elif isinstance(module, ResBlock):
            first_conv = module.conv1
            kernels, stride, padding = first_conv.weight.data, first_conv.stride, first_conv.padding

        if kernels is None:
            prev_fmaps = module(prev_fmaps)
            continue

        for k, kernel in enumerate(kernels):
            Y = interConv2d(prev_fmaps, kernel, stride, padding)
            Y_sum = Y.sum(axis=1, keepdim=True)

            e_W = global_max(Y).squeeze(-1).squeeze(-1)
            v_W = global_max(Y_sum).squeeze(-1).squeeze(-1)

            for batch_idx in range(batchs):
                vertices[batch_idx][i + 1][k] = v_W[batch_idx].item()
                for p in range(layer_feats[i]):
                    edges[batch_idx][i][k][p] = e_W[batch_idx][p].item()

        prev_fmaps = module(prev_fmaps)

    nodes_idx, nodes_tot = nodes_indexing(layer_feats)
    graphs = [nx.DiGraph() for _ in range(batchs)]
    for batch_idx in range(batchs):
        weighted_nodes = [
            (v, {'v_w': DAGPosEnc(vertices[batch_idx][L][i], nodes_idx, nodes_tot, L, v)})
            for L, Layer in enumerate(nodes_idx)
            for i, v in enumerate(Layer)
        ]

        v2w = {wno[0]: wno[1]['v_w'][0] for wno in weighted_nodes}
        remain_flag = [normalize([v2w[node] for node in layer]) >= 0.5 for layer in nodes_idx]
        remain_nodes = [idx for (t1, t2) in zip(nodes_idx, remain_flag) for idx, fg in zip(t1, t2) if fg]

        weighted_nodes = [(v, attrs) for v, attrs in weighted_nodes if v in remain_nodes]

        if not weighted_nodes:
            top_node = max(v2w, key=v2w.get)
            weighted_nodes = [(top_node, {'v_w': [v2w[top_node]]})]
            remain_nodes = [top_node]
        weighted_edges = [(u, v, {'e_w': [edges[batch_idx][L][k][p]]})
                          for L, Layer in enumerate(nodes_idx) if L + 1 < len(nodes_idx)
                          for p, u in enumerate(Layer) if u in remain_nodes
                          for k, v in enumerate(nodes_idx[L + 1]) if
                          v in remain_nodes and edges[batch_idx][L][k][p] != 0]

        graphs[batch_idx].add_nodes_from(weighted_nodes)
        graphs[batch_idx].add_edges_from(weighted_edges)

    return [dgl.from_networkx(G, node_attrs=['v_w'], edge_attrs=['e_w']).add_self_loop().to(GPU) for G in graphs]


if __name__ == '__main__':
    pass