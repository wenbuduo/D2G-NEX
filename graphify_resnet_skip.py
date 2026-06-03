"""
ResNet 跨层边（Skip Connection）支持的 Decision2Graph 实现

解决原 graphify.py 中 ResBlock 的 shortcut 路径未被建模为跨层边的问题。
原代码只用 conv1 权重构建相邻层边，忽略了 skip connection 的信息直通路径。

本实现为每个 ResBlock 的 shortcut 创建从输入层到输出层的跨层边：
- 1x1 Conv shortcut: 用实际卷积核权重作为边权
- Identity shortcut (维度相同): 用 1/d 均匀权重作为边权（d = 输入通道数）

用法:
    from graphify_resnet_skip import graphify_v1Topk_ResNetSkip
    graphs = graphify_v1Topk_ResNetSkip(backbone.features, backbone.layer_feats, images, topk=1.0)
"""

import dgl
import torch
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx
import math
from functools import wraps

from models.CustomConv2d import CustomConv2d
from models.ResNet import ResBlock

GPU = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def without_grad(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        with torch.no_grad():
            return func(*args, **kwargs)
    return wrapper


def normalize(tensor):
    tensor = torch.Tensor(tensor)
    if tensor.numel() == 1:
        return tensor
    mean = tensor.mean()
    std = tensor.std()
    normalized_tensor = (tensor - mean) / std
    minv, maxv = normalized_tensor.min(), normalized_tensor.max()
    return (normalized_tensor - minv) / (maxv - minv)


def interConv2d(X, K, stride=1, padding=0):
    C = X.shape[1]
    K_expanded = K.unsqueeze(1)
    return F.conv2d(X, K_expanded, groups=C, stride=stride, padding=padding)


def nodes_indexing(layer_feats):
    start_idx, nodes_idx = 0, []
    for Li in layer_feats:
        nodes_idx.append(list(range(start_idx, start_idx + Li)))
        start_idx += Li
    return nodes_idx, start_idx


def _extract_conv_params(module):
    """从模块中提取卷积核参数，返回 (kernels, stride, padding) 或 None"""
    if isinstance(module, CustomConv2d):
        return module.params().values()
    elif isinstance(module, nn.Conv2d):
        return module.weight.data, module.stride, module.padding
    elif isinstance(module, nn.Sequential) and len(module) > 0:
        if isinstance(module[0], nn.Conv2d):
            return module[0].weight.data, module[0].stride, module[0].padding
        elif isinstance(module[0], ResBlock):
            first_conv = module[0].conv1
            return first_conv.weight.data, first_conv.stride, first_conv.padding
    elif isinstance(module, ResBlock):
        return module.conv1.weight.data, module.conv1.stride, module.conv1.padding
    return None


def _get_resblocks(module):
    """从模块中提取所有 ResBlock 实例"""
    blocks = []
    if isinstance(module, ResBlock):
        blocks.append(module)
    elif isinstance(module, nn.Sequential):
        for m in module:
            if isinstance(m, ResBlock):
                blocks.append(m)
    return blocks


def _build_cross_layer_edges(submodel, layer_feats, prev_fmaps, global_max, batchs):
    """
    为 ResNet 的 skip connection 构建跨层边权重。
    返回 cross_edges[batch][src_layer][dst_node_idx][src_node_idx] = weight
    """
    # 初始化跨层边存储：cross_edges[b][src_L][dst_k][src_p]
    cross_edges = [
        [[ [0.0] * layer_feats[src_L] for _ in range(layer_feats[src_L + 1]) ]
         for src_L in range(len(layer_feats) - 1)]
        for _ in range(batchs)
    ]

    # 跟踪当前输入特征图，与主循环同步
    cur_fmaps = prev_fmaps
    for i, module in enumerate(submodel):
        resblocks = _get_resblocks(module)
        if not resblocks:
            cur_fmaps = module(cur_fmaps)
            continue

        first_block = resblocks[0]
        shortcut = first_block.shortcut
        in_ch = first_block.conv1.in_channels
        out_ch = first_block.conv2.out_channels

        if isinstance(shortcut, nn.Conv2d):
            # 1x1 Conv shortcut：用实际权重
            sc_kernels = shortcut.weight.data  # (out_ch, in_ch, 1, 1)
            sc_stride = shortcut.stride
            sc_padding = shortcut.padding

            for k in range(out_ch):
                Y = interConv2d(cur_fmaps, sc_kernels[k], sc_stride, sc_padding)
                e_W = global_max(Y).squeeze(-1).squeeze(-1)  # (B, in_ch)
                for batch_idx in range(batchs):
                    for p in range(in_ch):
                        cross_edges[batch_idx][i][k][p] = e_W[batch_idx][p].item()

        elif isinstance(shortcut, nn.Identity):
            # Identity shortcut：均匀权重
            weight = 1.0 / in_ch
            for batch_idx in range(batchs):
                for k in range(out_ch):
                    for p in range(in_ch):
                        cross_edges[batch_idx][i][k][p] = weight

        # 完整前向传播以推进特征图状态
        cur_fmaps = module(cur_fmaps)

    return cross_edges


def _build_graphs_with_skip(submodel, layer_feats, x, topk=1.0):
    """构建包含跨层边的图（NetworkX 格式）"""
    global_max = nn.AdaptiveMaxPool2d(output_size=(1, 1))
    batchs, layers = x.shape[0], len(layer_feats)
    topk = float(topk)

    v_W0 = global_max(x).squeeze(-1).squeeze(-1)

    # 初始化顶点与相邻层连边
    vertices = [[[v_W0[batch_idx][k].item() if L == 0 else 0
                  for k in range(Li)]
                 for Li, L in zip(layer_feats, range(layers))]
                for batch_idx in range(batchs)]
    edges = [[[[0 for _ in range(layer_feats[i - 1])] for _ in range(layer_feats[i])]
              for i in range(1, layers)]
             for _ in range(batchs)]

    # 正常的逐层前向传播，提取相邻层边权重
    prev_fmaps = x
    for i, module in enumerate(submodel):
        result = _extract_conv_params(module)
        if result is None:
            prev_fmaps = module(prev_fmaps)
            continue

        kernels, stride, padding = result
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

    cross_edges = _build_cross_layer_edges(submodel, layer_feats, x, global_max, batchs)
    nodes_idx, _ = nodes_indexing(layer_feats)
    graphs = []

    for batch_idx in range(batchs):
        G = nx.DiGraph()
        weighted_nodes = [
            (v, {'v_w': [weight]})
            for L, Layer in enumerate(nodes_idx)
            for v, weight in sorted(
                [(v, vertices[batch_idx][L][i]) for i, v in enumerate(Layer)],
                key=lambda t: t[1], reverse=True
            )[:math.ceil(len(Layer) * topk)]
        ]
        remain_nodes = set(dict(weighted_nodes).keys())

        # 相邻层边
        weighted_edges = [
            (u, v, {'e_w': [edges[batch_idx][L][k][p]]})
            for L, Layer in enumerate(nodes_idx) if L + 1 < len(nodes_idx)
            for p, u in enumerate(Layer) if u in remain_nodes
            for k, v in enumerate(nodes_idx[L + 1])
            if v in remain_nodes and edges[batch_idx][L][k][p] != 0
        ]

        # 跨层边（skip connection: layer i → layer i+1，跳过中间层）
        cross_weighted_edges = [
            (nodes_idx[src_L][p], nodes_idx[src_L + 1][k], {'e_w': [cross_edges[batch_idx][src_L][k][p]]})
            for src_L in range(len(layer_feats) - 1)
            for k in range(layer_feats[src_L + 1])
            for p in range(layer_feats[src_L])
            if nodes_idx[src_L][p] in remain_nodes
            and nodes_idx[src_L + 1][k] in remain_nodes
            and cross_edges[batch_idx][src_L][k][p] != 0
        ]

        G.add_nodes_from(weighted_nodes)
        G.add_edges_from(weighted_edges)
        G.add_edges_from(cross_weighted_edges)
        graphs.append(G)

    return graphs


def _nx_to_dgl(G):
    """NetworkX → DGL"""
    if len(G.nodes()) == 0:
        return dgl.graph(([], [])).to(GPU)
    if len(G.edges()) > 0:
        dgl_g = dgl.from_networkx(G, node_attrs=['v_w'], edge_attrs=['e_w'])
    else:
        dgl_g = dgl.from_networkx(G, node_attrs=['v_w'])
    return dgl_g.add_self_loop().to(GPU)


@without_grad
def graphify_v1Topk_ResNetSkip(submodel, layer_feats, x, topk=1.0, **kw):
    """v1Topk + ResNet skip connection 跨层边"""
    graphs_nx = _build_graphs_with_skip(submodel, layer_feats, x, topk)
    return [_nx_to_dgl(G) for G in graphs_nx]


@without_grad
def graphify_v4PE_ResNetSkip(submodel, layer_feats, x, **kw):
    """v4PE + ResNet skip connection 跨层边"""
    from graphify import DAGPosEnc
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
        result = _extract_conv_params(module)
        if result is None:
            prev_fmaps = module(prev_fmaps)
            continue

        kernels, stride, padding = result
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

    cross_edges = _build_cross_layer_edges(submodel, layer_feats, x, global_max, batchs)

    nodes_idx, nodes_tot = nodes_indexing(layer_feats)
    graphs = []

    for batch_idx in range(batchs):
        G = nx.DiGraph()

        weighted_nodes = [
            (v, {'v_w': DAGPosEnc(vertices[batch_idx][L][i], nodes_idx, nodes_tot, L, v)})
            for L, Layer in enumerate(nodes_idx)
            for i, v in enumerate(Layer)
        ]

        v2w = {wno[0]: wno[1]['v_w'][0] for wno in weighted_nodes}
        remain_flag = [normalize([v2w[node] for node in layer]) >= 0.5 for layer in nodes_idx]
        remain_nodes = set(idx for t1, t2 in zip(nodes_idx, remain_flag) for idx, fg in zip(t1, t2) if fg)

        weighted_nodes = [(v, attrs) for v, attrs in weighted_nodes if v in remain_nodes]
        if not weighted_nodes:
            top_node = max(v2w, key=v2w.get)
            weighted_nodes = [(top_node, {'v_w': [v2w[top_node]]})]
            remain_nodes = {top_node}

        weighted_edges = [
            (u, v, {'e_w': [edges[batch_idx][L][k][p]]})
            for L, Layer in enumerate(nodes_idx) if L + 1 < len(nodes_idx)
            for p, u in enumerate(Layer) if u in remain_nodes
            for k, v in enumerate(nodes_idx[L + 1])
            if v in remain_nodes and edges[batch_idx][L][k][p] != 0
        ]

        cross_weighted_edges = [
            (nodes_idx[src_L][p], nodes_idx[src_L + 1][k], {'e_w': [cross_edges[batch_idx][src_L][k][p]]})
            for src_L in range(len(layer_feats) - 1)
            for k in range(layer_feats[src_L + 1])
            for p in range(layer_feats[src_L])
            if nodes_idx[src_L][p] in remain_nodes
            and nodes_idx[src_L + 1][k] in remain_nodes
            and cross_edges[batch_idx][src_L][k][p] != 0
        ]

        G.add_nodes_from(weighted_nodes)
        G.add_edges_from(weighted_edges)
        G.add_edges_from(cross_weighted_edges)
        graphs.append(G)

    return [_nx_to_dgl(G) for G in graphs]


if __name__ == '__main__':
    import models

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 测试 ResNet
    backbone = models.pickConvNet('resnet', (None, 3, 32, 32), 10).to(device)
    x = torch.randn(2, 3, 32, 32).to(device)

    print(f"layer_feats: {backbone.layer_feats}")
    print(f"features modules: {[type(m).__name__ for m in backbone.features]}")

    graphs = graphify_v1Topk_ResNetSkip(backbone.features, backbone.layer_feats, x, topk=1.0)
    for i, g in enumerate(graphs):
        print(f"Graph {i}: {g.num_nodes()} nodes, {g.num_edges()} edges")

    # 对比：不带跨层边的版本
    from graphify import graphify_v1Topk
    graphs_orig = graphify_v1Topk(backbone.features, backbone.layer_feats, x, topk=1.0)
    for i, g in enumerate(graphs_orig):
        print(f"Original Graph {i}: {g.num_nodes()} nodes, {g.num_edges()} edges")
