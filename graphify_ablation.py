"""
消融实验的图化算法
简化版本 - 基于原始graphify.py
"""

import dgl
import torch
import torch.nn as nn
import networkx as nx
import random
from graphify import (
    without_grad,
    GPU,
    interConv2d,
    nodes_indexing,
    normalize,
    DAGPosEnc
)
import math


def _nx_to_dgl(G):
    """安全地将NetworkX图转换为DGL图"""
    if len(G.nodes()) == 0:
        dgl_g = dgl.graph(([], []))
        return dgl_g.to(GPU)

    if len(G.edges()) > 0:
        dgl_g = dgl.from_networkx(G, node_attrs=['v_w'], edge_attrs=['e_w'])
    else:
        dgl_g = dgl.from_networkx(G, node_attrs=['v_w'])

    return dgl_g.add_self_loop().to(GPU)


@without_grad
def graphify_v1Topk_ShuffleLayer(submodel, layer_feats, x, topk=1.0, **kw):
    """基于v1Topk，但随机打乱节点的层级归属"""
    graphs_nx = _build_graphs_v1(submodel, layer_feats, x, float(topk))

    graphs_shuffled = []
    for G in graphs_nx:
        if len(G.nodes()) == 0:
            graphs_shuffled.append(G)
            continue

        G_new = nx.DiGraph()
        G_new.add_nodes_from(G.nodes(data=True))

        edges_list = list(G.edges(data=True))
        if len(edges_list) > 0:
            nodes = list(G.nodes())
            edge_weights = [e[2]['e_w'] for e in edges_list]
            random.shuffle(edge_weights)
            new_edges = []
            for w in edge_weights:
                u, v = random.sample(nodes, 2)
                new_edges.append((u, v, {'e_w': w}))
            G_new.add_edges_from(new_edges)

        graphs_shuffled.append(G_new)

    return [_nx_to_dgl(G) for G in graphs_shuffled]


@without_grad
def graphify_v1Topk_ShuffleEdge(submodel, layer_feats, x, topk=1.0, **kw):
    """基于v1Topk，但随机打乱边权重（保持连接关系不变）"""
    graphs_nx = _build_graphs_v1(submodel, layer_feats, x, float(topk))

    graphs_shuffled = []
    for G in graphs_nx:
        if len(G.nodes()) == 0:
            graphs_shuffled.append(G)
            continue

        G_new = nx.DiGraph()
        G_new.add_nodes_from(G.nodes(data=True))

        edges_list = list(G.edges(data=True))
        if len(edges_list) > 0:
            edge_weights = [e[2]['e_w'] for e in edges_list]
            random.shuffle(edge_weights)
            new_edges = [(u, v, {'e_w': w}) for (u, v, _), w in zip(edges_list, edge_weights)]
            G_new.add_edges_from(new_edges)

        graphs_shuffled.append(G_new)

    return [_nx_to_dgl(G) for G in graphs_shuffled]


def _build_graphs_v1(submodel, layer_feats, x, topk=1.0):
    """构建v1Topk图，返回NetworkX格式（用于后续消融）"""
    global_max = nn.AdaptiveMaxPool2d(output_size=(1, 1))
    batchs, layers = x.shape[0], len(layer_feats)
    topk = float(topk)

    v_W0 = global_max(x).squeeze(-1).squeeze(-1)

    vertices = [[[v_W0[batch_idx][k].item() if L == 0 else 0
                  for k in range(Li)]
                  for Li, L in zip(layer_feats, range(layers))]
                  for batch_idx in range(batchs)]
    edges = [[[[0 for _ in range(layer_feats[i-1])] for _ in range(layer_feats[i])]
                  for i in range(1, layers)]
                  for _ in range(batchs)]

    prev_fmaps = x
    conv_idx = 0
    for layer in submodel:
        if isinstance(layer, nn.Conv2d):
            kernels = layer.weight.data
            stride = layer.stride
            padding = layer.padding

            for k, kernel in enumerate(kernels):
                Y = interConv2d(prev_fmaps, kernel, stride, padding)
                Y_sum = Y.sum(axis=1, keepdim=True)

                e_W = global_max(Y).squeeze(-1).squeeze(-1)
                v_W = global_max(Y_sum).squeeze(-1).squeeze(-1)

                for batch_idx in range(batchs):
                    vertices[batch_idx][conv_idx + 1][k] = v_W[batch_idx].item()
                    for p in range(layer_feats[conv_idx]):
                        edges[batch_idx][conv_idx][k][p] = e_W[batch_idx][p].item()

            prev_fmaps = layer(prev_fmaps)
            conv_idx += 1
        else:
            prev_fmaps = layer(prev_fmaps)

    nodes_idx, nodes_tot = nodes_indexing(layer_feats)
    graphs = []

    for batch_idx in range(batchs):
        G = nx.DiGraph()

        weighted_nodes = [(v, {'v_w': [weight]})
            for L, Layer in enumerate(nodes_idx)
            for v, weight in sorted(
                [(v, vertices[batch_idx][L][i]) for i, v in enumerate(Layer)],
                key=lambda x: x[1],
                reverse=True
            )[:math.ceil(len(Layer) * topk)]
        ]

        remain_nodes = set(dict(weighted_nodes).keys())
        weighted_edges = [(u, v, {'e_w': [edges[batch_idx][L][k][p]]})
                          for L, Layer in enumerate(nodes_idx) if L + 1 < len(nodes_idx)
                          for p, u in enumerate(Layer) if u in remain_nodes
                          for k, v in enumerate(nodes_idx[L + 1]) if v in remain_nodes and edges[batch_idx][L][k][p] != 0]

        G.add_nodes_from(weighted_nodes)
        G.add_edges_from(weighted_edges)
        graphs.append(G)

    return graphs


@without_grad
def extract_flatten_features(submodel, layer_feats, x, **kw):
    """提取所有层的全局池化特征，拼接为平向量"""
    global_max = nn.AdaptiveMaxPool2d(output_size=(1, 1))

    all_features = [global_max(x).squeeze(-1).squeeze(-1)]

    prev_fmaps = x
    feat_idx = 1
    for layer in submodel:
        prev_fmaps = layer(prev_fmaps)
        if (
            feat_idx < len(layer_feats)
            and prev_fmaps.dim() == 4
            and prev_fmaps.shape[1] == layer_feats[feat_idx]
        ):
            all_features.append(global_max(prev_fmaps).squeeze(-1).squeeze(-1))
            feat_idx += 1

    return torch.cat(all_features, dim=1)


@without_grad
def graphify_v4PE_ShuffleLayer(submodel, layer_feats, x, **kw):
    """v4PE + 打乱层级"""
    graphs_nx = _build_graphs_v4(submodel, layer_feats, x)

    graphs_shuffled = []
    for G in graphs_nx:
        if len(G.nodes()) == 0:
            graphs_shuffled.append(G)
            continue

        G_new = nx.DiGraph()
        G_new.add_nodes_from(G.nodes(data=True))

        edges_list = list(G.edges(data=True))
        if len(edges_list) > 0:
            nodes = list(G.nodes())
            edge_weights = [e[2]['e_w'] for e in edges_list]
            random.shuffle(edge_weights)
            new_edges = []
            for w in edge_weights:
                u, v = random.sample(nodes, 2)
                new_edges.append((u, v, {'e_w': w}))
            G_new.add_edges_from(new_edges)

        graphs_shuffled.append(G_new)

    return [_nx_to_dgl(G) for G in graphs_shuffled]


@without_grad
def graphify_v4PE_ShuffleEdge(submodel, layer_feats, x, **kw):
    """v4PE + 打乱边权重（保持连接关系不变）"""
    graphs_nx = _build_graphs_v4(submodel, layer_feats, x)

    graphs_shuffled = []
    for G in graphs_nx:
        if len(G.nodes()) == 0:
            graphs_shuffled.append(G)
            continue

        G_new = nx.DiGraph()
        G_new.add_nodes_from(G.nodes(data=True))

        edges_list = list(G.edges(data=True))
        if len(edges_list) > 0:
            edge_weights = [e[2]['e_w'] for e in edges_list]
            random.shuffle(edge_weights)
            new_edges = [(u, v, {'e_w': w}) for (u, v, _), w in zip(edges_list, edge_weights)]
            G_new.add_edges_from(new_edges)

        graphs_shuffled.append(G_new)

    return [_nx_to_dgl(G) for G in graphs_shuffled]


def _build_graphs_v4(submodel, layer_feats, x):
    """构建v4PE图，返回NetworkX格式"""
    global_max = nn.AdaptiveMaxPool2d(output_size=(1, 1))
    batchs, layers = x.shape[0], len(layer_feats)

    v_W0 = global_max(x).squeeze(-1).squeeze(-1)

    vertices = [[[v_W0[batch_idx][k].item() if L == 0 else 0
                  for k in range(Li)]
                  for Li, L in zip(layer_feats, range(layers))]
                  for batch_idx in range(batchs)]
    edges = [[[[0 for _ in range(layer_feats[i-1])] for _ in range(layer_feats[i])]
                  for i in range(1, layers)]
                  for _ in range(batchs)]

    prev_fmaps = x
    conv_idx = 0
    for layer in submodel:
        if isinstance(layer, nn.Conv2d):
            kernels = layer.weight.data
            stride = layer.stride
            padding = layer.padding

            for k, kernel in enumerate(kernels):
                Y = interConv2d(prev_fmaps, kernel, stride, padding)
                Y_sum = Y.sum(axis=1, keepdim=True)

                e_W = global_max(Y).squeeze(-1).squeeze(-1)
                v_W = global_max(Y_sum).squeeze(-1).squeeze(-1)

                for batch_idx in range(batchs):
                    vertices[batch_idx][conv_idx + 1][k] = v_W[batch_idx].item()
                    for p in range(layer_feats[conv_idx]):
                        edges[batch_idx][conv_idx][k][p] = e_W[batch_idx][p].item()

            prev_fmaps = layer(prev_fmaps)
            conv_idx += 1
        else:
            prev_fmaps = layer(prev_fmaps)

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
        remain_nodes = set([idx for (t1, t2) in zip(nodes_idx, remain_flag) for idx, fg in zip(t1, t2) if fg])

        weighted_nodes = [(v, attrs) for v, attrs in weighted_nodes if v in remain_nodes]
        weighted_edges = [(u, v, {'e_w': [edges[batch_idx][L][k][p]]})
                          for L, Layer in enumerate(nodes_idx) if L + 1 < len(nodes_idx)
                          for p, u in enumerate(Layer) if u in remain_nodes
                          for k, v in enumerate(nodes_idx[L + 1]) if v in remain_nodes and edges[batch_idx][L][k][p] != 0]

        G.add_nodes_from(weighted_nodes)
        G.add_edges_from(weighted_edges)
        graphs.append(G)

    return graphs


if __name__ == '__main__':
    print("Ablation functions loaded successfully")
