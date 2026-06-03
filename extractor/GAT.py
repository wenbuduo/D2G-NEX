import dgl
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from dgl.nn.pytorch import EdgeWeightNorm
from dgl.nn.pytorch import GATConv


class GraphAT(nn.Module):
    def __init__(self, in_feats, h_feats, num_classes, num_heads=1, aggr='mean'):
        super(GraphAT, self).__init__()
        self.norm = EdgeWeightNorm(norm='right')
        # 使用GATConv作为第一层，以引入图注意力机制
        self.conv1 = GATConv(in_feats, h_feats, num_heads=num_heads, feat_drop=0.6, attn_drop=0.6, negative_slope=0.2, residual=False)
        # 第二层可以是GATConv或SAGEConv，这里选择保留SAGEConv作为对比
        self.conv2 = dgl.nn.SAGEConv(h_feats * num_heads, h_feats, aggregator_type=aggr)  # 注意调整输入特征尺寸
        # MLP层的输入通道数需要根据GATConv的输出调整
        self.linear = torchvision.ops.MLP(in_channels=h_feats, 
                                          hidden_channels=[h_feats, num_classes],
                                          dropout=0.5)

    def forward(self, g, in_feat):
        edge_weight = self.norm(g, edge_weight=g.edata['e_w'].squeeze(1))
        # 注意GATConv的输出是[num_nodes, num_heads * out_feats]，所以后续处理需要考虑这一点
        h = self.conv1(g, in_feat).view(in_feat.size(0), -1)  # 将多头输出合并
        h = F.elu(h)
        h = self.conv2(g, h, edge_weight=edge_weight)
        g.ndata['h'] = h
        embedding = dgl.mean_nodes(g, 'h')   
        return self.linear(embedding)