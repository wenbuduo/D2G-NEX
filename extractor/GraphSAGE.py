import dgl
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from dgl.nn.pytorch import EdgeWeightNorm

class GraphSAGE(nn.Module):
    def __init__(self, in_feats, h_feats, num_classes, aggr = 'mean'):
        super(GraphSAGE, self).__init__()
        if aggr == 'lstm':
            # For LSTM aggregator, we need to ensure the input size matches
            self.conv1 = dgl.nn.SAGEConv(in_feats, h_feats, aggregator_type=aggr)
            self.conv2 = dgl.nn.SAGEConv(h_feats, h_feats, aggregator_type=aggr)
        else:
            self.conv1 = dgl.nn.SAGEConv(in_feats, h_feats, aggregator_type=aggr)
            self.conv2 = dgl.nn.SAGEConv(h_feats, h_feats, aggregator_type=aggr)
        self.linear = torchvision.ops.MLP(in_channels = h_feats,
                                          hidden_channels = [h_feats, num_classes],
                                          dropout = 0.5)

    def forward(self, g, in_feat):
        h = self.conv1(g, in_feat)
        h = F.relu(h)
        h = self.conv2(g, h)
        g.ndata['h'] = h
        embedding = dgl.mean_nodes(g, 'h')   
        return self.linear(embedding)


class GraphEWSAGE(nn.Module):
    def __init__(self, in_feats, h_feats, num_classes, aggr = 'mean'):
        super(GraphEWSAGE, self).__init__()
        self.norm = EdgeWeightNorm(norm = 'right') 
        self.conv1 = dgl.nn.SAGEConv(in_feats, h_feats, aggregator_type = aggr)
        self.conv2 = dgl.nn.SAGEConv(h_feats, h_feats, aggregator_type = aggr)
        self.linear = torchvision.ops.MLP(in_channels = h_feats, 
                                          hidden_channels = [h_feats, num_classes],
                                          dropout = 0.5)

    def forward(self, g, in_feat):
        edge_weight = self.norm(g, edge_weight = g.edata['e_w'].squeeze(1))
        h = self.conv1(g, in_feat, edge_weight = edge_weight)
        h = F.relu(h)
        h = self.conv2(g, h, edge_weight = edge_weight)
        g.ndata['h'] = h
        embedding = dgl.mean_nodes(g, 'h')   
        return self.linear(embedding)



# 结合 SortPooling 的深度 GraphSAGE，适用于图分类任务
class DGraphSAGE(nn.Module):
    def __init__(self, in_feats, h_feats, num_classes, aggr = 'mean', k = 5):
        super(DGraphSAGE, self).__init__()
        # DGraphSAGE doesn't work well with LSTM, use mean instead
        aggr = 'mean' if aggr == 'lstm' else aggr
        self.conv1 = dgl.nn.SAGEConv(in_feats, h_feats, aggregator_type = aggr)
        self.conv2 = dgl.nn.SAGEConv(h_feats, h_feats, aggregator_type = aggr)
        self.sortpool = dgl.nn.SortPooling(k)
        
        hg_feats = (3 * ((2 * k * h_feats) - 5 + 1)) // 4
        
        self.mlp = nn.Sequential(
            nn.Conv1d(1, 3, kernel_size=5, stride=1),
            nn.BatchNorm1d(3),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size = 4, stride = 4),
            nn.Flatten(),
            torchvision.ops.MLP(in_channels = hg_feats,  hidden_channels = [hg_feats // 2, num_classes], dropout = 0.5)
        )

    def forward(self, g, in_feat):
        h1 = F.relu(self.conv1(g, in_feat))
        h2 = F.relu(self.conv2(g, h1))
        
        hg = torch.cat((h1, h2), dim = 1)    
        hg = self.sortpool(g, hg).unsqueeze(1)
        
        return self.mlp(hg)