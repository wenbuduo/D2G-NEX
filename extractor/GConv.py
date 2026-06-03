import dgl
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from dgl.nn.pytorch import EdgeWeightNorm

# 这个模型用于节点级别的分类预测，需要根据具体任务额外搭建 MLP 模块与之组合使用
class NodeGCN(nn.Module):
    def __init__(self, in_feats, h_feats, num_classes):
        super(NodeGCN, self).__init__()
        self.conv1 = dgl.nn.GraphConv(in_feats, h_feats)
        self.conv2 = dgl.nn.GraphConv(h_feats, num_classes)
        
    def forward(self, g, in_features):
        h = self.conv1(g, in_features)
        h = F.relu(h)
        h = self.conv2(g, h)
        return h

# 没有利用连边的权值
class GraphGCN(nn.Module):
    def __init__(self, in_feats, h_feats, num_classes):
        super(GraphGCN, self).__init__()
        self.conv1 = dgl.nn.GraphConv(in_feats, h_feats)
        self.conv2 = dgl.nn.GraphConv(h_feats, h_feats)
        
        self.linear = torchvision.ops.MLP(in_channels = h_feats, 
                                          hidden_channels = [h_feats, num_classes],
                                          dropout = 0.5)
        
    def forward(self, g, in_feats):
        h = F.relu(self.conv1(g, in_feats))
        h = self.conv2(g, h)
        g.ndata['h'] = h
        embedding = dgl.mean_nodes(g, 'h')        
        return self.linear(embedding)
    

# 利用了连边的权值
class GraphEWGCN(nn.Module):
    def __init__(self, in_feats, h_feats, num_classes):
        super(GraphEWGCN, self).__init__()
        self.norm = EdgeWeightNorm(norm = 'right')  
        self.conv1 = dgl.nn.GraphConv(in_feats, h_feats)
        self.conv2 = dgl.nn.GraphConv(h_feats, h_feats)
        
        self.linear = torchvision.ops.MLP(in_channels = h_feats, 
                                          hidden_channels = [h_feats, num_classes],
                                          dropout = 0.5)
        
    def forward(self, g, in_features):
        edge_weight = self.norm(g, edge_weight = g.edata['e_w'].squeeze(1))
        
        h = F.relu(self.conv1(g, in_features, edge_weight = edge_weight))
        h = self.conv2(g, h, edge_weight = edge_weight)
        g.ndata['h'] = h
        embedding = dgl.mean_nodes(g, 'h')
        return self.linear(embedding)

    
if __name__ == '__main__':
    gcn = GraphGCN(in_feats = 1, h_feats = 10, num_classes = 10)
    print(gcn)