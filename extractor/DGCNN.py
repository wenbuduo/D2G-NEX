import torch
import torch.nn as nn
import torchvision
import torch.nn.functional as F
import dgl
from dgl.nn import GraphConv, SortPooling

class DGCNN(nn.Module):
    def __init__(self, in_feats, h_feats, num_classes, k = 5):
        super(DGCNN, self).__init__()
        self.k = k  # SortPooling保留的节点数
        # 图卷积层
        self.gconv1 = GraphConv(in_feats, h_feats)
        self.gconv2 = GraphConv(h_feats, h_feats)
        
        # SortPooling
        self.sortpool = SortPooling(k)                              
        
        # 使用MLP模块处理一维卷积之后的多通道序列
        hg_feats = 3 * ((2 * h_feats * k) - 5 + 1)
        self.mlp = nn.Sequential(
            nn.Conv1d(1, 3, kernel_size=5, stride = 1),
            nn.ReLU(),
            nn.Flatten(),
            torchvision.ops.MLP(in_channels = hg_feats,  hidden_channels = [hg_feats // 2, num_classes])   
        )

    def forward(self, g, x):
        # 应用两个图卷积层
        h1 = F.relu(self.gconv1(g, x))
        h2 = F.relu(self.gconv2(g, h1))
        
        hg = torch.cat((h1, h2), dim=1)
        hg = self.sortpool(g, hg).unsqueeze(1) 
    
        return self.mlp(hg)


if __name__ == '__main__':
     # 创建三个随机图，每个图有不同的节点和边数
    g1 = dgl.rand_graph(10, 1).add_self_loop()
    g2 = dgl.rand_graph(8, 1).add_self_loop()
    g3 = dgl.rand_graph(12, 1).add_self_loop()

    # 为每个图生成随机节点特征
    inputs_g1 = torch.rand(10, 1)  # 假设特征维度为5
    inputs_g2 = torch.rand(8, 1)
    inputs_g3 = torch.rand(12, 1)

    # 批处理图
    batched_graph = dgl.batch([g1, g2, g3])
    batched_inputs = torch.cat([inputs_g1, inputs_g2, inputs_g3], dim=0)
     
    model = DGCNN(in_feats=1, h_feats=10, num_classes=2, k=5)
    logits = model(batched_graph, batched_inputs)
    print(logits)
