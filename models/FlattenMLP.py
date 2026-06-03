"""
平向量基线模型（Flatten Vector Baseline with MLP）

用于消融实验：验证图拓扑结构的独立贡献
将所有层的全局池化特征拼接后直接用MLP分类
"""

import torch
import torch.nn as nn
import torchvision


class FlattenMLP(nn.Module):
    """
    平向量 + MLP 基线模型

    输入: 拼接的全局池化特征向量 (batch, total_features)
    输出: 类别logits (batch, num_classes)
    """

    def __init__(self, in_feats, num_classes, h_feats=128, dropout=0.5):
        """
        Args:
            in_feats: 输入特征维度（所有层通道数之和）
            num_classes: 分类类别数
            h_feats: 隐藏层维度
            dropout: dropout比例
        """
        super(FlattenMLP, self).__init__()

        # 使用torchvision的MLP模块
        self.mlp = torchvision.ops.MLP(
            in_channels=in_feats,
            hidden_channels=[h_feats, h_feats, num_classes],
            dropout=dropout,
            activation_layer=nn.ReLU
        )

    def forward(self, x):
        """
        Args:
            x: (batch, in_feats) 拼接的特征向量
        Returns:
            logits: (batch, num_classes)
        """
        return self.mlp(x)


class FlattenMLPDeep(nn.Module):
    """
    更深的平向量MLP基线（与GNN深度匹配）
    """

    def __init__(self, in_feats, num_classes, h_feats=128, dropout=0.5):
        super(FlattenMLPDeep, self).__init__()

        self.mlp = nn.Sequential(
            nn.Linear(in_feats, h_feats * 2),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(h_feats * 2, h_feats),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(h_feats, h_feats),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(h_feats, num_classes)
        )

    def forward(self, x):
        return self.mlp(x)


if __name__ == '__main__':
    # 测试
    batch_size = 32
    in_feats = 256  # 例如: 3 + 64 + 64 + 128 = 259
    num_classes = 10

    model = FlattenMLP(in_feats, num_classes)
    x = torch.randn(batch_size, in_feats)
    output = model(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
