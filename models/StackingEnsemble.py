import torch
import torch.nn as nn


class StackingEnsemble(nn.Module):
    def __init__(self, num_classes=10):
        super(StackingEnsemble, self).__init__()
        self.meta_learner = nn.Linear(num_classes * 2, num_classes)

    # 对两个模型的logits简单拼接起来， 再用元学习器对拼接之后的logits进行处理得到最终预测结果
    def forward(self, logits_cnn, logits_gnn):
        logits = torch.cat([logits_cnn, logits_gnn], dim = 1)
        return self.meta_learner(logits)