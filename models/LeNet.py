import torch
import torch.nn as nn
from models.CustomConv2d import CustomConv2d


class LeNet(nn.Module):
    def __init__(self, input_size: tuple = (None, 1, 28, 28), 
                       num_classes: int = 10, 
                       Activation: nn.Module = nn.ReLU):
        super(LeNet, self).__init__()
        _, c, h, w = input_size
        self.layer_feats = [c, 6, 16]
        self.conv1 = CustomConv2d(in_channels = c, out_channels = 6, kernel_size = 5, padding = 2, 
                                  other = nn.Sequential(nn.BatchNorm2d(6), nn.ReLU(), nn.MaxPool2d(kernel_size = 2, stride = 2)))
        self.conv2 = CustomConv2d(in_channels = 6, out_channels = 16, kernel_size = 5, padding = 2, 
                                  other = nn.Sequential(nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(kernel_size = 2, stride = 2)))
        
        self.features = nn.Sequential(self.conv1, self.conv2)
        
        h, w = h // 4, w // 4
        self.linear = nn.Sequential(nn.Flatten(),
                                    nn.Linear(16 * h * w, 120),   nn.BatchNorm1d(120),   Activation(), 
                                    nn.Linear(120, 84),           nn.BatchNorm1d(84),    Activation(),
                                    nn.Linear(84, num_classes))
            
    def forward(self, x):
        x = self.features(x)
        x = self.linear(x)
        return x # logits


if __name__ == '__main__':
    pass
    
    
    
    
    