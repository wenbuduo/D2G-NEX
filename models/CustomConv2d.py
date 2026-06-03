import torch
import torch.nn as nn


class CustomConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, 
                 other = None):
        super(CustomConv2d, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.other = other
        
    def forward(self, x):
        x = self.conv(x)
        x = self.other(x)
        return x
    
    # 提供方法来访问卷积层的参数
    def params(self):
        return {'weight': self.conv.weight.data, 'stride': self.conv.stride, 'padding': self.conv.padding}


if __name__ == '__main__':
    conv1 = CustomConv2d(in_channels = 1, out_channels = 6, kernel_size = 5, padding = 2, 
                     other = nn.Sequential(
                         nn.BatchNorm2d(6), nn.ReLU(), nn.MaxPool2d(kernel_size = 2, stride = 2)
                     ))
    conv2 = CustomConv2d(in_channels = 6, out_channels = 16, kernel_size = 5, padding = 2, 
                     other = nn.Sequential(
                         nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(kernel_size = 2, stride = 2)
                     ))

    kernels, stride, padding = conv1.params().values()

    
    
    