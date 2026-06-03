import torch
import torch.nn as nn


from models.CustomConv2d import CustomConv2d

class ResBlock(nn.Module):   
    def __init__(self, in_channels: int, out_channels: int, strides: int = 1, use_1x1conv: bool = False, 
                 Activation = nn.ReLU):
        super(ResBlock, self).__init__()
        
        self.conv1 = nn.Conv2d(in_channels = in_channels, out_channels = out_channels, 
                               kernel_size = 3,  padding = 1, stride = strides)
        self.conv2 = nn.Conv2d(in_channels = out_channels, out_channels = out_channels, 
                               kernel_size = 3, padding = 1)
        self.shortcut = nn.Conv2d(in_channels = in_channels, out_channels = out_channels, 
                               kernel_size = 1, stride = strides) if use_1x1conv else nn.Identity()
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.features = nn.Sequential(self.conv1, 
                                      self.bn1, Activation(), 
                                      self.conv2, 
                                      self.bn2)
        

    def forward(self, X):        
        Y = self.features(X)
        Y += self.shortcut(X)
        return Y

def resnet_block(in_channels: int, out_channels: int, num_blocks: int, 
                 Activation = nn.ReLU, first_block = False):
    blk = []
    for i in range(num_blocks):
        if i == 0 and not first_block:
            blk.append(ResBlock(in_channels, out_channels, strides = 2, 
                                    use_1x1conv = True, Activation = Activation))
        else:
            blk.append(ResBlock(out_channels, out_channels, strides = 1, 
                                    use_1x1conv = False, Activation = Activation))
    blk += [nn.Dropout(0.5)]
    return blk

# 这是一个浅层的ResNet-14(含参模块未计入BN模块)模型
class ResNet(nn.Module):
    def __init__(self, input_size: tuple = (None,3, 32, 32), num_classes:int = 10, Activation = nn.ReLU):
        super(ResNet, self).__init__()
        self.layer_feats = [input_size[1], 64, 64, 128]
        b1 = nn.Sequential(nn.Conv2d(input_size[1], 64, kernel_size = 7, stride = 2, padding = 3),
                    nn.BatchNorm2d(64), nn.ReLU(),
                    nn.MaxPool2d(kernel_size = 3, stride = 2, padding = 1))
        b2 = nn.Sequential(*resnet_block(64, 64, 2, Activation, first_block=True))
        b3 = nn.Sequential(*resnet_block(64, 128, 2, Activation))
        
        self.features = nn.Sequential(b1, b2, b3, 
                                    nn.AdaptiveAvgPool2d((1,1)),
                                    nn.Flatten())
        self.linear = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.linear(x)
        return x
