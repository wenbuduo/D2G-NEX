import torch
import torch.nn as nn

from models.CustomConv2d import CustomConv2d

'''
param {*} num_convs         vgg_block 包含多少卷积层
param {*} in_channels       vgg_block 输入通道数
param {*} out_channels      vgg_block 输出通道数
param {*} activate          vgg_block 使用何种激活函数
return {nn.Module}          返回一个 VGG 模型的基本模块 VGG Block

description: 这个函数用于构建 VGG 基本模块，一个基本模块包含卷积层与池化层(汇聚层)
             每个基本模块的卷积部分不影响输入特征图的尺寸，尺寸只在经过池化之后 h、w 各自减半
'''
def vgg_block(num_convs, in_channels, out_channels, Activation):
    layers = [] 
    for _ in range(num_convs):
        layers += [CustomConv2d(in_channels, out_channels, kernel_size = 3, padding = 1,
                    other = nn.Sequential(
                        nn.BatchNorm2d(out_channels), 
                        Activation(inplace = True)
                    )
                )]
        in_channels = out_channels
    layers[-1].other.append(nn.MaxPool2d(kernel_size = 2,stride = 2))
    return layers



CONV_ARCH = ((1, 64), (1, 128), (2, 256), (2, 512), (2, 512))

class VGG(nn.Module):
    def __init__(self, input_size: tuple = (None,3,224,224), num_classes:int = 10, Activation: nn.Module = nn.ReLU,
                 conv_arch = CONV_ARCH):
        super(VGG, self).__init__()
        self.layer_feats = [input_size[1]]
        conv_blks, in_channels = [], input_size[1] 
        
        for (num_convs, out_channels) in conv_arch:
            self.layer_feats.extend([out_channels] * num_convs)
            conv_blks += vgg_block(num_convs, in_channels, out_channels, Activation)
            in_channels = out_channels

        self.features = nn.Sequential(*conv_blks)
        self.gap = nn.AdaptiveMaxPool2d((7, 7))
        self.linear = nn.Sequential(
            nn.Linear(in_channels * 7 * 7, 4096), 
            Activation(), nn.Dropout(0.5),
            nn.Linear(4096, 4096), 
            Activation(), nn.Dropout(0.5),
            nn.Linear(4096, num_classes) 
        )
        
    def forward(self, x):
        x = self.features(x)
        x = self.gap(x).flatten(1, -1)
        x = self.linear(x)
        return x

class TinyVGG(VGG):
    def __init__(self, input_size: tuple = (None,3,224,224), num_classes:int = 10, Activation: nn.Module = nn.ReLU):
        super(TinyVGG, self).__init__(input_size=input_size, 
                                      num_classes = num_classes, 
                                      conv_arch = ((1, 32), (1, 64)))
        self.layer_feats = [input_size[1], 32, 64]
        self.gap = nn.AdaptiveMaxPool2d((7, 7)) 
        self.linear = nn.Sequential(nn.Linear(64 * 7 * 7, 1500), 
                                    nn.BatchNorm1d(1500), Activation(), nn.Dropout(0.5),
                                    nn.Linear(1500, 800), 
                                    nn.BatchNorm1d(800), Activation(), nn.Dropout(0.5), 
                                    nn.Linear(800, num_classes))
    
    def forward(self, x):
        x = self.features(x)
        x = self.gap(x).flatten(1, -1)
        x = self.linear(x)
        return x 

    

if __name__ == '__main__':
    
    # vgg8 = VGG(conv_arch = ((1, 64), (1, 128), (1, 256), (2, 512)))
    # vgg8 = VGG(conv_arch = ((1, 32), (1, 64), (1, 128), (2, 128)))
    # print(vgg8)
    r = torch.rand(32, 3, 32, 32)
    tinyVGG = TinyVGG(input_size = (32, 3, 32, 32), num_classes = 10)
    print(tinyVGG)
    print(tinyVGG(r))
    
    
