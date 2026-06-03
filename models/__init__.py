from .LeNet import LeNet
from .ResNet import ResNet
from .VGG import TinyVGG, VGG
from .CustomConv2d import CustomConv2d
from .StackingEnsemble import StackingEnsemble
from .FlattenMLP import FlattenMLP, FlattenMLPDeep


CONV_ARCH_CIFAR = ((1, 64), (1, 128), (2, 256))

def pickConvNet(model_name, input_size, num_classes):
    model_name = model_name.lower()
    if model_name == 'lenet':
        return LeNet(input_size, num_classes)
    elif model_name == 'tinyvgg':
        return TinyVGG(input_size, num_classes)
    elif model_name == 'vgg':
        h, w = input_size[2], input_size[3]
        if h <= 32 and w <= 32:
            return VGG(input_size, num_classes, conv_arch=CONV_ARCH_CIFAR)
        return VGG(input_size, num_classes)
    elif model_name == 'resnet':
        return ResNet(input_size, num_classes)
    raise ValueError(f"Unknown model: {model_name}")
