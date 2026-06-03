import numpy as np
import torch.nn as nn
import time
import os
import pickle

from models import CustomConv2d
from tqdm import tqdm
from graphify import (
    graphify_v1Topk,  graphify_v2Norm, 
    graphify_v3Pos,   graphify_v4PE
)

from TaoistTorchKit.light import Classifier
from TaoistTorchKit.dataset import ImageToyData
from TaoistTorchKit.utils import (
    ArgParser, Logger, Tracker, 
    seed_everything
)




class TestModel(nn.Module):
    def __init__(self, input_size: tuple = (None, 1, 28, 28), 
                       layer_feats = [1, 6, 16]):
        super(TestModel, self).__init__()
        _, c, h, w = input_size
        self.layer_feats = layer_feats
        
        prev = layer_feats[0]
        features =  []
        for i in range(1, len(layer_feats)):
            curr = layer_feats[i]
            features += [
                 CustomConv2d(in_channels = prev, out_channels = curr, kernel_size = 5, padding = 2, 
                    other = nn.Sequential(
                        nn.BatchNorm2d(curr), 
                        nn.ReLU()
                    )
                )
            ]
            prev = layer_feats[i]
            
        self.features = nn.Sequential(*features)
            
    def forward(self, x):
        return x
    

def RunOnce(args, graphify, layer_feats):
    backbone = TestModel(layer_feats = layer_feats).cuda()
    dataM = ImageToyData(dataset=args.dataset, 
                         input_size=args.input_size,
                         batch_size=args.batch_size,
                         valid_split=0,
                         test_split=0.2)
    for images, _ in dataM.train_loader:
        images = images.cuda()
        start_time = time.time()
        graphify(backbone.features, 
                 backbone.layer_feats, 
                 images, topk = args.topk)
        elapsed_time = time.time() - start_time
        break

    return elapsed_time

# 固定宽度增加层数
def TestIncreasingDepth(args, graphify, fixed_width, max_depth):
    results = []
    for depth in tqdm(range(1, max_depth + 1)):
        metrics = []
        for runID in range(3): 
            seed_everything(args.seed + runID)
            layer_feats = [1] + [fixed_width] * depth
            elapsed_time = RunOnce(args, graphify, layer_feats)
            metrics.append(elapsed_time)
        
        mean_time = np.mean(metrics)
        std_time = np.std(metrics)
        results.append((depth, mean_time, std_time))
        print(f"Depth: {depth}, Elapsed Time: {mean_time:.4f} ± {std_time:.4f} seconds")
    
    save_path = f'./res/csv/depth-v{args.mark}.pkl'
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'wb') as f:
        pickle.dump(results, f)
    
    return results

# 固定层数增加宽度 
def TestIncreasingWidth(args, graphify, fixed_depth, max_width):
    results = []
    for width in tqdm(range(1, max_width + 1)):
        metrics = []
        for runID in range(3): 
            seed_everything(args.seed + runID)
            layer_feats = [1] + [width] * fixed_depth
            elapsed_time = RunOnce(args, graphify, layer_feats)
            metrics.append(elapsed_time)
        
        mean_time = np.mean(metrics)
        std_time = np.std(metrics)
        results.append((width, mean_time, std_time))
        print(f"Width: {width}, Elapsed Time: {mean_time:.4f} ± {std_time:.4f} seconds")
    
    save_path = f'./res/csv/width-v{args.mark}.pkl'
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'wb') as f:
        pickle.dump(results, f)
    
    return results


# python time_complex.py --batch-size 512 --mark 1 --input-size 32 1 28 28 --dataset mnist --topk 1
if __name__ == '__main__':
    args = ArgParser().parse_args()
  
    graphify_fns = {
        1: graphify_v1Topk,
        2: graphify_v2Norm,
        3: graphify_v3Pos,
        4: graphify_v4PE
    }
    
    graphify =  graphify_fns[args.mark] 
    res = TestIncreasingDepth(args, graphify, fixed_width = 10, max_depth = 5)
    res = TestIncreasingWidth(args, graphify, fixed_depth = 10, max_width = 5)
    
    
    

     