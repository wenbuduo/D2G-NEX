import dgl
import torch

g = dgl.graph((torch.tensor([0, 1]), torch.tensor([1, 0])))
g = g.to('GPU')
print(g.device) 
