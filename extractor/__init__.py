from .GAT import *
from .DGCNN import *
from .GConv import *
from .GraphSAGE import *

# 此时需要再封装一个用于获取图神经网络的模块
def pickGraphNN(args, in_feats = 1, h_feats = 100):
    if args.gnn == 'GraphGCN':
        model = GraphGCN(in_feats = in_feats, h_feats = h_feats, num_classes = args.num_classes)
    
    elif args.gnn == 'GraphEWGCN':
        model = GraphEWGCN(in_feats = in_feats, h_feats = h_feats, num_classes = args.num_classes)
    
    elif args.gnn == 'GraphSAGE':
        model = GraphSAGE(in_feats = in_feats, h_feats = h_feats, num_classes = args.num_classes, aggr = args.aggr)
    
    elif args.gnn == 'GraphEWSAGE':
        model = GraphEWSAGE(in_feats = in_feats, h_feats = h_feats, num_classes = args.num_classes, aggr = args.aggr)
    
    elif args.gnn == 'DGCNN':
        model = DGCNN(in_feats = in_feats, h_feats = h_feats, num_classes = args.num_classes)
        
    elif args.gnn == 'DGraphSAGE':
        model = DGraphSAGE(in_feats = in_feats, h_feats = h_feats, num_classes = args.num_classes, aggr = args.aggr)
    
    elif args.gnn == 'GraphAT':
        model = GraphAT(in_feats = in_feats, h_feats = h_feats, num_classes = args.num_classes, aggr = args.aggr)
        
    return model

