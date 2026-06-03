import torch
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc
from itertools import cycle

from train_gnn import setup_experprepare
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

# python roc.py --input-size 32 1 28 28  --backbone lenet --loss-func ce  --optim adam --dataset mnist --load-path res/weight/lenet-mnist.pt --gnn GraphSAGE -ag lstm --mark 1 --topk 1
# python roc.py --input-size 32 1 28 28  --backbone lenet --loss-func ce  --optim adam --dataset mnist --load-path res/weight/lenet-mnist.pt --gnn GraphSAGE -ag lstm --mark 4 --topk 1 --dim 27
if __name__ == '__main__':
    args = ArgParser().parse_args()
    logger = Logger(log_file = f'x-{args.dataset}-{args.gnn}-v{args.mark}', task_type = 'multiclass-hard')
    
    graphify_fns = {
        1: graphify_v1Topk,
        2: graphify_v2Norm,
        3: graphify_v3Pos,
        4: graphify_v4PE
    }
    
    # 当前模型 
    model = setup_experprepare(args, graphify_fn = graphify_fns[args.mark])
    # 当前数据集
    data_loader = model.dataM.test_loader
    
    pts = torch.load(f'res/weight/x-{args.dataset}-{args.gnn}-v{args.mark}.pt')
    for idx, pt in enumerate(pts):
        w = pt['best_model_state']
        try:
            model.load_state_dict(w)
            print("Successfully loaded.")
            break
        except RuntimeError as e:
            print(f"Failed to load checkpoint {idx} due to mismatch:")

    
    # y_true, y_scores = [], []
    # model.eval()
    # for inputs, labels in data_loader:
    #     outputs = model(inputs)
    #     y_true.extend(labels.detach().cpu().numpy())
    #     y_scores.extend(outputs.detach().cpu().numpy())

    # # Convert labels to a binary format
    # n_classes = outputs.shape[1]  # Assuming `outputs` from your model is batch_size x num_classes
    # y_true = label_binarize(y_true, classes=range(n_classes))
    # y_scores = np.array(y_scores)

    # # Compute ROC curve and ROC area for each class
    # fpr = dict()
    # tpr = dict()
    # roc_auc = dict()
    # for i in range(n_classes):
    #     fpr[i], tpr[i], _ = roc_curve(y_true[:, i], y_scores[:, i])
    #     roc_auc[i] = auc(fpr[i], tpr[i])

    # # Plot all ROC curves
    # plt.figure()
    # colors = cycle(['blue', 'green', 'red', 'cyan', 'magenta', 'yellow', 'black', 'pink', 'lightgreen', 'lightblue'])
    # for i, color in zip(range(n_classes), colors):
    #     plt.plot(fpr[i], tpr[i], color=color, lw=2,
    #              label='ROC curve of class {0} (area = {1:0.2f})'.format(i, roc_auc[i]))

    # plt.plot([0, 1], [0, 1], 'k--', lw=2)
    # plt.xlim([0.0, 1.0])
    # plt.ylim([0.0, 1.05])
    # plt.xlabel('False Positive Rate')
    # plt.ylabel('True Positive Rate')
    # mark = args.mark if args.mark == 1 else 2
    # plt.title(f'Multi-class ROC, Graph Classifier: {args.gnn} v{mark}')
    # plt.legend(loc="lower right")
    # plt.savefig(f'./res/fig/x-{args.dataset}-{args.gnn}-{args.aggr}-v{args.mark}.png')
    # plt.show()

            
        
