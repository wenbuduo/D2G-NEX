import torch
import torch.nn as nn
import torch.optim as optim
import dgl
import foolbox as fb
import TaoistTorchKit as ttk

import models
import extractor
import os, csv

from tqdm import tqdm
from graphify import graphify_v4PE
from TaoistTorchKit.ops.Tracker import MultiTracker

from torchmetrics.classification import AUROC
from torchmetrics.classification import ConfusionMatrix
from torchmetrics.classification import MulticlassAccuracy

from train_utils import attack
from train_utils import move2device, freeze4models

    

def trainEnsemble(args, cnn, gnn, ensemble, criterion, optimizer, loader, graphify, metrics):
    logger = args.setup_logger(log_fname = f'{args.backbone}-{args.dataset}-GNN')
    logger.info(f'Ensembling Training: {args.backbone} + {args.gnn}\n' + str(args))
    tracker = MultiTracker(metrics, model = ensemble, loss_fn = criterion, optimizer = optimizer, 
                                    device = args.device)
    
    ensemble.train(), cnn.eval(), gnn.eval()
    for epoch in range(args.epoch):
        tracker.increment()
        progress_bar = tqdm(loader, desc = f'Epoch {epoch + 1} / {args.epoch}')
        for images, labels in progress_bar:
            images, labels = images.to(args.device), labels.to(args.device)
            with torch.no_grad():
                logits_cnn = cnn(images)
                graphs = graphify(cnn.features, cnn.layer_feats, images)
                graphs = dgl.batch(graphs)
                logits_gnn = gnn(graphs, graphs.ndata['v_w'])

            preds = ensemble(logits_cnn, logits_gnn)
            
            loss = criterion(preds, labels)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        
            tracker.update(preds_lst = [logits_cnn, logits_gnn, preds], 
                           targets_lst = [labels, labels, labels])
            tracker.update_losscp(loss.item())
        respairs = tracker.compute(scalar = 100, return_log = True)
        logger.info(f"Epoch [{epoch + 1}/{args.epoch}] " + ", ".join([res2str for _, res2str in respairs]))
        
    return tracker.merge_checkpoint(filename = f'./res/weight/{args.backbone}-{args.dataset}-Ensemble.pt',
                                    mkey = args.gnn)


def testEnsemble(args, cnn, gnn, ensemble, criterion,  loader, graphify, metrics):
    logger = args.setup_logger(log_fname = f'{args.backbone}-{args.dataset}-GNN')
    logger.info(f'Ensembling Testing: {args.backbone} + {args.gnn}\n' + str(args))
    tracker = MultiTracker(metrics, loss_fn = criterion, device = args.device)
    
    ensemble.eval(), cnn.eval(), gnn.eval()
    with torch.no_grad():
        tracker.increment()
        for images, labels in tqdm(loader, desc = 'Testing'):
            images, labels = images.to(args.device), labels.to(args.device)
            logits_cnn = cnn(images)
            graphs = graphify(cnn.features, cnn.layer_feats, images)
            graphs = dgl.batch(graphs) 
            logits_gnn = gnn(graphs, graphs.ndata['v_w'])
            preds = ensemble(logits_cnn, logits_gnn)
            
            tracker.update(preds_lst = [logits_cnn, logits_gnn, preds], 
                        targets_lst = [labels, labels, labels])
            
    respairs = tracker.compute(scalar = 100, return_log = True)
    logger.info(f"Test Results - " +  ", ".join([res2str for _, res2str in respairs]))
    return respairs


def testEnsembleAT(args, cnn, gnn, ensemble, criterion,  loader, graphify, metrics, attack_fb, eps = 0.3):
    logger = args.setup_logger(log_fname = f'{args.backbone}-{args.dataset}-GNNAT')
    logger.info(f'Attack {args.attack_type}, eps = {args.eps}, Ensembling AT Testing: {args.backbone} + {args.gnn}\n' + str(args))
    tracker = MultiTracker(metrics, loss_fn = criterion, device = args.device)
    
    ensemble.eval(), cnn.eval(), gnn.eval()
    tracker.increment()
    for images, labels in tqdm(loader, desc = 'Testing'):
        images, labels = images.to(args.device), labels.to(args.device)
        _, advs, _ = attack(cnn, images, labels, epsilons = eps, attack_fb = attack_fb, denorm = args.input_size[1] != 1)
        with torch.no_grad():
            logits_cnn = cnn(advs)
            graphs = graphify(cnn.features, cnn.layer_feats, advs)
            graphs = dgl.batch(graphs) 
            logits_gnn = gnn(graphs, graphs.ndata['v_w'])
            preds = ensemble(logits_cnn, logits_gnn)
            
            tracker.update(preds_lst = [logits_cnn, logits_gnn, preds], 
                           targets_lst = [labels, labels, labels])
            
    respairs = tracker.compute(scalar = 100, return_log = True)
    logger.info(f"Test Results - " +  ", ".join([res2str for _, res2str in respairs]))
    return respairs


# python tune.py --input-size 32 1 28 28 --backbone lenet --gnn GraphEWSAGE -ag lstm --dataset mnist --dim 27 --epoch 3 --batch-size 1024 --load-path res/weight/lenet-mnist-Ensemble.pt
if __name__ == '__main__':    
    args = ttk.ops.ArgParser()
    
    cnn = models.pickConvNet(args.backbone, args.input_size, args.num_classes)    
    checkpoint = torch.load(f'res/weight/{args.backbone}-{args.dataset}.pt')
    cnn.load_state_dict(checkpoint['best_model_state'])
    
    gnn = extractor.pickGraphNN(args, in_feats = args.dim)
    checkpoint = torch.load(f'res/weight/{args.backbone}-{args.dataset}-{args.gnn}.pt')
    gnn.load_state_dict(checkpoint[f'{args.gnn}']['best_model_state'])
    
    del checkpoint
    
    ensemble = models.StackingEnsemble(args.num_classes).to(args.device)
        
    freeze4models([cnn, gnn])
    move2device([cnn, gnn, ensemble], args.device)
    
    if args.load_path is not None:
        checkpoint = torch.load(f'res/weight/{args.backbone}-{args.dataset}-Ensemble.pt')[args.gnn]
        ensemble.load_state_dict(checkpoint['best_model_state'])
        
        
    # 指标名称、指标评估器、指标变化系数
    metrics = [
        {"ACC-C": MulticlassAccuracy(num_classes = args.num_classes).to(args.device),
        "AUROC-C": AUROC(num_classes = args.num_classes, task = "multiclass").to(args.device)},

        {"ACC-G": MulticlassAccuracy(num_classes = args.num_classes).to(args.device),
        "AUROC-G": AUROC(num_classes = args.num_classes, task = "multiclass").to(args.device)},
        
        {"ACC-E": MulticlassAccuracy(num_classes = args.num_classes).to(args.device),
        "AUROC-E": AUROC(num_classes = args.num_classes, task = "multiclass").to(args.device)},
    ]
    

    optimizer = optim.Adam(ensemble.parameters(), lr = args.learning_rate)
    criterion = nn.CrossEntropyLoss()
    
    dataset = ttk.dataset.DataCLS(args, root_path = ttk.DATASET_PATH)
    eset = dataset.get_loader(is_train = False)
    
    if args.mode == 10:
        trainEnsemble(args, cnn, gnn, ensemble, criterion, optimizer, eset, graphify_v4PE, metrics)
        testEnsemble(args, cnn, gnn, ensemble, criterion, eset, graphify_v4PE, metrics)
    
    elif args.mode == 1:
        trainEnsemble(args, cnn, gnn, ensemble, criterion, optimizer, eset, graphify_v4PE, metrics)

    elif args.mode == 0:
        testEnsemble(args, cnn, gnn, ensemble, criterion, eset, graphify_v4PE, metrics)
        
    elif args.mode == 5:
        if args.attack_type == 'fgsm':
            attack_fb = fb.attacks.FGSM()
        elif args.attack_type == 'fgm':
            attack_fb = fb.attacks.FGM()
        elif args.attack_type == 'pgd':
            attack_fb = fb.attacks.LinfPGD(steps = 5, random_start = True)
        elif args.attack_type == 'cw':
            attack_fb = fb.attacks.L2CarliniWagnerAttack(steps = 7)
        
        resparis = testEnsembleAT(args, cnn, gnn, ensemble, criterion, eset, graphify_v4PE, metrics, attack_fb, eps = eval(args.eps))
        file_path = f'./res/csv/{args.backbone}-{args.dataset}-GNNAT.csv'
        os.makedirs(os.path.dirname(file_path), exist_ok=True)


        all_keys, all_values = ['Attack Type', 'Eps'], [args.attack_type, args.eps]
        for res, _ in resparis:
            all_keys.extend(res.keys())
            all_values.extend(res.values())
        
        
        # 使用 item 取出元素，去掉设备信息
        all_values = [v.item() if isinstance(v, torch.Tensor) and v.numel() == 1 else v 
                               for v in all_values ]
        
        with open(file_path, 'a', newline='') as file:
            writer = csv.writer(file)
            if file.tell() == 0:
                writer.writerow(all_keys)
            writer.writerow(all_values)

        
        
         
    
    
    
