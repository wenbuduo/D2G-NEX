import torch
import torch.nn as nn
import torch.nn.functional as F

import os
import foolbox as fb


from functools import wraps


''' 这个文件里面包含了一些实用的辅助工具

    对抗攻击转化工具，主要使用 attack 来对 foolbox 再做一次封装
        1. normalize
        2. denormalize
        3. mode_shift
        4. attack

    损失函数配置工具:
        1. setup_pairloss
        2. ATLoss
            - MadryAT
            - ALP
            - TRADES

    模型测试工具:
        1. testNT/validateNT               普通测试/验证，标准精度
        2. testAT/validateAT               对抗测试/验证，鲁棒精度

    模型参数设置器
        1. move2device                     模型移到特定设备上面
        2. freeze4models                   冻结模型参数
'''



def normalize(tensors, means, stds):
    means = torch.tensor(means).to(tensors.device)[None, :, None, None]
    stds = torch.tensor(stds).to(tensors.device)[None, :, None, None]
    return (tensors - means) / stds

def denormalize(tensors, means, stds):
    means = torch.tensor(means).to(tensors.device)[None, :, None, None]
    stds = torch.tensor(stds).to(tensors.device)[None, :, None, None]
    return tensors * stds + means



def mode_shift(func):
    @wraps(func)
    def wrapper(model, *args, **kwargs):
        model.eval()
        fmodel = fb.PyTorchModel(model, bounds=(0, 1))
        result = func(fmodel, *args, **kwargs)
        model.train()
        return result
    return wrapper


# 禁用梯度计算的装饰器模块
def without_grad(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        with torch.no_grad():
            return func(*args, **kwargs)
    return wrapper
    
    
@mode_shift
def attack(model, images, labels, epsilons, attack_fb, denorm = False):
    if denorm:
        mean = [0.485, 0.456, 0.406]
        std  = [0.229, 0.224, 0.225]
        images = denormalize(images, mean, std)
    
    _, advs, success = attack_fb(model, images, labels, epsilons = epsilons)
    
    if denorm:
        advs = normalize(advs, mean, std)
        
    return _, advs, success



class MadryAT(nn.Module):
    def __init__(self, main_loss, alpha=0.5):
        super(MadryAT, self).__init__()
        self.main_loss = main_loss
        self.alpha = alpha

    def forward(self, preds_std, preds_adv, labels):
        loss = self.alpha * self.main_loss(preds_std, labels) + (1 - self.alpha) * self.main_loss(preds_adv, labels)
        return loss

class ALP(nn.Module):
    def __init__(self, main_loss, pair_loss, alpha=0.5):
        super(ALP, self).__init__()
        self.main_loss = main_loss
        self.pair_loss = pair_loss
        self.alpha = alpha

    def forward(self, preds_std, preds_adv, labels):
        loss = self.main_loss(preds_std, labels) + self.alpha * self.pair_loss(preds_std, preds_adv)
        return loss

class TRADES(nn.Module):
    def __init__(self, main_loss, alpha=0.5):
        super(TRADES, self).__init__()
        self.main_loss = main_loss
        self.alpha = alpha
        self.criterion_kl = nn.KLDivLoss(reduction='batchmean').cuda()

    def forward(self, preds_std, preds_adv, labels):
        loss_natural = self.main_loss(preds_std, labels)
        loss_robust = self.criterion_kl(F.log_softmax(preds_adv, dim=1), F.softmax(preds_std, dim=1))
        loss = loss_natural + self.alpha * loss_robust
        return loss

def setup_pairloss(loss_type):
    if loss_type.lower() == "cosine":
        return lambda x1, x2: -F.cosine_similarity(x1, x2).mean()
    elif loss_type.lower() == "l1":
        return lambda x1, x2: F.l1_loss(x1, x2, reduction='mean')
    elif loss_type.lower() == "l2":
        return lambda x1, x2: F.mse_loss(x1, x2, reduction='mean')


# 要求ATLoss作为一个工厂方法构造 Loss 对象返回
def ATLoss(args, main_loss, alpha):
    if 'at' in args.train_remark.lower():
        return MadryAT(main_loss, alpha = alpha)
    elif 'alp' in args.train_remark.lower():
        pair_loss = setup_pairloss(args.pairloss)
        return ALP(main_loss, pair_loss, alpha = alpha)
    elif 'trades' in args.train_remark.lower():
        return TRADES(main_loss, alpha = alpha)
    else:
        raise ValueError("Unsupported training mode: {}".format(args.train_remark))

def testNT(args, model, criterion, loader, metrics):
    logger = args.setup_logger()
    logger.info(f'Testing Stage, Test-Size: {args.test_size}')
    
    tracker = Tracker(metrics, loss_fn = criterion, device = args.device)
    model.eval()
    with torch.no_grad():
        tracker.increment()
        for images, labels in tqdm(loader, desc="Testing"):
            images, labels = images.to(args.device), labels.to(args.device)
            preds = model(images)
            tracker.update(preds, labels)
            
    metric_res, res2str = tracker.compute(scalar = 100, return_log = True) 
    logger.info(f"{res2str}")

    return metric_res

def validateNT(args, model, criterion, loader, tracker):
    model.eval()
    running_loss = 0.0
    progress_bar = tqdm(loader, desc = f'Validation')
    for images, labels in progress_bar:
        images, labels = images.to(args.device), labels.to(args.device)
        with torch.no_grad():    
            preds = model(images)
            
            running_loss += criterion(preds, labels).item()
            tracker.update(preds, labels)
    
    model.train()
    return running_loss / len(loader) 


def testAT(args, model, criterion, loader, metrics, attack_fb, alpha = 0.5, eps = 8/255):
    logger = args.setup_logger()
    logger.info(f'Adversarial Testing Stage, Test-Size: {args.test_size}')
    
    model.eval() 
    fmodel = fb.PyTorchModel(model, bounds=(0, 1))
    
    tracker = MultiTracker(metrics, loss_fn = criterion, device = args.device)
    tracker.increment()
    
    running_loss = 0.0
    criterion = ATLoss(args, criterion, alpha)
    
    for images, labels in tqdm(loader, desc = "Testing"):
        images, labels = images.to(args.device), labels.to(args.device)
        _, advs, _ = attack_fb(fmodel, images, labels, epsilons = eps, denorm = args.input_size[1] != 1)
        with torch.no_grad():        
            preds_std = model(images)
            preds_adv = model(advs)
            
            # 计算损失
            loss = criterion(preds_std, preds_adv, labels)
            
            running_loss += loss.item()
            tracker.update(preds_lst = [preds_std, preds_adv], targets_lst = [labels, labels])

        running_loss /= len(loader)       
        tracker.update_losscp(loss = running_loss)
              

    # 训练过程的信息写入日志文件
    respairs = tracker.compute(scalar = 100, return_log = True)
    logger.info(f"Loss: {running_loss:.4f}, " + ", ".join([res2str for _, res2str in respairs]))

    return respairs


def validateAT(args, model, criterion, loader, tracker, attack_fb, eps = 8/255):
    model.eval()
    running_loss = 0.0
    progress_bar = tqdm(loader, desc = f'Validation')
    for images, labels in progress_bar:
        images, labels = images.to(args.device), labels.to(args.device)
        _, advs, _ = attack(model, images, labels, epsilons = eps, attack_fb = attack_fb, denorm = args.input_size[1] != 1)  
        with torch.no_grad():    
            preds_std = model(images)
            preds_adv = model(advs)
            
            running_loss += criterion(preds_std, preds_adv, labels).item()
            tracker.update(preds_lst = [preds_std, preds_adv], targets_lst = [labels, labels])
        
    model.train()
    return running_loss / len(loader) 


def freeze4models(models):
    for model in models:
        for param in model.parameters():
            param.requires_grad = False
            
def move2device(models, device):
    for model in models:
        model.to(device)
            