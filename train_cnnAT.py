import torch
import torch.nn as nn
import torch.optim as optim
import foolbox as fb
import TaoistTorchKit as ttk
from TaoistTorchKit.ops.Tracker import MultiTracker
from tqdm import tqdm
from torchmetrics.classification import AUROC
from torchmetrics.classification import ConfusionMatrix
from torchmetrics.classification import MulticlassAccuracy
from train_utils import ATLoss
from train_utils import attack, testAT, validateAT


# ==============================================================================
# 函数：trainAT
# 功能：标准对抗训练（Adversarial Training）主函数
# 输入：参数、模型、损失函数、优化器、训练集、指标、学习率调度器、攻击器
# 输出：训练好的模型权重（保存到文件）
# ==============================================================================
def trainAT(args, model, criterion, optimizer, loader, metrics, scheduler, attack_fb, alpha=0.5, eps=8 / 255):
    logger = args.setup_logger()
    logger.info(f'Adversarial Training Stage, TrainRemark-{args.train_remark}\n' + str(args.parse_args()))
    tracker = MultiTracker(metrics, model=model, loss_fn=criterion, optimizer=optimizer, device=args.device)
    model.train()
    criterion = ATLoss(args, criterion, alpha)

    for epoch in range(args.epoch):
        running_loss = 0.0
        tracker.increment()
        progress_bar = tqdm(loader, desc=f'Epoch {epoch + 1}/{args.epoch}')

        for images, labels in progress_bar:
            images, labels = images.to(args.device), labels.to(args.device)

            _, advs, _ = attack(model, images, labels, epsilons=eps, attack_fb=attack_fb,
                                denorm=args.input_size[1] != 1)

            preds_std = model(images)
            preds_adv = model(advs)
            loss = criterion(preds_std, preds_adv, labels)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            running_loss += loss.item()
            tracker.update(preds_lst=[preds_std, preds_adv], targets_lst=[labels, labels])

        if scheduler is not None:
            scheduler.step()

        running_loss /= len(loader)
        tracker.update_losscp(loss=running_loss)
        progress_bar.set_postfix(loss=running_loss)

        respairs = tracker.compute(scalar=100, return_log=True)
        logger.info(f"Epoch [{epoch + 1}/{args.epoch}], Loss: {running_loss:.4f}, " + ", ".join(
            [res2str for _, res2str in respairs]))

    return tracker.merge_checkpoint(f'./res/weight/{args.model}-{args.dataset}-{args.train_remark}.pt', mkey=args.eps)


# ==============================================================================
# 函数：trainAT_valid
# 功能：带验证集的对抗训练（每轮训练完在验证集上评估）
# 用途：防止过拟合、监控验证集损失
# ==============================================================================
def trainAT_valid(args, model, criterion, optimizer, tset, eset, metrics, scheduler, attack_fb, alpha=0.5, eps=8 / 255):
    logger = args.setup_logger()
    logger.info(f'Adversarial Training Stage, TrainRemark-{args.train_remark}\n' + str(args.parse_args()))
    tracker = MultiTracker(metrics, model=model, loss_fn=criterion, optimizer=optimizer, device=args.device)
    model.train()

    criterion = ATLoss(args, criterion, alpha)

    for epoch in range(args.epoch):
        tracker.increment()
        progress_bar = tqdm(tset, desc=f'Epoch {epoch + 1}/{args.epoch}')

        # 训练集前向、对抗攻击、反向传播
        for images, labels in progress_bar:
            images, labels = images.to(args.device), labels.to(args.device)
            _, advs, _ = attack(model, images, labels, epsilons=eps, attack_fb=attack_fb,
                                denorm=args.input_size[1] != 1)

            preds_std = model(images)
            preds_adv = model(advs)

            loss = criterion(preds_std, preds_adv, labels)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        if scheduler is not None:
            scheduler.step()

        running_loss = validateAT(args, model, criterion, eset, tracker, attack_fb, eps=eps)

        tracker.update_losscp(loss=running_loss)
        progress_bar.set_postfix(loss=running_loss)

        respairs = tracker.compute(scalar=100, return_log=True)
        logger.info(f"Epoch [{epoch + 1}/{args.epoch}], Loss: {running_loss:.4f}, " + ", ".join(
            [res2str for _, res2str in respairs]))

    return tracker.merge_checkpoint(f'./res/weight/{args.model}-{args.dataset}-{args.train_remark}.pt', mkey=args.eps)

if __name__ == '__main__':
    args = ttk.ops.ArgParser()
    dataset = ttk.dataset.DataCLS(args, ttk.DATASET_PATH)
    tset = dataset.get_loader(is_train=True)
    eset = dataset.get_loader(is_train=False)

    assert args.load_path is not None
    checkpoint = torch.load(args.load_path)
    model = checkpoint['model']

    attack_fb = fb.attacks.LinfPGD(steps=5, random_start=True)

    criterion = nn.CrossEntropyLoss().to(args.device)
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer=optimizer, step_size=args.lr_decay_step,
                                          gamma=args.lr_decay_gamma)

    metrics = [
        {"Acc": MulticlassAccuracy(num_classes=args.num_classes).to(args.device),
         "AUROC-STD": AUROC(num_classes=args.num_classes, task="multiclass").to(args.device),
         "AccMTX": ConfusionMatrix(num_classes=args.num_classes, task="multiclass").to(args.device)},

        {"Rob": MulticlassAccuracy(num_classes=args.num_classes).to(args.device),
         "AUROC-ADV": AUROC(num_classes=args.num_classes, task="multiclass").to(args.device),
         "RobMTX": ConfusionMatrix(num_classes=args.num_classes, task="multiclass").to(args.device)}
    ]

    eps = eval(args.eps)

    if args.mode == 10:
        trainAT(args, model, criterion, optimizer, tset, metrics, scheduler, attack_fb, eps=eps)
        testAT(args, model, criterion, eset, metrics, attack_fb, eps=eps)
    elif args.mode == 1:
        trainAT(args, model, criterion, optimizer, tset, metrics, scheduler, attack_fb, eps=eps)
    elif args.mode == 0:
        testAT(args, model, criterion, eset, metrics, attack_fb, eps=eps)
    elif args.mode == 5:
        trainAT_valid(args, model, criterion, optimizer, tset, eset, metrics, scheduler, attack_fb, eps=eps)