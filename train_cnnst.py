import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', message='.*datapipes.*')

import numpy as np
import collections

from TaoistTorchKit.dataset import ImageToyData
from TaoistTorchKit.light.Classifier import Classifier
from TaoistTorchKit.utils import (
    ArgParser,
    Logger, 
    Tracker, 
    seed_everything
)

# 实验准备, 每个不同的实验文件都要重写这个部分
def setup_experprepare(args):
    from models import pickConvNet
    model = pickConvNet(args.model, args.input_size, args.num_classes)
    
    dataModule = ImageToyData(dataset = args.dataset, 
                input_size = args.input_size, batch_size = args.batch_size, 
                valid_split = args.valid_size,  test_split = args.test_size)
    
    return Classifier(model = model, dataModule = dataModule).configure_opt(args)

# 运行一次实验
def run_once(args, runID):
    seed_everything(args.seed + runID)
    model = setup_experprepare(args)  
    track = Tracker(args.patience, model = model, task = 'multiclass', num_classes = args.num_classes) 
        
    for epoch in range(args.epochs):
        epoch_loss, time_cost = model.train_one_epoch(track)
        val_loss, preds, reals = model.valid_one_epoch()
        
        valid_results = track.check_one_epoch(epoch, epoch_loss, preds, reals)
        logger.print_epoch_results(runID, track, valid_results, time_cost, epoch, args.epochs, val_loss)
        
        if track.should_early_stop():
            logger.logger.info(f'Early stopping triggered at epoch {epoch + 1}')
            break
    
    val_loss, preds, reals = model.test_one_epoch()
    valid_results = track.compute(preds, reals)

    track.checkpoints(f'{args.model}-{args.dataset}')
    logger.print_results(runID, track, valid_results, time_cost)
    
    return valid_results


# 运行多次实验取均值和标准差
def run_experiments(args, logger):
    logger.info('*' * 20 + ' Experiment Start ' + '*' * 20)
    logger.info(args)

    metrics = collections.defaultdict(list)
    for runID in range(args.rounds):
        results = run_once(args, runID)
        for k, v in results.items():
            metrics[k].append(v.item())
    
    logger.info('*' * 20 + ' Experiment Results: ' + '*' * 20)
    for k, v in metrics.items():
        mean_v, std_v = np.mean(v), np.std(v)
        logger.info(f'{k:<5}: {mean_v:.4f} ± {std_v:.4f}')
    
    logger.info('*' * 20 + ' Experiment Success ' + '*' * 20)

    return metrics
   

# python train_cnnst.py --model lenet  --input-size 32 1 28 28 --batch-size 2048 --num-classes 10 --dataset mnist --epoch 10  --loss-func ce --optim adam
if __name__ == '__main__':
    args = ArgParser().parse_args()
    logger = Logger(log_file = f'{args.model}-tmp')
    
    run_experiments(args, logger)
    
    
  
    