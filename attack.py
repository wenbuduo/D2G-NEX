import torch
import foolbox as fb
import pandas as pd
import TaoistTorchKit as ttk
from tqdm import tqdm
from train_utils import attack

def setup_attack(args):
    if args.attack_type == 'fgsm':
        attack_fb = fb.attacks.FGSM()
    elif args.attack_type == 'fgm':
        attack_fb = fb.attacks.FGM()
    elif args.attack_type == 'pgd':
        attack_fb = fb.attacks.LinfPGD(steps=5, random_start=True)
    elif args.attack_type == 'cw':
        attack_fb = fb.attacks.L2CarliniWagnerAttack(steps=7)
    return attack_fb

if __name__ == '__main__':
    args = ttk.ops.ArgParser()
    eset = ttk.dataset.DataCLS(args, ttk.DATASET_PATH).get_loader(is_train=False)
    
    checkpoint = torch.load(args.load_path)
    cnn = checkpoint['model']
    cnn.to(args.device)
    
    attack_fb = setup_attack(args)
    
    # Set up dictionary to store success rates
    epsilon_values = [0.1, 0.2, 0.3, 0.4, 0.5]
    success_counts = {eps: 0 for eps in epsilon_values}
    total_counts = {eps: 0 for eps in epsilon_values}
    
    for images, labels in tqdm(eset):
        images = images.to(args.device)
        labels = labels.to(args.device)
        _, advs, success = attack(cnn, images, labels, epsilons=epsilon_values, attack_fb=attack_fb, denorm=args.input_size[1] != 1)
        
        # Count successes for each epsilon
        for i, eps in enumerate(epsilon_values):
            success_counts[eps] += success[i].float().sum().item()
            total_counts[eps] += success[i].size(0)
    
    # Calculate Rob via Success Rate 
    success_rates = {eps: (success_counts[eps] / total_counts[eps]) * 100 for eps in epsilon_values}
    
    # Create a DataFrame to display the success rates
    success_df = pd.DataFrame(list(success_rates.items()), columns=['Epsilon', 'Success Rate'])
    success_df =  success_df.round(3)
    
    success_df.to_csv(f'./res/csv/{args.dataset}-{args.attack_type}.csv', index = False)
    print(success_df)
