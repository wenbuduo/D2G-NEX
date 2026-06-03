import pickle
import matplotlib.pyplot as plt

def plot_hyper_vs_time(hyper = 'depth'):
    pkl_file_v1 = f'res/csv/{hyper}-v1.pkl'
    pkl_file_v4 = f'res/csv/{hyper}-v4.pkl'
    with open(pkl_file_v1, 'rb') as f:
        results_v1 = pickle.load(f)
    with open(pkl_file_v4, 'rb') as f:
        results_v4 = pickle.load(f)

    depths_v1 = [item[0] for item in results_v1]
    mean_times_v1 = [item[1] for item in results_v1]
    std_times_v1 = [item[2] for item in results_v1]

    depths_v4 = [item[0] for item in results_v4]
    mean_times_v4 = [item[1] for item in results_v4]
    std_times_v4 = [item[2] for item in results_v4]

    plt.figure(figsize=(3.5, 2.5))
    
    plt.errorbar(depths_v1, mean_times_v1, yerr=std_times_v1, fmt='-o', capsize=5, label='v1 Mean Elapsed Time', color='green')
    plt.errorbar(depths_v4, mean_times_v4, yerr=std_times_v4, fmt='-s', capsize=5, label='v4 Mean Elapsed Time', color='purple')


    plt.title(f'Elapsed Time vs. {hyper.capitalize()}')
    plt.xlabel(f'{hyper.capitalize()}')
    plt.ylabel(f'Elapsed Time (seconds)')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{hyper} vs time.png')

if __name__ == '__main__':
    plot_hyper_vs_time(hyper = 'depth')
    plot_hyper_vs_time(hyper = 'width')
