import matplotlib.pyplot as plt
import os
import numpy as np

def load_ppl_data(txt_pth):
    nll_values = []
    with open(txt_pth, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                if 'nll' in line:
                    text = line.split('nll: ')[-1].split(',')[0].strip()
                    nll_values.append(float(text))
    return nll_values

def color_map(ppl_exp):
    if 'h2o' in ppl_exp:
        return 'green'
    if 'obc_value' in ppl_exp:
        if 'obc_value_key' in ppl_exp:
            return 'orange'
        else:
            return 'blue'

def plot_ppl(ppl_exp_path, ppl_exps=None, save_path=None):
    if not os.path.exists(ppl_exp_path):
        print(f"Path {ppl_exp_path} does not exist.")
        return
    
    plt.figure(figsize=(20, 10))
    if ppl_exps is None:
        ppl_exps = [f for f in os.listdir(ppl_exp_path) if os.path.isdir(os.path.join(ppl_exp_path, f))]

    for ppl_exp in ppl_exps:
        exp_trials = [f for f in os.listdir(os.path.join(ppl_exp_path, ppl_exp)) if f.endswith('.txt')]
        nll_values_trial = []
        ppl_values_trial = []
        for trial in exp_trials:
            trial_path = os.path.join(ppl_exp_path, ppl_exp, trial)
            nll_values = load_ppl_data(trial_path)
            acc_nll_values = np.cumsum(nll_values) / np.arange(1, len(nll_values) + 1) 
            acc_ppl_values = np.exp(acc_nll_values)
            nll_values_trial.append(acc_nll_values)
            ppl_values_trial.append(acc_ppl_values)

        nll_values_trial = np.array(nll_values_trial)
        ppl_values_trial = np.array(ppl_values_trial)
        mean_nll = np.mean(nll_values_trial, axis=0)
        mean_ppl = np.mean(ppl_values_trial, axis=0)
        # std_nll = np.std(nll_values_trial, axis=0)
        token_indices = list(range(1, len(nll_values)+1))

        # plt.plot(token_indices, mean_nll, label=f"{ppl_exp}(mean of {len(exp_trials)} trials)", linestyle='--' if 'h2o' in ppl_exp else '-')
        plt.plot(token_indices, mean_ppl, label=f"{ppl_exp} PPL (mean of {len(exp_trials)} trials)", linestyle='--' if 'h2o' in ppl_exp else '-', color=color_map(ppl_exp))
        # plt.fill_between(token_indices, mean_nll - std_nll, mean_nll + std_nll, alpha=0.2)

    # range_y = (6, 10)
    range_y = (11, 22)
    plt.vlines(x=256, linestyles='--', ymin=range_y[0], ymax=range_y[1])
    plt.ylim(range_y[0], range_y[1])
    plt.xlabel('Decoding time step $t$')
    plt.ylabel('PPL averaged up to time-step $t$')
    plt.title(f'WikiText2 Perplexity Evaluation')
    plt.legend()
    plt.grid()
    if not save_path:
        save_path = os.path.join(ppl_exp_path, 'ppl_plot.png')
    
    if not os.path.exists(os.path.dirname(save_path)):
        os.makedirs(os.path.dirname(save_path))
    plt.savefig(save_path, dpi=500, bbox_inches='tight')
    print(f"Plot saved to {save_path}")    


if __name__ == "__main__":
    import sys

    ppl_exp_path = sys.argv[1]
    ppl_exps = sys.argv[2:] if len(sys.argv) > 2 else None

    plot_ppl(ppl_exp_path, ppl_exps)


"""
python plot_ppl.py ../exp_ppl
"""