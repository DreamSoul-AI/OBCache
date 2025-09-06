import matplotlib.pyplot as plt
import os
import numpy as np

from mpl_toolkits.axes_grid1.inset_locator import zoomed_inset_axes, inset_axes, mark_inset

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
    if ppl_exp.startswith('obc_value'):
        if ppl_exp.startswith('obc_value_key'):
            if ppl_exp.startswith('obc_value_key_p2_wo_cross'):
                return 'purple'
            else:
                return 'orange'
        else:
            return 'blue'
    elif ppl_exp.startswith('obc_key'):
        return 'red'
    

def plot_ppl(
    ppl_exp_path,
    ppl_exps=None,
    save_path=None,
    *,
    y_range=None,               # e.g. (7.5, 8.5)
    zoom=None,                  # e.g. {"x": (30000, 32000), "y": (6.75, 6.9)}
    zoom_loc="upper right",
    zoom_size=("40%", "40%"),   # (width, height)
    zoom_connect=(2, 4),        # which corners to connect
):
    if not os.path.exists(ppl_exp_path):
        print(f"Path {ppl_exp_path} does not exist.")
        return
    model_name = ppl_exp_path.split("/")[-1]
    data_name = ppl_exp_path.split("/")[-2]

    fig, ax = plt.subplots(figsize=(20, 10))

    if ppl_exps is None:
        ppl_exps = [f for f in os.listdir(ppl_exp_path) if os.path.isdir(os.path.join(ppl_exp_path, f))]

    # Prepare optional inset
    axins = None
    if isinstance(zoom, dict) and ("x" in zoom) and ("y" in zoom):
        axins = inset_axes(
            ax,
            width=zoom_size[0],
            height=zoom_size[1],
            loc=zoom_loc,
            bbox_to_anchor=(0.4, 0.4, 0.35, 0.35),
            bbox_transform=ax.transAxes,
            borderpad=0.8,
        )

    for ppl_exp in ppl_exps:
        exp_trials = [f for f in os.listdir(os.path.join(ppl_exp_path, ppl_exp)) if f.endswith('.txt')]
        nll_values_trial = []
        ppl_values_trial = []

        for trial in exp_trials:
            trial_path = os.path.join(ppl_exp_path, ppl_exp, trial)
            nll_values = load_ppl_data(trial_path)[:30000]
            if len(nll_values) == 0:
                continue
            acc_nll_values = np.cumsum(nll_values) / np.arange(1, len(nll_values) + 1)
            acc_ppl_values = np.exp(acc_nll_values)
            nll_values_trial.append(acc_nll_values)
            ppl_values_trial.append(acc_ppl_values)

        if len(ppl_values_trial) == 0:
            continue

        nll_values_trial = np.array(nll_values_trial, dtype=object)
        ppl_values_trial = np.array(ppl_values_trial, dtype=object)

        # All trials should be same length; if not, align to min length
        min_len = min(arr.shape[-1] for arr in ppl_values_trial)
        ppl_values_trial = np.stack([arr[:min_len] for arr in ppl_values_trial], axis=0)
        mean_ppl = np.mean(ppl_values_trial, axis=0)

        token_indices = np.arange(1, mean_ppl.shape[-1] + 1)
        style = '--' if 'h2o' in ppl_exp else '-'
        color = color_map(ppl_exp)

        ax.plot(
            token_indices, mean_ppl, linewidth=1,
            label=f"{ppl_exp} PPL (mean of {len(exp_trials)} trials)",
            linestyle=style, color=color
        )

        if axins is not None:
            axins.plot(token_indices, mean_ppl, linewidth=1, linestyle=style, color=color)

    ax.vlines(x=1024, linestyles='--', ymin=y_range[0], ymax=y_range[1])
    ax.set_ylim(*y_range)
    ax.set_xlabel('Input Length')
    ax.set_ylabel('Perplexity (lower is better)')
    ax.set_title(f'< Language Modeling Evaluation >  Dataset: {data_name} | Model: {model_name}')
    ax.legend()
    ax.grid(True, alpha=0.3)

    if axins is not None:
        x1, x2 = zoom["x"]
        y1, y2 = zoom["y"]
        axins.set_xlim(x1, x2)
        axins.set_ylim(y1, y2)
        axins.grid(True, alpha=0.2)

        if x1 <= 1024 <= x2:
            axins.vlines(1024, y1, y2, linestyles='--', linewidth=0.8)
        # draw connectors
        mark_inset(ax, axins, loc1=zoom_connect[0], loc2=zoom_connect[1], fc="none", ec="0.5", lw=1.0)

    if not save_path:
        save_path = os.path.join(ppl_exp_path, 'ppl_plot.png')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=500, bbox_inches='tight')
    print(f"Plot saved to {save_path}")

if __name__ == "__main__":
    import sys
    ppl_exp_path = sys.argv[1]
    ppl_exps = sys.argv[2:] if len(sys.argv) > 2 else None
    
    plot_ppl(ppl_exp_path, ppl_exps, 
             y_range=(5, 7),
            #  zoom={"x": (25000, 30000), "y": (6.5, 7.0)}, 
             zoom_loc="center",
             zoom_size=(4, 3),
             zoom_connect=(1, 3))


"""
python plot_ppl.py ../exp_ppl
"""