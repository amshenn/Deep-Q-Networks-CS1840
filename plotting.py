"""Plotting helpers for comparing the four DQN variants across seeds.

Adapted from the CS1840 imitation-learning pset's plot_losses (train.py), extended to plot the
mean over seeds with a 95% confidence band, one line per variant.
"""
import os

import matplotlib
matplotlib.use("Agg")  # save files without needing a display (e.g. on Open OnDemand)
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

LABELS = {"dqn": "DQN", "double": "Double", "dueling": "Dueling", "double_dueling": "Double+Dueling"}
# colorblind-checked palette; line styles give a second cue for print / grayscale
COLORS = {"dqn": "#257de0", "double": "#f47230", "dueling": "#00b894", "double_dueling": "#f2a600"}
STYLES = {"dqn": "-", "double": "--", "dueling": "-.", "double_dueling": ":"}


def mean_and_ci95(values):
    """values: array of shape (num_seeds, num_points). Returns the mean and the 95% CI half-width (t-distribution)."""
    values = np.asarray(values, dtype=float)
    n = values.shape[0]
    mean = values.mean(axis=0)
    if n < 2:
        return mean, np.zeros_like(mean)
    half = stats.t.ppf(0.975, n - 1) * values.std(axis=0, ddof=1) / np.sqrt(n)
    return mean, half


def plot_variants(x, curves: dict, title: str, ylabel: str, path: str, zero_line: bool = False):
    """Plot one line per variant: mean over seeds with a shaded 95% CI.

    x:      shared x values (e.g. environment steps), length num_points
    curves: {variant_name: array of shape (num_seeds, num_points)}
    """
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for variant, values in curves.items():
        mean, half = mean_and_ci95(values)
        ax.plot(x, mean, color=COLORS[variant], ls=STYLES[variant], lw=2,
                label=f"{LABELS[variant]} (n={len(values)})")
        ax.fill_between(x, mean - half, mean + half, color=COLORS[variant], alpha=0.15, lw=0)
    if zero_line:
        ax.axhline(0, color="#999999", lw=1)
    ax.set_title(title, pad=46)
    ax.set_xlabel("environment steps")
    ax.set_ylabel(ylabel)
    ax.grid(color="#e6e6e6")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda t, _: f"{t / 1e6:g}M"))
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01))

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved plot to {path}")
