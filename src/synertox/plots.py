"""Figures. All text is serif."""
from __future__ import annotations

import numpy as np


def plot_summary(summ, metric="pearson", order=None, path=None, ylabel=None):
    """Grouped bars of `<metric>_mean` with `<metric>_sd` error bars, one group per split.
    A missing bar means the metric was undefined (NaN) in every fold."""
    import matplotlib
    import matplotlib.pyplot as plt
    with matplotlib.rc_context({"font.family": "serif", "mathtext.fontset": "dejavuserif"}):
        order = list(order or summ["split"].unique())
        models = list(summ["model"].unique())
        w = 0.8 / len(models)
        fig, ax = plt.subplots(figsize=(9, 4))
        for i, mod in enumerate(models):
            s = summ[summ["model"] == mod].set_index("split").reindex(order)
            ax.bar(np.arange(len(order)) + i * w, s[f"{metric}_mean"], w,
                   yerr=s[f"{metric}_sd"], label=mod, capsize=2)
        ax.set_xticks(np.arange(len(order)) + 0.4 - w / 2)
        ax.set_xticklabels(order, rotation=15)
        ax.set_ylabel(ylabel or f"{metric} (mean, SD over folds x seeds)")
        ax.axhline(0, c="k", lw=0.5)
        ax.legend(fontsize=8)
        fig.tight_layout()
        if path:
            fig.savefig(path, dpi=150)
    return fig
