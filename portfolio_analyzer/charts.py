"""Matplotlib figures for the parts Streamlit's built in charts do not cover."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def correlation_heatmap(returns: pd.DataFrame):
    """Pairwise correlation of daily returns. Lower numbers mean better diversification."""
    corr = returns.corr()
    size = max(3.5, 0.75 * len(corr) + 1.5)
    # transparent figure and mid grey text so it reads on light and dark themes
    ink = "#8a8f98"
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):
            value = corr.iloc[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if abs(value) > 0.6 else "black",
            )
    bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    bar.ax.tick_params(colors=ink)
    bar.outline.set_visible(False)
    ax.tick_params(colors=ink)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    return fig
