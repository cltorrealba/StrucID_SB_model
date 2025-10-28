from __future__ import annotations
from typing import List, Optional, Iterable
import numpy as np
import matplotlib.pyplot as plt


def plot_singular_vector_monte_carlo(vectors: np.ndarray,
                                     labels: List[str],
                                     smins: np.ndarray,
                                     title: str = "Smallest singular vector (Monte Carlo)",
                                     highlight_idx: Optional[Iterable[int]] = None,
                                     save_path_base: Optional[str] = None):
    """Stem plot of smallest singular vector components across realizations with mean.

    - vectors: (n_realizations, n_params)
    - labels: list of length n_params
    - smins: (n_realizations,) smallest singular values per realization
    """
    n_realizations, n_params = vectors.shape
    x = np.arange(n_params)

    fig, ax = plt.subplots(figsize=(max(8, n_params * 0.5), 5))

    # All realizations (light color)
    for k in range(n_realizations):
        # Plot each realization in a light color to provide context
        ax.stem(x, vectors[k, :], linefmt='C0-', markerfmt='C0o', basefmt=' ', label='_nolegend_')
    # Mean vector (bold)
    mean_vec = np.mean(vectors, axis=0)
    mean_lines = ax.stem(x, mean_vec, linefmt='k-', markerfmt='ko', basefmt=' ', label='mean')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_ylabel('component in v_min')
    ax.set_title(title)
    ax.grid(True, axis='y', alpha=0.3)

    # Annotation for singular values
    txt = f"n={n_realizations}\nmin σ_min={np.min(smins):.2e}\nmean σ_min={np.mean(smins):.2e}\nmax σ_min={np.max(smins):.2e}"
    ax.text(0.01, 0.99, txt, transform=ax.transAxes, va='top', ha='left', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.7, edgecolor='gray'))

    # Highlight indices if provided
    if highlight_idx is not None:
        highlight_idx = list(highlight_idx)
        ax.stem(highlight_idx, mean_vec[np.array(highlight_idx, dtype=int)], linefmt='r-', markerfmt='ro', basefmt=' ', label='highlight')

    # Special emphasis: dominant component (max absolute value in mean v_min)
    if n_params > 0:
        dom_idx = int(np.argmax(np.abs(mean_vec)))
        dom_val = float(mean_vec[dom_idx])
        ax.stem([dom_idx], [dom_val], linefmt='C3-', markerfmt='C3D', basefmt=' ', label='dominant')
        # Annotate with parameter name and value
        y_off = 0.05 * np.sign(dom_val if dom_val != 0 else 1.0)
        ax.annotate(f"max |v|min → {labels[dom_idx]}\n{dom_val:.2e}",
                    xy=(dom_idx, dom_val), xytext=(dom_idx, dom_val + y_off),
                    textcoords='data', ha='center', va='bottom', fontsize=9,
                    arrowprops=dict(arrowstyle='-|>', color='C3', lw=1.0))

    ax.legend(loc='upper right')
    fig.tight_layout()
    # Save if requested
    if save_path_base:
        fig.savefig(save_path_base + ".png", dpi=150)
        fig.savefig(save_path_base + ".svg")
    return ax
