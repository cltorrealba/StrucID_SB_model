from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt


def plot_singular_values(S: np.ndarray, title: str = "Singular values (log10)"):
    if S.size == 0:
        return
    logS = np.log10(np.where(S > 0, S, np.finfo(float).eps))
    fig, ax = plt.subplots()
    ax.plot(logS, ".", markersize=8)
    ax.set_xlabel("Index")
    ax.set_ylabel("log10(σ)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    return ax
