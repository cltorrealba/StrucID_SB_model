from __future__ import annotations
import argparse
from pathlib import Path
import sys
import numpy as np

# Ensure repository root is on sys.path when running as a script
REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from pystrucid.model import parse_model_file
from pystrucid.core import simulate_nominal


def main():
    ap = argparse.ArgumentParser(description="Integrate and plot nominal dynamics for a legacy model file.")
    ap.add_argument("--model", type=str, required=True, help="Path to legacy model .txt file")
    ap.add_argument("--Tf", type=float, default=72.0, help="Final time for integration (default 72)")
    ap.add_argument("--method", type=str, default="LSODA", help="solve_ivp method: RK45, LSODA, Radau, BDF (default LSODA)")
    ap.add_argument("--rtol", type=float, default=1e-6, help="Integrator rtol (default 1e-6)")
    ap.add_argument("--atol", type=float, default=1e-8, help="Integrator atol (default 1e-8)")
    ap.add_argument("--outputs", type=str, default=None, help="Comma-separated output indices (1-based) to select")
    ap.add_argument("--nt", type=int, default=200, help="Number of time points (default 200)")
    ap.add_argument("--save", action="store_true", help="Save figures (PNG & SVG) with base name from model")
    ap.add_argument("--no-states", action="store_true", help="Do not plot states")
    ap.add_argument("--no-outputs", action="store_true", help="Do not plot outputs")
    ap.add_argument("--autoscale", action="store_true", help="Auto-assign series to y1/y2 axes based on magnitude for better visualization")
    ap.add_argument("--autoscale-metric", type=str, default="rms", choices=["rms", "p90"], help="Metric to rank magnitudes: rms or 90th percentile of |value| (default rms)")
    args = ap.parse_args()

    model_path = Path(args.model)
    model = parse_model_file(str(model_path))

    # Output selection if provided
    out_sel = None
    if args.outputs:
        out_sel = [int(s.strip()) - 1 for s in args.outputs.split(',') if s.strip()]
        model.OutputSelect = list(out_sel)

    t_eval = np.linspace(0.0, args.Tf, args.nt)
    sim = simulate_nominal(model, Tf=args.Tf, t_eval=t_eval, method=args.method, rtol=args.rtol, atol=args.atol,
                           output_select=out_sel)

    t = sim["t"]; X = sim["X"]; Y = sim["Y"]

    import matplotlib.pyplot as plt

    def _series_metric(vec: np.ndarray, metric: str) -> float:
        a = np.asarray(vec)
        if metric == "rms":
            return float(np.sqrt(np.mean(a**2)))
        else:  # p90
            return float(np.percentile(np.abs(a), 90.0))

    def _cluster_two_groups(vals: np.ndarray) -> np.ndarray:
        """1D 2-means clustering; returns mask for 'large' group (True => y1)."""
        if vals.size <= 1 or np.allclose(vals, vals[0]):
            return np.ones_like(vals, dtype=bool)
        c0, c1 = float(np.min(vals)), float(np.max(vals))
        for _ in range(15):
            # assign
            d0 = np.abs(vals - c0)
            d1 = np.abs(vals - c1)
            m1 = d1 < d0
            if not np.any(m1) or np.all(m1):
                break
            # update
            c0_new = float(np.mean(vals[~m1])) if np.any(~m1) else c0
            c1_new = float(np.mean(vals[m1])) if np.any(m1) else c1
            if np.isclose(c0, c0_new) and np.isclose(c1, c1_new):
                break
            c0, c1 = c0_new, c1_new
        # Ensure c1 is the larger cluster center
        if c0 > c1:
            c0, c1 = c1, c0
        # recompute final mask using final centers
        d0 = np.abs(vals - c0)
        d1 = np.abs(vals - c1)
        mask_large = d1 < d0  # True means closer to larger center
        return mask_large

    # Plot states
    figs = []
    if not args.no_states and X.size:
        fig_s, ax_s = plt.subplots(figsize=(10, 6))
        handles = []
        labels = []
        if args.autoscale and X.shape[1] >= 2:
            metrics = np.array([_series_metric(X[:, i], args.autoscale_metric) for i in range(X.shape[1])])
            mask_large = _cluster_two_groups(metrics)
            ax_s2 = ax_s.twinx()
            # plot large on ax_s (y1), small on ax_s2 (y2)
            for i in range(X.shape[1]):
                lbl = model.stateNames[i] if i < len(model.stateNames) else f"x{i+1}"
                ln = (ax_s if mask_large[i] else ax_s2).plot(t, X[:, i], label=lbl)[0]
                handles.append(ln)
                labels.append(lbl)
            ax_s.set_ylabel("x (large)")
            ax_s2.set_ylabel("x (small)")
            ax_s2.grid(False)
            ax_s.set_title(f"States (method={args.method}) — autoscale y1/y2")
        else:
            for i in range(X.shape[1]):
                lbl = model.stateNames[i] if i < len(model.stateNames) else f"x{i+1}"
                ln = ax_s.plot(t, X[:, i], label=lbl)[0]
                handles.append(ln)
                labels.append(lbl)
            ax_s.set_ylabel("x")
            ax_s.set_title(f"States (method={args.method})")
        ax_s.set_xlabel("t")
        ax_s.grid(True, alpha=0.3)
        # unified legend
        ax_s.legend(handles, labels, ncol=2, fontsize=8, loc="best")
        figs.append((fig_s, "states"))

    # Plot outputs
    if not args.no_outputs and Y.size:
        fig_y, ax_y = plt.subplots(figsize=(10, 6))
        # Build names according to selection
        if out_sel is None:
            names = model.outputNames
        else:
            names = [model.outputNames[j] for j in out_sel]
        handles = []
        labels_out = []
        if args.autoscale and Y.shape[1] >= 2:
            metrics = np.array([_series_metric(Y[:, i], args.autoscale_metric) for i in range(Y.shape[1])])
            mask_large = _cluster_two_groups(metrics)
            ax_y2 = ax_y.twinx()
            for i in range(Y.shape[1]):
                lbl = names[i] if i < len(names) else f"y{i+1}"
                ln = (ax_y if mask_large[i] else ax_y2).plot(t, Y[:, i], label=lbl)[0]
                handles.append(ln)
                labels_out.append(lbl)
            ax_y.set_ylabel("y (large)")
            ax_y2.set_ylabel("y (small)")
            ax_y2.grid(False)
            ax_y.set_title(f"Outputs (method={args.method}) — autoscale y1/y2")
        else:
            for i in range(Y.shape[1]):
                lbl = names[i] if i < len(names) else f"y{i+1}"
                ln = ax_y.plot(t, Y[:, i], label=lbl)[0]
                handles.append(ln)
                labels_out.append(lbl)
            ax_y.set_ylabel("y")
            ax_y.set_title(f"Outputs (method={args.method})")
        ax_y.set_xlabel("t")
        ax_y.grid(True, alpha=0.3)
        ax_y.legend(handles, labels_out, ncol=2, fontsize=8, loc="best")
        figs.append((fig_y, "outputs"))

    if args.save and figs:
        base = model_path.stem + f"_nominal_{args.method}"
        for fig, tag in figs:
            fig.savefig(base + f"_{tag}.png", dpi=150)
            fig.savefig(base + f"_{tag}.svg")

    plt.show()


if __name__ == "__main__":
    main()
