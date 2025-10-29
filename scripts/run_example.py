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
from pystrucid.core import integrate_forward_sensitivities, analyze_identifiability_forward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True, help="Path to legacy model .txt file")
    ap.add_argument("--Tf", type=float, default=1.0, help="Final time for analysis/integration")
    ap.add_argument("--outputs", type=str, default=None, help="Comma-separated output indices (1-based) to select")
    ap.add_argument("--unknown", type=str, default=None, help="Comma-separated variable names to analyze (subset of par+state names)")
    ap.add_argument("--plot-svd", action="store_true", help="Plot singular values")
    ap.add_argument("--svd-rtol", type=float, default=1e-6, help="Relative threshold for SVD zero (default 1e-6)")
    ap.add_argument("--graph", action="store_true", help="Build and show directed graph from dfdx")
    ap.add_argument("--mc", type=int, default=0, help="Monte Carlo realizations (0 to skip; default 0)")
    ap.add_argument("--mc-scale", type=float, default=0.2, help="±scale for parameter variation (default 0.2)")
    ap.add_argument("--vary-ics", action="store_true", help="Also vary initial conditions in Monte Carlo")
    ap.add_argument("--ic-scale", type=float, default=None, help="±scale for IC variation (defaults to mc-scale)")
    ap.add_argument("--mc-auto", action="store_true", help="Auto-choose MC n and scales based on model size")
    ap.add_argument("--mc-jobs", type=int, default=1, help="Parallel workers for MC (threads)")
    ap.add_argument("--save", action="store_true", help="Save plots to files (PNG and SVG)")
    ap.add_argument("--out", type=str, default=None, help="Output filename base for saved plots")
    ap.add_argument("--rank-sens", action="store_true", help="Print sensitivity ranking: column norms and top entries of v_max (largest singular value)")
    ap.add_argument("--top-k", type=int, default=10, help="How many top entries to print when ranking sensitivities (default 10)")
    args = ap.parse_args()

    model_path = Path(args.model)
    model = parse_model_file(str(model_path))

    # Apply output selection if provided
    if args.outputs:
        # Convert to 0-based indices
        sel = [int(s.strip()) - 1 for s in args.outputs.split(',') if s.strip()]
        model.OutputSelect = sel

    # Apply unknown variable selection by names if provided
    if args.unknown:
        var_aug = model.parNames + model.stateNames
        names = [s.strip() for s in args.unknown.split(',') if s.strip()]
        model.UnknownVarIndex = [var_aug.index(nm) for nm in names if nm in var_aug]

    # Minimal smoke test: evaluate x0, u(0), v, f at nominal p
    p_par = model.parValues.copy()
    p_par[np.isnan(p_par)] = 1.0
    p_ic = model.stateValues.copy()
    p_ic[np.isnan(p_ic)] = 1.0
    theta = np.concatenate([p_par, p_ic])

    x0 = model.x0(theta)
    u0 = model.U(0.0, theta)
    v0 = model.v_alg(x0, theta, u0)
    f0 = model.f_dyn(0.0, x0, u0, theta, v0)

    print("States (nx):", model.nx)
    print("Parameters (np):", model.np)
    print("Inputs (nu):", model.nu)
    print("Outputs (ny):", model.ny)
    print("Algebraics (nv):", model.nv)
    var_aug_all = model.parNames + model.stateNames
    print("Analyzed unknowns:", [var_aug_all[i] for i in model.UnknownVarIndex])
    print("x0:", x0)
    print("u(0):", u0)
    print("v(x0):", v0)
    print("f(0,x0):", f0)

    # Quick forward sensitivities integration test
    try:
        t, X, dxdth_rows = integrate_forward_sensitivities(model, Tf=args.Tf)
        print("Forward sensitivities integrated:")
        print("  t.shape:", t.shape)
        print("  X.shape:", X.shape)
        print("  dxdth_rows.shape:", dxdth_rows.shape)
    except Exception as e:
        print("[warn] Forward sensitivities integration failed:", e)

    # Quick identifiability analysis via SVD
    try:
        res = analyze_identifiability_forward(model, Tf=args.Tf, output_select=model.OutputSelect, rtol_svd=args.svd_rtol)
        print("Identifiability (forward):")
        print("  Iden:", res["Iden"], "ZeroSV:", res["NumberZeroSingularValues"], "Gap:", res["GapSize"], "Thr:", res.get("Threshold"))
        if res["NumberZeroSingularValues"] > 0:
            idx = res["CorParIndex"]
            var_aug = model.parNames + model.stateNames
            names = [var_aug[model.UnknownVarIndex[i]] for i in idx] if idx else []
            print("  Correlated (indices in analyzed set):", idx)
            print("  Correlated (names):", names)

        # Sensitivity ranking (optional)
        if args.rank_sens:
            try:
                labels = [ (model.parNames + model.stateNames)[i] for i in model.UnknownVarIndex ]
                J = res.get("dydth")
                if J is None:
                    print("[warn] No sensitivity matrix available for ranking.")
                else:
                    col_norms = np.linalg.norm(J, axis=0)
                    order_cols = np.argsort(-col_norms)
                    k = min(args.top_k, len(labels))
                    print("Top", k, "by column ||dydθ||_2:")
                    for r in range(k):
                        j = int(order_cols[r])
                        print(f"  {r+1:2d}. {labels[j]}\t||col||={col_norms[j]:.3e}")
                V = res.get("V")
                if V is not None and V.size:
                    vmax = V[:, 0]
                    order_v = np.argsort(-np.abs(vmax))
                    print("Top", k, "entries of v_max (|component|):")
                    for r in range(k):
                        j = int(order_v[r])
                        print(f"  {r+1:2d}. {labels[j]}\t|v|={abs(vmax[j]):.3e}\tv={vmax[j]:.3e}")
            except Exception as e:
                print("[warn] Sensitivity ranking failed:", e)
    except Exception as e:
        print("[warn] Identifiability analysis failed:", e)

    # Optional plotting
    if args.plot_svd:
        try:
            from pystrucid.viz import plot_singular_values
            plot_singular_values(res["S"])
            import matplotlib.pyplot as plt
            plt.show()
        except Exception as e:
            print("[warn] Plotting singular values failed:", e)

    if args.graph:
        try:
            from pystrucid.viz import directed_graph_from_jacobian
            A, G = directed_graph_from_jacobian(model, t=1.0)
            print("Adjacency (|dfdx|>0) shape:", A.shape, "edges:", G.number_of_edges())
            # Optionally draw (headless-friendly print only)
        except Exception as e:
            print("[warn] Graph build failed:", e)

    # Monte Carlo study for smallest singular vector
    if args.mc_auto and args.mc == 0:
        from pystrucid.core import compute_mc_defaults
        defaults = compute_mc_defaults(model, par_index=model.UnknownVarIndex)
        args.mc = defaults["n_realizations"]
        if args.mc_scale is None:
            args.mc_scale = defaults["scale"]
        if args.ic_scale is None:
            args.ic_scale = defaults["ic_scale"]
        if not args.vary_ics:
            args.vary_ics = defaults["vary_ics"]

    if args.mc and args.mc > 0:
        try:
            from pystrucid.core import monte_carlo_identifiability
            from pystrucid.viz import plot_singular_vector_monte_carlo
            var_aug = model.parNames + model.stateNames
            labels = [var_aug[i] for i in model.UnknownVarIndex]
            mc_res = monte_carlo_identifiability(model, Tf=args.Tf, n_realizations=args.mc, scale=args.mc_scale,
                                                 vary_ics=args.vary_ics, ic_scale=args.ic_scale,
                                                 par_index=model.UnknownVarIndex, output_select=model.OutputSelect,
                                                 rtol_svd=args.svd_rtol, n_jobs=args.mc_jobs)
            vectors = mc_res["vectors"]
            smins = mc_res["smins"]
            # Highlight indices from single-run analysis if available
            highlight = res.get("CorParIndex", []) if 'res' in locals() else []
            out_base = args.out if args.out else (f"svd_vmin_MC_{model_path.stem}")
            ax = plot_singular_vector_monte_carlo(vectors, labels, smins,
                                                  title=f"v_min across {args.mc} realizations (±{args.mc_scale*100:.0f}% params)",
                                                  highlight_idx=highlight,
                                                  save_path_base=(out_base if args.save else None))
            import matplotlib.pyplot as plt
            plt.show()
        except Exception as e:
            print("[warn] Monte Carlo analysis failed:", e)


if __name__ == "__main__":
    main()
