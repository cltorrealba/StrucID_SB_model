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
from pystrucid.core.sensitivity import integrate_forward_sensitivities
from pystrucid.core.analysis import build_dydth_timeseries, identifiability_svd, compute_mc_defaults
from typing import Optional, List, Tuple


def main():
    ap = argparse.ArgumentParser(description="Multi-experiment identifiability: stack sensitivities from multiple legacy model files.")
    ap.add_argument("--models", type=str, required=True, help="Comma-separated paths to legacy model .txt files (same structure, different inputs/ICs)")
    ap.add_argument("--Tf", type=float, default=1.0, help="Final time (shared across experiments)")
    ap.add_argument("--outputs", type=str, default=None, help="Comma-separated output indices (1-based) to select (shared)")
    ap.add_argument("--unknown", type=str, default=None, help="Comma-separated variable names to analyze (subset of par+state names), overrides file 'Analyse' (shared)")
    ap.add_argument("--svd-rtol", type=float, default=1e-6, help="Relative threshold for SVD zero (default 1e-6)")
    # Parity with single-experiment options
    ap.add_argument("--plot-svd", action="store_true", help="Plot singular values of the stacked multi-experiment SVD")
    ap.add_argument("--graph", action="store_true", help="Build and show directed graph from dfdx (uses first model)")
    ap.add_argument("--rank-sens", action="store_true", help="Print sensitivity ranking: column norms and top entries of v_max (largest singular value)")
    ap.add_argument("--top-k", type=int, default=10, help="How many top entries to print when ranking sensitivities (default 10)")
    # Monte Carlo options
    ap.add_argument("--mc", type=int, default=0, help="Monte Carlo realizations (0 to skip; default 0)")
    ap.add_argument("--mc-scale", type=float, default=0.2, help="±scale for parameter variation (default 0.2)")
    ap.add_argument("--vary-ics", action="store_true", help="Also vary initial conditions in Monte Carlo")
    ap.add_argument("--ic-scale", type=float, default=None, help="±scale for IC variation (defaults to mc-scale)")
    ap.add_argument("--mc-auto", action="store_true", help="Auto-choose MC n and scales based on model size")
    ap.add_argument("--mc-jobs", type=int, default=1, help="Parallel workers for MC (threads)")
    # Save/Out
    ap.add_argument("--save", action="store_true", help="Save plots to files (PNG and SVG)")
    ap.add_argument("--out", type=str, default=None, help="Output filename base for saved plots")
    args = ap.parse_args()

    paths = [Path(s.strip()) for s in args.models.split(',') if s.strip()]
    if not paths:
        raise SystemExit("--models must list at least one file")

    models = [parse_model_file(str(p)) for p in paths]

    # Apply shared output selection
    if args.outputs:
        sel = [int(s.strip()) - 1 for s in args.outputs.split(',') if s.strip()]
        for m in models:
            m.OutputSelect = sel

    # Apply shared unknowns by name across all experiments
    if args.unknown:
        names = [s.strip() for s in args.unknown.split(',') if s.strip()]
        var_aug = models[0].parNames + models[0].stateNames
        unknown_idx = [var_aug.index(nm) for nm in names if nm in var_aug]
        for m in models:
            # sanity check same structure
            if (m.parNames + m.stateNames) != var_aug:
                raise SystemExit("All models must have identical parameter/state names and ordering for stacking.")
            m.UnknownVarIndex = list(unknown_idx)

    # Use unknown set from first model
    par_index = list(models[0].UnknownVarIndex)
    if not par_index:
        par_index = list(range(models[0].np + models[0].nx))
    nthA = len(par_index)

    # Informative printout of analyzed unknowns
    var_aug_all = models[0].parNames + models[0].stateNames
    print("Analyzed unknowns:", [var_aug_all[i] for i in par_index])

    # Integrate per experiment and build dydth blocks
    blocks = []
    shapes = []
    for i, m in enumerate(models):
        p_par = np.where(np.isnan(m.parValues), 1.0, m.parValues)
        p_ic = np.where(np.isnan(m.stateValues), 1.0, m.stateValues)
        theta = np.concatenate([p_par, p_ic])

        t, X, dxdth_rows = integrate_forward_sensitivities(m, Tf=args.Tf)
        dydth = build_dydth_timeseries(m, t, X, dxdth_rows, theta, par_index=par_index, output_select=m.OutputSelect)
        blocks.append(dydth)
        shapes.append((t.size, m.ny if m.OutputSelect is None else len(m.OutputSelect)))
        print(f"Exp {i+1}: t={t.shape}, X={X.shape}, dydth={dydth.shape}")

    # Stack across experiments (row-wise)
    dydth_stack = np.vstack(blocks) if blocks else np.zeros((0, nthA))
    print("Stacked dydth shape:", dydth_stack.shape, "; analyzed variables:", nthA)

    svd_res = identifiability_svd(dydth_stack, nthA=nthA, par_index=par_index, rtol=args.svd_rtol)
    print("Identifiability (multi-experiment):")
    print("  Iden:", svd_res["Iden"], "ZeroSV:", svd_res["NumberZeroSingularValues"], "Gap:", svd_res["GapSize"], "Thr:", svd_res.get("Threshold"))

    if svd_res["NumberZeroSingularValues"] > 0:
        var_aug = models[0].parNames + models[0].stateNames
        names = [var_aug[par_index[i]] for i in svd_res["CorParIndex"]] if svd_res["CorParIndex"] else []
        print("  Correlated (indices in analyzed set):", svd_res["CorParIndex"])
        print("  Correlated (names):", names)

    # Sensitivity ranking (most sensitive parameters)
    if args.rank_sens:
        try:
            labels = [var_aug_all[i] for i in par_index]
            # Column 2-norms of stacked sensitivity
            J = dydth_stack
            col_norms = np.linalg.norm(J, axis=0)
            order_cols = np.argsort(-col_norms)
            k = min(args.top_k, len(labels))
            print("Top", k, "by column ||dydθ||_2:")
            for r in range(k):
                j = int(order_cols[r])
                print(f"  {r+1:2d}. {labels[j]}\t||col||={col_norms[j]:.3e}")

            # v_max (right singular vector of largest singular value)
            V = svd_res.get("V")
            if V is not None and V.size:
                vmax = V[:, 0]
                order_v = np.argsort(-np.abs(vmax))
                print("Top", k, "entries of v_max (|component|):")
                for r in range(k):
                    j = int(order_v[r])
                    print(f"  {r+1:2d}. {labels[j]}\t|v|={abs(vmax[j]):.3e}\tv={vmax[j]:.3e}")
        except Exception as e:
            print("[warn] Sensitivity ranking failed:", e)

    # Optional plotting of singular values
    if args.plot_svd:
        try:
            from pystrucid.viz import plot_singular_values
            ax = plot_singular_values(svd_res["S"], title="Singular values (multi-experiment)")
            import matplotlib.pyplot as plt
            if args.save:
                base = args.out if args.out else "svd_multi"
                fig = ax.get_figure()
                fig.savefig(base + ".png", dpi=150)
                fig.savefig(base + ".svg")
            plt.show()
        except Exception as e:
            print("[warn] Plotting singular values failed:", e)

    # Optional graph from first model
    if args.graph:
        try:
            from pystrucid.viz import directed_graph_from_jacobian
            A, G = directed_graph_from_jacobian(models[0], t=1.0)
            print("Adjacency (|dfdx|>0) shape:", A.shape, "edges:", G.number_of_edges())
        except Exception as e:
            print("[warn] Graph build failed:", e)

    # Monte Carlo across experiments (stacked sensitivities per realization)
    if args.mc_auto and args.mc == 0:
        defaults = compute_mc_defaults(models[0], par_index=par_index)
        args.mc = defaults["n_realizations"]
        if args.mc_scale is None:
            args.mc_scale = defaults["scale"]
        if args.ic_scale is None:
            args.ic_scale = defaults["ic_scale"]
        if not args.vary_ics:
            args.vary_ics = defaults["vary_ics"]

    if args.mc and args.mc > 0:
        try:
            from concurrent.futures import ThreadPoolExecutor, as_completed
            from pystrucid.viz import plot_singular_vector_monte_carlo
            import matplotlib.pyplot as plt

            # Labels for analyzed set
            var_aug = models[0].parNames + models[0].stateNames
            labels = [var_aug[i] for i in par_index]

            # Base theta from first model
            p_par_base = np.where(np.isnan(models[0].parValues), 1.0, models[0].parValues)
            p_ic_base = np.where(np.isnan(models[0].stateValues), 1.0, models[0].stateValues)
            theta_base = np.concatenate([p_par_base, p_ic_base])

            def one_run(seed: int) -> Tuple[np.ndarray, float]:
                rng = np.random.default_rng(seed)
                theta = theta_base.copy()
                # Vary parameters
                mult_par = rng.uniform(1.0 - args.mc_scale, 1.0 + args.mc_scale, size=models[0].np)
                theta[:models[0].np] = theta[:models[0].np] * mult_par
                # Optionally vary ICs
                if args.vary_ics:
                    sc = args.ic_scale if args.ic_scale is not None else args.mc_scale
                    ic_vals = theta[models[0].np:].copy()
                    nonzero = np.abs(ic_vals) > 1e-12
                    ref_mag = np.median(np.abs(ic_vals[nonzero])) if np.any(nonzero) else 1.0
                    mult_ic = rng.uniform(1.0 - sc, 1.0 + sc, size=ic_vals.size)
                    add_ic = rng.uniform(-sc, sc, size=ic_vals.size) * ref_mag
                    ic_new = ic_vals.copy()
                    ic_new[nonzero] = ic_vals[nonzero] * mult_ic[nonzero]
                    ic_new[~nonzero] = ic_vals[~nonzero] + add_ic[~nonzero]
                    theta[models[0].np:] = ic_new

                # Build stacked dydth for this realization across experiments
                blocks_mc = []
                for m in models:
                    t, X, dxdth_rows = integrate_forward_sensitivities(m, Tf=args.Tf, theta=theta)
                    dydth = build_dydth_timeseries(m, t, X, dxdth_rows, theta, par_index=par_index, output_select=m.OutputSelect)
                    blocks_mc.append(dydth)
                dydth_mc = np.vstack(blocks_mc) if blocks_mc else np.zeros((0, nthA))
                svd = identifiability_svd(dydth_mc, nthA=nthA, par_index=par_index, rtol=args.svd_rtol)
                S = svd["S"]; V = svd["V"]
                v_last = V[:, -1] if V.shape[1] > 0 else np.zeros(nthA)
                s_min = S[-1] if S.size > 0 else 0.0
                return v_last, s_min

            vectors = np.zeros((args.mc, nthA))
            smins = np.zeros((args.mc,))

            if args.mc_jobs and args.mc_jobs > 1:
                seeds = np.random.SeedSequence().spawn(args.mc)
                with ThreadPoolExecutor(max_workers=args.mc_jobs) as ex:
                    futs = [ex.submit(one_run, int(s.generate_state(1, dtype=np.uint32)[0])) for s in seeds]
                    for k, fut in enumerate(as_completed(futs)):
                        v_last, s_min = fut.result()
                        vectors[k, :] = v_last
                        smins[k] = s_min
            else:
                rng = np.random.default_rng()
                for k in range(args.mc):
                    seed = int(rng.integers(0, 2**32 - 1))
                    v_last, s_min = one_run(seed)
                    vectors[k, :] = v_last
                    smins[k] = s_min

            # Align signs by first vector
            ref = vectors[0, :].copy()
            for k in range(1, args.mc):
                if np.dot(vectors[k, :], ref) < 0:
                    vectors[k, :] *= -1.0

            print("Monte Carlo (multi-experiment): n=", args.mc,
                  " min σ_min=", np.min(smins),
                  " mean σ_min=", np.mean(smins),
                  " max σ_min=", np.max(smins))

            # Plot MC vectors
            try:
                base = args.out if args.out else "svd_vmin_MC_multi"
                ax = plot_singular_vector_monte_carlo(vectors, labels, smins,
                                                      title=f"v_min across {args.mc} realizations (multi-experiment)",
                                                      highlight_idx=svd_res.get("CorParIndex", []),
                                                      save_path_base=(base if args.save else None))
                plt.show()
            except Exception as e:
                print("[warn] Plotting MC vectors failed:", e)
        except Exception as e:
            print("[warn] Monte Carlo analysis failed:", e)


if __name__ == "__main__":
    main()
