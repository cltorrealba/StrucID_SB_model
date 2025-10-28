from __future__ import annotations
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
from .templates import y_template
from .sensitivity import integrate_forward_sensitivities


def identifiability_svd(dydth: np.ndarray, nthA: int, par_index: List[int], rtol: Optional[float] = 1e-6) -> Dict[str, Any]:
    """Run SVD on sensitivity matrix and report identifiability metrics.

    Parameters
    - dydth: (m x n) sensitivity block (y wrt theta analyzed)
    - nthA: number of analyzed variables (|ParIndex|)
    - par_index: indices of analyzed variables in the full var list

    Returns dict with Iden, NumberZeroSingularValues, GapSize, CorParIndex, S, V
    """
    # econ SVD
    U, S, Vt = np.linalg.svd(dydth, full_matrices=False)
    SingularValues = S

    # numerical rank criterion
    # If rtol is provided (default 1e-6), use relative threshold: thr = rtol * sigma_max
    # Otherwise, fall back to MATLAB-like threshold: max(m,n)*eps*sigma_max
    if S.size:
        if rtol is not None:
            thr = rtol * S[0]
        else:
            eps_ref = np.finfo(S.dtype).eps if np.issubdtype(S.dtype, np.floating) else np.finfo(float).eps
            thr = max(dydth.shape) * eps_ref * S[0]
    else:
        thr = 0.0
    rank_sens = int(np.sum(SingularValues > thr))
    NumberZeroSingularValues = nthA - rank_sens

    logS = np.log10(np.where(SingularValues > 0, SingularValues, np.finfo(float).eps))
    diffLog = np.abs(np.diff(logS)) if logS.size > 1 else np.array([0.0])
    GapSize = float(np.max(diffLog)) if diffLog.size else 0.0

    IndexAfterGap = nthA - NumberZeroSingularValues
    V = Vt.T
    nullspace = V[:, IndexAfterGap:]

    if NumberZeroSingularValues == 1:
        CorParIndex = list(np.where(np.abs(nullspace.T) > 2e-2)[1])
    elif NumberZeroSingularValues > 1:
        CorParIndex = list(np.where(np.any(np.abs(nullspace.T) > 2e-2, axis=0))[0])
    else:
        CorParIndex = []

    Iden = 2 if (NumberZeroSingularValues > 0 and GapSize > 0.0) else 1

    return {
        "Iden": Iden,
        "NumberZeroSingularValues": NumberZeroSingularValues,
        "GapSize": GapSize,
        "CorParIndex": CorParIndex,
        "S": S,
        "V": V,
        "Threshold": thr,
    }


def _snapshot_y(model, t: float, x: np.ndarray, p: np.ndarray, output_select: Optional[List[int]] = None) -> np.ndarray:
    if model.ny == 0:
        return np.zeros(0)
    sel = output_select if output_select is not None else list(range(model.ny))
    return y_template(t, x, model.U, p, model.Y, model.v_alg, sel)


def _jacobians_y_fd(model, t: float, x: np.ndarray, p: np.ndarray, eps: float = 1e-6, output_select: Optional[List[int]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Finite-difference Jacobians of y wrt x and p at snapshot (t,x,p)."""
    y0 = _snapshot_y(model, t, x, p, output_select=output_select)
    ny = y0.size
    nx = x.size
    np_ = p.size
    dhdx = np.zeros((ny, nx))
    dhdp = np.zeros((ny, np_))
    if ny == 0:
        return dhdx, dhdp
    # wrt x
    for i in range(nx):
        x1 = x.copy(); x1[i] += eps
        y1 = _snapshot_y(model, t, x1, p, output_select=output_select)
        dhdx[:, i] = (y1 - y0) / eps
    # wrt p
    for j in range(np_):
        p1 = p.copy(); p1[j] += eps
        y1 = _snapshot_y(model, t, x, p1, output_select=output_select)
        dhdp[:, j] = (y1 - y0) / eps
    return dhdx, dhdp


def build_dydth_timeseries(model,
                           t: np.ndarray,
                           X: np.ndarray,
                           dxdth_rows: np.ndarray,
                           theta: np.ndarray,
                           par_index: Optional[List[int]] = None,
                           output_select: Optional[List[int]] = None,
                           eps: float = 1e-6) -> np.ndarray:
    """Map dxdθ to dydθ over all time points and select analyzed variables.

    Inputs:
      - t: (Nt,)
      - X: (Nt, nx)
      - dxdth_rows: (Nt, nx*nth)
      - theta: (nth,)
      - par_index: indices of analyzed variables (default model.UnknownVarIndex)

    Returns:
      - dydth_all: (Nt*ny, len(par_index)) stacked rows per time.
    """
    nx = model.nx
    nth = model.np + model.nx
    ny = model.ny
    if par_index is None:
        par_index = list(model.UnknownVarIndex)
    if ny == 0:
        return np.zeros((0, len(par_index)))

    blocks = []
    for k in range(t.size):
        tk = t[k]
        xk = X[k, :]
        dxdth_k = dxdth_rows[k, :].reshape(nx, nth)
        dhdx, dhdth = _jacobians_y_fd(model, tk, xk, theta, eps=eps, output_select=output_select)
        dydth_k = dhdx @ dxdth_k + dhdth
        blocks.append(dydth_k[:, par_index])
    return np.vstack(blocks)


def analyze_identifiability_forward(model,
                                    Tf: float,
                                    theta: Optional[np.ndarray] = None,
                                    par_index: Optional[List[int]] = None,
                                    output_select: Optional[List[int]] = None,
                                    t_eval: Optional[np.ndarray] = None,
                                    rtol: float = 1e-8,
                                    atol: float = 1e-10,
                                    rtol_svd: Optional[float] = 1e-6) -> Dict[str, Any]:
    """End-to-end identifiability analysis via forward sensitivities and SVD.

    Returns dict with SVD metrics and sensitivity shapes.
    """
    from .sensitivity import integrate_forward_sensitivities

    if par_index is None:
        par_index = list(model.UnknownVarIndex)
    nthA = len(par_index)

    t, X, dxdth_rows = integrate_forward_sensitivities(model, Tf=Tf, theta=theta, t_eval=t_eval, rtol=rtol, atol=atol)
    dydth_all = build_dydth_timeseries(model, t, X, dxdth_rows, theta if theta is not None else np.concatenate([
        np.where(np.isnan(model.parValues), 1.0, model.parValues),
        np.where(np.isnan(model.stateValues), 1.0, model.stateValues),
    ]), par_index, output_select=output_select)

    svd_res = identifiability_svd(dydth_all, nthA=nthA, par_index=par_index, rtol=rtol_svd)
    svd_res.update({
        "t": t,
        "dydth": dydth_all,
    })
    return svd_res


def monte_carlo_identifiability(model,
                                Tf: float,
                                n_realizations: int = 10,
                                scale: float = 0.2,
                                vary_ics: bool = False,
                                ic_scale: Optional[float] = None,
                                par_index: Optional[List[int]] = None,
                                output_select: Optional[List[int]] = None,
                                rtol_ivp: float = 1e-8,
                                atol_ivp: float = 1e-10,
                                rtol_svd: Optional[float] = 1e-6,
                                rng: Optional[np.random.Generator] = None,
                                n_jobs: int = 1) -> Dict[str, Any]:
    """Monte Carlo study: vary parameters by ±scale and run identifiability n times.

    Returns dict with arrays of smallest singular vectors (aligned by sign),
    their singular values, and aggregate statistics.
    """
    if par_index is None:
        par_index = list(model.UnknownVarIndex)
    nthA = len(par_index)

    if rng is None:
        rng = np.random.default_rng()

    # Base theta: [par; x_ic]
    p_par_base = np.where(np.isnan(model.parValues), 1.0, model.parValues)
    p_ic_base = np.where(np.isnan(model.stateValues), 1.0, model.stateValues)
    theta_base = np.concatenate([p_par_base, p_ic_base])

    vectors = np.zeros((n_realizations, nthA))
    smins = np.zeros((n_realizations,))

    def _one_run(seed: int, k: int):
        local_rng = np.random.default_rng(seed)
        theta = theta_base.copy()
        # Vary parameters
        mult_par = local_rng.uniform(1.0 - scale, 1.0 + scale, size=model.np)
        theta[:model.np] = theta[:model.np] * mult_par
        # Optionally vary ICs
        if vary_ics:
            sc = ic_scale if ic_scale is not None else scale
            ic_vals = theta[model.np:].copy()
            # choose a reference magnitude for additive jitter on near-zero
            nonzero = np.abs(ic_vals) > 1e-12
            ref_mag = np.median(np.abs(ic_vals[nonzero])) if np.any(nonzero) else 1.0
            mult_ic = local_rng.uniform(1.0 - sc, 1.0 + sc, size=ic_vals.size)
            add_ic = local_rng.uniform(-sc, sc, size=ic_vals.size) * ref_mag
            ic_new = ic_vals.copy()
            ic_new[nonzero] = ic_vals[nonzero] * mult_ic[nonzero]
            ic_new[~nonzero] = ic_vals[~nonzero] + add_ic[~nonzero]
            theta[model.np:] = ic_new
        # Forward + SVD
        t, X, dxdth_rows = integrate_forward_sensitivities(model, Tf=Tf, theta=theta, rtol=rtol_ivp, atol=atol_ivp)
        dydth_all = build_dydth_timeseries(model, t, X, dxdth_rows, theta, par_index, output_select=output_select)
        svd_res = identifiability_svd(dydth_all, nthA=nthA, par_index=par_index, rtol=rtol_svd)
        S = svd_res["S"]; V = svd_res["V"]
        v_last = V[:, -1] if V.shape[1] > 0 else np.zeros(nthA)
        s_min = S[-1] if S.size > 0 else 0.0
        return v_last, s_min

    if n_jobs is None or n_jobs <= 1:
        for k in range(n_realizations):
            v_last, s_min = _one_run(rng.integers(0, 2**32 - 1), k)
            vectors[k, :] = v_last
            smins[k] = s_min
    else:
        import concurrent.futures as cf
        seeds = rng.integers(0, 2**32 - 1, size=n_realizations, dtype=np.uint64)
        with cf.ThreadPoolExecutor(max_workers=n_jobs) as ex:
            futures = [ex.submit(_one_run, int(seeds[k]), k) for k in range(n_realizations)]
            for k, fut in enumerate(cf.as_completed(futures)):
                v_last, s_min = fut.result()
                vectors[k, :] = v_last
                smins[k] = s_min

    # Align signs across realizations (relative to first vector)
    ref = vectors[0, :]
    for k in range(1, n_realizations):
        if np.dot(vectors[k, :], ref) < 0:
            vectors[k, :] *= -1.0

    mean_vector = vectors.mean(axis=0)
    return {
        "vectors": vectors,
        "mean_vector": mean_vector,
        "smins": smins,
        "par_index": par_index,
    }


def compute_mc_defaults(model,
                        par_index: Optional[List[int]] = None,
                        vary_ics_hint: Optional[bool] = None) -> Dict[str, Any]:
    """Heuristics to choose Monte Carlo defaults based on model size.

    - n_realizations: scales with number of analyzed variables, clipped [20, 200]
    - scale: 0.2 (±20%) baseline for parameters
    - vary_ics: True if any IC is in the analyzed set or if hint=True
    - ic_scale: same as scale by default
    """
    if par_index is None:
        par_index = list(model.UnknownVarIndex)
    nthA = len(par_index)
    n_realizations = int(np.clip(5 * nthA, 20, 200))
    scale = 0.2
    # Detect if any state IC is part of the unknowns
    has_unknown_ic = any(i >= model.np for i in par_index)
    vary_ics = vary_ics_hint if vary_ics_hint is not None else has_unknown_ic
    ic_scale = scale
    return {
        "n_realizations": n_realizations,
        "scale": scale,
        "vary_ics": vary_ics,
        "ic_scale": ic_scale,
    }
