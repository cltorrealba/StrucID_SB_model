from __future__ import annotations
from typing import Optional, Tuple, List, Dict, Any
import numpy as np
from scipy.integrate import solve_ivp

from .templates import xdot_template, y_template


def _build_theta(model) -> np.ndarray:
    """Concatenate parameter values and initial-condition placeholders.

    Any NaN in parValues/stateValues is replaced by 1.0, matching the
    behavior used elsewhere for nominal evaluations.
    """
    p_par = np.where(np.isnan(model.parValues), 1.0, model.parValues)
    p_ic = np.where(np.isnan(model.stateValues), 1.0, model.stateValues)
    return np.concatenate([p_par, p_ic])


def simulate_nominal(model,
                     Tf: float,
                     t_eval: Optional[np.ndarray] = None,
                     method: str = "RK45",
                     rtol: float = 1e-6,
                     atol: float = 1e-8,
                     output_select: Optional[List[int]] = None) -> Dict[str, Any]:
    """Integrate the state dynamics at nominal values and return states/outputs.

    Parameters
    - model: parsed legacy model
    - Tf: final time
    - t_eval: optional time grid (defaults to ~max(50, nx+20) points)
    - method: solve_ivp method (e.g., 'RK45', 'LSODA', 'Radau', 'BDF')
    - rtol, atol: IVP tolerances
    - output_select: optional output indices (0-based). Defaults to model.OutputSelect.

    Returns dict with keys:
    - t: (Nt,) time grid used
    - X: (Nt, nx) state trajectory
    - Y: (Nt, ny_sel) output trajectory (empty if no outputs)
    - theta: (np+nx,) nominal vector used
    - method, rtol, atol: echo of solver settings
    """
    theta = _build_theta(model)
    x0 = model.x0(theta)

    # RHS for states only
    def rhs(t, x):
        return xdot_template(t, x, model.U, theta, model.f_dyn, model.v_alg)

    if t_eval is None:
        Nt = max(50, model.nx + 20)
        t_eval = np.linspace(0.0, Tf, Nt)

    sol = solve_ivp(rhs, (0.0, Tf), x0, t_eval=t_eval, method=method, rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(f"Integration failed: {sol.message}")

    t = sol.t
    X = sol.y.T  # (Nt, nx)

    # Build outputs if present
    if model.ny and model.Y is not None:
        sel = output_select if output_select is not None else list(getattr(model, "OutputSelect", list(range(model.ny))))
        Ys = []
        for k in range(t.size):
            yk = y_template(t[k], X[k, :], model.U, theta, model.Y, model.v_alg, sel)
            Ys.append(yk)
        Y = np.vstack(Ys)
    else:
        Y = np.zeros((t.size, 0))

    return {
        "t": t,
        "X": X,
        "Y": Y,
        "theta": theta,
        "method": method,
        "rtol": rtol,
        "atol": atol,
        "output_select": output_select,
    }
