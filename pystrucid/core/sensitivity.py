from __future__ import annotations
from typing import Callable, Tuple, Optional
import numpy as np
from scipy.integrate import solve_ivp

from .templates import xdot_template

try:
    import jax
    import jax.numpy as jnp
    JAX_AVAILABLE = True
except Exception:
    JAX_AVAILABLE = False


def _compose_xdot(model) -> Callable[[float, np.ndarray, np.ndarray], np.ndarray]:
    def g(t: float, x: np.ndarray, p: np.ndarray) -> np.ndarray:
        return xdot_template(t, x, model.U, p, model.f_dyn, model.v_alg)
    return g


def _jacobians_with_jax(model, t: float, x: np.ndarray, p: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    g = _compose_xdot(model)
    dfdx = jax.jacrev(lambda x_: g(t, x_, p))(x)
    dfdp = jax.jacrev(lambda p_: g(t, x, p_))(p)
    return np.array(dfdx), np.array(dfdp)


def _jacobians_fd(model, t: float, x: np.ndarray, p: np.ndarray, eps: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    nx = x.size
    np_ = p.size
    g = _compose_xdot(model)
    f0 = g(t, x, p)
    dfdx = np.zeros((nx, nx))
    dfdp = np.zeros((nx, np_))
    for i in range(nx):
        x1 = x.copy(); x1[i] += eps
        f1 = g(t, x1, p)
        dfdx[:, i] = (f1 - f0) / eps
    for j in range(np_):
        p1 = p.copy(); p1[j] += eps
        f1 = g(t, x, p1)
        dfdp[:, j] = (f1 - f0) / eps
    return dfdx, dfdp


def forward_snapshot(model, t: float, x: np.ndarray, p: np.ndarray, use_jax: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate xdot and local Jacobians dfdx, dfdp at (t,x,p).

    Set use_jax=True to use JAX-based AD (requires rewriting model callables with jax.numpy).
    By default uses finite differences for robustness.
    """
    g = _compose_xdot(model)
    f = g(t, x, p)
    if use_jax and JAX_AVAILABLE:
        dfdx, dfdp = _jacobians_with_jax(model, t, x, p)
    else:
        dfdx, dfdp = _jacobians_fd(model, t, x, p)
    return f, dfdx, dfdp


def _x0_and_sens(model, p: np.ndarray, use_jax: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    x0 = model.x0(p)
    nx = x0.size
    np_ = p.size
    if use_jax and JAX_AVAILABLE:
        J = jax.jacrev(lambda pp: model.x0(pp))(p)
        dxdth0 = np.array(J)
    else:
        eps = 1e-6
        dxdth0 = np.zeros((nx, np_))
        f0 = model.x0(p)
        for j in range(np_):
            p1 = p.copy(); p1[j] += eps
            f1 = model.x0(p1)
            dxdth0[:, j] = (f1 - f0) / eps
    return x0, dxdth0


def integrate_forward_sensitivities(model,
                                    Tf: float,
                                    theta: Optional[np.ndarray] = None,
                                    t_eval: Optional[np.ndarray] = None,
                                    rtol: float = 1e-8,
                                    atol: float = 1e-10,
                                    atol_state: Optional[float] = None,
                                    atol_sens: Optional[float] = None,
                                    method: Optional[str] = None,
                                    max_step: Optional[float] = None,
                                    use_jax: bool = False):
    """Integrate forward sensitivities over [0, Tf].

    Returns (t, X, dxdth_rows) where:
      - t: (Nt,) time grid
      - X: (Nt, nx) state trajectory
      - dxdth_rows: (Nt, nx*nth) flattened sensitivities per time
    """
    nx = model.nx
    nth = model.np + model.nx

    # Build theta if not provided: [parValues; stateValues] with NaNs->1.0
    if theta is None:
        p_par = model.parValues.copy(); p_par[np.isnan(p_par)] = 1.0
        p_ic = model.stateValues.copy(); p_ic[np.isnan(p_ic)] = 1.0
        theta = np.concatenate([p_par, p_ic])

    x0, dxdth0 = _x0_and_sens(model, theta, use_jax=use_jax)
    X0_aug = np.concatenate([x0, dxdth0.ravel()])

    def rhs(t, X):
        x = X[:nx]
        dxdth = X[nx:].reshape(nx, nth)
        f, dfdx, dfdp = forward_snapshot(model, t, x, theta, use_jax=use_jax)
        dxdthdot = dfdx @ dxdth + dfdp
        return np.concatenate([f, dxdthdot.ravel()])

    if t_eval is None:
        Nt = max(30, nth + 1)
        t_eval = np.linspace(0.0, Tf, Nt)

    # Build scalar or vector absolute tolerance
    if atol_state is not None or atol_sens is not None:
        a_state = float(atol_state if atol_state is not None else atol)
        a_sens = float(atol_sens if atol_sens is not None else atol)
        atol_vec = np.concatenate([
            np.full((nx,), a_state, dtype=float),
            np.full((nx * nth,), a_sens, dtype=float),
        ])
        solve_kwargs = {"rtol": rtol, "atol": atol_vec}
    else:
        solve_kwargs = {"rtol": rtol, "atol": atol}
    if method is not None:
        solve_kwargs["method"] = method
    if max_step is not None:
        solve_kwargs["max_step"] = max_step
    sol = solve_ivp(rhs, (0.0, Tf), X0_aug, t_eval=t_eval, **solve_kwargs)
    if not sol.success:
        raise RuntimeError(f"Integration failed: {sol.message}")

    X = sol.y[:nx, :].T
    dxdth_rows = sol.y[nx:, :].T
    return sol.t, X, dxdth_rows
