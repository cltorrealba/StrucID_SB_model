from __future__ import annotations
import numpy as np
from typing import Callable

# These templates mirror MATLAB counterparts and compose v(x,p,u), f(t,x,u,p,v), etc.

def xdot_template(t: float, x: np.ndarray, u_input: Callable[[float, np.ndarray], np.ndarray] | np.ndarray,
                  p: np.ndarray, f_dyn: Callable, v_alg: Callable) -> np.ndarray:
    if callable(u_input):
        u = u_input(t, p)
    else:
        u = u_input
    v = v_alg(x, p, u)
    return f_dyn(t, x, u, p, v)


def y_template(t: float, x: np.ndarray, u_input: Callable[[float, np.ndarray], np.ndarray] | np.ndarray,
                p: np.ndarray, h: Callable, v_alg: Callable, output_select: list[int]) -> np.ndarray:
    u = u_input(t, p) if callable(u_input) else u_input
    v = v_alg(x, p, u)
    y = h(t, x, u, p, v)
    return y[output_select]


def y_reduce_template(t: float, z: np.ndarray, u_input, p: np.ndarray, h: Callable, v_alg: Callable,
                      V: np.ndarray, k: int, output_select: list[int]) -> np.ndarray:
    x = V[:, :k] @ z
    u = u_input(t, p) if callable(u_input) else u_input
    v = v_alg(x, p, u)
    y = h(t, x, u, p, v)
    return y[output_select]


def zdot_reduce_template(t: float, z: np.ndarray, u_input, p: np.ndarray, f_dyn: Callable, v_alg: Callable,
                         V: np.ndarray, k: int) -> np.ndarray:
    T = V[:, :k]
    x = T @ z
    u = u_input(t, p) if callable(u_input) else u_input
    v = v_alg(x, p, u)
    return T.T @ f_dyn(t, x, u, p, v)
