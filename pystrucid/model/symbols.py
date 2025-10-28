from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Dict, Any, Tuple
import numpy as np


@dataclass
class EquationText:
    """Holds original text of equations for traceability/debugging."""
    algebraic: List[str] = field(default_factory=list)
    odes: List[str] = field(default_factory=list)
    ic_states: List[str] = field(default_factory=list)
    outputs: List[str] = field(default_factory=list)
    inputs: List[str] = field(default_factory=list)


@dataclass
class Model:
    """Python representation of a StrucID model.

    Functions are expected to use numpy arrays:
      - v_alg(x, p, u) -> v (nv,)
      - f_dyn(t, x, u, p, v) -> xdot (nx,)
      - x0(p) -> x0 (nx,)
      - U(t, p) -> u (nu,)
      - Y(t, x, u, p, v) -> y (ny,)
    """
    f_dyn: Callable[[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray]
    v_alg: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
    x0: Callable[[np.ndarray], np.ndarray]
    U: Callable[[float, np.ndarray], np.ndarray]
    Y: Callable[[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray]

    inputNames: List[str]
    outputNames: List[str]
    icNames: List[str]
    stateNames: List[str]
    stateValues: np.ndarray
    parNames: List[str]
    parValues: np.ndarray

    EqnsTxt: EquationText
    UnknownVarIndex: List[int]
    FixedVarIndex: List[bool]
    OutputSelect: List[int]

    # Convenience sizes
    nx: int = 0
    np: int = 0
    nu: int = 0
    ny: int = 0
    nv: int = 0


@dataclass
class Options:
    Obs: bool = True
    Integrator: Callable[..., Any] = None  # placeholder; use scipy.integrate.solve_ivp
    IntegratorOptions: Dict[str, Any] = field(default_factory=lambda: {"rtol": 1e-8, "atol": 1e-10})
    Tf: float = 3.0
    JacobiComplex: bool = True  # in Python we'll use AD; flag kept for parity
    TypeOfAnalysis: str = "1"  # "1" identifiability, "2" reduction, "3" MOS
    nTraject: int = 1
    kRed: int = 0
    nyMissing: int = 0
    Tsim: float = 9.0
    IncludeAdjointSens: bool = False

    def finalize(self):
        from scipy.integrate import solve_ivp
        if self.Integrator is None:
            self.Integrator = solve_ivp
        return self
