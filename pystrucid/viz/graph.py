from __future__ import annotations
from typing import Optional, Tuple
import numpy as np
import networkx as nx

from ..core.sensitivity import forward_snapshot


def directed_graph_from_jacobian(model,
                                 t: float = 1.0,
                                 theta: Optional[np.ndarray] = None,
                                 x_nominal: Optional[np.ndarray] = None,
                                 tol: float = 0.0) -> Tuple[np.ndarray, nx.DiGraph]:
    """Build adjacency from A = ∂f/∂x at a nominal snapshot and return NetworkX DiGraph.

    Edges i->j if |A[j,i]| > tol (influence of state i on state j).
    """
    nx_ = model.nx
    # Build theta and x_nominal defaults
    if theta is None:
        p_par = np.where(np.isnan(model.parValues), 1.0, model.parValues)
        p_ic = np.where(np.isnan(model.stateValues), 1.0, model.stateValues)
        theta = np.concatenate([p_par, p_ic])
    if x_nominal is None:
        x_nominal = model.x0(theta)

    # Snapshot Jacobian
    _, A, _ = forward_snapshot(model, t, x_nominal, theta, use_jax=False)
    A_adj = (np.abs(A) > tol).astype(int)

    # Build DiGraph with edge from i to j if A[j,i] != 0
    G = nx.DiGraph()
    G.add_nodes_from(range(nx_))
    rows, cols = np.nonzero(A_adj)
    for r, c in zip(rows, cols):
        # A[r,c] = influence of x_c on dx_r/dt
        G.add_edge(c, r)
    return A, G
