from __future__ import annotations
from typing import List, Tuple, Dict
from dataclasses import dataclass
import re
import numpy as np

from .symbols import Model, EquationText


_SECTION_COUNT = 7


def _strip_comment(line: str) -> str:
    idx = line.find('%')
    return line[:idx] if idx != -1 else line


def _preprocess_lines(text: str) -> List[str]:
    lines = text.splitlines()
    cleaned: List[str] = []
    for ln in lines:
        ln = _strip_comment(ln)
        ln = ln.replace(';', '')
        ln = ln.replace('\t', '')
        ln = ln.replace(' ', '')
        ln = ln.strip()
        if ln:
            cleaned.append(ln)
    return cleaned


def _split_sections(lines: List[str]) -> List[List[str]]:
    """Split by header lines that contain '!'.

    The legacy files use human-readable headers ending with '!'. This function
    treats any line containing '!' as a section header and collects the lines
    after it until the next header.
    """
    sections: List[List[str]] = []
    current: List[str] | None = None
    for ln in lines:
        if '!' in ln:
            if current is not None:
                sections.append(current)
            current = []
        else:
            if current is not None:
                current.append(ln)
    if current is not None:
        sections.append(current)

    if len(sections) != _SECTION_COUNT:
        raise ValueError(
            f"Expected 7 sections, got {len(sections)}. Ensure the file contains 7 headers ending with '!'."
        )
    return sections


def _split_assignments(block: List[str]) -> Tuple[List[str], List[str]]:
    names, exprs = [], []
    for ln in block:
        if '=' not in ln:
            continue
        name, expr = ln.split('=', 1)
        names.append(name)
        exprs.append(expr)
    return names, exprs


def _map_variables(
    par_names: List[str], state_names: List[str], input_names: List[str], alg_names: List[str]
) -> Dict[str, str]:
    # Replace long names first to avoid partial matches
    all_old = par_names + state_names + input_names + [f"{nm}" for nm in alg_names]
    # New placeholders MATLAB-style
    new_pl = (
        [f"p({i+1})" for i in range(len(par_names))]
        + [f"x({i+1})" for i in range(len(state_names))]
        + [f"u({i+1})" for i in range(len(input_names))]
        + [f"v({i+1})" for i in range(len(alg_names))]
    )
    # Sort by length desc
    pairs = sorted(zip(all_old, new_pl), key=lambda t: len(t[0]), reverse=True)
    return dict(pairs)


def _apply_mapping(exprs: List[str], repl: Dict[str, str]) -> List[str]:
    out: List[str] = []
    for e in exprs:
        for old, new in repl.items():
            e = e.replace(old, new)
        out.append(e)
    return out


def _mat_to_py_indexing(expr: str) -> str:
    # Convert x(1) -> x[0], p(2) -> p[1], etc.
    def repl(m: re.Match) -> str:
        var = m.group(1)
        idx = int(m.group(2)) - 1
        return f"{var}[{idx}]"

    return re.sub(r"\b([xpuv])\((\d+)\)", repl, expr)


def _mat_to_py_ops(expr: str) -> str:
    """Translate basic MATLAB operators to Python/NumPy.

    - elementwise ops: .*, ./, .^ -> *, /, **
    - power: ^ -> **
    """
    expr = expr.replace('.^', '**')
    expr = expr.replace('.*', '*')
    expr = expr.replace('./', '/')
    expr = expr.replace('^', '**')
    return expr


def _compile_vector_fn(exprs: List[str], args: List[str]):
    # Build a Python function that evaluates the vector of expressions using eval in a restricted env
    py_exprs = [ _mat_to_py_ops(_mat_to_py_indexing(e)) for e in exprs ]
    body = ",".join(py_exprs)
    code = f"lambda {', '.join(args)}: np.array(([{body}]), dtype=float)"
    env = {
        "np": np,
        # common math symbols often used without np. prefix
        "exp": np.exp,
        "log": np.log,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "tanh": np.tanh,
        "sqrt": np.sqrt,
        "abs": np.abs,
        "minimum": np.minimum,
        "maximum": np.maximum,
        "power": np.power,
    }
    return eval(code, env)


def parse_model_file(path: str) -> Model:
    """Parse a legacy StrucID `.txt` model file into a Python Model object.

    This is a first-pass parser mirroring MATLAB's `process_model_file.m` logic.
    It generates numpy-based callables for v(x,p,u), f(t,x,u,p,v), x0(p), U(t,p), Y(t,x,u,p,v).
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()

    lines = _preprocess_lines(raw)
    sections = _split_sections(lines)

    # 1: Algebraic relations
    alg_names, alg_exprs = _split_assignments(sections[0])

    # 2: ODEs
    _, ode_exprs = _split_assignments(sections[1])

    # 3: Inputs
    in_names, in_exprs = _split_assignments(sections[2])

    # 4: Outputs
    out_names, out_exprs = _split_assignments(sections[3])

    # 5: Parameters
    par_names, par_vals_str = _split_assignments(sections[4])
    par_vals = np.array([float(v) if v else np.nan for v in par_vals_str], dtype=float)

    # 6: States
    state_names, ic_exprs = _split_assignments(sections[5])
    ic_names = [f"{n}(0)" for n in state_names]
    state_vals = np.array([np.nan] * len(state_names), dtype=float)

    # 7: Variables to analyze (subset of par+states)
    analyze_list = [ln.strip() for ln in sections[6] if ln.strip()]

    # Build unified placeholders and apply
    repl = _map_variables(par_names, state_names, in_names, alg_names)

    alg_exprs2 = _apply_mapping(alg_exprs, repl)
    ode_exprs2 = _apply_mapping(ode_exprs, repl)
    out_exprs2 = _apply_mapping(out_exprs, repl) if out_exprs else []
    in_exprs2 = _apply_mapping(in_exprs, repl) if in_exprs else []
    # Fill empty IC expressions with parameter placeholders p(np+j)
    ic_exprs_filled = [ (f"p({len(par_names)+j+1})" if (e is None or e == "") else e) for j, e in enumerate(ic_exprs) ]
    ic_exprs2 = _apply_mapping(ic_exprs_filled, repl)

    # Compile vectorized callables
    v_alg = _compile_vector_fn(alg_exprs2, args=["x", "p", "u"]) if alg_exprs2 else (lambda x, p, u: np.zeros(0))
    f_dyn = _compile_vector_fn(ode_exprs2, args=["t", "x", "u", "p", "v"])  # t is unused inside exprs but kept for signature
    Y = _compile_vector_fn(out_exprs2, args=["t", "x", "u", "p", "v"]) if out_exprs2 else (lambda t, x, u, p, v: np.zeros(0))
    x0 = _compile_vector_fn(ic_exprs2, args=["p"]) if ic_exprs2 else (lambda p: np.zeros(len(state_names)))
    U = _compile_vector_fn(in_exprs2, args=["t", "p"]) if in_exprs2 else (lambda t, p: np.zeros(0))

    # UnknownVarIndex from final section: subset of par+state lists
    var_aug = par_names + state_names
    unknown_idx = sorted([var_aug.index(nm) for nm in analyze_list if nm in var_aug])
    if not unknown_idx:
        unknown_idx = list(range(len(var_aug)))

    ny = len(out_names)
    eqtxt = EquationText(
        algebraic=alg_exprs,
        odes=ode_exprs,
        ic_states=ic_exprs,
        outputs=out_exprs,
        inputs=in_exprs,
    )

    model = Model(
        f_dyn=f_dyn,
        v_alg=v_alg,
        x0=x0,
        U=U,
        Y=Y,
        inputNames=in_names,
        outputNames=out_names,
        icNames=ic_names,
        stateNames=state_names,
        stateValues=state_vals,
        parNames=par_names,
        parValues=par_vals,
        EqnsTxt=eqtxt,
        UnknownVarIndex=unknown_idx,
        FixedVarIndex=[True] * (len(par_names) + len(state_names)),
        OutputSelect=list(range(ny)),
        nx=len(state_names),
        np=len(par_names),
        nu=len(in_names),
        ny=ny,
        nv=len(alg_names),
    )

    return model
