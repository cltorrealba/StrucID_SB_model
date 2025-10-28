# PyStrucID (Python port of StrucID)

This is an in-repo Python scaffolding to port the MATLAB-based StrucID toolbox to Python, with:

- Automatic differentiation (JAX)
- Numerical integration (SciPy)
- Optimization formulations (Pyomo) for minimal output set (MOS) and related tasks
- Visualization (Matplotlib, NetworkX)

## Layout

- `pystrucid/` — Python package
  - `model/` — model dataclasses and parser for legacy `.txt` model files
  - `core/` — templates, sensitivity engines, and SVD-based identifiability
  - `optim/` — Pyomo-based optimization (e.g., minimal sensor set)
  - `viz/` — plotting utilities
- `scripts/run_example.py` — tiny runner to try a legacy model

## Install (Windows PowerShell)

```powershell
python -m venv .venv ; .\.venv\Scripts\Activate.ps1 ; pip install -U pip ; pip install -r requirements.txt
```

Note: JAX CPU builds install via pip on Windows; for GPU you must follow JAX's official instructions.

## Try it

```powershell
# Activate your virtualenv first
python scripts/run_example.py --model .\legacy\MB_Ex3_JAKSTAT.txt
```

This first script runs a basic parse + placeholder analysis and will be expanded as the port progresses.

## Status

- [x] Scaffolding and design
- [ ] Parser for legacy model files
- [ ] Sensitivity engines (forward/adjoint) with AD
- [ ] SVD identifiability analysis
- [ ] Visualizations
- [ ] Pyomo-based MOS
- [ ] Validation vs MATLAB legacy cases

## License

This port follows the original repository's license. See the root `README.md` for details.
