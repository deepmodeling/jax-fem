# GPU Sparse Solvers (Opt-in)

JAX-FEM includes two optional GPU-resident backends—`cudss_solver` and
`cupy_solver`—that keep element Jacobian assembly, CSR scatter, Dirichlet BC
elimination, and linear solves on the GPU via zero-copy DLPack. Existing CPU
and PETSc paths are untouched unless you explicitly opt in through
`solver_options`.

| Backend | Type | Best for | Extra dependencies |
| --- | --- | --- | --- |
| `cudss_solver` | Direct (LU/Cholesky) | Plasticity, inverse AD, Stokes saddle-point, small–medium 3D meshes | `cupy-cuda12x` + `nvmath-python[cu12]` (or `cu13`) |
| `cupy_solver` | Iterative (GMRES/CG + Jacobi) | Large 3D meshes where direct factorization exceeds GPU VRAM | `cupy-cuda12x` (or `cupy-cuda13x`) |

## Installation

Match the optional extra to your `jax[cuda12]` or `jax[cuda13]` installation
(do not mix CUDA 12 JAX with CUDA 13 CuPy/nvmath or vice versa):

```bash
# CUDA 13 (Linux NVIDIA driver >= 580)
pip install "jax[cuda13]"
pip install -e ".[gpu-cupy-cu13]"   # iterative only (CuPy)
pip install -e ".[gpu-cudss-cu13]"  # direct + iterative (cuDSS + CuPy)

# CUDA 12
pip install "jax[cuda12]"
pip install -e ".[gpu-cupy-cu12]"   # iterative only (CuPy)
pip install -e ".[gpu-cudss-cu12]"  # direct + iterative (cuDSS + CuPy)
```

## Quick usage

Pass `cudss_solver` or `cupy_solver` inside `solver_options` just like any
other linear backend:

```python
from jax_fem.solver import ad_wrapper, solver

# Forward solve with cuDSS (direct)
sol = solver(problem, solver_options={
    "newton": {"linear": {"cudss_solver": {"matrix_type": "general"}}}
})

# Forward solve with CuPy GMRES (lower VRAM for large 3D meshes)
sol = solver(problem, solver_options={
    "newton": {"linear": {"cupy_solver": {"method": "gmres", "tol": 1e-10}}}
})

# Differentiable solve (uses GPU transpose CSR gather for the adjoint)
fwd_pred = ad_wrapper(
    problem,
    solver_options={"newton": {"linear": {"cudss_solver": {}}}},
    adjoint_solver_options={"cudss_solver": {}},
)
```

## Options

### `cudss_solver`

| Option | Default | Notes |
| --- | --- | --- |
| `matrix_type` | `"general"` | `"general"`, `"symmetric"`, or `"spd"` |
| `check_residual` | `True` | Raise `AssertionError` if residual exceeds `residual_tol` |
| `residual_tol` | `0.1` | Absolute residual check threshold |

### `cupy_solver`

| Option | Default | Notes |
| --- | --- | --- |
| `method` | `"gmres"` | `"gmres"` or `"cg"` |
| `tol` | `1e-10` | Relative and absolute solver tolerance |
| `maxiter` | `5000` | Maximum Krylov iterations |
| `restart` | `50` | GMRES restart length |
| `precond` | `True` | Jacobi diagonal preconditioner |
| `check_residual` | `True` | Raise `AssertionError` if residual exceeds `residual_tol` |
| `residual_tol` | `0.1` | Absolute residual check threshold |

## Benchmarks

Warm solve times in `float64` across Apple M3 CPU, RTX 4080 (16 GB), RTX 4090
(24 GB), RTX 5090 (32 GB), and A100-SXM4 (40 GB) on CUDA 12, plus **RTX PRO 6000
Blackwell Max-Q (96 GB)** on **CUDA 13** scaling past 1M+ DOFs. CPU baselines
use `petsc_solver` for 3D mechanics and `spsolve_solver` for Stokes (where PETSc
LU fails with `NaN`).

![3D hyperelasticity scaling](../_static/assets/gpu_solver_scaling.png)

* **Up to 398k DOFs (`50³`):** `cupy_solver` (`gmres`) completes in **3.63 s**
  (RTX 4080), **2.30 s** (RTX 4090), **1.74 s** (RTX 5090), **1.86 s**
  (RTX PRO 6000, cu13), and **1.50 s** (A100) vs. **17.18 s** on M3 CPU
  (`petsc`). `cudss_solver` hits `ALLOC_FAILED` on 16–24 GB RTX GPUs at 398k
  DOFs, while succeeding on 32 GB+ cards (**9.72 s** on RTX 5090, **11.41 s**
  on RTX PRO 6000, **3.10 s** on A100).
* **Million-DOF scale on 96 GB (RTX PRO 6000, CUDA 13):**

| Mesh | DOFs | `cudss_solver` | `cupy_solver` (`gmres`) |
| --- | ---: | ---: | ---: |
| `50³` | 398k | 11.41 s | **1.86 s** |
| `60³` | 681k | 29.94 s | **3.30 s** |
| `70³` | 1.07M | 69.68 s | **5.46 s** |
| `85³` | 1.91M | OOM | **10.26 s** |

![Warm solve times across four workloads](../_static/assets/gpu_solver_workloads.png)

* **Multi-step plasticity, AD & Stokes:** `cudss_solver` reuses its symbolic
  `plan()` across Newton and load steps, cutting warm time to **0.75–1.50 s** on
  25³ inverse AD (vs. **2.53 s** M3 CPU), **0.88–1.76 s/step** on 25³
  plasticity (vs. **2.07 s** M3 CPU), and **0.056–0.17 s** on Stokes (vs.
  **0.43 s** CPU `spsolve`).

## Limitations

* Supported in `solver()` (Newton) and `ad_wrapper()` / `implicit_vjp()` only.
  Passing GPU solver keys to `arc_length`, `dynamic_relax`, or `linear_solver()`
  raises `NotImplementedError`.
* Requires a GPU JAX backend (`jax.default_backend() == "gpu"`); otherwise
  raises `RuntimeError`.
* Multipoint constraints (`problem.P_mat`) and custom `Problem.compute_newton_vars`
  / `Problem.newton_update` overrides are not yet supported and raise
  `NotImplementedError`.
* Large 3D meshes can exceed GPU VRAM during `cudss_solver` factorization on
  16–24 GB cards; switch to `cupy_solver` for those problems.
