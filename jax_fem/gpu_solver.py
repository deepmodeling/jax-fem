"""GPU-resident CSR tangent assembly and NVIDIA cuDSS / CuPy linear solvers.

Optional dependencies (only required when using ``cudss_solver`` or ``cupy_solver``):
- CUDA 12: ``cupy-cuda12x`` and ``nvmath-python[cu12]`` (for ``cudss_solver``)
- CUDA 13: ``cupy-cuda13x`` and ``nvmath-python[cu13]`` (for ``cudss_solver``)

All existing CPU / PETSc / SciPy / JAX / AMGX code paths remain unchanged.
"""

from __future__ import annotations

import math
import time
import weakref
from typing import Any

import jax
import jax.flatten_util
import jax.numpy as jnp
import numpy as onp
from jax import config

from jax_fem import logger

config.update("jax_enable_x64", True)

try:
    import cupy as cp
    import cupyx.scipy.sparse as cp_sparse
    import cupyx.scipy.sparse.linalg as cp_splinalg

    CUPY_AVAILABLE = True
except ImportError:
    cp = None
    cp_sparse = None
    cp_splinalg = None
    CUPY_AVAILABLE = False

try:
    from nvmath.sparse.advanced import (
        DirectSolver,
        DirectSolverOptions,
    )

    try:
        from nvmath.sparse.advanced import (
            DirectSolverMatrixType,
            DirectSolverMatrixViewType,
        )
    except ImportError:
        DirectSolverMatrixType = None
        DirectSolverMatrixViewType = None

    CUDSS_AVAILABLE = CUPY_AVAILABLE
except ImportError:
    DirectSolver = None
    DirectSolverOptions = None
    DirectSolverMatrixType = None
    DirectSolverMatrixViewType = None
    CUDSS_AVAILABLE = False

_CUDSS_MATRIX_TYPES = ("general", "symmetric", "spd")
_CUPY_METHODS = ("gmres", "cg")
_CUDSS_OPTION_KEYS = frozenset({"matrix_type", "check_residual", "residual_tol"})
_CUPY_OPTION_KEYS = frozenset({
    "method", "tol", "maxiter", "restart", "precond", "check_residual", "residual_tol",
})


_CUPY_INSTALL_HINT = "Install `cupy-cuda12x` (CUDA 12) or `cupy-cuda13x` (CUDA 13)."
_CUDSS_INSTALL_HINT = (
    "Install `cupy-cuda12x` + `nvmath-python[cu12]` (CUDA 12) "
    "or `cupy-cuda13x` + `nvmath-python[cu13]` (CUDA 13)."
)


def _require_gpu_backend(backend_name: str) -> None:
    if jax.default_backend() != "gpu":
        raise RuntimeError(
            f"{backend_name} requires JAX to run on a GPU backend, "
            f"but jax.default_backend() is {jax.default_backend()!r}."
        )


def jax_to_cupy(arr: jax.Array):
    """Zero-copy conversion from a JAX GPU array to a CuPy ndarray via DLPack."""
    if not CUPY_AVAILABLE:
        raise RuntimeError(f"cupy is not installed. {_CUPY_INSTALL_HINT}")
    _require_gpu_backend("GPU solver")
    arr = jnp.asarray(arr)
    return cp.from_dlpack(arr)


def cupy_to_jax(arr) -> jax.Array:
    """Zero-copy conversion from a CuPy ndarray to a JAX GPU array via DLPack."""
    if not CUPY_AVAILABLE:
        raise RuntimeError(f"cupy is not installed. {_CUPY_INSTALL_HINT}")
    arr = cp.ascontiguousarray(arr)
    return jnp.from_dlpack(arr)


def _safe_free_solver(solver_obj) -> None:
    try:
        if solver_obj is not None:
            solver_obj.free()
    except Exception:
        pass


def _build_scatter_map(src_rows: onp.ndarray, src_cols: onp.ndarray,
                       dst_indptr: onp.ndarray, dst_indices: onp.ndarray,
                       n_cols: int) -> onp.ndarray:
    """Map each COO entry (src_rows[k], src_cols[k]) to its flat CSR slot."""
    row_counts = onp.diff(dst_indptr)
    dst_rows = onp.repeat(onp.arange(len(row_counts), dtype=onp.int64), row_counts)
    n_cols_i64 = onp.int64(n_cols)
    dst_keys = dst_rows * n_cols_i64 + dst_indices.astype(onp.int64)
    src_keys = src_rows.astype(onp.int64) * n_cols_i64 + src_cols.astype(onp.int64)
    idx = onp.searchsorted(dst_keys, src_keys)
    # Defensive bounds / exactness check (catches duplicate/missing key bugs early).
    if idx.size > 0 and (onp.any(idx >= dst_keys.size) or onp.any(dst_keys[idx] != src_keys)):
        raise RuntimeError("COO-to-CSR scatter map construction failed: key mismatch.")
    return idx.astype(onp.int32)


class GpuCsrTangentCache:
    """Reusable GPU-resident CSR sparsity structure with dynamic Dirichlet BC rows.

    Precomputes once per mesh:
    - Canonical sorted CSR ``(indptr, indices)`` guaranteed to contain every diagonal ``(r, r)``
    - ``coo_to_csr_idx`` scatter map from raw element/face COO values ``V`` to CSR ``data``
    - Transpose CSR ``(indptr_T, indices_T)`` and ``csr_to_csrT_idx`` gather map for adjoints
    - Cached ``CuDssLinearSolver`` handles for forward (``A``) and transpose (``A^T``)
    """

    def __init__(self, problem):
        if hasattr(problem, "P_mat"):
            raise NotImplementedError(
                "GPU CSR tangent cache does not yet support multipoint constraints (P_mat)."
            )
        import scipy.sparse

        n = int(problem.num_total_dofs_all_vars)
        self.n = n

        raw_i = onp.asarray(problem.I, dtype=onp.int64)
        raw_j = onp.asarray(problem.J, dtype=onp.int64)

        # Include explicit diagonal entries so Dirichlet row elimination never changes nnz.
        diag = onp.arange(n, dtype=onp.int64)
        all_i = onp.concatenate([raw_i, diag])
        all_j = onp.concatenate([raw_j, diag])
        ones = onp.ones(all_i.size, dtype=onp.uint8)
        pattern = scipy.sparse.coo_matrix((ones, (all_i, all_j)), shape=(n, n)).tocsr()
        pattern.sum_duplicates()
        pattern.sort_indices()

        self.indptr = pattern.indptr.astype(onp.int32, copy=True)
        self.indices = pattern.indices.astype(onp.int32, copy=True)
        self.nnz = int(pattern.nnz)

        # Scatter index from raw (I, J) -> canonical CSR slot.
        coo_to_csr_np = _build_scatter_map(raw_i, raw_j, self.indptr, self.indices, n)
        self.coo_to_csr_idx = jnp.asarray(coo_to_csr_np, dtype=jnp.int32)

        # Diagonal CSR slot for each row r in [0, n).
        self._diag_csr_idx_np = _build_scatter_map(diag, diag, self.indptr, self.indices, n)

        # Precompute transpose CSR pattern and gather map csr_data_T = csr_data[csr_to_csrT_idx].
        row_counts = onp.diff(self.indptr)
        csr_rows = onp.repeat(onp.arange(n, dtype=onp.int64), row_counts)
        csr_cols = self.indices.astype(onp.int64)
        # Canonical CSR order for A^T is sorted by (col, row).
        t_keys = csr_cols * onp.int64(n) + csr_rows
        order_T = onp.argsort(t_keys, kind="stable").astype(onp.int32)
        t_rows = csr_cols[order_T]
        t_cols = csr_rows[order_T].astype(onp.int32)
        self.indptr_T = onp.zeros(n + 1, dtype=onp.int32)
        onp.add.at(self.indptr_T[1:], t_rows, 1)
        onp.cumsum(self.indptr_T, out=self.indptr_T)
        self.indices_T = t_cols
        self.csr_to_csrT_idx = jnp.asarray(order_T, dtype=jnp.int32)

        # Device copies of static CSR structure for CuPy (allocated lazily on GPU).
        self._indptr_cp = None
        self._indices_cp = None
        self._indptr_T_cp = None
        self._indices_T_cp = None

        # Dynamic Dirichlet BC state.
        self._bc_index_sources: tuple[Any, ...] = ()
        self._bc_rows_np = onp.empty((0,), dtype=onp.int32)
        self.bc_entry_mask = jnp.ones((self.nnz,), dtype=jnp.bool_)
        self.bc_diag_csr_idx = jnp.empty((0,), dtype=jnp.int32)
        self._has_bc = False
        self._refresh_bc_rows_if_needed(problem)

        # Cached direct solver handles (forward and transpose).
        self._cudss_fwd: CuDssLinearSolver | None = None
        self._cudss_T: CuDssLinearSolver | None = None

        # JIT-compiled scatter + BC elimination kernel (recompiled only if BC changes).
        @jax.jit
        def _scatter_and_apply_bc(V_gpu, bc_entry_mask, bc_diag_csr_idx):
            csr_data = jnp.zeros((self.nnz,), dtype=V_gpu.dtype).at[self.coo_to_csr_idx].add(V_gpu)
            csr_data = jnp.where(bc_entry_mask, csr_data, jnp.asarray(0.0, dtype=V_gpu.dtype))
            csr_data = csr_data.at[bc_diag_csr_idx].set(jnp.asarray(1.0, dtype=V_gpu.dtype))
            return csr_data

        @jax.jit
        def _scatter_no_bc(V_gpu):
            return jnp.zeros((self.nnz,), dtype=V_gpu.dtype).at[self.coo_to_csr_idx].add(V_gpu)

        @jax.jit
        def _gather_T(csr_data):
            return csr_data[self.csr_to_csrT_idx]

        self._scatter_and_apply_bc = _scatter_and_apply_bc
        self._scatter_no_bc = _scatter_no_bc
        self._gather_T = _gather_T

    @staticmethod
    def _get_bc_index_sources(problem):
        sources = []
        for fe in problem.fes:
            for i in range(len(fe.node_inds_list)):
                sources.append((fe.node_inds_list[i], fe.vec_inds_list[i]))
        return tuple(sources)

    def _refresh_bc_rows_if_needed(self, problem) -> None:
        sources = self._get_bc_index_sources(problem)
        sources_unchanged = len(sources) == len(self._bc_index_sources) and all(
            node_inds is old_node_inds and vec_inds is old_vec_inds
            for (node_inds, vec_inds), (old_node_inds, old_vec_inds) in zip(
                sources, self._bc_index_sources
            )
        )
        if sources_unchanged:
            return

        parts = []
        for ind, fe in enumerate(problem.fes):
            for i in range(len(fe.node_inds_list)):
                row_inds = (
                    onp.asarray(fe.node_inds_list[i], dtype=onp.int64) * fe.vec
                    + onp.asarray(fe.vec_inds_list[i], dtype=onp.int64)
                    + problem.offset[ind]
                )
                if row_inds.size > 0:
                    parts.append(row_inds.astype(onp.int32))

        if parts:
            bc_rows = onp.unique(onp.concatenate(parts))
            row_is_bc = onp.zeros(self.n, dtype=onp.bool_)
            row_is_bc[bc_rows] = True
            row_counts = onp.diff(self.indptr)
            entry_mask = ~onp.repeat(row_is_bc, row_counts)
            diag_idx = self._diag_csr_idx_np[bc_rows]
            self._bc_rows_np = bc_rows
            self.bc_entry_mask = jnp.asarray(entry_mask, dtype=jnp.bool_)
            self.bc_diag_csr_idx = jnp.asarray(diag_idx, dtype=jnp.int32)
            self._has_bc = True
        else:
            self._bc_rows_np = onp.empty((0,), dtype=onp.int32)
            self.bc_entry_mask = jnp.ones((self.nnz,), dtype=jnp.bool_)
            self.bc_diag_csr_idx = jnp.empty((0,), dtype=jnp.int32)
            self._has_bc = False

        # Keep references to avoid object-id reuse bugs.
        self._bc_index_sources = sources

    def assemble_csr_gpu(self, problem, V_gpu: jax.Array) -> jax.Array:
        """Assemble BC-eliminated CSR ``data`` array completely on device."""
        self._refresh_bc_rows_if_needed(problem)
        if self._has_bc:
            return self._scatter_and_apply_bc(V_gpu, self.bc_entry_mask, self.bc_diag_csr_idx)
        return self._scatter_no_bc(V_gpu)

    def assemble_transpose_data(self, csr_data: jax.Array) -> jax.Array:
        """Gather CSR ``data`` in canonical ``A^T`` ordering on device."""
        return self._gather_T(csr_data)

    def get_cupy_csr(self, csr_data_jax: jax.Array, transpose: bool = False):
        """Wrap JAX CSR ``data`` into a CuPy CSR matrix with zero-copy DLPack."""
        if not CUPY_AVAILABLE:
            raise RuntimeError("cupy is not installed.")
        if transpose:
            if self._indptr_T_cp is None:
                self._indptr_T_cp = cp.asarray(self.indptr_T)
                self._indices_T_cp = cp.asarray(self.indices_T)
            indptr_cp, indices_cp = self._indptr_T_cp, self._indices_T_cp
        else:
            if self._indptr_cp is None:
                self._indptr_cp = cp.asarray(self.indptr)
                self._indices_cp = cp.asarray(self.indices)
            indptr_cp, indices_cp = self._indptr_cp, self._indices_cp

        data_cp = jax_to_cupy(jnp.asarray(csr_data_jax, dtype=jnp.float64))
        return cp_sparse.csr_matrix((data_cp, indices_cp, indptr_cp), shape=(self.n, self.n), copy=False)


def get_gpu_csr_tangent_cache(problem) -> GpuCsrTangentCache:
    cache = getattr(problem, "_gpu_csr_tangent_cache", None)
    if cache is None:
        cache = GpuCsrTangentCache(problem)
        problem._gpu_csr_tangent_cache = cache
    return cache


def compute_newton_vars_gpu(
    problem,
    sol_list,
    max_chunk_bytes: int = 256 * 1024 * 1024,
) -> tuple[list[jax.Array], jax.Array]:
    """Evaluate element/face residuals and Jacobians staying 100% on GPU.

    Unlike ``problem.compute_newton_vars`` (which hardcodes ``num_cuts=20`` and
    calls ``onp.vstack`` on CPU every Newton step), this picks an adaptive chunk
    count based on Jacobian memory and keeps ``V_gpu`` on device.
    """
    from jax_fem.problem import Problem

    if (
        type(problem).compute_newton_vars is not Problem.compute_newton_vars
        or type(problem).newton_update is not Problem.newton_update
    ):
        raise NotImplementedError(
            "GPU-resident assembly does not support custom Problem.compute_newton_vars "
            "or Problem.newton_update overrides."
        )

    logger.debug("Computing cell Jacobian and cell residual (GPU-resident)...")
    cells_sol_list = [sol[cells] for cells, sol in zip(problem.cells_list, sol_list)]
    cells_sol_flat = jax.vmap(lambda *x: jax.flatten_util.ravel_pytree(x)[0])(*cells_sol_list)

    dof_per_cell = int(cells_sol_flat.shape[1])
    est_bytes = int(problem.num_cells) * dof_per_cell * dof_per_cell * 8
    num_cuts = max(1, min(int(problem.num_cells), int(math.ceil(est_bytes / max_chunk_bytes))))

    input_collection = [
        cells_sol_flat,
        problem.physical_quad_points,
        problem.shape_grads,
        problem.JxW,
        problem.v_grads_JxW,
        *problem.internal_vars,
    ]

    if num_cuts == 1:
        weak_form_flat, cells_jac_flat = problem.kernel_jac(*input_collection)
    else:
        batch_size = problem.num_cells // num_cuts
        values = []
        jacs = []
        for i in range(num_cuts):
            if i < num_cuts - 1:
                sl = slice(i * batch_size, (i + 1) * batch_size)
            else:
                sl = slice(i * batch_size, None)
            input_col = jax.tree_util.tree_map(lambda x, s=sl: x[s], input_collection)
            val, jac = problem.kernel_jac(*input_col)
            values.append(val)
            jacs.append(jac)
        weak_form_flat = jnp.concatenate(values, axis=0)
        cells_jac_flat = jnp.concatenate(jacs, axis=0)

    v_parts = [cells_jac_flat.reshape(-1)]

    weak_form_face_flat = []
    if len(problem.boundary_inds_list) > 0:
        for i, boundary_inds in enumerate(problem.boundary_inds_list):
            vmap_fn = problem.kernel_jac_face[i]
            selected_cell_sols_flat = cells_sol_flat[boundary_inds[:, 0]]
            input_col_f = [
                selected_cell_sols_flat,
                problem.physical_surface_quad_points[i],
                problem.selected_face_shape_vals[i],
                problem.selected_face_shape_grads[i],
                problem.nanson_scale[i],
                *problem.internal_vars_surfaces[i],
            ]
            val_f, jac_f = vmap_fn(*input_col_f)
            weak_form_face_flat.append(val_f)
            v_parts.append(jac_f.reshape(-1))

    V_gpu = v_parts[0] if len(v_parts) == 1 else jnp.concatenate(v_parts, axis=0)
    res_list = problem.compute_residual_vars_helper(weak_form_flat, weak_form_face_flat)
    return res_list, V_gpu


def _build_cudss_options(matrix_type: str):
    if matrix_type not in _CUDSS_MATRIX_TYPES:
        raise ValueError(
            f"Unknown cuDSS matrix_type={matrix_type!r}; choose 'general', 'symmetric', or 'spd'."
        )
    if DirectSolverMatrixType is None:
        return None
    opts_kwargs: dict[str, Any] = {
        "sparse_system_type": getattr(DirectSolverMatrixType, matrix_type.upper()),
    }
    if matrix_type in ("symmetric", "spd") and DirectSolverMatrixViewType is not None:
        view = getattr(DirectSolverMatrixViewType, "FULL", None)
        if view is not None:
            opts_kwargs["sparse_system_view"] = view
    return DirectSolverOptions(**opts_kwargs)


class CuDssLinearSolver:
    """Cached stateful NVIDIA cuDSS direct sparse solver via ``nvmath-python``."""

    def __init__(self, options: dict[str, Any] | None = None):
        if not CUDSS_AVAILABLE:
            raise RuntimeError(f"cuDSS solver unavailable. {_CUDSS_INSTALL_HINT}")
        opts = options or {}
        self.matrix_type = opts.get("matrix_type", "general")
        if self.matrix_type not in _CUDSS_MATRIX_TYPES:
            raise ValueError(
                f"Unknown cuDSS matrix_type={self.matrix_type!r}; choose 'general', 'symmetric', or 'spd'."
            )
        self.check_residual = bool(opts.get("check_residual", True))
        self.residual_tol = float(opts.get("residual_tol", 0.1))

        self._solver = None
        self._finalizer = None
        self._rhs_2d = False
        self._data_cp = None
        self._indptr_cp = None
        self._indices_cp = None
        self._A_cp = None
        self._b_cp = None
        self._plan_info: dict[str, Any] = {}
        self.plan_time_s = 0.0
        self.num_plans = 0
        self.num_factorizes = 0
        self.num_solves = 0

    def _config_key(self) -> str:
        return self.matrix_type

    def _init_and_plan(self, A_cp, b_cp) -> None:
        self.close()
        ds_opts = _build_cudss_options(self.matrix_type)
        t0 = time.perf_counter()

        # Allocate persistent GPU buffers so subsequent Newton/load steps update
        # values in-place and skip re-running plan() (required by nvmath >= 1.0).
        self._data_cp = cp.array(A_cp.data, dtype=cp.float64, copy=True)
        self._indptr_cp = cp.array(A_cp.indptr, dtype=cp.int32, copy=True)
        self._indices_cp = cp.array(A_cp.indices, dtype=cp.int32, copy=True)
        self._A_cp = cp_sparse.csr_matrix(
            (self._data_cp, self._indices_cp, self._indptr_cp),
            shape=A_cp.shape,
            copy=False,
        )
        self._b_cp = cp.array(b_cp.reshape(-1), dtype=cp.float64, copy=True)

        # Some nvmath versions require 2D (n, 1) RHS while others accept 1D (n,).
        for try_2d in (False, True):
            b_try = self._b_cp.reshape(-1, 1) if try_2d else self._b_cp
            try:
                if ds_opts is not None:
                    s = DirectSolver(self._A_cp, b_try, options=ds_opts)
                else:
                    s = DirectSolver(self._A_cp, b_try)
                s.plan()
                self._solver = s
                self._rhs_2d = try_2d
                self._finalizer = weakref.finalize(self, _safe_free_solver, s)
                self._plan_info = {"key": self._config_key(), "shape": A_cp.shape, "nnz": int(A_cp.nnz)}
                break
            except Exception:
                if try_2d:
                    raise
                # Retry once with 2D (n, 1) RHS.
                continue

        dt = time.perf_counter() - t0
        self.plan_time_s += dt
        self.num_plans += 1
        logger.debug(
            "cuDSS plan complete | shape %s | nnz %d | rhs_2d=%s | %.3f s",
            A_cp.shape, int(A_cp.nnz), self._rhs_2d, dt,
        )

    def solve(self, A_cp, b_jax: jax.Array) -> jax.Array:
        b_cp = jax_to_cupy(jnp.asarray(b_jax, dtype=jnp.float64))
        b_orig = b_cp.reshape(-1)

        need_plan = (
            self._solver is None
            or self._plan_info.get("key") != self._config_key()
            or self._plan_info.get("shape") != A_cp.shape
            or self._plan_info.get("nnz") != int(A_cp.nnz)
        )
        if need_plan:
            self._init_and_plan(A_cp, b_orig)
        else:
            # In-place GPU->GPU copies preserve buffer pointers so plan() is reused.
            cp.copyto(self._data_cp, A_cp.data)
            cp.copyto(self._b_cp, b_orig)

        self._solver.factorize()
        self.num_factorizes += 1
        x_cp = self._solver.solve()
        self.num_solves += 1

        x_cp = cp.ascontiguousarray(x_cp).reshape(-1)
        if self.check_residual:
            res = cp.linalg.norm(self._A_cp @ x_cp - self._b_cp)
            err = float(res.get())
            logger.debug("cuDSS solve complete | residual %.3e", err)
            if not math.isfinite(err) or err >= self.residual_tol:
                raise AssertionError(f"cuDSS linear solver failed to converge, err = {err}")

        return cupy_to_jax(x_cp)

    def close(self) -> None:
        if self._finalizer is not None:
            self._finalizer()
            self._finalizer = None
        elif self._solver is not None:
            _safe_free_solver(self._solver)
        self._solver = None
        self._data_cp = None
        self._indptr_cp = None
        self._indices_cp = None
        self._A_cp = None
        self._b_cp = None


def cupy_iterative_solve(A_cp, b_jax: jax.Array, x0_jax: jax.Array | None, options: dict[str, Any]):
    """GPU-resident iterative Krylov solve on a CuPy CSR matrix."""
    if not CUPY_AVAILABLE:
        raise RuntimeError(f"cupy is not installed. {_CUPY_INSTALL_HINT}")
    method = options.get("method", "gmres")
    tol = float(options.get("tol", 1e-10))
    maxiter = int(options.get("maxiter", 5000))
    precond = bool(options.get("precond", True))
    check_residual = bool(options.get("check_residual", True))
    residual_tol = float(options.get("residual_tol", 0.1))

    b_cp = jax_to_cupy(jnp.asarray(b_jax, dtype=jnp.float64)).reshape(-1)
    x0_cp = None if x0_jax is None else jax_to_cupy(jnp.asarray(x0_jax, dtype=jnp.float64)).reshape(-1)

    M = None
    if precond:
        diag = A_cp.diagonal()
        inv_diag = cp.where(cp.abs(diag) > 1e-30, 1.0 / diag, 1.0)
        M = cp_splinalg.LinearOperator(A_cp.shape, matvec=lambda v: v * inv_diag, dtype=cp.float64)

    if method == "cg":
        try:
            x_cp, info = cp_splinalg.cg(A_cp, b_cp, x0=x0_cp, rtol=tol, atol=tol, maxiter=maxiter, M=M)
        except TypeError:
            x_cp, info = cp_splinalg.cg(A_cp, b_cp, x0=x0_cp, tol=tol, atol=tol, maxiter=maxiter, M=M)
    elif method == "gmres":
        restart = int(options.get("restart", 50))
        try:
            x_cp, info = cp_splinalg.gmres(
                A_cp, b_cp, x0=x0_cp, rtol=tol, atol=tol, restart=restart, maxiter=maxiter, M=M
            )
        except TypeError:
            x_cp, info = cp_splinalg.gmres(
                A_cp, b_cp, x0=x0_cp, tol=tol, atol=tol, restart=restart, maxiter=maxiter, M=M
            )
    else:
        raise ValueError(f"Unknown cupy_solver method={method!r}; choose 'gmres' or 'cg'.")

    x_cp = cp.ascontiguousarray(x_cp).reshape(-1)
    if check_residual:
        err = float(cp.linalg.norm(A_cp @ x_cp - b_cp).get())
        logger.debug("CuPy %s solve complete | info %s | residual %.3e", method, info, err)
        if not math.isfinite(err) or err >= residual_tol:
            raise AssertionError(f"CuPy {method} solver failed to converge, info={info}, err={err}")

    return cupy_to_jax(x_cp)


def _extract_gpu_backend(linear_options: dict[str, Any] | None) -> tuple[str, dict[str, Any]]:
    opts = linear_options or {}
    gpu_keys = {"cudss_solver", "cupy_solver"}
    found = gpu_keys & opts.keys()
    if len(found) != 1:
        raise ValueError(f"Expected exactly one GPU linear solver, got {sorted(opts.keys())}.")
    backend, = found
    if extra := opts.keys() - found:
        raise ValueError(f"Put {backend} options inside its configuration, got {sorted(extra)}.")
    bopts = opts[backend]
    if not isinstance(bopts, dict):
        raise ValueError(f"{backend} options must be a dict.")
    allowed = _CUDSS_OPTION_KEYS if backend == "cudss_solver" else _CUPY_OPTION_KEYS
    if unknown := bopts.keys() - allowed:
        raise ValueError(f"Unknown {backend} options: {sorted(unknown)}.")
    if backend == "cudss_solver":
        matrix_type = bopts.get("matrix_type", "general")
        if matrix_type not in _CUDSS_MATRIX_TYPES:
            raise ValueError(
                f"Unknown cuDSS matrix_type={matrix_type!r}; choose 'general', 'symmetric', or 'spd'."
            )
    else:
        method = bopts.get("method", "gmres")
        if method not in _CUPY_METHODS:
            raise ValueError(f"Unknown cupy_solver method={method!r}; choose 'gmres' or 'cg'.")
    return backend, bopts


def _gpu_linear_solve(
    cache: GpuCsrTangentCache,
    csr_data: jax.Array,
    b_jax: jax.Array,
    x0_jax: jax.Array | None,
    linear_options: dict[str, Any],
    *,
    transpose: bool = False,
) -> jax.Array:
    backend, bopts = _extract_gpu_backend(linear_options)
    if backend == "cudss_solver" and not CUDSS_AVAILABLE:
        raise RuntimeError(f"cuDSS solver unavailable. {_CUDSS_INSTALL_HINT}")
    if backend == "cupy_solver" and not CUPY_AVAILABLE:
        raise RuntimeError(f"cupy is not installed. {_CUPY_INSTALL_HINT}")
    _require_gpu_backend(backend)
    A_cp = cache.get_cupy_csr(csr_data, transpose=transpose)
    if backend == "cudss_solver":
        attr = "_cudss_T" if transpose else "_cudss_fwd"
        solver_obj = getattr(cache, attr)
        if solver_obj is None:
            solver_obj = CuDssLinearSolver(bopts)
            setattr(cache, attr, solver_obj)
        else:
            # Reset options from bopts so omitted keys do not inherit stale values.
            solver_obj.matrix_type = bopts.get("matrix_type", "general")
            solver_obj.check_residual = bool(bopts.get("check_residual", True))
            solver_obj.residual_tol = float(bopts.get("residual_tol", 0.1))
        return solver_obj.solve(A_cp, b_jax)
    return cupy_iterative_solve(A_cp, b_jax, x0_jax, bopts)


def gpu_newton_solve(problem, cfg: dict[str, Any]):
    """GPU-resident Newton solver matching ``jax_fem.solver.solver`` semantics."""
    from jax_fem.solver import (
        _log_newton_iter_start,
        _log_newton_iter_summary,
        _log_timing_table,
        _timing_record,
        apply_bc_vec,
        assign_bc,
        copy_bc,
        line_search,
    )

    linear_options = cfg.get("linear", {})
    backend, _ = _extract_gpu_backend(linear_options)
    if backend == "cudss_solver" and not CUDSS_AVAILABLE:
        raise RuntimeError(f"cuDSS solver unavailable. {_CUDSS_INSTALL_HINT}")
    if backend == "cupy_solver" and not CUPY_AVAILABLE:
        raise RuntimeError(f"cupy is not installed. {_CUPY_INSTALL_HINT}")
    _require_gpu_backend(backend)
    cache = get_gpu_csr_tangent_cache(problem)
    logger.info("Starting GPU Newton solve (%s)", backend)
    timing = {"local_assembly": 0.0, "global_matrix": 0.0, "linear": 0.0}
    wall_start = time.perf_counter()

    if "initial_guess" in cfg:
        initial_guess = jax.lax.stop_gradient(cfg["initial_guess"])
        dofs = jax.flatten_util.ravel_pytree(initial_guess)[0]
    else:
        dofs = jnp.zeros(problem.num_total_dofs_all_vars)

    rel_tol = cfg.get("rel_tol", 1e-8)
    tol = cfg.get("tol", 1e-6)
    max_iters = cfg.get("max_iters", 100)
    if not isinstance(max_iters, (int, onp.integer)) or max_iters < 0:
        raise ValueError("max_iters must be a non-negative integer")

    def newton_update_helper(dofs_vec):
        sol_list = problem.unflatten_fn_sol_list(dofs_vec)
        t0 = time.perf_counter()
        res_list, V_gpu = compute_newton_vars_gpu(problem, sol_list)
        jax.block_until_ready(V_gpu)
        local_s = time.perf_counter() - t0
        _timing_record(timing, "local_assembly", local_s)

        res_vec = jax.flatten_util.ravel_pytree(res_list)[0]
        res_vec = apply_bc_vec(res_vec, dofs_vec, problem)

        t0 = time.perf_counter()
        csr_data = cache.assemble_csr_gpu(problem, V_gpu)
        jax.block_until_ready(csr_data)
        global_s = time.perf_counter() - t0
        _timing_record(timing, "global_matrix", global_s)
        return res_vec, csr_data, local_s, global_s

    _log_newton_iter_start(0)
    res_vec, csr_data, local_s, global_s = newton_update_helper(dofs)
    res_val = float(jnp.linalg.norm(res_vec))
    res_val_initial = res_val
    rel_res_val = res_val / res_val_initial if res_val_initial != 0.0 else 0.0
    _log_newton_iter_summary(0, local_s, global_s, res_val, rel_res_val)

    n_iters = 0
    while (rel_res_val > rel_tol) and (res_val > tol):
        if n_iters >= max_iters:
            raise RuntimeError(
                f"Newton solver did not converge in {max_iters} iterations: "
                f"residual = {res_val}, relative residual = {rel_res_val}"
            )
        n_iters += 1
        _log_newton_iter_start(n_iters)

        b = -res_vec
        x0_1 = assign_bc(jnp.zeros(problem.num_total_dofs_all_vars), problem)
        x0_2 = copy_bc(dofs, problem)
        x0 = x0_1 - x0_2

        t0 = time.perf_counter()
        inc = _gpu_linear_solve(cache, csr_data, b, x0, linear_options, transpose=False)
        jax.block_until_ready(inc)
        linear_s = time.perf_counter() - t0
        _timing_record(timing, "linear", linear_s)

        if cfg.get("line_search_flag", False):
            dofs = line_search(problem, dofs, inc)
        else:
            dofs = dofs + inc

        res_vec, csr_data, local_s, global_s = newton_update_helper(dofs)
        res_val = float(jnp.linalg.norm(res_vec))
        rel_res_val = res_val / res_val_initial if res_val_initial != 0.0 else 0.0
        _log_newton_iter_summary(n_iters, local_s, global_s, res_val, rel_res_val, linear_s)

    assert math.isfinite(res_val), "res_val contains NaN, stop the program!"
    assert bool(jnp.all(jnp.isfinite(dofs))), "dofs contains NaN, stop the program!"

    sol_list = problem.unflatten_fn_sol_list(dofs)
    _log_timing_table(n_iters, timing, time.perf_counter() - wall_start)
    logger.info("Solution DOF range | min %.3e | max %.3e", float(jnp.min(dofs)), float(jnp.max(dofs)))
    return sol_list


def gpu_implicit_vjp(problem, sol_list, params, v_list, adjoint_solver_options):
    """GPU-resident implicit differentiation adjoint solve using CSR transpose gather."""
    from jax_fem.solver import apply_bc, get_flatten_fn

    backend, _ = _extract_gpu_backend(adjoint_solver_options)
    if backend == "cudss_solver" and not CUDSS_AVAILABLE:
        raise RuntimeError(f"cuDSS solver unavailable. {_CUDSS_INSTALL_HINT}")
    if backend == "cupy_solver" and not CUPY_AVAILABLE:
        raise RuntimeError(f"cupy is not installed. {_CUPY_INSTALL_HINT}")
    _require_gpu_backend(backend)
    cache = get_gpu_csr_tangent_cache(problem)

    def constraint_fn(dofs, p):
        problem.set_params(p)
        res_fn = problem.compute_residual
        res_fn = get_flatten_fn(res_fn, problem)
        res_fn = apply_bc(res_fn, problem)
        return res_fn(dofs)

    def constraint_fn_sol_to_sol(s_list, p):
        dofs = jax.flatten_util.ravel_pytree(s_list)[0]
        con_vec = constraint_fn(dofs, p)
        return problem.unflatten_fn_sol_list(con_vec)

    def partial_params_c_fn(p):
        return constraint_fn_sol_to_sol(sol_list, p)

    problem.set_params(params)
    _, V_gpu = compute_newton_vars_gpu(problem, sol_list)
    csr_data = cache.assemble_csr_gpu(problem, V_gpu)
    csr_data_T = cache.assemble_transpose_data(csr_data)

    v_vec = jax.flatten_util.ravel_pytree(v_list)[0]
    adjoint_vec = _gpu_linear_solve(
        cache, csr_data_T, v_vec, None, adjoint_solver_options, transpose=True
    )

    _, f_vjp = jax.vjp(partial_params_c_fn, params)
    vjp_result, = f_vjp(problem.unflatten_fn_sol_list(adjoint_vec))
    return jax.tree_util.tree_map(lambda x: -x, vjp_result)
