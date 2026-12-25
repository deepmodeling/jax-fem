import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as onp
import scipy.sparse

from jax_fem import gpu_solver
from jax_fem.generate_mesh import Mesh
from jax_fem.problem import Problem
from jax_fem.solver import apply_bc_vec, get_A, linear_solver, solver


class _LinearElasticity(Problem):
    def get_tensor_map(self):
        def stress(u_grad):
            E, nu = 10.0, 0.3
            mu = E / (2.0 * (1.0 + nu))
            lmbda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
            eps = 0.5 * (u_grad + u_grad.T)
            return lmbda * jnp.trace(eps) * jnp.eye(self.dim) + 2.0 * mu * eps

        return stress

    def get_surface_maps(self):
        def traction(u, x):
            return jnp.array([0.5, 0.0, 0.0])

        return [traction]


class _CustomNewtonVarsProblem(_LinearElasticity):
    def compute_newton_vars(self, sol_list, internal_vars, internal_vars_surfaces):
        return super().compute_newton_vars(sol_list, internal_vars, internal_vars_surfaces)


def _petsc_to_dense(A):
    indptr, indices, data = A.getValuesCSR()
    return scipy.sparse.csr_matrix((data, indices, indptr), shape=A.getSize()).toarray()


class TestGpuSolver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        nx = ny = nz = 3
        xs = onp.linspace(0.0, 1.0, nx + 1)
        ys = onp.linspace(0.0, 1.0, ny + 1)
        zs = onp.linspace(0.0, 1.0, nz + 1)
        gx, gy, gz = onp.meshgrid(xs, ys, zs, indexing="ij")
        points = onp.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

        def nid(i, j, k):
            return (i * (ny + 1) + j) * (nz + 1) + k

        cells = onp.array(
            [
                [
                    nid(i, j, k),
                    nid(i + 1, j, k),
                    nid(i + 1, j + 1, k),
                    nid(i, j + 1, k),
                    nid(i, j, k + 1),
                    nid(i + 1, j, k + 1),
                    nid(i + 1, j + 1, k + 1),
                    nid(i, j + 1, k + 1),
                ]
                for i in range(nx)
                for j in range(ny)
                for k in range(nz)
            ],
            dtype=onp.int64,
        )
        cls.mesh = Mesh(points, cells)

    def _build(self, cls_type=_LinearElasticity, dirichlet_x=0.0):
        fixed = lambda p: jnp.isclose(p[0], dirichlet_x, atol=1e-5)
        right = lambda p: jnp.isclose(p[0], 1.0, atol=1e-5)
        zero = lambda p: 0.0
        return cls_type(
            self.mesh,
            vec=3,
            dim=3,
            ele_type="HEX8",
            dirichlet_bc_info=[[fixed, fixed, fixed], [0, 1, 2], [zero, zero, zero]],
            location_fns=[right],
        )

    def test_csr_assembly_and_transpose_match_petsc(self):
        problem = self._build()
        sol_list = [jnp.zeros((problem.fes[0].num_total_nodes, 3))]
        dofs = jax.flatten_util.ravel_pytree(sol_list)[0]

        res_ref_list = problem.newton_update(sol_list)
        res_ref = apply_bc_vec(jax.flatten_util.ravel_pytree(res_ref_list)[0], dofs, problem)
        A_ref = _petsc_to_dense(get_A(problem))

        res_gpu_list, V_gpu = gpu_solver.compute_newton_vars_gpu(problem, sol_list)
        res_gpu = apply_bc_vec(jax.flatten_util.ravel_pytree(res_gpu_list)[0], dofs, problem)
        cache = gpu_solver.GpuCsrTangentCache(problem)
        csr_data = cache.assemble_csr_gpu(problem, V_gpu)
        A_gpu = scipy.sparse.csr_matrix(
            (onp.asarray(csr_data), cache.indices, cache.indptr),
            shape=(cache.n, cache.n),
        ).toarray()
        csr_data_T = cache.assemble_transpose_data(csr_data)
        A_gpu_T = scipy.sparse.csr_matrix(
            (onp.asarray(csr_data_T), cache.indices_T, cache.indptr_T),
            shape=(cache.n, cache.n),
        ).toarray()

        self.assertLess(float(onp.max(onp.abs(onp.asarray(res_gpu - res_ref)))), 1e-13)
        self.assertLess(float(onp.max(onp.abs(A_gpu - A_ref))), 1e-13)
        self.assertLess(float(onp.max(onp.abs(A_gpu_T - A_ref.T))), 1e-13)

    def test_dynamic_bc_refresh(self):
        problem = self._build(dirichlet_x=0.0)
        sol_list = [jnp.zeros((problem.fes[0].num_total_nodes, 3))]
        cache = gpu_solver.GpuCsrTangentCache(problem)
        _, V_gpu = gpu_solver.compute_newton_vars_gpu(problem, sol_list)
        _ = cache.assemble_csr_gpu(problem, V_gpu)

        # Swap Dirichlet BC nodes on the same problem and cache.
        fe = problem.fes[0]
        new_nodes = onp.where(onp.isclose(onp.asarray(self.mesh.points[:, 0]), 1.0, atol=1e-5))[0]
        fe.node_inds_list = [new_nodes, new_nodes, new_nodes]
        fe.vec_inds_list = [onp.zeros_like(new_nodes), onp.ones_like(new_nodes), onp.full_like(new_nodes, 2)]
        fe.vals_list = [onp.zeros(new_nodes.size), onp.zeros(new_nodes.size), onp.zeros(new_nodes.size)]

        problem.newton_update(sol_list)
        A_ref = _petsc_to_dense(get_A(problem))
        csr_data = cache.assemble_csr_gpu(problem, V_gpu)
        A_gpu = scipy.sparse.csr_matrix(
            (onp.asarray(csr_data), cache.indices, cache.indptr),
            shape=(cache.n, cache.n),
        ).toarray()
        self.assertLess(float(onp.max(onp.abs(A_gpu - A_ref))), 1e-13)

    def test_option_validation_and_guards(self):
        problem = self._build()

        with self.assertRaises(NotImplementedError):
            solver(problem, {"arc_length": {"control": "displacement", "linear": {"cudss_solver": {}}}})
        with self.assertRaises(NotImplementedError):
            solver(problem, {"dynamic_relax": {"linear": {"cupy_solver": {}}}})
        with self.assertRaises(NotImplementedError):
            linear_solver(None, None, None, {"cudss_solver": {}})

        with self.assertRaises(ValueError):
            solver(problem, {"cudss_solver": {}, "petsc_solver": {}})
        with self.assertRaises(ValueError):
            solver(problem, {"cudss_solver": {"bogus": True}})
        with self.assertRaises(ValueError):
            solver(problem, {"cudss_solver": {"matrix_type": "diagonal"}})
        with self.assertRaises(ValueError):
            solver(problem, {"cupy_solver": {"method": "bicg"}})

        custom_problem = self._build(cls_type=_CustomNewtonVarsProblem)
        with self.assertRaises(NotImplementedError):
            gpu_solver.compute_newton_vars_gpu(
                custom_problem, [jnp.zeros((custom_problem.fes[0].num_total_nodes, 3))]
            )

        pmat_problem = self._build()
        pmat_problem.P_mat = scipy.sparse.eye(pmat_problem.num_total_dofs_all_vars)
        with self.assertRaises(NotImplementedError):
            gpu_solver.GpuCsrTangentCache(pmat_problem)

    def test_missing_gpu_dependencies_error(self):
        problem = self._build()
        with mock.patch.object(gpu_solver, "CUPY_AVAILABLE", False), mock.patch.object(
            gpu_solver, "CUDSS_AVAILABLE", False
        ):
            with self.assertRaisesRegex(RuntimeError, "nvmath-python"):
                solver(problem, {"cudss_solver": {}})
            with self.assertRaisesRegex(RuntimeError, "cupy"):
                solver(problem, {"cupy_solver": {}})

        with mock.patch.object(gpu_solver, "CUPY_AVAILABLE", True), mock.patch.object(
            gpu_solver, "CUDSS_AVAILABLE", True
        ), mock.patch.object(jax, "default_backend", return_value="cpu"):
            with self.assertRaisesRegex(RuntimeError, "GPU backend"):
                solver(problem, {"cudss_solver": {}})


if __name__ == "__main__":
    unittest.main()
