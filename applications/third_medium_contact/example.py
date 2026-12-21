"""Plane-strain self-contact with incremental rotation regularization."""

from pathlib import Path

import basix
import jax
import jax.numpy as np
import numpy as onp

from jax_fem.basis import get_elements
from jax_fem.generate_mesh import Mesh, rectangle_mesh
from jax_fem.problem import Problem
from jax_fem.solver import solver
from jax_fem.utils import save_sol


vtk_dir = Path(__file__).parent / 'output' / 'vtk'


@jax.custom_jvp
def polar_rotation(F):
    """Return the rotation in the right polar decomposition for det(F) > 0."""
    left, _, right_t = np.linalg.svd(F, full_matrices=False)
    return left @ right_t


@polar_rotation.defjvp
def polar_rotation_jvp(primals, tangents):
    (F,), (dF,) = primals, tangents
    R = polar_rotation(F)
    U = R.T @ F
    H = R.T @ dF
    # Axial form of U Ω + Ω U = H - H.T, valid also at repeated stretches.
    skew = H - H.T
    rhs = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
    omega = np.linalg.solve(np.trace(U) * np.eye(3) - U, rhs)
    return R, R @ np.cross(omega, np.eye(3)).T


def first_piola(F, solid, bulk, shear, kappa_v, medium_modulus):
    J = np.linalg.det(F)
    J = np.where(J > 0., J, np.nan)
    cof = np.array([[F[1, 1], -F[1, 0]], [-F[0, 1], F[0, 0]]])
    F_inv_t = cof / J
    # The out-of-plane stretch is one in plane strain.
    I1 = np.sum(F**2) + 1.
    solid_stress = bulk * np.log(J) * F_inv_t + shear * J**(-2. / 3.) * (F - I1 * F_inv_t / 3.)

    F_3d = np.eye(3).at[:2, :2].set(F)
    R = polar_rotation(F_3d)[:2, :2]
    medium_stress = 0.5 * kappa_v * (1. - J**-2) * cof + medium_modulus * (F - R)
    return np.where(solid, solid_stress, medium_stress)


def rotation_stiffness(fe, kappa_r):
    family, cell, _, _, degree, order = get_elements(fe.ele_type)
    element = basix.create_element(family, cell, degree)
    ref_grads = element.tabulate(1, onp.array([[0.5, 0.5]]))[1:, 0, :, 0].T[order]
    jac = fe.points[fe.cells].transpose(0, 2, 1) @ ref_grads
    center_grads = ref_grads @ np.linalg.inv(jac)

    # Each node contributes (-N_,y, N_,x)/2 to the scalar rotation.
    gx, gy = (fe.shape_grads - center_grads[:, None]).transpose(3, 0, 1, 2)
    A = 0.5 * np.stack((-gy, gx), axis=-1).reshape(fe.num_cells, fe.num_quads, -1)
    return kappa_r * np.einsum('cqi,cqj,cq->cij', A, A, fe.JxW)


class Contact(Problem):
    def custom_init(self, solid, bulk, shear, kappa_v, gamma_e, kappa_r):
        self.fe = self.fes[0]
        self.solid = solid
        medium_modulus = gamma_e * 9. * bulk * shear / (3. * bulk + shear)
        self.material = (bulk, shear, kappa_v, medium_modulus)
        self.K_reg = rotation_stiffness(self.fe, kappa_r) * (~solid)[:, None, None]
        self.set_params(np.zeros((self.fe.num_total_nodes, 2)))

    def set_params(self, previous_sol):
        previous_dofs = previous_sol[self.fe.cells].reshape(self.num_cells, -1)
        self.internal_vars = (self.solid, self.K_reg, previous_dofs)

    def get_universal_kernel(self):
        def kernel(dofs, _points, shape_grads, _JxW, v_grads_JxW, solid, K_reg, previous_dofs):
            F = np.eye(2) + dofs.reshape(self.fe.num_nodes, 2).T @ shape_grads
            stress = jax.vmap(lambda F_q: first_piola(F_q, solid, *self.material))(F)
            residual = np.einsum('qij,qnj->ni', stress, v_grads_JxW[..., 0, :])
            return residual.ravel() + K_reg @ (dofs - previous_dofs)

        return kernel


def problem():
    length, height, arm, h = 1., 0.5, 0.1, 0.05
    grid = rectangle_mesh(round(length / h) + 1, round(height / h), length + h, height)
    mesh = Mesh(grid.points, grid.cells_dict['quad'])
    x, y = np.mean(mesh.points[mesh.cells], axis=1).T
    solid = (x < length) & ((x < arm) | (y < arm) | (y > height - arm))

    def left(point):
        return np.isclose(point[0], 0.)

    def tip(point):
        return np.isclose(point[0], length) & np.isclose(point[1], height)

    def zero(point):
        return 0.

    bc = [[left, left, tip], [0, 1, 1], [zero] * 3]
    bulk, shear = 40., 20.
    kappa_v, gamma_e, kappa_r = 1e-5, 1e-5, 50.
    contact = Contact(mesh, vec=2, dim=2, ele_type='QUAD4', dirichlet_bc_info=bc,
                      quadrature_rule='Gauss-Lobatto-Legendre', quadrature_order=2,
                      additional_info=(solid, bulk, shear, kappa_v, gamma_e, kappa_r))
    fe = contact.fe
    sol = np.zeros((fe.num_total_nodes, 2))

    def save_step(step, sol):
        displacement = np.pad(sol, ((0, 0), (0, 1)))
        F = np.eye(2) + fe.sol_to_grad(sol)
        min_J = np.min(np.linalg.det(F), axis=1)
        save_sol(fe, displacement, str(vtk_dir / f'u_{step:04d}.vtu'),
                 cell_infos=[('solid', solid.astype(int)), ('min_J', min_J)])

    save_step(0, sol)
    steps, max_displacement = 200, 0.8
    loads = np.linspace(0., -max_displacement, steps + 1)[1:]
    for step, load in enumerate(loads, 1):
        print(f'\nStep {step}/{steps}: u_y = {load:.5f}', flush=True)
        contact.set_params(sol)
        bc[2][-1] = lambda point, load=load: load
        fe.update_Dirichlet_boundary_conditions(bc)
        sol, = solver(contact, {'initial_guess': [sol], 'spsolve_solver': {}, 'tol': 1e-9})
        save_step(step, sol)
    return sol


if __name__ == '__main__':
    problem()
