# JAX-FEM applications

This directory contains examples that apply JAX-FEM to solid mechanics,
fluid flow, heat transfer, and coupled problems. It also includes examples
of boundary conditions, nonlinear solution methods, and differentiation
for inverse problems.

For example, see [explicit dynamics](explicit_dynamics/) for lumped-mass
time integration, [Stokes flow](stokes/) for a mixed formulation,
[third-medium contact](third_medium_contact/) for self-contact, and
[differentiable meshes](differentiable_mesh/) for sensitivities with respect
to nodal coordinates.

Check each example's README or entry script for run commands, input files,
and additional dependencies. The [tutorials](https://deepmodeling.github.io/jax-fem/learn/overview.html)
introduce the basic workflow. [Advanced topics](https://deepmodeling.github.io/jax-fem/advanced/adv_main.html)
provides a guide to selected applications. The [outdated](outdated/) directory
contains historical examples that may require older APIs.
