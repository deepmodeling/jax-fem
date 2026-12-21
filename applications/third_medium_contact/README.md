# Third-medium self-contact of a 2D C-shaped beam

## Overview

This example simulates self-contact in a C-shaped beam under plane strain.
As the upper arm bends toward the lower arm, the third medium between them
compresses and transmits contact forces.

The left edge is clamped and the upper tip is displaced downward by 0.8 m
over 200 steps. The mesh uses 21 × 10 QUAD4 elements with Gauss–Lobatto–Legendre
quadrature. The third medium fills the opening and extends one element column
beyond the tips.

## Formulation

The solid is compressible neo-Hookean with bulk modulus $K=40$ Pa and shear
modulus $\mu=20$ Pa. The third medium combines a volumetric barrier with a Biot
strain energy.

```math
W_m(F) = \frac{\kappa_V}{2}(J+J^{-1}-2)
        + \frac{E_m}{2}\lVert U-I\rVert_F^2,
\qquad
U=(F^T F)^{1/2},\quad E_m=\gamma_E\frac{9K\mu}{3K+\mu}.
```

In each third-medium element, the regularizer penalizes the difference
between the incremental rotation at a quadrature point and at the element
center. The incremental rotation is the out-of-plane component of
$\tfrac12\operatorname{curl}_X(u-u_k)$, with $u_k$ fixed at the previous
converged displacement throughout the Newton solve. The element tangent is
constant and is assembled into the residual as
$K_{\mathrm{reg}}^e(d^e-d_k^e)$.

The example uses $\kappa_V=10^{-5}$ Pa, $\gamma_E=10^{-5}$, and
$\kappa_R=50$ Pa.

## Execution

Run from the repository root in the JAX-FEM environment.

```bash
python -m applications.third_medium_contact.example
```

The first load step includes JAX compilation. The initial state and each
converged step are written to `applications/third_medium_contact/output/vtk/`
as `u_0000.vtu`, `u_0001.vtu`, and so on.

## Results

In ParaView, apply **Warp By Vector** to `sol` to display the deformed mesh.
The cell field `solid` identifies the solid (1) and the third medium (0).
`min_J` is the minimum of $J=\det F$ over each element's quadrature points.

<table>
  <tr>
    <th>Step 0</th>
    <th>Step 100</th>
    <th>Step 200</th>
  </tr>
  <tr>
    <td align="center" valign="top"><img src="assets/0.png" alt="Initial C-shaped beam" width="280" /></td>
    <td align="center" valign="top"><img src="assets/100.png" alt="C-shaped beam at load step 100" width="275" /></td>
    <td align="center" valign="top"><img src="assets/200.png" alt="C-shaped beam at load step 200" width="195" /></td>
  </tr>
</table>

The solid is shown in red and the third medium in blue.

## Reference

Wang, Xinyu, Guangjin Mou, Bingbing Xu, and Tianju Xue. “Incremental Rotation
Regularization for Third Medium Contact with First-Order Finite Elements.”
*arXiv preprint* [arXiv:2612.25850](https://arxiv.org/abs/2612.25850) (2026).

More third-medium contact examples are available in the
[CMSL-HKUST/TMC repository](https://github.com/CMSL-HKUST/TMC).
