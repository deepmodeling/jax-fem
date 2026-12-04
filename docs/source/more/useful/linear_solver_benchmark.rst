Linear solver benchmark
=======================

Problem setup
-------------

A 3D dog-bone tensile specimen is 10 mm long and 1 mm thick, with 4 mm wide
grips and a 2 mm wide gauge section. The left end is fixed in all directions.
The right end moves axially and is free to contract laterally. Its prescribed
displacement increases to 0.04 mm in 20 equal increments and returns to zero
in another 20. The small-strain von Mises material has a Young's modulus of 70 GPa,
a Poisson's ratio of 0.3, a yield stress of 250 MPa and zero hardening.
Newton line search is disabled.

.. figure:: figures/specimen_mesh_and_strain.png
   :alt: Dog-bone mesh and equivalent plastic strain concentrated in the narrow gauge section.

   Undeformed mesh (left) and equivalent plastic strain at peak displacement
   (right), for the specimen with 27,440 elements.

.. csv-table:: Meshes of eight-node hexahedral elements (HEX8)
   :header: "Elements", "Displacement DOFs"

   "2,160", "8,463"
   "10,000", "35,343"
   "27,440", "92,655"
   "92,610", "300,828"
   "327,680", "1,036,035"
   "1,038,230", "3,228,480"

JAX-FEM on CPUs
---------------

The CPU tests are used only to compare and select solver configurations for this problem.

The HPC4 runs used an AMD EPYC 9754 with one numerical-library thread.
Four configurations were tested on each mesh: SciPy's sparse direct solver
(SPSOLVE) and three PETSc combinations (GMRES with LU, TFQMR with MUMPS LU,
and GMRES with HYPRE BoomerAMG). Thirteen of the 24 runs completed the cycle.
At 300,828 DOFs, TFQMR with MUMPS LU took 5,322.62 s on HPC4 and 3,926.29 s
on a MacBook Pro. On HPC4 it took 55,247.70 s at 1,036,035 DOFs and reached
the time limit at 3,228,480 DOFs.
The HPC4 figures measure assembly and solve time.

.. figure:: figures/cpu_solver_times.png
   :alt: Stacked bars comparing assembly and linear solve times for four CPU solver configurations at six mesh sizes.

   CPU time on HPC4. The dark part of each bar shows the linear solve.
   Symbols along the horizontal axis mark runs that did not finish.

Abaqus on CPU and JAX-FEM on GPUs
---------------------------------

The GPU tests measure how fast JAX-FEM can run this problem on the hardware tested.

Both codes used the same five meshes through 1,036,035 DOFs with field output
disabled. Abaqus/Standard 2024 ran on an Intel Core i9-14900K with one MPI
rank and 1, 2, 4 or 12 threads for the direct and CG/PAMG solvers. The direct
solver was also tested with 24 threads. JAX-FEM used a custom double-precision
PETSc-CUDA GMRES solver with HYPRE preconditioning on one GPU per run.
Each time below covers one run from launch to exit, including startup and the
first JIT compilation where applicable.

.. csv-table:: Wall time at 1,036,035 DOFs (327,680 elements)
   :header: "Platform and solver", "Time (s)"

   "JAX-FEM on RTX 5090", "776.20"
   "JAX-FEM on A100", "780.58"
   "JAX-FEM on V100", "1,468.39"
   "JAX-FEM on RTX 8000", "1,563.33"
   "Abaqus CG/PAMG, 12 threads", "1,788.18"
   "Abaqus direct, 12 threads", "2,196.35"

The fastest Abaqus direct run took less time than the RTX 5090 on each mesh through
300,828 DOFs. At 1,036,035 DOFs, the fastest Abaqus run (CG/PAMG) took
2.30 times as long as the RTX 5090. The relative linear tolerances differed:
one part per million for Abaqus CG/PAMG and one part per ten million for
the custom GPU solver.

.. figure:: figures/gpu_abaqus_times.png
   :alt: Wall time versus displacement DOFs for four JAX-FEM GPUs and the Abaqus direct solver at five CPU thread counts.

   End-to-end wall time for JAX-FEM on four GPUs and Abaqus/Standard
   with the direct solver. Both axes use logarithmic scales.

:download:`Download the full linear solver benchmark report (PDF) <notes/Linear_solver_report.pdf>`
