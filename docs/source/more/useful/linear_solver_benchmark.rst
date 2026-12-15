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

JAX-FEM on CPUs and GPUs
------------------------

The CPU tests compare four configurations to guide solver selection for
ideal J2 plasticity.

The HPC4 runs used an AMD EPYC 9754 with one numerical-library thread.
Each mesh was tested with SciPy's sparse direct solver
(SPSOLVE) and three PETSc combinations (GMRES with LU, TFQMR with MUMPS LU,
and GMRES with HYPRE BoomerAMG).

Thirteen of the 24 CPU runs completed the cycle. At 1,036,035 DOFs, TFQMR
with MUMPS LU took 55,247.70 s for assembly and solves, while SPSOLVE
reached the time limit. TFQMR with MUMPS LU reached the time limit at
3,228,480 DOFs.

On an NVIDIA Quadro RTX 8000, GMRES with HYPRE BoomerAMG completed all six
meshes. At 3,228,480 DOFs, assembly and solve time totaled 4,650.87 s.

.. figure:: figures/cpu_solver_times.png
   :alt: Assembly and solve times for four CPU solver configurations and GMRES with BoomerAMG on the RTX 8000 across six meshes.

   Assembly and solve time across all 40 increments, excluding state updates.
   Dark segments show linear solve time. Symbols mark incomplete runs.

Abaqus on CPU and JAX-FEM on GPUs
---------------------------------

The GPU tests measure how fast JAX-FEM can solve the same problem on each
of four NVIDIA GPUs.

Both codes used the same five meshes through 1,036,035 DOFs with field output
disabled. Abaqus/Standard 2024 ran on an Intel Core i9-14900K with one MPI
rank and 1, 2, 4 or 12 threads for the direct and CG/PAMG solvers. The direct
solver was also tested with 24 threads. JAX-FEM used a custom double-precision
PETSc-CUDA GMRES solver with HYPRE preconditioning on one GPU per run.
Each end-to-end wall time covers one run from process launch to exit,
including startup and the first JIT compilation where applicable.

.. csv-table:: Wall time at 1,036,035 DOFs (327,680 elements)
   :header: "Platform and solver", "Time (s)"

   "JAX-FEM on RTX 5090", "776.20"
   "JAX-FEM on A100", "780.58"
   "JAX-FEM on V100", "1,468.39"
   "JAX-FEM on RTX 8000", "1,563.33"
   "Abaqus CG/PAMG, 12 threads", "1,788.18"
   "Abaqus direct, 12 threads", "2,196.35"

Abaqus direct had the shortest wall time on each mesh through 300,828 DOFs.
At 1,036,035 DOFs, all four GPUs were faster than either Abaqus solver.
The fastest Abaqus run (CG/PAMG with 12 threads) took 2.30 times as long
as the RTX 5090 run. The relative linear tolerance was one part per million
for Abaqus CG/PAMG and one part per ten million for the custom GPU solver.

.. figure:: figures/gpu_abaqus_times.png
   :alt: Wall time versus displacement DOFs for Abaqus direct, Abaqus CG/PAMG and JAX-FEM on four GPUs.

   End-to-end wall time for Abaqus/Standard with the direct and CG/PAMG
   solvers and JAX-FEM on four GPUs. Both axes use logarithmic scales.

:download:`Download the full linear solver benchmark report (PDF) <notes/Linear_solver_report.pdf>`
