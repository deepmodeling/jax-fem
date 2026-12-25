## Installation

Clone the repository to get the environment file.

```bash
git clone https://github.com/deepmodeling/jax-fem.git
cd jax-fem
```

Create and activate the [conda](https://docs.conda.io/en/latest/) environment.

```bash
conda env create -f environment.yml
conda activate jax-fem-env
```

Install the CPU or GPU build of JAX for your hardware using the
[JAX installation guide](https://docs.jax.dev/en/latest/installation.html).
Then install JAX-FEM from the checkout.

```bash
pip install -e .
```

To use the [PyPI release](https://pypi.org/project/jax-fem/) in the same
environment, install it with the following command.

```bash
pip install jax-fem
```

For optional NVIDIA GPU sparse solvers (`cudss_solver` and `cupy_solver`),
install the extra matching your JAX CUDA build (`[gpu-cupy-cu12]` /
`[gpu-cudss-cu12]` or `[gpu-cupy-cu13]` / `[gpu-cudss-cu13]`) and see
[GPU solvers](GpuSolvers.md).
