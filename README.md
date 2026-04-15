# psax

JAX implementation of **Protein Strain Analysis** (per-site weighted finite strain), aligned with the [Sartori-Lab/PSA](https://github.com/Sartori-Lab/PSA) reference and the [Phys. Rev. X (2024)](references/sartori_leibler_2024_prx.md) paper.

## Install

```bash
pip install -e ".[dev]"
# Optional: structure I/O via proxide (PDB/mmCIF) — not on PyPI; install from your checkout
pip install -e ".[dev,io]"
# Optional: parity tests against upstream PSA (pinned git commit in pyproject)
pip install -e ".[dev,upstream]"
```

Requires Python 3.11+.

### uv / monorepo note

If this package lives in a **uv workspace** next to a local `proxide` member, `uv` may require a workspace-level source mapping for the optional `io` extra. Add to the **workspace root** `pyproject.toml` (see [uv workspace sources](https://docs.astral.sh/uv/concepts/projects/workspaces/)):

```toml
[tool.uv.sources]
proxide = { workspace = true }
```

If you do not use a workspace, `pip install -e ".[dev]"` is enough.

## Batching ref / design pairs (`vmap`)

- **Aligned batch** — `B` independent pairs `(x_ref[b], x_def[b])` with the **same** graph (shared `edges_i`, `edges_j`, `edge_weights`): use `psax.batch.deformation_gradient_per_site_vmap_pairs` or `run_pairwise_psa_batched_shared_graph` when the dense weight mask `(N, N)` is shared.
- **Ref × design grid** — all combinations `(b_ref, b_design)` with **fixed** shared edges: `psax.batch.deformation_gradient_per_site_grid_ref_design`.
- **Per-sample edges** — same batch size and edge count `E`: `deformation_gradient_per_site_batched_edges` / `edge_batch_mode="per_pair"`.
- Different `E` per sample needs padding/masking or a Python loop with `psax.utils.safe_map` (see `docs` / `bucket` placeholder).

## Quickstart (two coordinate sets → per-site F → strain)

```python
import jax.numpy as jnp
from psax.run.pipeline import run_pairwise_psa

x_ref = jnp.array(...)  # (N, 3)
x_def = jnp.array(...)  # (N, 3)
out = run_pairwise_psa(x_ref, x_def, r_inner=6.0, r_outer=8.0)
F = out.deformation_gradient       # (N, 3, 3)
E = out.green_lagrange_strain      # (N, 3, 3)
lam = out.principal_strain_eigenvalues  # (N, 3)
```

With structures on disk (requires `psax[io]` / proxide):

```python
from psax.run.pipeline import run_pairwise_psa_from_structures

out = run_pairwise_psa_from_structures("ref.pdb", "def.pdb", align_kabsch=False)
```

## CLI

After install, the `psax` console script is available:

```bash
psax version
psax run --help
# Needs proxide:
psax run ref.pdb def.pdb -o out.npz --bfactors-out colored.pdb --template-pdb ref.pdb
psax export template.pdb out.pdb --values "1.0,2.0,3.0"
```

The CLI only parses arguments and calls `psax.run.pipeline` / `psax.io.export`.

## Parity & limitations

| What is validated | How |
|-------------------|-----|
| JAX vs in-repo NumPy PSA loop | `tests/test_core_parity.py` (`parity_numpy`) |
| JAX vs **installed** `psa.elastic.deformation_gradient` (dense weights, fp64) | `tests/parity_upstream/` (`parity_upstream`), optional extra `upstream` |
| Symmetrized `D` + solvers vs NumPy reference | Covered indirectly when `ridge_eps=0` matches upstream dense path |

**Not** fully cross-checked here: upstream sparse/Numba dict fast paths, energy/rotation pipelines in PSA, or every PSA strain helper name-for-name—only the dense deformation-gradient path and Green–Lagrange strain built from `F`.

See `tests/parity_upstream/README.md` for dense vs sparse scope.

## Documentation (Sphinx)

```bash
pip install -e ".[docs]"
sphinx-build -b html docs docs/_build/html
# or: make -C docs html
```

## Testing & coverage

```bash
pytest
pytest --cov=psax --cov-report=term-missing
```

Markers: `unit`, `parity_numpy`, `parity_upstream`, `io`, `slow` (see `pyproject.toml`).

## API sketch

- Build a **directed edge list** from a dense weight matrix **outside** `jit` (`psax.graph.edges_from_dense_weight_matrix`).
- **`deformation_gradient_per_site`**: \(\mathbf{F}_i\) from weighted bond vectors using `jax.ops.segment_sum`, with **`method=`** ``solve`` / ``lstsq`` / ``svd`` and optional **`return_diagnostics`** (condition numbers).
- **Strain / kinematics** (`psax.core`): Green–Lagrange and small-strain Lagrange, **Euler** strains, **Cauchy–Green invariants**, **principal stretches**, **rotation axis/angle** (polar decomposition).
- **Energy** (`psax.core.energy`): Saint Venant–Kirchhoff density and unit helpers.
- **Alignment** (`psax.alignment`): vendored **soft Smith–Waterman / Needleman–Wunsch** (`sequence`), **Kabsch** rigid superposition (`structure`).
- **Spatial** (`psax.spatial`): cylindrical/spherical coordinates, tensor rotation into cylindrical frame, rough **effective volumes**.
- **I/O** (`psax.io`, extra `io`): **`load_structure`** via **proxide**, **B-factor** export without BioPython.
- **Synthetic tests** (`psax.testing.forms`): rods, twist/spin/radial deformations.

Legacy **global** least-squares \(\mathbf{F}\) (from the prxteinmpnn snapshot) lives under `old_psa` for regression tests only; it is **not** the published per-site PSA.

## JAX notes

- **`safe_map`** (`psax.utils.safe_map`): when batching many independent structures, pass a **Python `int`** `batch_size` into `safe_map` (not a traced value). Inside `jit`, prefer fixed-shape kernels and **bucketing** (see `psax.bucket`) instead of compiling over Python loops.
- **Float precision:** enable `jax_enable_x64` if you need to match double-precision NumPy/SciPy baselines (tests set this in `conftest.py`).
- **Eigenvectors:** `principal_strain_eigensystem` fixes eigenvector signs deterministically (no random hemisphere flips).
- **RNG:** core PSA is deterministic; if you add stochastic workflows, derive subkeys with `jax.random.fold_in(key, index)`.

## Prior art

The `old_psa` package is adapted from **prxteinmpnn**’s PSA helpers (global \(\mathbf{F}\) and dense linear weights).

## Citation

See [references/sartori_leibler_2024_prx.md](references/sartori_leibler_2024_prx.md).
