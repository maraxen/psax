# Upstream parity (`parity_upstream`)

These tests compare **psax** against **Sartori-Lab/PSA** (`psa.elastic`), when `psa` is installed from git (PyPI packages cannot declare this VCS dependency in extras).

## Scope

- **Dense weights:** parity uses `psa.elastic.deformation_gradient(weights, xyz_rel, xyz_def)` with a full `(N, N)` NumPy weight matrix, the same regime as our in-repo `reference_psa_numpy` loop.
- **Sparse / dict fast path:** upstream’s `deformation_gradient_fast` builds `D`/`A` from a **Numba** `dict` of pairs. That path is not exercised here; psax always uses an **explicit directed edge list** (`edges_from_dense_weight_matrix`) that matches the same sum over neighbor pairs as the dense reference when every nonzero `W_ij` is represented by an edge `i → j`.

## Running

```bash
pip install -e ".[dev]"
pip install "psa @ git+https://github.com/Sartori-Lab/PSA.git@a55f44eea3c8165d618cfd607f1c3cebe7535cbb"
pytest tests/parity_upstream -m parity_upstream
```

If `psa` is missing, tests are skipped (`pytest.importorskip`).
