# Upstream parity (`parity_upstream`)

These tests compare **psax** against **Sartori-Lab/PSA** (`psa.elastic`), when `psa` is installed (optional extra `upstream`).

## Scope

- **Dense weights:** parity uses `psa.elastic.deformation_gradient(weights, xyz_rel, xyz_def)` with a full `(N, N)` NumPy weight matrix, the same regime as our in-repo `reference_psa_numpy` loop.
- **Sparse / dict fast path:** upstream’s `deformation_gradient_fast` builds `D`/`A` from a **Numba** `dict` of pairs. That path is not exercised here; psax always uses an **explicit directed edge list** (`edges_from_dense_weight_matrix`) that matches the same sum over neighbor pairs as the dense reference when every nonzero `W_ij` is represented by an edge `i → j`.

## Running

```bash
pip install -e ".[dev,upstream]"
pytest tests/parity_upstream -m parity_upstream
```

If `psa` is missing, tests are skipped (`pytest.importorskip`).
