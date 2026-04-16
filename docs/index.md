# psax

JAX implementation of **Protein Strain Analysis** (PSA), aligned with the reference package [**Sartori-Lab/PSA**](https://github.com/Sartori-Lab/PSA) and the original study:

**Pablo Sartori and Stanislas Leibler**, *Evolutionary conservation of mechanical strain distributions in functional transitions of protein structures*, *Phys. Rev. X* **14**, 011042 (2024). **DOI:** [10.1103/PhysRevX.14.011042](https://doi.org/10.1103/PhysRevX.14.011042).

BibTeX, preprint, and method notes: `references/sartori_leibler_2024_prx.md` in the repository.

## Contents

```{toctree}
:maxdepth: 2

stablehlo
api
```

## Install

```bash
pip install -e ".[dev]"
pip install -e ".[docs]"
```

**proxide** (structure I/O) is not on PyPI; install it from source into the same environment to use `load_structure` / `psax run`. See the repository README.

## Theory

See `references/sartori_leibler_2024_prx.md` and the [PSA repository](https://github.com/Sartori-Lab/PSA).
