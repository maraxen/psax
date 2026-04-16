# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] - 2026-04-16

### Fixed

- Remove `[upstream]` optional extra with a `git+https` dependency so PyPI accepts uploads (install `psa` from git separately for parity tests; see README and CI).

## [0.1.0] - 2026-04-16

### Added

- PyPI-oriented packaging: `LICENSE`, `MANIFEST.in`, project URLs and classifiers.
- StableHLO / `jax.export` helpers in `psax.stablehlo` and CLI `psax emit-stablehlo`.
- Root `--version` / `-V` flag for the Typer app.
- GitHub Actions publish workflow (trusted publishing) and wheel smoke CI job.
- Citation and links for the original PSA paper (Phys. Rev. X, 2024) and [Sartori-Lab/PSA](https://github.com/Sartori-Lab/PSA).

### Changed

- Structure I/O (`proxide`) is no longer advertised via a broken `pip install 'psax[io]'` extra; install `proxide` from source and use `psax run` / `load_structure` as documented.

[0.1.1]: https://github.com/maraxen/psax/releases/tag/v0.1.1
[0.1.0]: https://github.com/maraxen/psax/releases/tag/v0.1.0
