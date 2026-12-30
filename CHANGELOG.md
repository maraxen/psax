# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `psax.io.sites.load_sites`: one site table per file (chain name, number, insertion code, residue name, atom name, alternate location, coordinates), with the residue and alternate-atom rules of Sartori-Lab/PSA as defaults and the selections `CA`, `CAB`, `backbone` (four sites per residue), `all` and `backbone_mean`.
- `psax.alignment.matching.match_sites`: match the sites of two files by global sequence alignment, as Sartori-Lab/PSA does, with an optional `chain_map` from reference to deformed chain names. Needs Biopython, in the new extra `psax[match]`.
- Results carry `squared_stretches`, `rotation_angle`, `rotation_axis`, `energy_density` and the edge list; results from files also carry labels for both files, the chains aligned and the residues left out. All of it is in `as_numpy_dict()` or on the result object.
- `run_pairwise_psa` takes `weights` (`linear`, `intersect`, `union`, `minimal`), `radius`, `neighbors` and `axis_convention`; `psax run` has the matching options, and `--chains`, `--chain-map`, `--pairing`, `--residues`, `--altloc`, `--ref-model`, `--def-model` and `--x64`.

### Changed

- `run_pairwise_psa_from_structures` and `psax run` read files through `load_sites` and match residues by sequence (`pairing="position"` pairs rows in order). Residues and atoms count as in Sartori-Lab/PSA unless `residues` or `altloc` say otherwise, `backbone` means four sites per residue (the former mean is `backbone_mean`), and `chains` takes chain names, not indices.
- `minimal_knn_weights` takes one neighbour per distinct distance and none at distance zero, as PSA does; `ties="index"` takes equal distances too.
- `psax run --bfactors-out` refuses a template whose CA records are not exactly the matched reference sites.
- `rotation_axis_angle_from_deformation_gradient` returns the right-handed axis by default, (Q21 − Q12, Q02 − Q20, Q10 − Q01) normalized, where Q is the orthogonal polar factor; see the docstring for det(Q) < 0. The angle is unchanged. Pass `axis_convention="psa"` for the values returned up to 0.1.1. For existing stored axes: with det(Q) > 0, negate the y and z components to get the new default; with det(Q) < 0, negate the x component.

### Fixed

- `align_kabsch=True` (single and batched) moved the deformed structure the wrong way, doubling a rigid rotation instead of removing it.
- `load_structure` left residues that lack a selected atom at the origin and used them as sites. They are now left out; `backbone` needs all of N, CA, C and O.
- `load_structure` returned a stacked array for a file with several models. It now loads one, chosen with `model` (default 0).
- `run_pairwise_psa_from_structures` paired rows by position without looking at them. Pairing by position (`pairing="position"`) now refuses when chain name, number, insertion code or atom name differ.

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
