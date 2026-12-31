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

- Results carry `rank_deficient`, True at sites whose reference neighbours do not span three directions (smallest eigenvalue of the neighbour matrix at most 1e-6 of the largest). The numbers there are returned as before, and are arbitrary; one `psax.diagnostics.PSAWarning` gives the count.
- `match_sites` warns (`PSAWarning`) when a matched pair stands apart from the rest of the alignment, or when the two numberings have no common offset over most matched residues. The matching is unchanged.
- `NOTICE.md` with the notices of Sartori-Lab/PSA and Biopython.

### Changed

- **Results change: `run_pairwise_psa`, `run_pairwise_psa_from_structures` and `psax run` now weight neighbours by `intersect` with a cutoff of 6 Å**, the default of PSA's weight function, instead of `linear` 6/8. Pass `weights="linear"` (`--weights linear`) for the former weighting; `r_inner` and `r_outer` now need it.
- `psax export` refuses, and writes nothing, when a value has no atom record to go to, is not finite or does not fit the B-factor columns, or when the template has no atoms or is not a text PDB file; it warns when atoms keep their old value. `run` and `emit-stablehlo` check that their outputs can be written before computing.
- `weight_matrix` must be finite, not negative and N by N; coordinates must be finite when weights are built from them; `align_weights` must fit the sites; linear weights need `r_inner < r_outer`.
- The B-factor writer refuses values that are not finite (`run` still writes its other outputs, names the sites and exits 1), `export` refuses empty value fields and matching records without a B-factor column, and a warning says when large values lose decimals. `emit-stablehlo` refuses a ridge that is not finite.
- Models are counted in `.pdb1`-style and suffix-less files.
- Water molecules are no longer listed in `ref_dropped` / `def_dropped` or counted by `psax run`.
- A missing structure or template file is reported by name (`FileNotFoundError` in Python, exit 1 on the command line); compressed `.gz` structure files are refused with a message to decompress them.
- A weight setting that the chosen method does not use (`r_inner` with `intersect`, `radius` with `linear`, any of them with `weight_matrix`) is an error; `r_inner`, `r_outer`, `radius`, `neighbors` and `weights` now default to None, meaning the method's own default.
- A request without sites, matches or any neighbour raises `ValueError`, in the loaders, the pipeline functions, `edges_from_dense_weight_matrix`, `deformation_gradient_per_site` (no sites or an empty edge list), the `psax.batch` functions (an empty batch), `minimal_knn_weights` (a count below 1), the StableHLO export and the command line. A single site without neighbours is computed and marked.
- **`jax_vmap_kabsch_pairs(x_ref, x_def, weights)` returns the opposite transform**: the `(R, t)` that moves `x_def` onto `x_ref`, to be applied to `x_def`. Code that applied it to `x_ref` gets different numbers without an error.
- `PSAStructure` has two more fields, `chain_id` and `insertion_code` (7 in all): unpacking it into five names fails.
- `PairwisePSAResult` and `PairwisePSABatchResult` have new required fields (`squared_stretches`, `rotation_angle`, `rotation_axis`, `energy_density`, `edges_i`, `edges_j`, `edge_weights`, `rank_deficient`), so code that constructs them must supply these.
- `load_structure(chains=...)` takes chain names as well as indices, and raises for a chain that is not in the file.
- `chain_map` raises for a name that is not in the files, or a key outside `chains`.
- `run_pairwise_psa_from_structures` and `psax run` read files through `load_sites` and match residues by sequence (`pairing="position"` pairs rows in order). Residues and atoms count as in Sartori-Lab/PSA unless `residues` or `altloc` say otherwise (so modified residues such as MSE are left out, and listed in `ref_dropped` / `def_dropped`),  `backbone` means four sites per residue (the former mean is `backbone_mean`), and `chains` takes chain names, not indices.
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
