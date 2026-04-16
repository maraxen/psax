# Evolutionary conservation of mechanical strain distributions in functional transitions of protein structures

## Bibliographic record

- **Authors:** Pablo Sartori, Stanislas Leibler  
- **Reference implementation (code):** [Sartori-Lab/PSA](https://github.com/Sartori-Lab/PSA)  
- **Journal:** *Physical Review X* **14**, 011042 (2024)  
- **DOI:** [10.1103/PhysRevX.14.011042](https://link.aps.org/doi/10.1103/PhysRevX.14.011042)  
- **Publisher:** American Physical Society  
- **Preprint:** [bioRxiv 2023.02.07.527482](https://www.biorxiv.org/content/10.1101/2023.02.07.527482v2)

### BibTeX (from [Sartori-Lab/PSA](https://github.com/Sartori-Lab/PSA) README)

```bibtex
@article{PhysRevX.14.011042,
  title = {Evolutionary Conservation of Mechanical Strain Distributions in Functional Transitions of Protein Structures},
  author = {Sartori, Pablo and Leibler, Stanislas},
  journal = {Phys. Rev. X},
  volume = {14},
  issue = {1},
  pages = {011042},
  numpages = {11},
  year = {2024},
  month = {Mar},
  publisher = {American Physical Society},
  doi = {10.1103/PhysRevX.14.011042},
  url = {https://link.aps.org/doi/10.1103/PhysRevX.14.011042}
}
```

## Method summary (PSA)

- **Goal:** Quantify **finite strain** on protein structures from pairs of aligned configurations (e.g. two functional states), in a way that focuses on **local deformation** rather than rigid-body motion alone.
- **Pipeline (conceptual):** Load reference and deformed structures, align sequences/residues, build **neighborhood weights** for each atom, estimate a **deformation gradient** \(\mathbf{F}\) per site from weighted bond vectors, then derive **Lagrangian strain** and **principal stretches** / eigenvectors for visualization and analysis.
- **Implementation lineage:** The open-source [PSA package](https://github.com/Sartori-Lab/PSA) follows discrete elasticity constructions for \(\mathbf{F}\) as in **Zimmerman et al. (2009)** (see also references in `psa/elastic.py` in that repository). PSAX reimplements the same weighted normal equations in JAX with batched/segmented ops.

## Secondary reference (discrete \(\mathbf{F}\))

The per-site accumulation \(\mathbf{D}_i = \sum_j w_{ij}\,\mathbf{d}\mathbf{X}_{ij}\mathbf{d}\mathbf{X}_{ij}^{\mathsf T}\), \(\mathbf{A}_i = \sum_j w_{ij}\,\mathbf{d}\mathbf{x}_{ij}\mathbf{d}\mathbf{X}_{ij}^{\mathsf T}\) and the linear solve used in PSA match the discrete framework discussed in the continuum / mesh elasticity literature cited in the upstream code (Zimmerman et al., 2009; Gullet et al., as noted in Sartori-Lab `elastic.py` docstrings). Use those papers for the **spatial discretization** context; the **biological** conservation results are in Phys. Rev. X above.
