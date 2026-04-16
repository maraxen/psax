# StableHLO export (`jax.export`)

The Python module `psax.stablehlo` exports fixed-shape PSA kernels using JAX’s public export API (`jax.export`). Serialized blobs follow JAX’s VHLO / calling-convention versioning and are **not** guaranteed to load under arbitrary older or newer JAX releases—pin JAX in downstream deployments.

**References**

- [JAX export documentation](https://jax.readthedocs.io/en/latest/jax.export.html)
- [Exporting StableHLO from JAX](https://openxla.org/stablehlo/tutorials/jax-export) (OpenXLA)

**Method background**

Per-site deformation gradients and strain follow the discrete construction in [**Sartori-Lab/PSA**](https://github.com/Sartori-Lab/PSA) and [Sartori & Leibler, *Phys. Rev. X* **14**, 011042 (2024)](https://doi.org/10.1103/PhysRevX.14.011042).
