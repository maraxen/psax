"""Bucketing / static-shape policy for XLA (placeholder).

TODO(bucket): group proteins by (N, max_degree) or pad neighborhoods to ``K_max`` so a single
compiled ``jit`` kernel can process batches without recompilation per structure size.
Avoid Python loops over batch sizes at the ``jit`` boundary; prefer one program per bucket.
"""
