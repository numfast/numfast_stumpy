# How to patch STUMPY with NumFast

No package, no install step: one file, one import.

```python
import sys
sys.path.insert(0, "path/to/numfast_stumpy/patch")   # or copy the file next to your code

import numfast_stumpy
numfast_stumpy.patch()

import stumpy
mp = stumpy.mass(Q, T)      # unchanged API, computed by NumFast on the GPU
```

`patch()` swaps two names and returns a small report:

```
{'patched': True,
 'targets': ['sliding_dot_product'],
 'precision': 'double-float',
 'df_backend': 'gpu' | 'cpu-fallback'}
```

`df_backend` is measured, not assumed: the package probes the shader compiler
and falls back to a float64 host path when the compiler rewrites the error-free
transformations away. See `TESTING.md`.

## What is replaced

| name | why |
|---|---|
| `stumpy.core.sliding_dot_product` | the hot primitive inside `mass`, `stump` and most of the library |
| ~~`stumpy.core._sliding_dot_product`~~ | **not patched**: it is a numba dispatcher, and swapping it breaks jitted callers |
| `stumpy.mass.sliding_dot_product` | `mass.py` binds the function at import time, so it needs its own swap |

Everything else keeps STUMPY's own code. Chains (`allc`, `atsc`), segmentation
(`fluss`, `floss`), motifs and snippets all work on an already computed array and
are untouched.

## What is NOT replaced yet

- `stump` / `aamp` themselves: the GPU matrix profile exists in the browser demo
  but has no Python wrapper yet. Until it does, `stumpy.stump` stays on the CPU.
- `mstump`, `scrump`, `stumpi`, `ostinato`, `stimp`: same reason — they need the
  matrix-profile kernel, not the dot product.

So the honest state: `mass` and anything built on `sliding_dot_product` can be
accelerated today; the matrix profile on the Python side is the next step.

## Fallback and safety

- `patch()` calls into NumFast first and raises if there is no GPU adapter. It
  does not leave a half-patched library behind.
- `unpatch()` restores the originals.
- If NumFast is not installed, nothing happens; STUMPY runs exactly as before.

## Precision, stated up front

NumFast computes in float32. Against STUMPY's float64 path:

- distance profiles agree to about 1e-6 relative;
- raw dot products agree to about 1e-7 relative of their magnitude.

That is enough for a distance profile and **not** enough for bit-exact equality.
A double-float accumulation mode exists in the kernel and reaches 3e-14 relative
against float64 at 1.7× the cost on the measured workload (see `TESTING.md`);
it is not exposed through this patch yet.
STUMPY's own unit tests assert `atol=1.5e-07` on dot products with magnitudes
around 1e5, which float32 cannot represent (one ulp at 1e5 is 0.0078). See
`TESTING.md` for the measured result and what it would take to close the gap.

## Requirements

- Python 3.11+
- NumFast with the `Sliding` extension (this repository's demo uses the same WGSL)
- a GPU that speaks Vulkan, DX12 or Metal — no CUDA, no admin rights

## Why not a PyPI package

Not yet. A package implies a support surface: version pinning, wheels, CI against
several STUMPY releases. Until the matrix-profile kernel exists and the test
picture is clean, a single file plus these instructions is the honest shape.
