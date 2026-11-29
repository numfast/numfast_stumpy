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

`patch()` prints one line and returns the same facts as a dict:

```
numfast_stumpy: patched core.sliding_dot_product, stumpy.stump |
GPU NVIDIA GeForce RTX 2060 (Vulkan, driver 621.40) | double-float: cpu-fallback
```

`numfast_stumpy.info()` returns that adapter/backend/driver description without
patching anything — useful when someone reports "it did not get faster" and you
need to know which adapter was actually picked.

Full report shape:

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
| `stumpy.stump` | the matrix profile itself: self-join, normalized, p=2, k=1 goes to the GPU kernel |
| `stumpy.core.sliding_dot_product` | the hot primitive behind `mass` and friends |
| ~~`stumpy.core._sliding_dot_product`~~ | **not patched**: a numba dispatcher; swapping it breaks jitted callers |
| ~~`stumpy.core.mass`~~ | **not patched**: its wrapper handles `M_T/Σ_T` ordering, `p≠2`, `normalize=False` and NaN/Inf semantics that a bare GPU call does not reproduce (measured: 16 failures) |

Everything else keeps STUMPY's own code. Chains (`allc`, `atsc`), segmentation
(`fluss`, `floss`), motifs and snippets all work on an already computed array and
are untouched.

## Driver switch

`sliding_profile(T, m, driver="auto")` accepts `"gpu"`, `"cpu"` or `"auto"`.
The NumFast driver layer is frozen, so the switch lives inside the extension:
same interface, same four columns, two implementations behind it. `"auto"` takes
the GPU when an adapter exists and the series is long enough to amortise the
transfer, the CPU otherwise.

## What is NOT replaced yet

- `aamp` (non-normalized), AB-joins, `k > 1`: the GPU path covers the self-join,
  normalized, p=2, k=1 case and defers everything else to STUMPY.
- `mstump`, `scrump`, `stumpi`, `ostinato`, `stimp`: still on the CPU. They need
  their own wrappers on top of the same kernel.

So the honest state: `stump` runs on the GPU (19-33× measured) and
`sliding_dot_product` is exact; the rest of the API is untouched and still
works, just without acceleration.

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
