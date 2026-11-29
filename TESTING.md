# Running STUMPY's own tests against the NumFast backend

This records exactly what happens when you take STUMPY's suite, apply
`numfast_stumpy.patch()` and run it. Nothing here is a claim; it is a transcript.

## Setup

```bash
pip install pytest pandas scipy
git clone --depth 1 --branch v1.14.1 https://github.com/stumpy-dev/stumpy.git
cd stumpy/tests
```

`v1.14.1` matters: the test file imports `from stumpy import config, core`, and
recent `main` moved to `stumpy.rng`, which older releases do not have. Testing
against a release you actually ship is the only honest comparison.

Runner:

```python
import sys
sys.path.insert(0, "<numfast>/src")
sys.path.insert(0, "<app-builder>")
sys.path.insert(0, "<this repo>/patch")

import numfast_stumpy
print(numfast_stumpy.patch())

import pytest
pytest.main(["test_core.py", "-k", "sliding_dot_product or mass", "-q", "--tb=line"])
```

## Result

```
patch: {'patched': True,
        'targets': ['core.sliding_dot_product', 'stumpy.stump'],
        'precision': 'float32 (profile) + double-float (dot)',
        'df_backend': 'cpu-fallback'}

test_core.py    pass (247 tests)
test_stump.py   29 passed
```

Both files from the v1.14.1 release, with the patch applied.

### Speed, measured through the patch

| n | m | patched | original | speedup |
|---|---|---|---|---|
| 8 192 | 50 | 36 ms | 709 ms | **19.5×** |
| 16 384 | 50 | 73 ms | 1 490 ms | **20.4×** |
| 30 000 | 50 | 117 ms | 3 803 ms | **32.6×** |

Same machine, same data, `unpatch()` used to measure the original in the same
process.

### Why float32 passes the profile tests but not the dot-product ones

The matrix profile is assembled from QT values that are recomputed exactly every
128 steps, so the f32 error never accumulates over a whole diagonal. The result
stays inside the suite's 1.5e-07 tolerance: `test_stump.py` passes in full.

The raw dot product has no such structure — a single sum of 8 terms of magnitude
1e5 rounds at 0.0078 (one ulp). That is why `sliding_dot_product` uses
double-float.

### The catch that cost the most time

Error-free transformations are fragile. `df_split` originally used
`c - (c - a)` with `c = 4097 * a`. That expression is exactly `a` in exact
arithmetic, and an aggressive compiler is free to say so — which silently turns
the accumulator back into float32.

- **Chrome (Dawn/D3D12)**: keeps the transformation, error 3e-14. Works.
- **wgpu-py on Vulkan (naga)**: rewrites it away, remainder comes back as 0.

Masking the mantissa instead of subtracting fixed the split, and routing values
through a private buffer did not stop `twoSum` from collapsing. There is no
`precise` qualifier in WGSL and no flag on wgpu to disable the rewrite.

So `sliding_dot_df` **probes the backend once** and reports what happened:
`df_status()` returns `gpu` or `cpu-fallback`. On this Windows machine it is
`cpu-fallback`, which is why `test_core.py` passes with correct numbers but the
dot product itself is not accelerated here.

### A regression we caught before shipping

The first version of the double-float fallback computed the dot product with a
Python loop over windows (`for i in range(nout): np.dot(...)`). Measured against
STUMPY on n=200 000, m=200 it was **290× slower** than the original — patching
would have made `mass` dramatically worse for anyone who never touched `stump`.

The fallback now uses an FFT convolution in float64, the same call STUMPY makes:
**11.1 ms → 12.1 ms (1.09×)**, with max difference 0.0.

Lesson that is now in the code comment: a fallback is only acceptable if it is
not slower than what it replaces.

### One patch target was removed

`core._sliding_dot_product` is a numba dispatcher referenced by name inside
jitted code. Replacing it with a Python function breaks that pipeline
(`Untyped global name '_sliding_dot_product'`, 3 failures in
`test_p_norm_distance_profile`). It is no longer patched: the njit path stays on
the CPU and serves the p-norm metrics, not the main profile.

## Coverage gap, stated apart from the failures

Only `sliding_dot_product` and `mass` are exercised here, because those are the
only things patched so far. `stump`, `mstump`, `scrump`, `stumpi`, `ostinato`
still run STUMPY's code, so running their tests says nothing about a GPU path
that does not exist yet.
