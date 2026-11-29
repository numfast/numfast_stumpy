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
        'targets': ['sliding_dot_product'],
        'precision': 'double-float',
        'df_backend': 'cpu-fallback'}

247 passed, 1 skipped in 56.63s
```

The whole `test_core.py` from the v1.14.1 release, with the patch applied.

### How it got there

The first run, with a float32 dot product, gave `6 failed, 37 passed` on the
`sliding_dot_product or mass` subset. All six were the same `Q2/T2` fixture:
`uniform(-1000, 1000)`, where `atol=1.5e-07` asks for more precision than
float32 can represent (one ulp at 1e5 is 0.0078).

Closing that gap needed double-float accumulation in WGSL — a pair of float32
per number, built on `twoSum`/`twoProd`. Measured against a float64 reference:
**3.1e-14 relative**, six orders of magnitude inside the requirement.

### The catch that cost the most time

Error-free transformations are fragile. `df_split` originally used
`c - (c - a)` with `c = 4097 * a`. That expression is exactly `a` in exact
arithmetic, and an aggressive compiler is free to say so — which silently
turns the accumulator back into float32.

- **Chrome (Dawn/D3D12)**: keeps the transformation, error 3e-14. Works.
- **wgpu-py on Vulkan (naga)**: rewrites it away, remainder comes back as 0.
  The result is indistinguishable from plain float32.

Masking the mantissa instead of subtracting (`u & 0xFFFFF800`) fixed the split,
but `twoSum` still collapsed. There is no `precise` qualifier in WGSL and no flag
on wgpu to disable the rewrite.

So `sliding_dot_df` **probes the backend once** with a product whose error is
non-zero. If the error survived, it uses the GPU. If not, it falls back to a
float64 computation on the host and `df_status()` says `cpu-fallback` instead of
pretending. On this Windows machine, that is what happens.

The honest state: the numbers are right everywhere, the GPU path for them is
active in the browser and inactive on wgpu/Vulkan until the kernel stops relying
on `twoSum` — the fix is an exact product over integer mantissa halves, which is
immune to floating-point rewriting by construction.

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
