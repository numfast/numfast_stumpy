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
        'targets': ['sliding_dot_product', '_sliding_dot_product'],
        'precision': 'float32'}

6 failed, 37 passed, 205 deselected in 7.12s
```

### What failed and why

| test | reason |
|---|---|
| `test_sliding_dot_product[Q2-T2]` | atol=1.5e-07 on values up to ~1e5 |
| `test_njit_sliding_dot_product[Q2-T2]` | same |
| `test_mass[Q2-T2]` | inherits the tolerance from the dot products |
| `test_mass_T_nan[Q2-T2]`, `test_mass_T_inf[Q2-T2]` | same |
| `test_mass_distance_matrix[T_A2-T_B2]` | same |

All six are the `Q2/T2` fixture: `uniform(-1000, 1000)` with `n=64`. Every other
fixture passes, including the integer-valued ones.

The number is not a bug in the kernel, it is arithmetic: one float32 ulp at 1e5
is 0.0078, and the assertion asks for 1.5e-07. No float32 implementation can pass
it, no matter how the accumulation is arranged.

### Confirmation that values are right, tolerance is wrong

Our own check on the same kind of data (distance profile, `m=50`, `n=1200`)
gives:

```
matrix profile vs reference      err 3.3e-04 (relative)
matrix profile indices           0 of 1151 rows inconsistent
```

So the values land where they should; they just do not land on the last seven
decimal digits.

## What it would take to reach 0 failures

Two options, and the choice is a product decision, not a technical one:

1. **Double-float emulation in WGSL** — implemented and measured (see below).
2. **Keep float32 and be explicit** — ship with a documented precision contract.

### Double-float: measured

Every number is a pair of float32 (`hi + lo`), built on error-free
transformations: `twoSum`/`quickTwoSum` (Knuth) and `twoProd` with Dekker
splitting, since WGSL gives no fused multiply-add guarantee.

| check | result |
|---|---|
| accuracy vs float64 reference, n=4000, m=200 | **3.1e-14 relative** (abs 4e-13 on values up to 12.8) |
| required by the failing tests | 1.5e-07 — beaten by ~6 orders of magnitude |
| cost, n=2²⁰, m=1000, end to end | 16.7 ms → **29.0 ms**, i.e. **1.7×** |
| cost, arithmetic only | higher; the end-to-end number is dominated by upload/readback |

So the accuracy gap is closable at a price that does not erase the advantage.
What remains is plumbing: the same accumulate has to reach the Python extension
(`numfast/src/Compute/Sliding`), not only the browser demo. Until that lands,
the six failures stand as recorded above.

## Coverage gap, stated apart from the failures

Only `sliding_dot_product` and `mass` are exercised here, because those are the
only things patched so far. `stump`, `mstump`, `scrump`, `stumpi`, `ostinato`
still run STUMPY's code, so running their tests says nothing about a GPU path
that does not exist yet.
