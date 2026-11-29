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

1. **Double-float emulation in WGSL.** Represent every number as a pair of
   float32 (hi/lo) and use error-free transformations for multiply-add. Gets
   ~1e-12 relative accuracy and passes the suite as written. Cost: roughly 5-10×
   more arithmetic per step, which narrows the speed advantage but does not
   erase it on large inputs.
2. **Keep float32 and be explicit.** Ship with a documented precision contract
   and a float32-mode tolerance, and state plainly that bit-exact parity with
   float64 is not offered.

Option 1 is a separate, self-contained task on the kernel. Option 2 is honest
tomorrow. Doing neither — quietly adjusting the tests — is not on the table.

## Coverage gap, stated apart from the failures

Only `sliding_dot_product` and `mass` are exercised here, because those are the
only things patched so far. `stump`, `mstump`, `scrump`, `stumpi`, `ostinato`
still run STUMPY's code, so running their tests says nothing about a GPU path
that does not exist yet.
