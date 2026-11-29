# numfast-stumpy

GPU acceleration for [STUMPY](https://github.com/stumpy-dev/stumpy) that does not need CUDA.

STUMPY computes the matrix profile of a time series — for every subsequence, the
distance to its nearest neighbour. It is a mature, NumFOCUS-affiliated scientific
library used in finance, industrial monitoring, wearables and research. Its GPU path
is CUDA-only (`numba.cuda`), and that path currently does not run out of the box:
see [stumpy-dev/stumpy#1205](https://github.com/stumpy-dev/stumpy/issues/1205).

This project adds a second backend: the same WGSL kernels that run in the browser
demo below, executed through `wgpu` on Vulkan, DX12 or Metal. NVIDIA, AMD, Intel and
Apple GPUs are all in scope.

**Live demo (no install, works on a phone):**
https://numfast.github.io/numfast_stumpy/

## Status

Work in progress. What is real today:

| piece | state |
|---|---|
| tiled sliding dot product + distance profile (WGSL) | done and benchmarked |
| rolling mean / std in the same pass | done |
| browser demo: single functions, batch, charts, file upload | done |
| `numfast_stumpy` adapter (one file, no package) | done |
| `stump` on GPU with indices (19-33× measured) | done |
| STUMPY's own `test_core.py` + `test_stump.py` | passing |

Measured on an RTX 2060 (Vulkan), distance profile at n=2²², compared with
`stumpy.mass` on the same machine:

| m | NumFast | stumpy.mass | speedup |
|---|---|---|---|
| 100 | 17 ms | 791 ms | 46× |
| 1000 | 26 ms | 3261 ms | 125× |
| 5000 | 59 ms | 13973 ms | 236× |

Accuracy against a float64 reference: 1e-6 relative on continuous data, up to
5e-4 on near-constant stretches. We accumulate in float32; that is enough for a
distance profile and not enough for bit-exact float64 parity.

## Install (from GitHub, not on PyPI yet)

```bash
pip install "numfast @ git+https://github.com/numfast/numfast"
pip install "numfast_stumpy @ git+https://github.com/numfast/numfast_stumpy"
```

The adapter package is published here first, without a PyPI release, until the
matrix-profile kernel and the STUMPY test suite both pass.

## Design in one paragraph

STUMPY's API has 53 public functions, but almost all of them are either a loop
over one heavy primitive or post-processing of an already computed profile. So the
integration replaces the heavy primitives and leaves the rest of STUMPY alone:
`core.sliding_dot_product` and `core.mass` are patched at import; `stump`/`aamp`
are replaced by implementations with the same signature and the same four-column
output; everything that walks an index array (`allc`, `atsc`, `fluss`, `motifs`,
`snippets`) keeps STUMPY's own code.

## Licensing

This project is **AGPL-3.0** (see `LICENSE`).

- **Free** for research, teaching, students and open-source work.
- **Commercial use** — including closed-source products that embed this backend —
  requires a separate commercial licence. Write to the maintainer.

STUMPY itself is BSD-3-Clause and remains untouched: this package sits beside it,
it does not vendor or modify it. "STUMPY" is a trademark of TD Ameritrade IP
Company, Inc.; this project is not affiliated with or endorsed by them.

## Roadmap

1. GPU matrix profile kernel (`stump`/`aamp`), verified against STUMPY's tests.
2. Adapter: patch `core.sliding_dot_product`, `core.mass`, then `stump`.
3. Streaming (`stumpi`) on top of the distance-profile kernel.
4. Batch wrappers for `stimp`, `ostinato`, `mstump`.
5. Benchmark harness on STUMPY's own grid (n = 2^i, m = 50, transfer included),
   with the script published next to the numbers.

## Demo internals

`docs/` is a static site, no build step. See `docs/README.md` for the file map,
the test commands and the honest limits of each measurement.
