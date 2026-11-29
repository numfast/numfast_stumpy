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

**Start here:** [QUICKSTART.md](QUICKSTART.md) — two things to try, in order.
What the page shows and why: [DEMO.md](DEMO.md).
How the patch works and what it touches: [PATCHING.md](PATCHING.md).
What STUMPY's own tests say: [TESTING.md](TESTING.md).

## Three implementations, one machine

Run `python bench/compare_backends.py` to reproduce this table on your own
hardware. It prints CPU, the new CUDA path and the WGSL path side by side, with
the accuracy of each against the float64 reference. If the CUDA path is not
configured, that row is skipped with a note instead of failing.

| n | CPU | CUDA (mlir) | WGSL | WGSL vs CPU | CUDA vs CPU | err WGSL | err CUDA |
|---|---|---|---|---|---|---|---|
| 8 192 | 704 ms | 2 991 ms | 29 ms | 24.0× | 0.2× | 2.3e-02 | 1.5e-10 |
| 16 384 | 1 358 ms | 5 879 ms | 57 ms | 23.8× | 0.2× | 2.3e-02 | 3.9e-10 |
| 32 768 | 2 817 ms | 11 475 ms | 126 ms | 22.4× | 0.2× | 2.5e-02 | 6.1e-10 |

Two things this table says plainly:

- the CUDA path is exact (1e-10) and, on this machine, five times slower than the
  CPU at these sizes — consistent with STUMPY's own published GPU-STUMP.1 numbers
  (1.97 s at n=2^13 on a 1080 Ti), so it is the backend, not our setup;
- our WGSL path is 22-24× faster than the CPU and carries a 2e-02 absolute error
  on near-duplicate windows, where float32 cannot separate two neighbours.
  It is a speed/accuracy trade, not a free win.

## Three implementations, one machine

Matrix profile, m=50, same data, same process (`bench/bench_profile.py`):

| n | stumpy (numba) | NumFast GPU | NumFast CPU | GPU vs stumpy | CPU vs stumpy |
|---|---|---|---|---|---|
| 1 024 | 94 ms | 12 ms | 54 ms | 8.0× | 1.7× |
| 4 096 | 416 ms | 24 ms | 383 ms | 17.1× | 1.1× |
| 16 384 | 1 374 ms | 77 ms | 6 430 ms | **17.9×** | **0.2×** |

Two things worth saying out loud:

- The GPU wins from ~1k points upward and loses below it (at n=256 it is 4 ms
  against 2 ms on the CPU): the transfer only amortises when the O(n²) work
  dominates it.
- **NumFast's own CPU path is slower than STUMPY** (0.2× at 16k). A BLAS matmul
  materialises the distance matrix and re-masks it; STUMPY's numba loop never
  does. A CPU driver is not automatically competitive just because it is
  vectorised.

## Status

Work in progress. What is real today:

| piece | state |
|---|---|
| tiled sliding dot product + distance profile (WGSL) | done and benchmarked |
| rolling mean / std in the same pass | done |
| browser demo: single functions, batch, charts, file upload | done |
| extension `Sliding` in this repository, mounted at import | done |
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

Accuracy against a float64 reference depends on which call you make, and the
difference matters:

| call | accuracy |
|---|---|
| distance profile (`mass`, one dot product per window) | ~1e-6 relative |
| matrix profile (`stump`, QT recurrence along diagonals) | median 5e-4 absolute, **up to 2.3e-2** on near-duplicate windows at n=8192, m=50 |
| raw dot product (`sliding_dot_product`) | 3e-14 relative (double-float), exact on the CPU fallback |

The 2e-2 figure is the honest cost of float32: two neighbours that differ by
0.01 cannot be separated, so the profile may pick either. For motif discovery
that rarely changes the answer; for ranking close candidates it does. STUMPY's
own `test_core.py` and `test_stump.py` still pass, because their fixtures do not
contain such near-ties.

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
