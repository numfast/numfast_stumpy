**Batching diagonals in `gpu_stump`: one dispatch per 256 diagonals instead of one per diagonal**

I measured the current `gpu_stump` against `stumpy.stump` on one machine
(Windows 11, RTX 2060, m=50, best of 3 after a warm-up) and at small-to-medium
sizes the GPU path is slower than the CPU:

| n | `stumpy.stump` | `stumpy.gpu_stump` |
|---|---|---|
| 8 192 | 704 ms | 2 991 ms |
| 16 384 | 1 358 ms | 5 879 ms |
| 32 768 | 2 817 ms | 11 475 ms |

The kernel also reports `Grid size 32 will likely result in GPU
under-utilization due to low occupancy` at these sizes. I think the cause is
structural rather than a tuning problem, and it is fixable without changing the
algorithm.

## What happens now

`gpu_stump` walks diagonals on the host:

```python
for i in range(range_start, range_stop):
    _compute_and_update_PI_kernel[blocks_per_grid, threads_per_block](i, ...)
```

One launch per diagonal, so `n - m + 1` launches, each of them small. At n=8192
that is ~8 000 launches. Per-launch overhead (a few microseconds, plus driver
work and no overlap) is then the dominant term, not the arithmetic, and the GPU
is idle most of the time.

## The alternative: one workgroup per 256 diagonals

The STOMP recurrence runs *along* a diagonal, which makes a diagonal a natural
unit of work for a thread:

```
QT(k+1, k+d) = QT(k, k+d) - T[k]·T[k+d] + T[k+m]·T[k+m+d]
```

so a thread can own diagonal `d`, keep `QT` in a register, and walk it with two
multiply-adds per step instead of a dot product.

The useful property is that at step `k`, **every thread in the workgroup is on the
same row** `i = k` — each with a different column `j = k + d`. So the per-row
minimum can be reduced *inside* the workgroup:

```cuda
// block = 256 threads, one diagonal each
double qt = dot(T[0..m], T[d..d+m]);          // once per diagonal

for (int k = 0; k < nout; ++k) {
    double d2 = INF;
    if (k + d < nout) d2 = squared_distance(qt, mean[k], std[k], mean[k+d], std[k+d]);

    shared[tid] = d2;                          // 256 values, same row
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) shared[tid] = min(shared[tid], shared[tid + s]);
        __syncthreads();
    }
    if (tid == 0) { profile[k]      = shared[0];     // one write per row
                    indices[k]      = argmin_d; }

    qt += T[k+m]*T[k+m+d] - T[k]*T[k+d];       // advance along the diagonal
}
```

Grid = `ceil((nout - excl) / 256)`, so the number of launches drops by 256×, and
there are **no atomics**: each row is written by exactly one thread of exactly one
block per step. Trivial matches are excluded by construction, because diagonals
start at `excl + 1`.

Two details that cost me time and are worth knowing:

- **The last `excl` rows have no non-trivial neighbour at all.** Their minimum
  stays at the sentinel; marking them explicitly (NaN or `inf`) stops them from
  poisoning statistics downstream.
- **An f32 recurrence drifts.** Restarting `QT` from an exact dot product every
  128 steps keeps the drift bounded; in f64 this matters much less, and since
  `gpu_stump` is f64 the restart may not be needed at all.

For the argmin you need to carry the diagonal index through the reduction, which
is a second shared array and one extra comparison per level — still no atomics.

## What we measured with this shape

Same machine, a WGSL implementation of exactly this scheme (so float32, no CUDA):

| n | `stumpy.stump` | this scheme | speedup |
|---|---|---|---|
| 8 192 | 704 ms | 29 ms | 24× |
| 16 384 | 1 358 ms | 57 ms | 24× |
| 32 768 | 2 817 ms | 126 ms | 22× |

The numbers are not a claim about a CUDA port — different hardware, different
precision. The point is the launch count, which is backend-independent: the same
256× reduction applies to the CUDA kernel you already have.

The f32 version carries a ~2e-2 absolute error on near-duplicate windows (two
neighbours 0.01 apart cannot be separated in f32); in f64 that issue disappears,
which is why I would expect a CUDA implementation to keep your current exactness
(1e-10) while removing the launch overhead.

Happy to share the full kernel source, or to sketch how it maps onto your existing
`_compute_and_update_PI_kernel`, if that is useful.

---

One note on where this sits in my own code, since it is relevant to "could this
land in `gpu_stump`". The kernel above is one backend behind a driver boundary.
Today that backend is WGSL with fp32 arithmetic, executed through wgpu, which is
why the same source covers Vulkan, D3D12 and Metal; a native CUDA backend would
be a separate driver, not a redesign, because the algorithm and the data layout
are already fixed by this scheme. I have not written that backend — nothing has
needed it so far — but if the batching is useful on CUDA with f64, adding it is
mechanical work on an existing boundary rather than new research. The driver
boundary is there precisely so that devices I have not touched yet can be added
without changing the kernel.
