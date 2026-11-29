I checked your solution properly: installed `numba-cuda-mlir`, took the PR branch,
and ran your path and mine on the same machine, same data, same process. Here is
what came out.

Setup: Windows 11, RTX 2060, single process, m=50, `stumpy.gpu_stump` from PR
#1207 with `numba-cuda-mlir` 0.6.1, compared against `stumpy.stump` and against my
WGSL kernel. Best of 3 after a warm-up.

| n | CPU | your CUDA | WGSL | WGSL vs CPU | CUDA vs CPU | err WGSL | err CUDA |
|---|---|---|---|---|---|---|---|
| 8 192 | 704 ms | 2 991 ms | 29 ms | 24.0× | 0.2× | 2.3e-02 | 1.5e-10 |
| 16 384 | 1 358 ms | 5 879 ms | 57 ms | 23.8× | 0.2× | 2.3e-02 | 3.9e-10 |
| 32 768 | 2 817 ms | 11 475 ms | 126 ms | 22.4× | 0.2× | 2.5e-02 | 6.1e-10 |

At these sizes your CUDA path is about 5× slower than your own CPU. I do not think
that is my configuration: your published GPU-STUMP.1 figure is 1.97 s at n=2^13 on
a 1080 Ti, and I get 2.99 s at the same size on a 2060 — same order. The kernel
itself also emits `Grid size 32 will likely result in GPU under-utilization` at
these n.

**Why mine is faster, and it is not the hardware.** `gpu_stump` launches one kernel
per diagonal — `for i in range(range_start, range_stop):
_compute_and_update_PI_kernel[...]`. At n=8192 that is ~8k launches, each one
small. My kernel gives one workgroup 256 diagonals and walks them with the QT
recurrence in registers; every thread in a workgroup is on the same row at the
same step, so the per-row minimum is reduced inside the workgroup and one value is
written per row — no atomics, no per-diagonal dispatch. Same number of pairs, 256×
fewer launches. The batching is the whole difference.

The honesty column matters though: your CUDA values are exact (1e-10), mine carry
a 2e-02 absolute error on near-duplicate windows, because float32 cannot separate
two neighbours that differ by 0.01. For motif discovery that rarely changes the
answer; for ranking close candidates it does.

Both paths are reproducible with one command: `python bench/compare_backends.py` in
https://github.com/numfast/numfast_stumpy — it prints this table on whatever
machine runs it, and skips the CUDA row with a note if that path is not set up.

If the batch-per-diagonal idea is useful for `gpu_stump`, I am happy to describe
the kernel in more detail — that part is independent of my backend.
