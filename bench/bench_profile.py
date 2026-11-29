"""Same task, three implementations, one machine.

    python bench/bench_profile.py

Runs the matrix profile with:
  * STUMPY's own implementation (numba, multi-threaded),
  * NumFast on the GPU (wgpu -> Vulkan),
  * a CPU path written with numpy/BLAS (block matmul), i.e. what a "NumFast on
    the CPU" would look like.

The point is not to win; it is to see where each one actually sits, including
the sizes where the GPU loses.
"""

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# Set NUMFAST_SRC / APP_BUILDER if the checkout lives elsewhere.
sys.path.insert(0, os.environ.get("NUMFAST_SRC", r"C:/App/numfast/numfast/src"))
sys.path.insert(0, os.environ.get("APP_BUILDER", r"C:/App/numfast/app-builder"))
sys.path.insert(0, os.path.join(ROOT, "patch"))


def profile_cpu(T, m, block=256):
    """Matrix profile with block matmul. Same definition, BLAS instead of numba."""
    T = np.asarray(T, dtype=np.float64)
    n = T.shape[0]
    nout = n - m + 1
    excl = max(1, m // 4)

    W = np.lib.stride_tricks.sliding_window_view(T, m)
    mean = W.mean(axis=1)
    std = W.std(axis=1)
    std_safe = np.where(std < 1e-7, 1.0, std)

    P = np.full(nout, np.inf)
    I = np.full(nout, -1, dtype=np.int64)

    for start in range(0, nout, block):
        stop = min(start + block, nout)
        QT = W[start:stop] @ W.T                      # (b, nout)
        rho = (QT - m * mean[start:stop, None] * mean[None, :]) / (
            m * std_safe[start:stop, None] * std_safe[None, :]
        )
        np.minimum(rho, 1.0, out=rho)
        d = np.sqrt(np.abs(2.0 * m * (1.0 - rho)))

        idx = np.arange(start, stop)
        trivial = np.abs(idx[:, None] - np.arange(nout)[None, :]) <= excl
        d[trivial] = np.inf
        # constant subsequences: distance is 0 against other constants, sqrt(m) otherwise
        const_row = std[start:stop] < 1e-7
        const_col = std < 1e-7
        if const_row.any() or const_col.any():
            d[const_row & const_col[None, :]] = 0.0
            d[const_row & ~const_col[None, :]] = np.sqrt(m)
            d[~const_row[:, None] & const_col[None, :]] = np.sqrt(m)

        best = d.argmin(axis=1)
        P[start:stop] = d[np.arange(stop - start), best]
        I[start:stop] = best

    P[~np.isfinite(P)] = np.nan
    return P, I


def nout_blocks(nout, block):
    return (nout + block - 1) // block


def main():
    import stumpy
    import numfast_stumpy

    # deliberately NOT patched: stumpy must run its own code here
    kernel = numfast_stumpy._kernel()
    print("numfast kernel ready; stumpy left unpatched")

    rng = np.random.default_rng(42)
    print(f"\n{'n':>7} {'m':>4} {'stumpy':>10} {'NumFast GPU':>12} {'NumFast CPU':>12} "
          f"{'GPU/CPU':>8} {'GPU vs stumpy':>14}")
    for n, m in ((256, 50), (1024, 50), (2048, 50), (4096, 50), (8192, 50), (16384, 50)):
        ix = np.arange(n)
        T = np.sin(ix / 17.0) + 0.4 * np.sin(ix / 53.0) + 0.02 * rng.standard_normal(n)

        stumpy.stump(T, m=m)
        t0 = time.perf_counter()
        ref = stumpy.stump(T, m=m)[:, 0].astype(float)
        t_stumpy = time.perf_counter() - t0

        kernel.sliding_profile(T, m, driver="gpu")
        t0 = time.perf_counter()
        Pg, Ig, _, _ = kernel.sliding_profile(T, m, driver="gpu")
        t_gpu = time.perf_counter() - t0

        t0 = time.perf_counter()
        Pc, Ic, _, _ = kernel.sliding_profile(T, m, driver="cpu")
        t_cpu = time.perf_counter() - t0
        t0 = time.perf_counter()
        _ = (np.lib.stride_tricks.sliding_window_view(T, m)[:256] @
             np.lib.stride_tricks.sliding_window_view(T, m).T)
        t_mm = (time.perf_counter() - t0) * (nout_blocks(T.shape[0] - m + 1, 256))

        ok = np.isfinite(ref)
        agree = float(np.max(np.abs(Pg[ok] - ref[ok])))
        agree_cpu = float(np.max(np.abs(Pc[ok] - ref[ok])))
        print(f"   matmul share ~{t_mm/max(t_cpu,1e-9)*100:>4.0f}% of the CPU time")
        print(f"{n:>7} {m:>4} {t_stumpy*1000:>9.0f}ms {t_gpu*1000:>11.0f}ms {t_cpu*1000:>11.0f}ms "
              f"{t_cpu/t_gpu:>7.1f}x {t_stumpy/t_gpu:>13.1f}x   "
              f"(agree gpu {agree:.1e} / cpu {agree_cpu:.1e})")


if __name__ == "__main__":
    main()
