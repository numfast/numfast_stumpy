"""Their CUDA path vs our WGSL path, same machine, same data, same process."""

import time

import numpy as np
import stumpy

import numfast_stumpy

kernel = numfast_stumpy._kernel()


def best(fn, reps=3):
    fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return min(ts)


print(f"{'n':>7} {'gpu_stump':>11} {'NumFast GPU':>12} {'stumpy CPU':>11} "
      f"{'ours vs cuda':>13} {'agree':>8}")

for n in (8192, 16384, 32768):
    ix = np.arange(n)
    T = np.sin(ix / 17.0) + 0.4 * np.sin(ix / 53.0) + 0.02 * np.cos(ix / 7.0)

    gpu = stumpy.gpu_stump(T, m=50, device_id=[0])
    t_cuda = best(lambda: stumpy.gpu_stump(T, m=50, device_id=[0]))

    P, I, IL, IR = kernel.sliding_profile(T, 50, driver="gpu")
    t_ours = best(lambda: kernel.sliding_profile(T, 50, driver="gpu"))

    t_cpu = best(lambda: stumpy.stump(T, 50))

    ref = gpu[:, 0].astype(float)
    ok = np.isfinite(ref)
    agree = float(np.max(np.abs(P[ok] - ref[ok])))
    print(f"{n:>7} {t_cuda*1000:>10.0f}ms {t_ours*1000:>11.0f}ms {t_cpu*1000:>10.0f}ms "
          f"{t_cuda/t_ours:>12.1f}x {agree:>8.1e}")
