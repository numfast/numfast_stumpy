"""Run all three matrix-profile paths on one machine and print one table.

    python bench/compare_backends.py

    CPU      stumpy.stump           (numba, always available)
    CUDA     stumpy.gpu_stump       (needs the numba-cuda-mlir branch and its runtime)
    WGSL     NumFast                (needs a Vulkan/DX12/Metal adapter)

The CUDA row is skipped with a note when gpu_stump is the "driver not found"
stub, so the script is safe to run anywhere.

Enabling the CUDA path on Windows (what we needed, in this order):

    pip install numba-cuda-mlir nvidia-cuda-runtime-cu12 \\
                nvidia-cuda-nvrtc-cu12 nvidia-cuda-nvcc-cu12
    set CUDA_HOME=<site-packages>/nvidia/cuda_nvcc
    set NUMBA_CUDA_DRIVER=C:\\Windows\\System32\\nvcuda.dll
    set PATH=%CUDA_HOME%\\bin;%CUDA_HOME%\\nvvm\\bin;<site-packages>\\nvidia\\cuda_runtime\\bin;%PATH%

and use the STUMPY branch that imports numba_cuda_mlir (PR #1207).
"""

import sys
import time

import numpy as np
import stumpy

import numfast_stumpy


def best(fn, reps=3):
    fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)


def cuda_available():
    try:
        src = sys.modules["stumpy"].gpu_stump.__qualname__  # type: ignore[attr-defined]
        return "dnf" not in src
    except Exception:
        return False


def main():
    kernel = numfast_stumpy._kernel()
    has_cuda = cuda_available()
    print(f"adapter: {kernel.gpu_info().get('adapter')} "
          f"({kernel.gpu_info().get('backend')})")
    print(f"cuda path: {'available' if has_cuda else 'not available (skipped)'}\n")

    header = f"{'n':>7} {'CPU':>10} {'CUDA':>10} {'WGSL':>10} {'WGSL vs CPU':>12}"
    if has_cuda:
        header += f" {'CUDA vs CPU':>12} {'err WGSL':>9} {'err CUDA':>9}"
    print(header)

    for n in (8192, 16384, 32768):
        ix = np.arange(n)
        T = np.sin(ix / 17.0) + 0.4 * np.sin(ix / 53.0) + 0.02 * np.cos(ix / 7.0)
        m = 50

        ref = stumpy.stump(T, m=m)
        t_cpu = best(lambda: stumpy.stump(T, m=m))

        P, I, IL, IR = kernel.sliding_profile(T, m, driver="gpu")
        t_wgsl = best(lambda: kernel.sliding_profile(T, m, driver="gpu"))

        row = f"{n:>7} {t_cpu*1000:>9.0f}ms"
        if has_cuda:
            gpu = stumpy.gpu_stump(T, m=m, device_id=[0])  # type: ignore[attr-defined]
            t_cuda = best(lambda: stumpy.gpu_stump(T, m=m, device_id=[0]))  # type: ignore[attr-defined]
            ref_gpu = gpu[:, 0].astype(float)
            row += f" {t_cuda*1000:>9.0f}ms"
        else:
            t_cuda = None
            ref_gpu = None
            row += f" {'—':>10}"

        row += f" {t_wgsl*1000:>9.0f}ms {t_cpu/t_wgsl:>11.1f}x"

        if has_cuda:
            refP = ref[:, 0].astype(float)
            ok = np.isfinite(refP) & np.isfinite(P)
            e_wgsl = float(np.max(np.abs(P[ok] - refP[ok])))
            ok2 = np.isfinite(refP) & np.isfinite(ref_gpu)
            e_cuda = float(np.max(np.abs(ref_gpu[ok2] - refP[ok2])))
            row += f" {t_cpu/t_cuda:>11.1f}x {e_wgsl:>9.1e} {e_cuda:>9.1e}"
        else:
            refP = ref[:, 0].astype(float)
            ok = np.isfinite(refP) & np.isfinite(P)
            row += f"  err {float(np.max(np.abs(P[ok] - refP[ok]))):.1e}"

        print(row)


if __name__ == "__main__":
    main()
