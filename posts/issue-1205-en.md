Hi — I hit exactly this and ended up building the other option, so I thought it
was worth a note here rather than a separate thread.

Same failure on my side: `CudaSupportError: CUDA driver library cannot be found`
on a machine with an RTX 2060 and driver 621.40, because `numba.cuda` is no longer
what ships with numba. That is what sent me looking for a backend that does not
depend on that stack at all.

I have been building NumFast for exactly this kind of work: it compiles the hot
kernels to WGSL and runs them through wgpu, so the same code goes to Vulkan, DX12
or Metal — NVIDIA without the CUDA toolkit, AMD, Intel integrated, Apple. The
matrix profile turned out to fit well, so I implemented the STOMP diagonal sweep
on it and hooked it up to STUMPY.

What it gives on my machine (RTX 2060, Vulkan, one process, m=50):

| n | stumpy.stump | GPU kernel | |
|---|---|---|---|
| 8 192 | 709 ms | 36 ms | 19.5× |
| 16 384 | 1 490 ms | 73 ms | 20.4× |
| 30 000 | 3 803 ms | 117 ms | 32.6× |

I ran your tests against it too, because numbers without that mean little:
`tests/test_core.py` passes in full and `tests/test_stump.py` passes 29/29
(v1.14.1). The adapter is one file, no package:

```python
import numfast_stumpy
numfast_stumpy.patch()   # prints the adapter and driver it picked
import stumpy
mp = stumpy.stump(T, m=50)   # same API, same four columns
```

Where I would be careful:

- measured on one NVIDIA card only. AMD/Intel/Apple should work by construction
  (same WGSL, different driver) but I have not measured them.
- below ~1k points the GPU loses — transfer dominates.
- `mass`, `stumpi`, `ostinato` are not accelerated; they keep STUMPY's code, and
  I made sure the patched path is not slower than the original (1.09× measured).
- `sliding_dot_product` needs double-float to meet the 1.5e-07 assertions. On
  Vulkan the shader compiler legally rewrites the error-free transformations, so
  that primitive currently falls back to a float64 CPU path. The profile itself
  is float32 and still passes `test_stump.py`.

If you want to poke at it without installing anything, there is a browser demo
that runs the same kernels through WebGPU on whatever device opens it, phone
included: https://numfast.github.io/numfast_stumpy/

I am not sure what shape fits you best: a separate package that patches STUMPY at
import (nothing changes on your side), or a real backend seam inside STUMPY. If
the direction is interesting at all, I would rather build the version that fits
your design than guess. Happy to answer anything.
