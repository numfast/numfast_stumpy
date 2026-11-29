# Start here

Two things live in this repository, and they answer different questions.

## 1. "Show me, without installing anything"

Open **https://numfast.github.io/numfast_stumpy/** in any modern browser, on a
laptop or a phone. The page computes on your own device through WebGPU; nothing
is uploaded.

What to click:

1. **Run the checks** — nine checks of the kernel against a float64 reference,
   with the time of each one on your GPU and on your CPU. You should see all of
   them pass, plus a second table showing that float32 *fails* the 1.5e-07
   tolerance while double-float passes it. That second table is the whole reason
   the Python side uses double-float for one primitive.
2. **"ЭКГ-подобный ряд"** (or "50 sensors × 20 000"), then **Matrix profile** —
   this computes the full profile and prints an actual answer: where the pattern
   repeats, where the most unique stretch is, and the nearest-neighbour position.
   Click any position in that answer and the chart jumps to it.
3. **Batch** — many series × many window sizes in one pass, next to a "one by
   one" button so the gain is visible rather than asserted.

`DEMO.md` explains each block in more detail and what the numbers mean.

## 2. "Use it on my own data, in Python"

```bash
pip install numfast
git clone https://github.com/numfast/numfast_stumpy
export PYTHONPATH="$PWD/numfast_stumpy/patch"
```

```python
import numfast_stumpy
numfast_stumpy.patch()        # mounts the extension, prints adapter/driver

import stumpy
mp = stumpy.stump(T, m=50)    # unchanged API, computed on your GPU
```

The extension is **not** part of the `numfast` package. It lives in this
repository (`extensions/Sliding`) and is mounted onto the live kernel at import
time — the same way any NumFast extension is added. That is why only `numfast`
comes from PyPI and everything else comes from here.

Requirements: Python 3.11+, and a GPU whose driver speaks Vulkan, DX12 or Metal.
No CUDA toolkit, no admin rights, no extra system packages.

If there is no usable adapter, `patch()` raises **before** changing anything, so
your STUMPY installation stays exactly as it was.

`PATCHING.md` covers what is replaced, what is not, and how to undo it.
`TESTING.md` records the measured behaviour against STUMPY's own test suite,
including the one primitive that still runs on the CPU and why.
