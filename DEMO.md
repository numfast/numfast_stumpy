# What the demo page does

The page exists for one reason: STUMPY is Python plus numba, so nobody can try it
from a link. This one runs the same arithmetic through WebGPU, in the visitor's
browser, on the visitor's GPU — including a phone.

Nothing is uploaded. There is no server.

## Blocks, in the order they appear

**Your device** — the adapter the browser picked, the platform, CPU threads, rough
memory, whether WASM is available, and the buffer limits the browser grants. On
mobile those limits are lower than on a desktop, and the page says so instead of
failing later.

**Data** — three synthetic samples (an ECG-like signal, a random walk, a batch of
50 sensors) plus a button for your own files: CSV, TSV, `.npy`, `.json`. One
column is one series; several columns give several series.

**What you are looking at** — three sentences, because the output is meaningless
without them: the series is cut into overlapping windows, the first window becomes
the template, everything else is a distance to that template.

**One function** — four tasks and the matrix profile. Each run reports GPU time,
CPU time on the same device, the speedup, the error against a reference, and a
stage breakdown (upload / compute / readback). Below that, the **result**: which
positions repeat the template, which place looks like nothing else, what share of
positions are similar. Every position is a link — clicking it centres the chart on
that spot.

**Batch** — N series × M window sizes in one pass, with a "one by one" button next
to it. That button exists because the claim is about keeping data resident, and a
claim like that should be checkable by the reader.

**Checks** — nine checks of the kernel against a float64 reference, with timings
on both devices, plus a table showing float32 failing the 1.5e-07 tolerance and
double-float passing it.

**Results by device** — every run is kept locally, and can be copied as one line
or exported as JSON. That is how a reader can compare their phone against the
numbers in this README.

## Numbers you should expect

On an RTX 2060 through Vulkan, Chrome on Windows:

| block | value |
|---|---|
| checks | 10 of 10 pass, ~0.7-1.2 s total |
| matrix profile, n=30 000, m=250 | ~200 ms, against ~3.8 s for `stumpy.stump` on the same machine |
| batch, 18 tasks of 8 000 points | ~16 ms, against ~180 ms one by one |
| double-float | ~3e-14 relative to float64 |

On a phone the same page runs; expect the checks to take a few seconds and the
numbers to be smaller. That is the honest answer for a device that cannot run the
Python library at all.

## What the CPU column is, and is not

It is **not** STUMPY. STUMPY is Python plus numba and does not run in a browser.
The CPU column is an equivalent implementation on the same device, in plain
JavaScript, and it is there to show the order of magnitude. Real STUMPY numbers,
measured on a real machine, are in the "Measured" table on the page and in
`TESTING.md`.

## If something fails

- "WebGPU is not available" — Chrome/Edge 113+, Safari 26+, Firefox behind
  `dom.webgpu.enabled`. On Linux, recent Mesa.
- "No adapter" — hardware acceleration is off, or the browser refuses the GPU.
  In that case the page still loads and explains itself.
- A series longer than the buffer limit — the page chunks it; the marker
  `chunks: N` in the status line says how many passes it took.
