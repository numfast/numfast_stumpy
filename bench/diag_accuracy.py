"""Where does our profile diverge from the float64 reference?"""

import numpy as np
import stumpy
import numfast_stumpy

kernel = numfast_stumpy._kernel()

for n in (2048, 4096, 8192):
    ix = np.arange(n)
    T = np.sin(ix / 17.0) + 0.4 * np.sin(ix / 53.0) + 0.02 * np.cos(ix / 7.0)
    m = 50
    ref = stumpy.stump(T, m=m)[:, 0].astype(float)
    P, I, IL, IR = kernel.sliding_profile(T, m, driver="gpu")
    ok = np.isfinite(ref) & np.isfinite(P)
    d = np.abs(P[ok] - ref[ok])
    big = np.where(ok)[0][d > 1e-3]
    print(f"n={n}: max {d.max():.4f} | rows over 1e-3: {len(big)} of {ok.sum()} | "
          f"p99 {np.percentile(d, 99):.2e} | median {np.median(d):.2e}")
    if len(big):
        i = int(big[np.argmax(d[big])])
        w = T[i:i + m]
        print(f"   worst row {i}: ours {P[i]:.4f} ref {ref[i]:.4f} | window std {w.std():.6f} | "
              f"neighbour {I[i]}")
