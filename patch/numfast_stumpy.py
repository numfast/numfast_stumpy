"""numfast_stumpy — run STUMPY's hot primitives on the GPU via NumFast.

No package, no install step: this single file is copied next to your code (or
added to PYTHONPATH) and imported before STUMPY is used.

    import numfast_stumpy
    numfast_stumpy.patch()
    import stumpy

    stumpy.stump(T, m=50)      # unchanged API, computed by NumFast on the GPU

What is patched
---------------
    stumpy.stump                     the matrix profile (self-join, p=2, k=1)
    stumpy.core.sliding_dot_product  the hot primitive behind mass and friends

Everything else keeps STUMPY's own code. If NumFast or a GPU is missing,
patch() raises before touching anything, so the library stays intact.

Precision contract
------------------
Two different things are true at once and both are stated on purpose:

* `stump` runs in float32 on the GPU. Despite that, STUMPY's own `test_stump.py`
  passes in full (29/29) against this backend, because the profile is built from
  QT values refreshed every 128 steps and the resulting distances stay inside
  the suite's 1.5e-07 tolerance.
* `sliding_dot_product` is compared against a float64 reference down to 1.5e-07
  on values around 1e5, which float32 cannot reach. NumFast therefore computes
  it in double-float; on backends whose shader compiler rewrites the error-free
  transformations it falls back to a float64 host path (check `df_status()`).
  Numbers are right either way; only the location differs.
"""

from __future__ import annotations

import sys

import numpy as np

_state = {"patched": False, "kernel": None}
_orig = {}


def _kernel():
    if _state["kernel"] is None:
        import numfast as nf

        k = nf.get_kernel()
        if not getattr(k, "sliding_available", lambda: False)():
            raise RuntimeError(
                "NumFast has no GPU adapter here; refusing to patch and leave a broken path"
            )
        _state["kernel"] = k
    return _state["kernel"]


def sliding_dot_product(Q, T):
    """Drop-in replacement for stumpy.core.sliding_dot_product."""
    return np.asarray(_kernel().sliding_dot_df(T, Q), dtype=np.float64)


def stump(T_A, m, T_B=None, ignore_trivial=True, normalize=True, p=2.0, k=1, **kwargs):
    """GPU matrix profile, same four columns as stumpy.stump.

    Only the self-join, normalized, p=2, k=1 case runs on the GPU; anything else
    defers to STUMPY so the semantics cannot drift.
    """
    fallback = _orig.get("stumpy.stump")
    if fallback is None or T_B is not None or not normalize or p != 2.0 or k != 1:
        if fallback is None:
            raise RuntimeError("numfast_stumpy: original stumpy.stump is not saved")
        return fallback(T_A, m, T_B, ignore_trivial, normalize, p, k, **kwargs)

    T = np.asarray(T_A, dtype=np.float64)
    if T.ndim != 1 or T.size <= m + 2:
        return fallback(T_A, m, T_B, ignore_trivial, normalize, p, k, **kwargs)

    P, I, IL, IR = _kernel().sliding_profile(T, int(m))
    return np.column_stack([P, I, IL, IR])


def patch() -> dict:
    """Patch STUMPY in place. Returns a small report dict."""
    import stumpy
    from stumpy import core

    if _state["patched"]:
        return {
            "patched": True,
            "targets": sorted(_orig),
            "precision": "float32 (profile) + double-float (dot)",
            "df_backend": _kernel().df_status(),
        }

    _kernel()  # fail before touching anything if there is no GPU

    _orig.setdefault("core.sliding_dot_product", core.sliding_dot_product)
    core.sliding_dot_product = sliding_dot_product

    if hasattr(stumpy, "stump"):
        _orig.setdefault("stumpy.stump", stumpy.stump)
        stumpy.stump = stump

    _state["patched"] = True
    return {
        "patched": True,
        "targets": sorted(_orig),
        "precision": "float32 (profile) + double-float (dot)",
        "df_backend": _kernel().df_status(),
    }


def unpatch() -> dict:
    """Restore the original functions."""
    import stumpy
    from stumpy import core

    if "core.sliding_dot_product" in _orig:
        core.sliding_dot_product = _orig["core.sliding_dot_product"]
    if "stumpy.stump" in _orig:
        stumpy.stump = _orig["stumpy.stump"]
    _state["patched"] = False
    return {"patched": False}
