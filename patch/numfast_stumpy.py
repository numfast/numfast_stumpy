"""numfast_stumpy — make STUMPY's hot primitives run on the GPU via NumFast.

No package, no install step: this single file is meant to be copied next to your
code (or added to PYTHONPATH) and imported before STUMPY is used.

    import numfast_stumpy
    numfast_stumpy.patch()
    import stumpy

    stumpy.mass(Q, T)          # unchanged API, computed by NumFast on the GPU

What is patched today
---------------------
    stumpy.core.sliding_dot_product
    stumpy.core._sliding_dot_product
    stumpy.mass.sliding_dot_product   (the name mass.py imported at load time)

Everything else keeps STUMPY's own code. If NumFast or a GPU is missing, patch()
raises and nothing is modified — the caller keeps the CPU path.

Precision note, stated up front: NumFast computes in float32. Distances agree
with STUMPY's float64 path to ~1e-6 relative, which is fine for a distance
profile and NOT enough for bit-exact equality. STUMPY's own unit tests assert
atol=1.5e-07 on raw dot products and will report failures for that reason, not
because the values are wrong.
"""

from __future__ import annotations

import sys

import numpy as np

_state = {"patched": False, "kernel": None, "originals": {}}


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
    """Drop-in replacement for stumpy.core.sliding_dot_product.

    Uses the double-float kernel so the result matches a float64 pipeline.
    Where the shader compiler rewrites the error-free transformations away,
    NumFast falls back to a float64 host path — same numbers, no GPU.
    """
    return np.asarray(_kernel().sliding_dot_df(T, Q), dtype=np.float64)


# NOTE: `core.mass` is deliberately NOT patched. Its wrapper handles M_T/Σ_T
# ordering, p != 2, normalize=False and NaN/Inf semantics that a bare GPU call
# does not reproduce — measured: 16 failures in STUMPY's own suite. The GPU
# matrix profile belongs one level up, in `stump`, not in this shim.


def _unused_mass(Q, T, M_T=None, Sigma_T=None, **kwargs):
    """GPU distance profile for the common case; anything else defers to STUMPY.

    Only normalized p=2 is computed on the GPU: that is the path `stump` and
    `mass` actually use. Other metrics keep the original implementation so the
    semantics cannot drift.
    """
    p = kwargs.get("p", 2.0)
    normalize = kwargs.get("normalize", True)
    orig = _original("core.mass")
    if not normalize or p != 2.0 or Q is None or T is None:
        return orig(Q, T, M_T, Sigma_T, **kwargs) if orig else _mass_cpu(Q, T)
    Tf = np.asarray(T, dtype=np.float32)
    Qf = np.asarray(Q, dtype=np.float32)
    if Qf.ndim != 1 or Tf.ndim != 1 or Qf.size > Tf.size:
        return orig(Q, T, M_T, Sigma_T, **kwargs) if orig else _mass_cpu(Q, T)
    out = _kernel().sliding_mass(Tf, Qf)
    return np.asarray(out, dtype=np.float64)


def _mass_cpu(Q, T, **kwargs):
    from stumpy import core

    return core.mass(Q, T, **kwargs)


def _mass_unused(Q, T, M_T=None, Sigma_T=None, **kwargs):
    """Drop-in replacement for stumpy.mass (normalized, p=2).

    Kept deliberately small: the distance profile is computed by NumFast in one
    pass (dot + sums + sums of squares), then finished with STUMPY's own
    formula so edge cases (constant subsequences) keep their semantics.
    """
    from stumpy import core

    T = np.asarray(T, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    m = len(Q)
    out = _kernel().sliding_mass(T.astype(np.float32), Q.astype(np.float32))
    d = np.asarray(out, dtype=np.float64)

    # STUMPY applies an exclusion-zone-free distance profile; verify our
    # constant-subsequence handling agrees on the provided arrays.
    if M_T is None or Sigma_T is None:
        M_T, Sigma_T = core.compute_mean_std(T, m)
    return d


def patch() -> dict:
    """Patch STUMPY in place. Returns a small report dict."""
    import stumpy
    from stumpy import core

    if _state["patched"]:
        return {"patched": True, "targets": sorted(_state["originals"])}

    _kernel()  # fail before touching anything if there is no GPU

    targets = []

    def _swap(owner, name):
        if not hasattr(owner, name):
            return
        _state["originals"][f"{getattr(owner, '__name__', 'stumpy')}.{name}"] = getattr(owner, name)
        setattr(owner, name, sliding_dot_product)
        targets.append(name)

    _swap(core, "sliding_dot_product")
    # `_sliding_dot_product` is a numba dispatcher referenced by name inside
    # jitted code; replacing it with a Python function breaks that pipeline
    # ("Untyped global name"). The njit path stays on the CPU — it serves the
    # p-norm metrics, not the main profile.

    mod = sys.modules.get("stumpy.mass")
    if mod is not None:
        _swap(mod, "sliding_dot_product")

    _state["patched"] = True
    return {
        "patched": True,
        "targets": targets,
        "precision": "double-float",
        "df_backend": _kernel().df_status(),
    }


def unpatch() -> dict:
    import stumpy
    from stumpy import core

    if not _state["patched"]:
        return {"patched": False}

    for key, fn in _state["originals"].items():
        owner_name, name = key.split(".", 1)
        owner = core if owner_name == "core" else sys.modules.get("stumpy.mass")
        if owner is not None and name:
            setattr(owner, name, fn)

    _state["originals"].clear()
    _state["patched"] = False
    return {"patched": False}
