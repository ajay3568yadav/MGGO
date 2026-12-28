#!/usr/bin/env python3
"""Stop the hierarchy at a size cap and solve the coarsest level directly.
"""
from __future__ import annotations

import torch


def coarse_inverse(L, dtype=None):
    """Dense inverse of a level's scaled operator, via float64 Cholesky (it is SPD).

    Returns None if the factorisation fails, which means the level is degenerate;
    do not substitute a pseudo-inverse.
    """
    csr = L["Ahat"]["csr"]
    try:
        A = csr.to_dense().double()
        Lf = torch.linalg.cholesky(A)
        del A
        inv = torch.cholesky_inverse(Lf)          # no identity right-hand side needed,
        del Lf                                    # which lowers peak memory
        return inv.to(dtype if dtype is not None else csr.dtype)
    except Exception:
        return None


def cut_index(levels, cap):
    """First level small enough to invert. Never the finest (that would be a direct
    solve, not a multigrid cycle) and never past the existing bottom."""
    for k in range(1, len(levels)):
        if int(levels[k]["n"]) <= cap:
            return k
    return len(levels) - 1


def truncate_levels(levels, cap=4096, reuse=True):
    """Return a shortened level list whose last entry carries an exact inverse.

    `reuse` keeps an inverse already attached at the cut level (by a previous call
    or features.to_device), so repeated calls on a cached hierarchy are free. The
    returned list shares tensors with the input.
    """
    k = cut_index(levels, cap)
    if k >= len(levels) - 1:
        return levels                                   # already as short as it gets
    L = levels[k]
    if not (reuse and L.get("Ainv") is not None):
        inv = coarse_inverse(L)
        if inv is None:
            return levels                               # degenerate: keep the full ladder
        L["Ainv"] = inv
    return levels[:k + 1]
