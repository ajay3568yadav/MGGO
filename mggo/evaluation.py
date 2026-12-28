#!/usr/bin/env python3
"""Checkpoint loading and the accuracy metrics (relative L2, max error, hotspot F1).
"""
from __future__ import annotations

import os

import numpy as np
import torch
from scipy.interpolate import RegularGridInterpolator as RGI
from scipy.interpolate import griddata

from mggo import features as _pt
from mggo.model import MGGO
from mggo.graph import N_FEAT
from mggo.config import CHECKPOINTS

RES = CHECKPOINTS
RASTER_N = 256          # image side for the raster metric
# A checkpoint is refused if its MGGO_COARSE setting differs from this
# process's, unless MGGO_EVAL_COARSE_MISMATCH=1.
_ALLOW_COARSE_MISMATCH = os.environ.get("MGGO_EVAL_COARSE_MISMATCH", "") not in ("", "0")

def f1_of(pred, gt):
    """Hotspot F1, threshold 0.9 * max(gt) applied to both (CFIRSTNET convention)."""
    tau = 0.9 * float(gt.max())
    bp, bt = pred > tau, gt > tau
    tp = float((bp & bt).sum()); fp = float((bp & ~bt).sum()); fn = float((~bp & bt).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1e-9)


def rasterise(vals, x, y, n=RASTER_N):
    """Device-layer node values -> (n x n image, mode).

    A full rectilinear lattice is interpolated cubically; other grids fall back to
    linear scattered interpolation (nearest outside the convex hull). Reference and
    prediction take the same branch for a given design.
    """
    ux, uy = np.unique(x), np.unique(y)
    X = np.linspace(x.min(), x.max(), n)
    Y = np.linspace(y.min(), y.max(), n)
    gx, gy = np.meshgrid(X, Y, indexing="ij")
    if len(ux) * len(uy) == len(vals):
        lat = np.zeros((len(ux), len(uy)))
        lat[np.searchsorted(ux, x), np.searchsorted(uy, y)] = vals
        f = RGI((ux, uy), lat, method="cubic", bounds_error=False, fill_value=None)
        return f(np.stack([gx.ravel(), gy.ravel()], 1)).reshape(n, n), "lattice"
    g = griddata(np.stack([x, y], 1), vals, (gx, gy), method="linear")
    if np.isnan(g).any():
        gn = griddata(np.stack([x, y], 1), vals, (gx, gy), method="nearest")
        g = np.where(np.isnan(g), gn, g)
    return g, "scatter"


def _metrics(name, n, up, ut, p, cs, res):
    rel = float(np.linalg.norm(up - ut) / max(np.linalg.norm(ut), 1e-300))
    mx = float(np.abs(up - ut).max())
    fn_ = f1_of(up, ut)
    d = np.load(p)
    free = cs["free"]
    lay, crd = d["layer"][free], d["coords"][free]
    m = lay == lay.min()
    try:
        g_or, mode = rasterise(ut[m], crd[m, 0], crd[m, 1])
        g_md, _ = rasterise(up[m], crd[m, 0], crd[m, 1])
        fr = f1_of(g_md, g_or)
    except Exception as e:
        fr, mode = float("nan"), f"fail:{type(e).__name__}"
    return dict(case=name, n=n, relL2=rel, maxErr=mx, f1_node=fn_, f1_raster=fr,
                resid=res, peak_ratio=float(up.max() / max(ut.max(), 1e-30)), mode=mode)


def load_arm(tag):
    """Load checkpoint `tag` and check its settings against this process.

    Returns ((model, checkpoint), None), or (None, reason) if it cannot be used.
    """
    f = RES / f"{tag}_best.pt"
    if not f.exists():
        f = RES / f"{tag}.pt"
    if not f.exists():
        return None, f"no checkpoint"
    ck = torch.load(f, map_location="cpu", weights_only=False)
    a = ck["args"]
    for k, cur in (("phys_feat", _pt._PHYS_FEAT), ("feat_norm", _pt._FEAT_NORM),
                   ("probe", _pt._PROBE), ("interp_err", _pt._INTERP_ERR)):
        if bool(a.get(k, False)) != bool(cur):
            return None, f"{k} ckpt={bool(a.get(k, False))} process={bool(cur)}"
    # a checkpoint without the key was trained with coarse="none"
    if a.get("coarse", "none") != _pt._COARSE and not _ALLOW_COARSE_MISMATCH:
        return None, (f"coarse ckpt={a.get('coarse','none')} process={_pt._COARSE}"
                      f"  (set MGGO_EVAL_COARSE_MISMATCH=1 to score anyway)")
    if "lmax_cap" in a and abs(a["lmax_cap"] - _pt._LMAX_CAP) > 1e-9:
        return None, f"lmax_cap ckpt={a['lmax_cap']} process={_pt._LMAX_CAP}"
    m = MGGO(in_dim=a.get("in_dim", N_FEAT), hidden=a["hidden"], channels=a["channels"],
             n_cycles=a["cycles"], n_smooth=a["smooth"],
             smooth_interp=a.get("smooth_interp", False),
             spec_norm=a.get("spec_norm", False),
             tie_cycles=a.get("tie_cycles", False),
             anchor=a.get("anchor", 0.0),
             coarse_smooth=(a.get("coarse", "none") == "smooth")).cuda()
    m.load_state_dict(ck["model"]); m.eval()
    return (m, ck), None
