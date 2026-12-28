"""ICCAD 2023 hidden testcases: golden IR-drop maps, rasterisation and F1."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import RegularGridInterpolator as RGI

from mggo.config import ROOT

CONTEST_GT = ROOT / "data/normalized/contest_real/test_hidden"
SHIFT = 5          # pixels searched when registering a raster onto the golden map

ICCAD = ["testcase7", "testcase8", "testcase9", "testcase10", "testcase13",
         "testcase14", "testcase15", "testcase16", "testcase19", "testcase20"]


def f1(pred, gt):
    tau = 0.9 * float(gt.max())
    bp, bt = pred > tau, gt > tau
    tp = float((bp & bt).sum()); fp = float((bp & ~bt).sum()); fn = float((~bp & bt).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1e-9)


def shift(a, dr, dc):
    out = np.empty_like(a)
    sr = np.clip(np.arange(a.shape[0]) - dr, 0, a.shape[0] - 1)
    sc = np.clip(np.arange(a.shape[1]) - dc, 0, a.shape[1] - 1)
    out[:] = a[np.ix_(sr, sc)]
    return out


def rasterise(vals, x, y, xall, yall, H, W):
    ux, uy = np.unique(x), np.unique(y)
    lat = np.zeros((len(ux), len(uy)))
    lat[np.searchsorted(ux, x), np.searchsorted(uy, y)] = vals
    X = np.linspace(xall.min(), xall.max(), H)
    Y = np.linspace(yall.min(), yall.max(), W)
    gx, gy = np.meshgrid(X, Y, indexing="ij")
    f = RGI((ux, uy), lat, method="cubic", bounds_error=False, fill_value=None)
    return f(np.stack([gx.ravel(), gy.ravel()], 1)).reshape(H, W)
