#!/usr/bin/env python3
"""Hotspot F1 on the image grid, with the rasterisation map built once per design.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import RegularGridInterpolator as RGI
from scipy.interpolate import LinearNDInterpolator

RASTER_N = 256


class RasterScorer:
    """Node values -> hotspot F1 against a fixed rasterised oracle."""

    def __init__(self, ut, x, y, n=RASTER_N):
        self.n = n
        X = np.linspace(x.min(), x.max(), n)
        Y = np.linspace(y.min(), y.max(), n)
        gx, gy = np.meshgrid(X, Y, indexing="ij")
        self.q = np.stack([gx.ravel(), gy.ravel()], 1)
        ux, uy = np.unique(x), np.unique(y)
        self.lattice = len(ux) * len(uy) == len(ut)
        if self.lattice:
            self.ux, self.uy = ux, uy
            self.ix = np.searchsorted(ux, x)
            self.iy = np.searchsorted(uy, y)
            self.mode = "lattice"
        else:
            from scipy.spatial import Delaunay, cKDTree
            pts = np.stack([x, y], 1)
            self.tri = Delaunay(pts)
            # query points are fixed, so the nearest-neighbour fallback is an index map
            self.nn = cKDTree(pts).query(self.q)[1]
            self.mode = "scatter"
        self.oracle = self.raster(ut)
        self.tau = 0.9 * float(self.oracle.max())
        self.gt = self.oracle > self.tau

    def raster(self, vals):
        if self.lattice:
            lat = np.zeros((len(self.ux), len(self.uy)))
            lat[self.ix, self.iy] = vals
            f = RGI((self.ux, self.uy), lat, method="cubic",
                    bounds_error=False, fill_value=None)
            return f(self.q).reshape(self.n, self.n)
        g = LinearNDInterpolator(self.tri, vals)(self.q)
        bad = np.isnan(g)
        if bad.any():
            g = np.where(bad, vals[self.nn], g)
        return g.reshape(self.n, self.n)

    def f1(self, up):
        """F1 of the prediction's hotspots against the oracle's, tau from the oracle."""
        bp = self.raster(up) > self.tau
        tp = float((bp & self.gt).sum())
        fp = float((bp & ~self.gt).sum())
        fn = float((~bp & self.gt).sum())
        return 2 * tp / max(2 * tp + fp + fn, 1e-9)
