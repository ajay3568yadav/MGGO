#!/usr/bin/env python3
"""Single-channel multigrid V-cycle, used as the classical arm of the ablation.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _mm(csr, x):
    return torch.sparse.mm(csr, x)


class CODA(nn.Module):
    """One-channel V-cycle preconditioner with flexible CG, optionally learned.

    The smoother applies `n_smooth` Richardson steps with distinct step sizes. With
    `learn`, a small network maps pooled per-level features to a Chebyshev band edge
    and bounded per-step deviations, and a learned gain scales the coarse
    correction.
    """

    def __init__(self, in_dim=7, hidden=32, n_smooth=2, anchor=0.9,
                 anchor_gain=0.5, learn=True, cheby=False, cheby_lo=0.15):
        super().__init__()
        self.n_smooth = n_smooth
        self.anchor = anchor
        self.anchor_gain = anchor_gain
        self.learn = learn
        self.cheby = cheby            # fixed (unlearned) Chebyshev smoother
        self.cheby_lo = cheby_lo      # smoothing band = [cheby_lo*lmax, lmax]
        self.lo_min, self.lo_max = 0.05, 0.15    # learned band-edge range (mid=0.10)
        self.anchor_dev = 0.35                    # per-step deviation from Chebyshev
        # per-level head: level summary -> [band-edge logit, per-step log-deviations].
        # Zero init, so the untrained smoother is Chebyshev with lo = 0.10.
        self.enc = nn.Sequential(
            nn.Linear(in_dim + 2, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1 + n_smooth),
        )
        nn.init.zeros_(self.enc[-1].weight)
        nn.init.zeros_(self.enc[-1].bias)
        self.gain_raw = nn.Parameter(torch.zeros(1))
        self._reg = 0.0               # accumulates deviation penalty during steps()

    def coarse_gain(self):
        if not self.learn:
            return 1.0
        return 1.0 + self.anchor_gain * torch.tanh(self.gain_raw)

    def _cheby_steps(self, lmax, lo):
        """Chebyshev-Richardson step sizes for the band [lo*lmax, lmax], as a tensor.

        The steps are 1/c_i, with c_i the n_smooth Chebyshev nodes of the band. `lo` may
        be a differentiable tensor.
        """
        import math
        b = max(float(lmax), 1e-6)
        a = lo * b
        d = self.n_smooth
        cs = [0.5 * (a + b) + 0.5 * (b - a) * math.cos(math.pi * (2 * i - 1) / (2 * d))
              for i in range(1, d + 1)]
        if torch.is_tensor(a):
            return torch.stack([1.0 / c.clamp_min(1e-12) for c in cs])
        return torch.tensor([1.0 / max(c, 1e-12) for c in cs])

    def steps(self, levels):
        """Per-level tensors of `n_smooth` Richardson step sizes.

        Fixed Chebyshev if `cheby`; else, if `learn`, Chebyshev with a learned band edge
        and per-step deviations; else the constant 4/(3*lmax).
        """
        import math
        out = []; self._reg = 0.0
        for L in levels:
            lmax = float(L.get("lmax", 1.0))
            base = 4.0 / (3.0 * max(lmax, 1e-6))
            if self.cheby:
                out.append(self._cheby_steps(lmax, self.cheby_lo).to(
                    L["feat"].device, L["feat"].dtype))
                continue
            if self.learn:
                f = L["feat"]
                summ = torch.cat([
                    f.mean(0),
                    torch.tensor([math.log10(max(L["n"], 2)) / 6.0, base],
                                 device=f.device, dtype=f.dtype),
                ], 0)
                raw = self.enc(summ)                          # [1+deg]
                lo = self.lo_min + (self.lo_max - self.lo_min) * torch.sigmoid(raw[0])
                taus = self._cheby_steps(lmax, lo).to(f.device, f.dtype)
                dev = self.anchor_dev * torch.tanh(raw[1:])   # [deg] per-step deviation
                theta = taus * torch.exp(dev)
                self._reg = self._reg + (raw[1:] ** 2).mean() + raw[0] ** 2 * 0.1
                out.append(theta)
            else:
                out.append(torch.full((self.n_smooth,), base,
                                      device=L["feat"].device, dtype=L["feat"].dtype))
        return out

    def _smooth(self, Ah, x, rhs, theta):
        for i in range(self.n_smooth):
            x = x + theta[i] * (rhs - _mm(Ah, x))
        return x

    def vcycle(self, levels, k, rhs, steps):
        L = levels[k]; Ah = L["Ahat"]["csr"]; th = steps[k]; K = len(levels)
        if k == K - 1:
            if L.get("Ainv") is not None:
                return torch.matmul(L["Ainv"], rhs)          # exact coarse solve
            return self._smooth(Ah, torch.zeros_like(rhs), rhs, th)
        x = self._smooth(Ah, torch.zeros_like(rhs), rhs, th)
        nxt = levels[k + 1]
        r = rhs - _mm(Ah, x)
        rc = _mm(nxt["PT"], r)
        xc = self.vcycle(levels, k + 1, rc, steps)
        x = x + self.coarse_gain() * _mm(nxt["P"], xc)
        x = self._smooth(Ah, x, rhs, th)
        return x

    def forward(self, levels, b_hat, m=8, omega=None, return_trace=False):
        """Flexible CG (PR+) with one V-cycle as preconditioner. b_hat: [n] or [n,1].

        `omega` is the step list from steps(), computed if None. Returns x [n,1] and,
        with return_trace, the energy after each iteration.
        """
        if omega is None:
            omega = self.steps(levels)
        A0 = levels[0]["Ahat"]["csr"]
        b = b_hat.reshape(-1, 1)
        x = torch.zeros_like(b)
        r = b.clone()                                        # x0 = 0
        z = self.vcycle(levels, 0, r, omega)
        p = z.clone()
        rz = (r * z).sum()
        energies = []
        for _ in range(m):
            Ap = _mm(A0, p)
            alpha = rz / (p * Ap).sum().clamp_min(1e-30)
            x = x + alpha * p
            r = r - alpha * Ap
            z_new = self.vcycle(levels, 0, r, omega)
            beta = ((r * (z_new - z)).sum() / rz.clamp_min(1e-30)).clamp_min(0.0)
            p = z_new + beta * p
            rz = (r * z_new).sum()
            z = z_new
            if return_trace:
                E = 0.5 * (x * _mm(A0, x)).sum() - (b * x).sum()
                energies.append(E)
        return (x, energies) if return_trace else x


def cast_levels(item, dtype):
    """Cast the hierarchy tensors in `item` to `dtype`, in place."""
    for L in item["levels"]:
        c = L["Ahat"]["csr"]
        L["Ahat"]["csr"] = torch.sparse_csr_tensor(
            c.crow_indices(), c.col_indices(), c.values().to(dtype), size=c.shape)
        L["feat"] = L["feat"].to(dtype)
        for key in ("P", "PT"):
            if key in L and L[key] is not None:
                s = L[key]
                L[key] = torch.sparse_csr_tensor(
                    s.crow_indices(), s.col_indices(), s.values().to(dtype), size=s.shape)
        if L.get("Ainv") is not None:
            L["Ainv"] = L["Ainv"].to(dtype)
    for k in ("b_hat", "x_hat", "dinv_sqrt"):
        item[k] = item[k].to(dtype)
    return item
