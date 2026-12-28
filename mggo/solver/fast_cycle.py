#!/usr/bin/env python3
"""V-cycle with every operator on its fastest sparse layout.

Same operator and weights as the low-rank cycle.
"""
from __future__ import annotations

import numpy as np
import torch

from mggo.solver.sell_cycle import SellCycle
from mggo.solver import sell_kernels as k2

import os

_DT = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
# Storage precision of the operator values and of the per-node weights. Weights
# multiply the residual directly, so they have their own switch (MGGO_WDTYPE,
# defaulting to MGGO_VDTYPE).
VDTYPE = _DT[os.environ.get("MGGO_VDTYPE", "fp32")]
WDTYPE = _DT[os.environ.get("MGGO_WDTYPE", os.environ.get("MGGO_VDTYPE", "fp32"))]
DROP = float(os.environ.get("MGGO_DROP", "0"))   # relative drop tolerance on A_hat
# Rescale the smoothing step of a design whose learned sweep amplifies error
# (MGGO_STAB=0 disables). The trigger sits above 1 because a sweep with spectral
# radius slightly above 1 can still be part of a contracting V-cycle.
STAB = float(os.environ.get("MGGO_STAB", "1"))            # 0 disables the check
RHO_TRIGGER = float(os.environ.get("MGGO_RHO_TRIGGER", "1.10"))  # rescale above this radius
LMAX_REF = float(os.environ.get("MGGO_LMAX_REF", "1.2"))         # rescale target
PAD_RATIO = 1.6          # switch to k-major once padded ELL reads >1.6x the nonzeros
WIDE_DEG = 12            # ... or once its serial k-loop is long enough to be latency-bound
MIN_ROWS = 4096          # below this the k-major kernel cannot fill the device
MIN_NNZ = 150_000        # ... and below this the operator is at the launch floor either
                         # way, where the k-major kernel's extra per-block setup loses
SELL_FLOOR_ROWS = 2048   # operators without an ELL handle would otherwise
                         # run on cuSPARSE, so from this many rows they go
                         # k-major even if small
TARGET_BLOCKS = 1500     # enough blocks to keep all SMs busy


def choose_cfg(n_rows, meandeg, maxdeg=None):
    """(BM, BK, num_warps) for the k-major kernel, from the operator's shape.

    BM sets the block count (n_rows / BM) and BK the loop trip count (slice K / BK):
    too few blocks leave the device idle, too many trips make it latency-bound.
    """
    BM = 128 if n_rows >= 100_000 else (16 if (n_rows < 40_000 and meandeg >= 30) else 64)
    while BM > 16 and n_rows / BM < TARGET_BLOCKS / 4:
        BM //= 2
    K = maxdeg if maxdeg else meandeg
    BK = 4
    while BK < 32 and K / BK > 8:
        BK *= 2
    return BM, BK, (4 if BM >= 64 else 2)


def _into(got, out):
    """Copy a fallback path's freshly allocated result into `out`, if one was given.

    The sliced-ELL and cuSPARSE fallbacks allocate, while the buffer ping-pong in
    __call__ relies on the result being in `out`.
    """
    if out is None or got is out:
        return got
    out.copy_(got)
    return out


FP16_RANGE = 1e-4        # min/max nonzero magnitude below which values stay fp32


def _vdtype_for(csr):
    """VDTYPE if the operator's nonzeros fit its range, else fp32.

    Galerkin and transfer operators can have tiny entries that fp16 would flush to
    zero, which hurts convergence, so this is checked per operator.
    """
    if VDTYPE is torch.float32:
        return torch.float32
    v = csr.values().abs()
    nz = v[v > 0]
    if nz.numel() == 0:
        return torch.float32
    if float(nz.min() / nz.max()) < FP16_RANGE:
        return torch.float32
    return VDTYPE


def _stats(csr):
    d = csr.crow_indices().diff()
    if d.numel() == 0:
        return 0.0, 0
    return float(d.float().mean()), int(d.max())


class FastCycle(SellCycle):
    """Same operator and same weights as LowRankCycle; faster layouts underneath."""

    @classmethod
    def from_lowrank(cls, lr):
        self = cls.__new__(cls)
        self.__dict__.update(lr.__dict__)
        # The __dict__ copy shares the parent's lists, and filtering assigns into
        # ellA, so copy the containers to leave `lr` untouched.
        self.ellA = list(self.ellA)
        self.ellPT = list(self.ellPT)
        self.ellP = list(self.ellP)
        self.W = list(self.W)
        self.RW = list(self.RW)
        self.PW = list(self.PW)
        lv, K = self.levels, self.K
        # f2A, f2PT, f2P[k] = (sell2 handle, cfg), or None for the ELL/cuSPARSE path
        self.f2A = [None] * K
        self.f2PT = [None] * K
        self.f2P = [None] * K
        self.sellA = [None] * K            # the parent's fields stay defined and unused
        self.sellPT = [None] * K
        self.sellP = [None] * K
        if DROP > 0:
            self._filter(DROP)
        for k in range(K):
            self.f2A[k] = self._pick(self.ellA[k][0], self.ellA[k][1], int(lv[k]["n"]))
        for k in range(1, K):
            self.f2PT[k] = self._pick(self.ellPT[k][0], self.ellPT[k][1],
                                      int(lv[k]["n"]))
            self.f2P[k] = self._pick(self.ellP[k][0], self.ellP[k][1],
                                     int(lv[k - 1]["n"]))
        if WDTYPE is not torch.float32:
            self._cast_weights(WDTYPE)
        self._alloc()
        if STAB > 0:
            self.stabilise()
        return self

    @torch.no_grad()
    def stabilise(self, probes=8):
        """Rescale the smoothing step if a level's learned sweep amplifies error.

        The sweep x <- x + W (rhs - A_hat x) is stable only if the learned step suits
        the level's spectrum. Its spectral radius is estimated by `probes` power
        iterations for every level and every slot of the first cycle. If none exceeds
        RHO_TRIGGER, nothing changes. Otherwise every level is scaled by
        min(1, LMAX_REF / lambda_max), because the coarse correction couples levels.

        Returns the per-level scale factors; the measured radius is in self.sweep_rho.
        """
        self.stab = [1.0] * max(self.K - 1, 0)
        worst = 0.0
        for k in range(self.K - 1):
            n = int(self.levels[k]["n"])
            for up in (False, True):
                for sm in range(self.mg.n_smooth):
                    slot = self.mg._slot(0, up, sm)
                    v = torch.randn(n, self.r, device=self.buf_x[k].device,
                                    dtype=self.dt)
                    v = v / v.norm().clamp_min(1e-30)
                    zero = torch.zeros_like(v)
                    r_ = 1.0
                    for _ in range(probes):
                        w = self._smooth(v, zero, k, slot)
                        r_ = float(w.norm())
                        if not np.isfinite(r_) or r_ == 0.0:
                            break
                        v = w / r_
                    worst = max(worst, r_ if np.isfinite(r_) else float("inf"))
        self.sweep_rho = worst
        if worst <= RHO_TRIGGER:
            return self.stab                     # nothing amplifies: no-op
        for k in range(self.K - 1):
            lm = float(self.levels[k]["lmax"]) if "lmax" in self.levels[k] else 1.0
            sc = min(1.0, LMAX_REF / max(lm, 1e-9))
            if sc < 1.0:
                self.W[k] = {s_: w * sc for s_, w in self.W[k].items()}
            self.stab[k] = sc
        return self.stab

    @staticmethod
    def _pick(ell, csr, n_rows):
        """k-major sliced ELL handle and kernel config, or None to keep the parent's path.

        Chosen when padded ELL would mostly read padding (maximum degree well above the
        mean) or has a long serial k-loop, for operators large enough to benefit.
        """
        md, mx = _stats(csr)
        small = n_rows < MIN_ROWS or int(csr.values().numel()) < MIN_NNZ
        if small and ell is not None:
            return None            # too small to be worth it, and ELL is available
        if small and n_rows < SELL_FLOOR_ROWS:
            return None            # too few rows to fill even one wave of blocks
        wide = mx >= WIDE_DEG                             # long k-loop: tiling wins
        padded = mx > PAD_RATIO * max(md, 1e-9)           # ELL reads mostly padding
        if ell is not None and not (wide or padded):
            return None                                  # narrow and tight: ELL wins
        cfg = choose_cfg(n_rows, md, mx)
        se = k2.build_sell2(csr, n_rows, cfg[0], vdtype=_vdtype_for(csr))
        if se is None:
            return None
        return se, (cfg[1], cfg[2], 3)

    def _filter(self, tau):
        """Sparsify every level operator and rebuild its ELL handle.

        Only the operator the cycle applies is filtered. The levels' own matrices are
        left as they are, so an outer solver still works on the exact system.
        """
        from mggo.solver.kernels import build_ell_torch
        self.dropped = 0
        for k in range(self.K):
            csr = self.ellA[k][1]
            new, nd = k2.filter_csr(csr, tau)
            if nd == 0:
                continue
            self.dropped += nd
            self.ellA[k] = (build_ell_torch(new, int(self.levels[k]["n"])), new)

    def _cast_weights(self, dt):
        """Cast per-node weights to `dt` on levels served by the k-major kernels."""
        self.W = [{s: w.to(dt) for s, w in d.items()} if self.f2A[k] is not None else d
                  for k, d in enumerate(self.W)]
        self.RW = [w.to(dt) if (self.f2A[k] is not None and w is not None) else w
                   for k, w in enumerate(self.RW)]
        self.PW = [w.to(dt) if (k + 1 < self.K and self.f2P[k + 1] is not None
                                and w is not None) else w
                   for k, w in enumerate(self.PW)]

    def _alloc(self):
        """Allocate every buffer once; the shapes are fixed by the hierarchy.

        This avoids per-call allocation and pool growth during CUDA-graph capture.
        """
        dev, dt = self.L[0].device, self.dt
        r, lv = self.r, self.levels
        self.buf_x = [torch.zeros(int(l["n"]), r, device=dev, dtype=dt) for l in lv]
        self.buf_y = [torch.zeros(int(l["n"]), r, device=dev, dtype=dt) for l in lv]
        self.buf_rhs = [torch.zeros(int(l["n"]), r, device=dev, dtype=dt) for l in lv]
        self.buf_rw = [torch.zeros(int(l["n"]), r, device=dev, dtype=dt) for l in lv]
        self.buf_out = torch.zeros(int(lv[0]["n"]), device=dev, dtype=dt)

    # ------------------------------------------------------------------ operators
    def _smooth(self, a, rhs_a, k, slot, out=None):
        W = self.W[k][slot]
        f2 = self.f2A[k]
        if f2 is not None:
            return k2.smooth2(a, rhs_a, W, f2[0], f2[1], out=out)
        ell, csr = self.ellA[k]
        if ell is not None:
            from mggo.solver.kernels import fused_smooth_lr
            return fused_smooth_lr(a, rhs_a, W, ell, out=out)
        return _into(SellCycle._smooth(self, a, rhs_a, k, slot), out)

    def _resid(self, x, rhs, k, out=None):
        f2 = self.f2A[k]
        if f2 is not None:
            return k2.smooth2(x, rhs, self.RW[k], f2[0], f2[1], resid=True, out=out)
        from mggo.solver.kernels import fused_resid_lr
        from mggo.solver.sell import sell_resid_lr
        ell, csr = self.ellA[k]
        if ell is not None:
            return fused_resid_lr(x, rhs, self.RW[k], ell, out=out)
        if self.sellA[k] is not None:
            got = sell_resid_lr(x.contiguous(), rhs.contiguous(), self.RW[k],
                                self.sellA[k])
        else:
            got = self._apply_W(self.RW[k], rhs - torch.sparse.mm(csr, x))
        return _into(got, out)

    def _restrict(self, k, rw, nout, out=None):
        f2 = self.f2PT[k]
        if f2 is not None:
            return k2.spmm2(f2[0], rw, nout, f2[1], out=out)
        from mggo.solver.kernels import ell_spmm
        if self.ellPT[k][0] is not None:
            return ell_spmm(self.ellPT[k][0], rw, nout, out=out)
        return _into(self._spmm_k(None, self.sellPT[k], self.ellPT[k][1], rw, nout), out)

    def _prolong(self, k, xf, xc, out=None):
        """xf + PW (P xc); k indexes the COARSE level, PW lives on the fine one."""
        f2 = self.f2P[k]
        if f2 is not None:
            return k2.prolong2(xf, xc, self.PW[k - 1], f2[0], f2[1], out=out)
        from mggo.solver.kernels import fused_prolong_lr
        from mggo.solver.sell import sell_prolong_lr
        ellp, csrp = self.ellP[k]
        if ellp is not None:
            return fused_prolong_lr(xf, xc, self.PW[k - 1], ellp, out=out)
        if self.sellP[k] is not None:
            return _into(sell_prolong_lr(xf.contiguous(), xc.contiguous(),
                                         self.PW[k - 1], self.sellP[k]), out)
        pc = torch.sparse.mm(csrp, xc.contiguous())
        return _into(xf + self._apply_W(self.PW[k - 1], pc), out)

    def __call__(self, b):
        """The same V-cycle, run out of the preallocated buffers. b: (n,) -> (n,).

        `xs` ping-pongs between buf_x and buf_y so that each smoothing sweep stays
        out-of-place (the kernel reads x while writing out) without allocating.
        The returned tensor is a reused buffer; clone it to keep it.
        """
        from mggo.solver.sell import fused_lift, fused_head
        mg, lv, K = self.mg, self.levels, self.K
        bflat = b.reshape(-1)
        scale = torch.linalg.vector_norm(bflat).clamp_min(1e-20)
        a0 = self.buf_rhs[0]
        fused_lift(bflat, self.L[0], scale.reciprocal(), out=a0)
        cur = self.buf_x[0].zero_()
        for cyc in range(mg.n_cycles):
            xs = [None] * K
            xs[0] = cur
            for k in range(K - 1):
                other = self.buf_y[k] if xs[k] is self.buf_x[k] else self.buf_x[k]
                for s in range(mg.n_smooth):
                    xs[k] = self._smooth(xs[k], self.buf_rhs[k], k,
                                         mg._slot(cyc + self.slot_cycle, False, s),
                                         out=other)
                    other = self.buf_y[k] if xs[k] is self.buf_x[k] else self.buf_x[k]
                rw = self._resid(xs[k], self.buf_rhs[k], k, out=self.buf_rw[k])
                self._restrict(k + 1, rw, int(lv[k + 1]["n"]),
                               out=self.buf_rhs[k + 1])
                xs[k + 1] = self.buf_x[k + 1].zero_()
            torch.matmul(lv[K - 1]["Ainv"], self.buf_rhs[K - 1], out=self.buf_y[K - 1])
            xs[K - 1] = self.buf_y[K - 1]
            for k in range(K - 2, -1, -1):
                other = self.buf_y[k] if xs[k] is self.buf_x[k] else self.buf_x[k]
                xs[k] = self._prolong(k + 1, xs[k], xs[k + 1], out=other)
                other = self.buf_y[k] if xs[k] is self.buf_x[k] else self.buf_x[k]
                for s in range(mg.n_smooth):
                    xs[k] = self._smooth(xs[k], self.buf_rhs[k], k,
                                         mg._slot(cyc + self.slot_cycle, True, s),
                                         out=other)
                    other = self.buf_y[k] if xs[k] is self.buf_x[k] else self.buf_x[k]
            cur = xs[0]
        return fused_head(cur, self.H[0], scale * mg.out_scale, out=self.buf_out)

    def layout_report(self):
        out = []
        for k in range(self.K):
            lay = ("SELL2" if self.f2A[k] is not None else
                   "ELL" if self.ellA[k][0] is not None else "cuSPARSE")
            out.append((k, int(self.levels[k]["n"]), lay))
        return out
