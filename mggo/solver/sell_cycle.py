#!/usr/bin/env python3
"""V-cycle that dispatches each level to padded ELL, sliced ELL or CSR.
"""
from __future__ import annotations

import torch

from mggo.solver.lowrank import LowRankCycle
from mggo.solver.kernels import fused_smooth_lr, fused_resid_lr, fused_prolong_lr, ell_spmm
from mggo.solver.sell import (maybe_sell, sell_spmm, sell_smooth_lr, sell_resid_lr,
                       sell_prolong_lr, fused_lift, fused_head)


class SellCycle(LowRankCycle):
    """Same operator, same weights; SELL fills the gap between ELL and cuSPARSE."""

    @classmethod
    def from_lowrank(cls, lr, autotune=True):
        """Wrap a built LowRankCycle, adding SELL where it is faster."""
        self = cls.__new__(cls)
        self.__dict__.update(lr.__dict__)
        lv = self.levels
        r = self.r
        # only operators without a padded-ELL form are candidates
        self.sellA = [None] * self.K
        for k in range(self.K):
            if self.ellA[k][0] is None:
                self.sellA[k] = maybe_sell(self.ellA[k][1], int(lv[k]["n"]))
        self.sellPT = [None] * self.K
        self.sellP = [None] * self.K
        for k in range(1, self.K):
            if self.ellPT[k][0] is None:
                self.sellPT[k] = maybe_sell(self.ellPT[k][1], int(lv[k]["n"]))
            if self.ellP[k][0] is None:
                self.sellP[k] = maybe_sell(self.ellP[k][1], int(lv[k - 1]["n"]))
        if autotune:
            self._autotune(r)
        return self

    @staticmethod
    def _t(f, reps=5):
        """Rough device time of f() in ms; inf if it fails."""
        try:
            for _ in range(2):
                f()
            torch.cuda.synchronize()
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            s.record()
            for _ in range(reps):
                f()
            e.record()
            torch.cuda.synchronize()
            return s.elapsed_time(e) / reps
        except Exception:
            return float("inf")

    def _autotune(self, r):
        """Drop every SELL handle that is not faster than the kernel it would replace."""
        lv = self.levels
        for k in range(self.K):
            se = self.sellA[k]
            if se is None:
                continue
            n = int(lv[k]["n"])
            csr = self.ellA[k][1]
            x = torch.zeros(n, r, device=se["val"].device, dtype=self.dt)
            rhs = torch.zeros_like(x)
            W = self.W[k][next(iter(self.W[k]))]
            t_sell = self._t(lambda: sell_smooth_lr(x, rhs, W, se))
            t_ref = self._t(lambda: x + self._apply_W(
                W, rhs - torch.sparse.mm(csr, x)))
            if not t_sell < t_ref:
                self.sellA[k] = None
        for k in range(1, self.K):
            for lst, hold, nout in ((self.sellPT, self.ellPT[k], int(lv[k]["n"])),
                                    (self.sellP, self.ellP[k], int(lv[k - 1]["n"]))):
                se = lst[k]
                if se is None:
                    continue
                csr = hold[1]
                xin = torch.zeros(csr.shape[1], r, device=se["val"].device,
                                  dtype=self.dt)
                t_sell = self._t(lambda: sell_spmm(se, xin, nout))
                t_ref = self._t(lambda: torch.sparse.mm(csr, xin))
                if not t_sell < t_ref:
                    lst[k] = None

    def layout_report(self):
        """Kernel used by each level operator, as (level, n, layout)."""
        out = []
        for k in range(self.K):
            lay = ("ELL" if self.ellA[k][0] is not None
                   else "SELL" if self.sellA[k] is not None else "cuSPARSE")
            out.append((k, int(self.levels[k]["n"]), lay))
        return out

    def _spmm_k(self, ell, sell, csr, x, nout):
        if ell is not None:
            return ell_spmm(ell, x.contiguous(), nout)
        if sell is not None:
            return sell_spmm(sell, x.contiguous(), nout)
        return torch.sparse.mm(csr, x.contiguous())

    def _smooth(self, a, rhs_a, k, slot):
        ell, csr = self.ellA[k]
        W = self.W[k][slot]
        if ell is not None:
            return fused_smooth_lr(a.contiguous(), rhs_a.contiguous(), W, ell)
        se = self.sellA[k]
        if se is not None:
            return sell_smooth_lr(a.contiguous(), rhs_a.contiguous(), W, se)
        res = rhs_a - torch.sparse.mm(csr, a)
        return a + self._apply_W(W, res)

    def __call__(self, b):
        mg, lv, K = self.mg, self.levels, self.K
        bflat = b.reshape(-1)
        scale = torch.linalg.vector_norm(bflat).clamp_min(1e-20)
        a0 = fused_lift(bflat, self.L[0], scale.reciprocal())
        a = torch.zeros_like(a0)
        for cyc in range(mg.n_cycles):
            rhs = [a0] + [None] * (K - 1)
            xs = [a] + [None] * (K - 1)
            for k in range(K - 1):
                for s in range(mg.n_smooth):
                    xs[k] = self._smooth(xs[k], rhs[k], k,
                                         mg._slot(cyc + self.slot_cycle, False, s))
                nk2 = lv[k + 1]["n"]
                ellk, csrk = self.ellA[k]
                sek = self.sellA[k]
                if ellk is not None:
                    rw = fused_resid_lr(xs[k].contiguous(), rhs[k].contiguous(),
                                        self.RW[k], ellk)
                elif sek is not None:
                    rw = sell_resid_lr(xs[k].contiguous(), rhs[k].contiguous(),
                                       self.RW[k], sek)
                else:
                    rw = self._apply_W(self.RW[k],
                                       rhs[k] - torch.sparse.mm(csrk, xs[k]))
                rhs[k + 1] = self._spmm_k(self.ellPT[k + 1][0], self.sellPT[k + 1],
                                          self.ellPT[k + 1][1], rw, nk2)
                xs[k + 1] = torch.zeros_like(rhs[k + 1])
            xs[K - 1] = torch.matmul(lv[K - 1]["Ainv"], rhs[K - 1])
            for k in range(K - 2, -1, -1):
                ellp, csrp = self.ellP[k + 1]
                sep = self.sellP[k + 1]
                if ellp is not None:
                    xs[k] = fused_prolong_lr(xs[k].contiguous(),
                                             xs[k + 1].contiguous(), self.PW[k], ellp)
                elif sep is not None:
                    xs[k] = sell_prolong_lr(xs[k].contiguous(),
                                            xs[k + 1].contiguous(), self.PW[k], sep)
                else:
                    pc = torch.sparse.mm(csrp, xs[k + 1].contiguous())
                    xs[k] = xs[k] + self._apply_W(self.PW[k], pc)
                for s in range(mg.n_smooth):
                    xs[k] = self._smooth(xs[k], rhs[k], k,
                                         mg._slot(cyc + self.slot_cycle, True, s))
            a = xs[0]
        return fused_head(a, self.H[0], scale * mg.out_scale)
