#!/usr/bin/env python3
"""Fold the learned channels of the V-cycle into per-node r x r matrices.
"""
from __future__ import annotations

import torch

from mggo.solver.kernels import (ell_spmm, fused_smooth_lr, fused_resid_lr,
                        fused_prolong_lr)


# --------------------------------------------------------------------------- basis
@torch.no_grad()
def fit_basis(mg, levels, enc, n_probe=6, rmax=8, seed=0):
    """Orthonormal channel basis Q (C, rmax) from the states a real apply visits.

    Runs the cycle on `n_probe` random right-hand sides and accumulates the per-node
    channel vectors of every level. Returns (Q, spectrum): the leading eigenvectors
    and the normalised eigenvalues, for choosing the rank.
    """
    C = mg.C
    dev = enc[0]["lift"].device
    g = torch.Generator(device=dev); g.manual_seed(seed)
    K = len(levels)
    acc = torch.zeros(C, C, dtype=torch.float64, device=dev)

    for t in range(n_probe):
        b = torch.randn(levels[0]["n"], device=dev, generator=g)
        B = b.unsqueeze(-1)
        scale = B.norm(dim=0, keepdim=True).clamp_min(1e-20)
        rhs0 = (B / scale).unsqueeze(-1) * enc[0]["lift"].unsqueeze(1)
        x = torch.zeros_like(rhs0)
        for cyc in range(mg.n_cycles):
            rhs = [rhs0] + [None] * (K - 1)
            xs = [x] + [None] * (K - 1)
            for k in range(K - 1):
                nk = levels[k]["n"]
                for s in range(mg.n_smooth):
                    xs[k] = mg._smooth(xs[k], rhs[k], levels[k]["Ahat"],
                                       enc[k]["omega"], mg._slot(cyc, False, s),
                                       levels[k].get("lmax", 1.0))
                    M = xs[k].reshape(nk, C).double()
                    acc += M.T @ M
                r_ = rhs[k] - torch.sparse.mm(
                    levels[k]["Ahat"]["csr"], xs[k].reshape(nk, C)).view(nk, 1, C)
                rw = r_ * enc[k]["rw"].unsqueeze(1)
                M = rw.reshape(nk, C).double(); acc += M.T @ M
                nk2 = levels[k + 1]["n"]
                rhs[k + 1] = torch.sparse.mm(
                    levels[k + 1]["PT"], rw.reshape(nk, C)).view(nk2, 1, C)
                xs[k + 1] = torch.zeros_like(rhs[k + 1])
            nc = levels[K - 1]["n"]
            xs[K - 1] = torch.matmul(levels[K - 1]["Ainv"],
                                     rhs[K - 1].reshape(nc, C)).view(nc, 1, C)
            M = xs[K - 1].reshape(nc, C).double(); acc += M.T @ M
            for k in range(K - 2, -1, -1):
                nk = levels[k]["n"]; nk2 = levels[k + 1]["n"]
                corr = torch.sparse.mm(
                    levels[k + 1]["P"], xs[k + 1].reshape(nk2, C)).view(nk, 1, C) \
                    * enc[k]["pw"].unsqueeze(1)
                xs[k] = xs[k] + corr
                for s in range(mg.n_smooth):
                    xs[k] = mg._smooth(xs[k], rhs[k], levels[k]["Ahat"],
                                       enc[k]["omega"], mg._slot(cyc, True, s),
                                       levels[k].get("lmax", 1.0))
                    M = xs[k].reshape(nk, C).double(); acc += M.T @ M
            x = xs[0]

    w, V = torch.linalg.eigh(acc)
    idx = torch.argsort(w, descending=True)
    w = w[idx].clamp_min(0); V = V[:, idx]
    spec = (w / w.sum().clamp_min(1e-300)).cpu()
    return V[:, :rmax].contiguous(), spec


def _mlp_trunk_and_final(seq, h):
    """Run an mlp() Sequential up to its last Linear; return (output, last layer).

    This lets encode_lowrank fold a projection into the last layer's weights.
    """
    x = h
    for layer in seq[:-1]:
        x = layer(x)
    return x, seq[-1]


@torch.no_grad()
def encode_lowrank(mg, levels, Q, slots_used, alpha=1.0, dtype=torch.float32):
    """Reduced-rank equivalent of `mg.encode(levels)` without the C-wide tensors.

    Each reduced quantity (Q^T lift, Q^T head, Q^T diag(rw) Q, Q^T diag(pw) Q and,
    for each s in `slots_used`, Q^T diag(omega_s) MIX_s^T Q) is linear in the raw
    output of an mlp, so the projection is folded into that mlp's final Linear
    layer. This needs anchor == 0: the tanh clamp used otherwise does not commute
    with the projection.

    Returns one dict per level: L, H (n, r); RW, PW (n, r, r); W {slot: (n, r, r)}.
    """
    C, r = mg.C, Q.shape[1]
    Qd = Q.double()
    use_anchor = float(getattr(mg, "anchor", 0.0)) > 0.0
    if use_anchor:
        raise ValueError("encode_lowrank requires anchor == 0 (see docstring); "
                         f"this model has anchor={float(mg.anchor)}")
    mix = mg.mix.detach().double()                          # (slots, C, C)
    spec = bool(getattr(mg, "spec_norm", False))
    Tqq = torch.einsum("ca,cb->cab", Qd, Qd).reshape(C, r * r)  # shared by rw, pw

    # The projection is fused in float64, then cast to `dtype` before it meets the
    # large (n, hidden) activation, which is never upcast (saves memory).
    def fused_linear(seq, h, Tflat):
        x_pre, last = _mlp_trunk_and_final(seq, h)
        Wf = (last.weight.detach().double().T @ Tflat).to(dtype)   # (hidden, r|r*r)
        bf = (last.bias.detach().double() @ Tflat).to(dtype)        # (r,) or (r*r,)
        return x_pre.to(dtype) @ Wf + bf

    out = []
    for L in levels:
        h = mg.enc(L["feat"], L["Ahat"])
        n = L["n"]
        Lr = fused_linear(mg.lift, h, Qd).view(n, r)
        Hr = fused_linear(mg.head, h, Qd).view(n, r)
        RWr = fused_linear(mg.restrict_w, h, Tqq).view(n, r, r)
        PWr = fused_linear(mg.prolong_w, h, Tqq).view(n, r, r)

        x_pre_om, last_om = _mlp_trunk_and_final(mg.omega, h)
        sc = max(float(L.get("lmax", 1.0)), 1e-6) if spec else 1.0
        Wdict = {}
        for s in slots_used:
            Ws = last_om.weight[s * C:(s + 1) * C, :].detach().double()   # (C, hidden)
            bs = last_om.bias[s * C:(s + 1) * C].detach().double()       # (C,)
            MQ = mix[s].T @ Qd                                            # (C, r)
            Tom = torch.einsum("ca,cb->cab", Qd, MQ).reshape(C, r * r)
            Wf = (Ws.T @ Tom).to(dtype)                                   # (hidden, r*r)
            bf = (bs @ Tom).to(dtype)                                     # (r*r,)
            Wdict[s] = ((x_pre_om.to(dtype) @ Wf + bf) * (alpha / sc)).view(n, r, r)
        out.append(dict(L=Lr, H=Hr, RW=RWr, PW=PWr, W=Wdict))
    return out


# ------------------------------------------------------------------- compressed form
class LowRankCycle:
    """The learned V-cycle with the channel dimension folded to rank r.

    Holds only per-node objects of size r or r*r. The build costs O(n C r^2) per
    level and is paid once per grid.
    """

    @classmethod
    def from_model(cls, mg, levels, Q, dtype=torch.float32, alpha=1.0, slot_cycle=0):
        """Build directly from the model, without calling mg.encode().

        encode()'s (n, slots, C) omega is large, and only a few slots are needed, at
        (r, r). Requires anchor == 0 (see encode_lowrank); otherwise equivalent to
        LowRankCycle(mg, levels, mg.encode(levels), Q) up to rounding.
        """
        self = cls.__new__(cls)
        self.mg, self.levels, self.r = mg, levels, Q.shape[1]
        self.slot_cycle = slot_cycle
        self.K = len(levels)
        self.dt = dtype
        nslots = mg.omega[-1].out_features // mg.C
        slots_used = self._slots_used(mg, nslots)
        reduced = encode_lowrank(mg, levels, Q, slots_used, alpha=alpha)
        self.Q = Q
        self.L = [r_["L"] for r_ in reduced]
        self.H = [r_["H"] for r_ in reduced]
        self.RW = [r_["RW"] for r_ in reduced]
        self.PW = [r_["PW"] for r_ in reduced]
        self.W = [r_["W"] for r_ in reduced]
        self.ellA = [(mg._ell_for(levels[k]["Ahat"], levels[k]["n"]),
                      levels[k]["Ahat"]["csr"]) for k in range(self.K)]
        self.ellPT = [None] * self.K
        self.ellP = [None] * self.K
        for k in range(1, self.K):
            self.ellPT[k] = (mg._ell_of(levels[k], "PT", levels[k]["PT"],
                                        levels[k]["n"]), levels[k]["PT"])
            self.ellP[k] = (mg._ell_of(levels[k], "P", levels[k]["P"],
                                       levels[k - 1]["n"]), levels[k]["P"])
        return self

    def __init__(self, mg, levels, enc, Q, dtype=torch.float32, alpha=1.0,
                 slot_cycle=0):
        """Project an existing `enc = mg.encode(levels)` onto the basis Q.

        alpha rescales every smoothing update: the weights were trained for a many-cycle
        iteration, whose best damping may differ from a preconditioner's. slot_cycle
        picks which trained cycle supplies the smoother weights.
        """
        self.mg, self.levels, self.r = mg, levels, Q.shape[1]
        self.slot_cycle = slot_cycle
        self.K = len(levels)
        self.dt = dtype
        C, r = mg.C, Q.shape[1]
        Qd = Q.double()
        self.Q = Q
        # Same weight convention as MGGO._smooth: with anchor > 0, the norm-bounded
        # mix and no lambda_max division; otherwise the raw mix, dividing omega by
        # lambda_max only under spec_norm.
        use_anchor = float(getattr(mg, "anchor", 0.0)) > 0.0
        mix = ((mg._mix_eff if (use_anchor and getattr(mg, "_mix_eff", None) is not None)
                else mg.mix)).detach().double()        # (slots, C, C)
        spec = bool(getattr(mg, "spec_norm", False)) and not use_anchor
        # per-level reduced weights
        self.L = []          # lift, (n, r)
        self.H = []          # head, (n, r)
        self.RW = []         # (n, r, r)
        self.PW = []         # (n, r, r)
        self.W = []          # per level: dict slot -> (n, r, r)
        for k in range(self.K):
            e = enc[k]
            self.L.append((e["lift"].double() @ Qd).to(dtype)
                          if "lift" in e else None)
            self.H.append((e["head"].double() @ Qd).to(dtype)
                          if "head" in e else None)
            self.RW.append(self._diag_sandwich(e["rw"].double(), Qd, Qd).to(dtype)
                           if "rw" in e else None)
            self.PW.append(self._diag_sandwich(e["pw"].double(), Qd, Qd).to(dtype)
                           if "pw" in e else None)
            om = e["omega"]                            # (n, slots, C), fp32
            sc = float(levels[k].get("lmax", 1.0)) if spec else 1.0
            sc = max(sc, 1e-6)
            wl = {}
            for s in self._slots_used(mg, om.shape[1]):
                # Q^T diag(omega_s / sc) MIX_s^T Q, with the level scale folded in.
                # Only the slots this cycle count visits are built, to save memory.
                MQ = (mix[s].T @ Qd)                   # (C, r)
                wl[s] = self._diag_sandwich(
                    om[:, s, :].double() * (alpha / sc), Qd, MQ).to(dtype)
            self.W.append(wl)
        # ELL handles for the operators and transfers, built once with the object
        self.ellA = [(mg._ell_for(levels[k]["Ahat"], levels[k]["n"]),
                      levels[k]["Ahat"]["csr"]) for k in range(self.K)]
        self.ellPT = [None] * self.K
        self.ellP = [None] * self.K
        for k in range(1, self.K):
            self.ellPT[k] = (mg._ell_of(levels[k], "PT", levels[k]["PT"],
                                        levels[k]["n"]), levels[k]["PT"])
            self.ellP[k] = (mg._ell_of(levels[k], "P", levels[k]["P"],
                                       levels[k - 1]["n"]), levels[k]["P"])

    def _slots_used(self, mg, nslots):
        """Slot indices that will be used, given n_cycles and the slot-cycle offset."""
        out = set()
        for cyc in range(mg.n_cycles):
            for up in (False, True):
                for s in range(mg.n_smooth):
                    j = mg._slot(cyc + self.slot_cycle, up, s)
                    if 0 <= j < nslots:
                        out.add(j)
        return sorted(out)

    @staticmethod
    def _diag_sandwich(d, Ql, Qr):
        """Q_l^T diag(d_i) Q_r for every node i -> (n, r, r), without forming diag."""
        # einsum over channels: (n,C),(C,rl),(C,rr) -> (n,rl,rr)
        return torch.einsum("nc,ca,cb->nab", d, Ql, Qr)

    @staticmethod
    def _spmm(op, x, nout):
        """SpMM with r columns. `op` is (ell, csr): padded ELL if the row degree allows
        it (kernels.ELL_MAX_DEG), otherwise cuSPARSE."""
        ell, csr = op
        if ell is not None:
            return ell_spmm(ell, x.contiguous(), nout)
        return torch.sparse.mm(csr, x.contiguous())

    def _apply_W(self, W, v):
        """Per-node r x r matrix times per-node r-vector.

        One broadcast multiply-reduce; torch.bmm over many tiny matrices is slower.
        """
        return (W * v.unsqueeze(1)).sum(-1)

    def _smooth(self, a, rhs_a, k, slot):
        """a <- a + W_slot (rhs_a - Ahat a), in the r-dimensional space.

        Fused kernel when the operator has a padded-ELL form, unfused otherwise.
        """
        ell, csr = self.ellA[k]
        if ell is not None:
            return fused_smooth_lr(a.contiguous(), rhs_a.contiguous(),
                                   self.W[k][slot], ell)
        res = rhs_a - torch.sparse.mm(csr, a)
        return a + self._apply_W(self.W[k][slot], res)

    def __call__(self, b):
        mg, lv, K, r = self.mg, self.levels, self.K, self.r
        B = b.reshape(-1, 1)
        scale = B.norm().clamp_min(1e-20)
        a0 = (B / scale) * self.L[0]                      # (n, r)
        a = torch.zeros_like(a0)
        for cyc in range(mg.n_cycles):
            rhs = [a0] + [None] * (K - 1)
            xs = [a] + [None] * (K - 1)
            for k in range(K - 1):
                for s in range(mg.n_smooth):
                    xs[k] = self._smooth(xs[k], rhs[k], k, mg._slot(cyc + self.slot_cycle, False, s))
                nk, nk2 = lv[k]["n"], lv[k + 1]["n"]
                ellk, csrk = self.ellA[k]
                if ellk is not None:
                    rw = fused_resid_lr(xs[k].contiguous(), rhs[k].contiguous(),
                                        self.RW[k], ellk)
                else:
                    rw = self._apply_W(
                        self.RW[k], rhs[k] - torch.sparse.mm(csrk, xs[k]))
                rhs[k + 1] = self._spmm(self.ellPT[k + 1], rw, nk2)
                xs[k + 1] = torch.zeros_like(rhs[k + 1])
            xs[K - 1] = torch.matmul(lv[K - 1]["Ainv"], rhs[K - 1])
            for k in range(K - 2, -1, -1):
                ellp, csrp = self.ellP[k + 1]
                if ellp is not None:
                    xs[k] = fused_prolong_lr(xs[k].contiguous(),
                                             xs[k + 1].contiguous(),
                                             self.PW[k], ellp)
                else:
                    pc = torch.sparse.mm(csrp, xs[k + 1].contiguous())
                    xs[k] = xs[k] + self._apply_W(self.PW[k], pc)
                for s in range(mg.n_smooth):
                    xs[k] = self._smooth(xs[k], rhs[k], k, mg._slot(cyc + self.slot_cycle, True, s))
            a = xs[0]
        return ((a * self.H[0]).sum(-1) * (mg.out_scale * scale.squeeze())).reshape(-1)
