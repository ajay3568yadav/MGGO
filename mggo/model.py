"""The MGGO network: a per-node encoder that predicts the weights of a multigrid V-cycle.
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt

# Fused Triton kernels replace the multi-kernel PyTorch smoother at inference.
# Set MGGO_FUSED=0 to use the reference path.
_FUSED = os.environ.get("MGGO_FUSED", "1") not in ("", "0")
try:
    from mggo.solver.kernels import fused_smooth, fused_resid, ell_spmm, HAVE_TRITON
except Exception:                                       # pragma: no cover
    HAVE_TRITON = False


class _SymSpMM(torch.autograd.Function):
    """y = A x for a symmetric sparse CSR matrix A.

    By symmetry the backward pass is the same product. This avoids the slow backward
    of a COO product and an (nnz, channels) temporary.
    """

    @staticmethod
    def forward(ctx, A, x):
        ctx.A = A
        return torch.sparse.mm(A, x)

    @staticmethod
    def backward(ctx, g):
        return None, torch.sparse.mm(ctx.A, g.contiguous())


def spmm(A, x):
    return _SymSpMM.apply(A["csr"], x)


def mlp(i, h, o, depth=2):
    layers, d = [], i
    for _ in range(depth):
        layers += [nn.Linear(d, h), nn.GELU()]
        d = h
    layers += [nn.Linear(d, o)]
    return nn.Sequential(*layers)


class LevelEncoder(nn.Module):
    """Per-node embedding from structure only.

    Two graph convolutions describe the local conductance environment; moving the
    solution is left to the hierarchy.
    """

    def __init__(self, in_dim, hidden):
        super().__init__()
        self.inp = mlp(in_dim, hidden, hidden)
        self.g1 = nn.Linear(2 * hidden, hidden)
        self.g2 = nn.Linear(2 * hidden, hidden)

    def forward(self, feat, Ahat):
        h = self.inp(feat)
        for g in (self.g1, self.g2):
            agg = spmm(Ahat, h)
            h = h + F.gelu(g(torch.cat([h, agg], -1)))
        return h


class MGGO(nn.Module):
    """A learned V-cycle with a fixed number of cycles and no convergence test.

    Each of the n_cycles V-cycles is linear in b, so their composition is too.
    anchor, spec_norm, smooth_interp, tie_cycles and coarse_smooth change what the
    weights mean or how they are applied, so they must match the checkpoint.
    """

    def __init__(self, in_dim=7, hidden=64, channels=32, n_cycles=2, n_smooth=2,
                 checkpoint=False, smooth_interp=False, spec_norm=False,
                 tie_cycles=False, anchor=0.0, coarse_smooth=False):
        super().__init__()
        self.C = channels
        self.n_cycles = n_cycles
        self.n_smooth = n_smooth
        # Relax on the coarsest level when no exact inverse is attached
        # (features.to_device attaches one under MGGO_COARSE=exact).
        self.coarse_smooth = coarse_smooth
        # anchor > 0 bounds the learned weights around the classical ones:
        #     omega = 4/(3*lambda_max_k) * (1 + anchor * tanh(mlp(features)))
        # with transfer gains 1 + anchor * tanh(mlp) and ||mix||_2 <= 1. An MLP
        # extrapolating on unfamiliar features can otherwise make the coarse-level
        # smoother amplify. anchor = 0 leaves the MLP outputs unbounded.
        self.anchor = anchor
        self._mix_eff = None   # set per forward by encode()
        # Relax the piecewise-constant transfer operators with a learned per-node
        # weight (smoothed aggregation), so smooth error is better represented.
        # Only used on levels without an explicit P. Still linear in b.
        self.smooth_interp = smooth_interp
        # Divide the learned relaxation weight by the level's lambda_max. This
        # changes what omega means, so it is recorded per checkpoint. Ignored when
        # anchor > 0.
        self.spec_norm = spec_norm
        # Reuse one set of weights for every cycle (a stationary iteration), so
        # n_cycles can be raised at inference.
        self.tie_cycles = tie_cycles
        # Recompute each V-cycle in backward instead of storing its activations,
        # trading extra compute for much less training memory.
        self.checkpoint = checkpoint

        self.enc = LevelEncoder(in_dim, hidden)
        # per-node, per-channel relaxation weights, one set per smoothing slot
        n_slots = (2 * n_smooth) if tie_cycles else (n_cycles * 2 * n_smooth)
        self.omega = mlp(hidden, hidden, channels * n_slots)
        self.mix = nn.Parameter(torch.stack([torch.eye(channels) for _ in range(n_slots)]))
        self.restrict_w = mlp(hidden, hidden, channels)
        self.prolong_w = mlp(hidden, hidden, channels)
        # relaxation weights for the transfer operators themselves
        self.psmooth_w = mlp(hidden, hidden, channels)
        self.rsmooth_w = mlp(hidden, hidden, channels)
        self.lift = mlp(hidden, hidden, channels)
        self.head = mlp(hidden, hidden, channels)
        self.out_scale = nn.Parameter(torch.tensor(0.1))

    # ── structure pass: independent of b, cacheable ──────────────────────────
    def encode(self, levels):
        """Structure pass: per-level weights from A alone, reusable for any b.

        No level index or level size is passed in, only each level's features and
        operator.
        """
        # Bound ||mix||_2 <= 1 per slot, once per forward. Only slots that grew past
        # unit norm are rescaled, so the identity initialisation is unchanged.
        if self.anchor > 0.0:
            mn = torch.linalg.matrix_norm(self.mix, ord=2).clamp_min(1.0)
            self._mix_eff = self.mix / mn.view(-1, 1, 1)
        else:
            self._mix_eff = None
        enc = []
        for L in levels:
            h = self.enc(L["feat"], L["Ahat"])
            if self.anchor > 0.0:
                # Classical smoothed-aggregation weight. lmax is estimated per level in
                # mggo.features and capped by MGGO_LMAX_CAP.
                w_cls = 4.0 / (3.0 * max(float(L.get("lmax", 1.0)), 1e-12))
                om = w_cls * (1.0 + self.anchor
                              * torch.tanh(self.omega(h).view(L["n"], -1, self.C)))
                # The transfer gains scale the coarse-grid correction, so bound them
                # around one as well.
                rw = 1.0 + self.anchor * torch.tanh(self.restrict_w(h))
                pw = 1.0 + self.anchor * torch.tanh(self.prolong_w(h))
            else:
                om = self.omega(h).view(L["n"], -1, self.C)
                rw = self.restrict_w(h)
                pw = self.prolong_w(h)
            enc.append({
                "h": h,
                "omega": om,
                "rw": rw,
                "pw": pw,
                # Transfer relaxation weights (smooth_interp). Ahat has a unit diagonal
                # and lambda_max around 2, and (I - w A) does not amplify only for
                # w <= 2/lambda_max: the sigmoid keeps w in (0, 1), and the +0.7
                # offset starts it near 4/(3*2) = 0.67.
                "psw": torch.sigmoid(self.psmooth_w(h) + 0.7),
                "rsw": torch.sigmoid(self.rsmooth_w(h) + 0.7),
                "lift": self.lift(h),
                "head": self.head(h),
            })
        return enc

    # ── the linear-in-b pass ─────────────────────────────────────────────────
    def _ell_for(self, Ahat, n):
        """Padded-ELL view of a level's operator, built once and cached on the level.

        Returns None when the maximum degree is too high to pad; the caller falls back.
        """
        if "ell" in Ahat:
            return Ahat["ell"]
        ell = None
        try:
            from mggo.solver.kernels import build_ell_torch
            ell = build_ell_torch(Ahat["csr"], n)
        except Exception:
            ell = None
        Ahat["ell"] = ell
        return ell

    def _ell_of(self, holder, key, csr, n_rows):
        """Cache a padded-ELL view of P or PT on the level dict (structure pass)."""
        ck = f"_ell_{key}"
        if ck in holder:
            return holder[ck]
        try:
            from mggo.solver.kernels import build_ell_torch
            e = build_ell_torch(csr, n_rows)
        except Exception:
            e = None
        holder[ck] = e
        return e

    def _fusable(self, R, x):
        return (_FUSED and HAVE_TRITON and R == 1 and not self.training
                and not x.requires_grad and x.is_cuda)

    def _smooth(self, x, rhs, Ahat, om, slot, lmax=1.0):
        """One learned damped-Jacobi sweep with channel mixing. x, rhs: (n, R, C).

        Ahat has a unit diagonal, so there is no divide. Weights come from each node's
        own embedding and `mix` is shared across levels.
        """
        n, R, C = x.shape

        # Fused path: x + w * ((rhs - A x) @ mix) in one kernel. Single RHS, eval
        # mode and no gradients only, because the kernel has no backward.
        if (_FUSED and HAVE_TRITON and R == 1 and not self.training
                and not x.requires_grad and not rhs.requires_grad
                and x.is_cuda and C == self.C):
            ell = self._ell_for(Ahat, n)
            if ell is not None:
                m = (self._mix_eff[slot] if (self.anchor > 0.0
                     and self._mix_eff is not None) else self.mix[slot])
                sc = lmax if (self.spec_norm and self.anchor <= 0.0) else 1.0
                w = om[:, slot, :] if sc == 1.0 else om[:, slot, :] / sc
                out = fused_smooth(x.view(n, C).contiguous(),
                                   rhs.view(n, C).contiguous(),
                                   w.contiguous(), ell, m.contiguous())
                return out.view(n, R, C)
        r = rhs - spmm(Ahat, x.reshape(n, R * C)).view(n, R, C)
        if self.anchor > 0.0:
            # mix multiplies the effective weight, so it must be norm-bounded too
            # (||mix||_2 <= 1) for the anchor's bound to hold.
            m = self._mix_eff[slot] if self._mix_eff is not None else self.mix[slot]
            return x + om[:, slot, :].unsqueeze(1) * (r @ m)
        # Damped Jacobi is stable only for weights below 2/lambda_max. With
        # spec_norm the learned weight is relative to the level's spectrum.
        sc = lmax if self.spec_norm else 1.0
        return x + (om[:, slot, :].unsqueeze(1) / sc) * (r @ self.mix[slot])

    def _slot(self, cycle, up, s):
        c = 0 if self.tie_cycles else cycle
        return (c * 2 + int(up)) * self.n_smooth + s

    def _vcycle(self, cyc, x, rhs0, levels, enc, R):
        """One V-cycle: smooth and restrict down, solve the bottom, prolong and smooth up.

        Separate from forward so that it can be checkpointed.
        """
        K = len(levels)
        rhs = [rhs0] + [None] * (K - 1)
        xs = [x] + [None] * (K - 1)

        for k in range(K - 1):
            for s in range(self.n_smooth):
                xs[k] = self._smooth(xs[k], rhs[k], levels[k]["Ahat"],
                                     enc[k]["omega"], self._slot(cyc, False, s),
                                     levels[k].get("lmax", 1.0))
            nk = levels[k]["n"]
            p = levels[k + 1]["parent"]
            fuse = self._fusable(R, xs[k])
            ell_k = self._ell_for(levels[k]["Ahat"], nk) if fuse else None
            if ell_k is not None:
                # rw * (rhs - A x) in one kernel
                rw = fused_resid(xs[k].view(nk, self.C).contiguous(),
                                 rhs[k].view(nk, self.C).contiguous(),
                                 enc[k]["rw"].contiguous(), ell_k).view(nk, R, self.C)
                r = None
            else:
                r = rhs[k] - spmm(levels[k]["Ahat"],
                                  xs[k].reshape(nk, R * self.C)).view(nk, R, self.C)
                rw = r * enc[k]["rw"].unsqueeze(1)
            if levels[k + 1].get("PT") is not None:
                # Transfer with the same smoothed P the coarse operators were built
                # from; a mismatch can make the cycle diverge.
                nk2 = levels[k + 1]["n"]
                ept = (self._ell_of(levels[k + 1], "PT", levels[k + 1]["PT"], nk2)
                       if fuse else None)
                if ept is not None:
                    rhs[k + 1] = ell_spmm(
                        ept, rw.view(nk, self.C).contiguous(), nk2).view(nk2, R, self.C)
                else:
                    rhs[k + 1] = torch.sparse.mm(
                        levels[k + 1]["PT"], rw.reshape(nk, R * self.C).contiguous()
                    ).view(nk2, R, self.C)
                xs[k + 1] = torch.zeros_like(rhs[k + 1])
                continue
            if self.smooth_interp:
                # R <- R (I - w A): smooth the residual before restricting it
                rw = rw - enc[k]["rsw"].unsqueeze(1) * spmm(
                    levels[k]["Ahat"], rw.reshape(nk, R * self.C)).view(nk, R, self.C)
            nxt = torch.zeros(levels[k + 1]["n"], R, self.C,
                              device=r.device, dtype=r.dtype)
            rhs[k + 1] = nxt.index_add_(0, p, rw)
            xs[k + 1] = torch.zeros_like(rhs[k + 1])

        # ── the bottom of the V ───────────────────────────────────────────────
        # Coarsest level: exact solve (linear in b, one inverse for all R*C columns)
        # or, with coarse_smooth, relaxation. Otherwise its correction stays zero.
        Lc = levels[K - 1]
        if Lc.get("Ainv") is not None:
            nc = Lc["n"]
            xs[K - 1] = torch.matmul(
                Lc["Ainv"], rhs[K - 1].reshape(nc, R * self.C)
            ).view(nc, R, self.C)
        elif self.coarse_smooth:
            for s in range(self.n_smooth):
                xs[K - 1] = self._smooth(xs[K - 1], rhs[K - 1], Lc["Ahat"],
                                         enc[K - 1]["omega"],
                                         self._slot(cyc, False, s),
                                         Lc.get("lmax", 1.0))

        for k in range(K - 2, -1, -1):
            p = levels[k + 1]["parent"]
            nk = levels[k]["n"]
            if levels[k + 1].get("P") is not None:
                nk2 = levels[k + 1]["n"]
                ep = (self._ell_of(levels[k + 1], "P", levels[k + 1]["P"], nk)
                      if self._fusable(R, xs[k]) else None)
                if ep is not None:
                    corr = ell_spmm(ep, xs[k + 1].view(nk2, self.C).contiguous(),
                                    nk).view(nk, R, self.C) * enc[k]["pw"].unsqueeze(1)
                else:
                    corr = torch.sparse.mm(
                        levels[k + 1]["P"],
                        xs[k + 1].reshape(nk2, R * self.C).contiguous()
                    ).view(nk, R, self.C) * enc[k]["pw"].unsqueeze(1)
                xs[k] = xs[k] + corr
                for s_ in range(self.n_smooth):
                    xs[k] = self._smooth(xs[k], rhs[k], levels[k]["Ahat"],
                                         enc[k]["omega"], self._slot(cyc, True, s_),
                                         levels[k].get("lmax", 1.0))
                continue
            corr = xs[k + 1][p] * enc[k]["pw"].unsqueeze(1)
            if self.smooth_interp:
                # P <- (I - w A) P: one relaxation on the piecewise-constant correction
                corr = corr - enc[k]["psw"].unsqueeze(1) * spmm(
                    levels[k]["Ahat"], corr.reshape(nk, R * self.C)).view(nk, R, self.C)
            xs[k] = xs[k] + corr
            for s in range(self.n_smooth):
                xs[k] = self._smooth(xs[k], rhs[k], levels[k]["Ahat"],
                                     enc[k]["omega"], self._slot(cyc, True, s),
                                     levels[k].get("lmax", 1.0))
        return xs[0]

    def forward(self, levels, b_hat, enc=None):
        """Apply the preconditioner. b_hat is [n] or [n, R]; returns the same shape.

        The structure pass depends only on the graph, so all R right-hand sides share
        it. Pass `enc` to reuse an earlier encode().
        """
        enc = enc if enc is not None else self.encode(levels)
        K = len(levels)
        single = b_hat.dim() == 1
        B = b_hat.unsqueeze(-1) if single else b_hat
        R = B.shape[1]

        # normalise per design, so that stacked designs stay independent
        scale = seg_norm(B, levels[0].get("gid"),
                         levels[0].get("n_graphs", 1)).clamp_min(1e-20)
        rhs0 = (B / scale).unsqueeze(-1) * enc[0]["lift"].unsqueeze(1)

        x = torch.zeros_like(rhs0)
        for cyc in range(self.n_cycles):
            if self.checkpoint and self.training and x.requires_grad:
                x = _ckpt(lambda xx, c=cyc: self._vcycle(c, xx, rhs0, levels, enc, R),
                          x, use_reentrant=False)
            else:
                x = self._vcycle(cyc, x, rhs0, levels, enc, R)

        out = (x * enc[0]["head"].unsqueeze(1)).sum(-1) * (self.out_scale * scale)
        return out.squeeze(-1) if single else out


def seg_sum(v, gid, G, dtype=None):
    """Sum [n, R] within each design -> [G, R] ([1, R] when unbatched).

    Pass dtype=torch.float64 for energies: accumulating in float32 loses the small
    gap E(x) - E(x*) and can even make it negative.
    """
    if dtype is not None:
        v = v.to(dtype)
    if gid is None or G == 1:
        return v.sum(0, keepdim=True)
    return torch.zeros(G, v.shape[1], device=v.device, dtype=v.dtype).index_add_(0, gid, v)


def seg_norm(v, gid, G):
    """Per-design column norms, expanded back to nodes so they broadcast."""
    if gid is None or G == 1:
        return v.norm(dim=0, keepdim=True)
    return seg_sum(v * v, gid, G).sqrt()[gid]
