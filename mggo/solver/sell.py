#!/usr/bin/env python3
"""Sliced ELL (SELL-C-sigma) for levels whose rows are too wide for padded ELL.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:                                   # pragma: no cover
    HAVE_TRITON = False

SELL_BM = 32          # slice height


# --------------------------------------------------------------------------- build
def build_sell(csr, n_rows, BM=SELL_BM):
    """CSR -> sliced-ELL. Returns a dict of device tensors, or None if degenerate."""
    dev = csr.values().device
    indptr, indices, data = csr.crow_indices(), csr.col_indices(), csr.values()
    deg = indptr.diff()
    if deg.numel() == 0 or n_rows == 0:
        return None
    if deg.numel() != n_rows:                       # rectangular P/PT carry their own n
        deg = torch.nn.functional.pad(deg, (0, n_rows - deg.numel()))
    # rows in descending degree, so each slice's max is its first entry
    perm = torch.argsort(deg, descending=True).to(torch.int32)
    dsorted = deg[perm.long()]
    nsl = (n_rows + BM - 1) // BM
    pad_rows = nsl * BM - n_rows
    if pad_rows:
        # pad with the sentinel n_rows, never 0: 0 is a real row, whose degree and
        # output slot a padded entry would inherit. The kernel masks on `row < n`.
        perm = torch.cat([perm,
                          torch.full((pad_rows,), n_rows, dtype=torch.int32, device=dev)])
        dsorted = torch.cat([dsorted,
                             torch.zeros(pad_rows, dtype=dsorted.dtype, device=dev)])
    sliceK = dsorted.view(nsl, BM).max(dim=1).values.to(torch.int32)
    sizes = sliceK.long() * BM
    off = torch.zeros(nsl + 1, dtype=torch.int64, device=dev)
    off[1:] = torch.cumsum(sizes, 0)
    total = int(off[-1].item())
    if total == 0:
        return None
    nbr = torch.zeros(total, dtype=torch.int32, device=dev)
    val = torch.zeros(total, dtype=torch.float32, device=dev)
    # scatter each nonzero to off[slice] + local_row * K[slice] + position_in_row;
    # padded slots have degree 0, so their clamped source row is never read
    row_deg = dsorted.long()
    src_row = perm.long().clamp(max=n_rows - 1)
    gid = torch.arange(nsl * BM, device=dev)
    dst_base = off[gid // BM] + (gid % BM) * sliceK[gid // BM].long()
    src_base = indptr[src_row].long()
    nz = int(row_deg.sum().item())
    if nz == 0:
        return None
    rep = torch.repeat_interleave(gid, row_deg)
    within = torch.arange(nz, device=dev) - torch.repeat_interleave(
        torch.cumsum(row_deg, 0) - row_deg, row_deg)
    dst = dst_base[rep] + within
    src = src_base[rep] + within
    nbr[dst] = indices[src].to(torch.int32)
    val[dst] = data[src].float()
    return {"perm": perm, "off": off, "K": sliceK, "nbr": nbr, "val": val,
            "n": int(n_rows), "nsl": int(nsl), "BM": int(BM),
            "maxK": int(sliceK.max().item())}


if HAVE_TRITON:
    @triton.jit
    def _sell_spmm_kernel(X, PERM, OFF, SK, NBR, VAL, OUT,
                          n, R: tl.constexpr, BM: tl.constexpr):
        """out[perm[i], :] = sum_j A[perm[i], j] x[j, :]  -- one program per slice."""
        pid = tl.program_id(0)
        local = tl.arange(0, BM)
        gid = pid * BM + local
        row = tl.load(PERM + gid).to(tl.int32)
        rmask = row < n
        row = tl.where(rmask, row, 0)
        base = tl.load(OFF + pid)
        Ks = tl.load(SK + pid)
        cs = tl.arange(0, R)
        acc = tl.zeros((BM, R), dtype=tl.float32)
        for k in range(0, Ks):
            ptr = base + local * Ks + k
            j = tl.load(NBR + ptr, mask=rmask, other=0).to(tl.int32)
            a = tl.load(VAL + ptr, mask=rmask, other=0.0).to(tl.float32)
            xj = tl.load(X + j[:, None] * R + cs[None, :],
                         mask=rmask[:, None], other=0.0).to(tl.float32)
            acc += a[:, None] * xj
        tl.store(OUT + row[:, None].to(tl.int64) * R + cs[None, :], acc,
                 mask=rmask[:, None])

    @triton.jit
    def _sell_smooth_lr_kernel(X, RHS, W, PERM, OFF, SK, NBR, VAL, OUT,
                               n, R: tl.constexpr, BM: tl.constexpr):
        """out[i,a] = x[i,a] + sum_b W[i,a,b] (rhs[i,b] - sum_j A[i,j] x[j,b])."""
        pid = tl.program_id(0)
        local = tl.arange(0, BM)
        gid = pid * BM + local
        row = tl.load(PERM + gid).to(tl.int32)
        rmask = row < n
        row = tl.where(rmask, row, 0)
        base = tl.load(OFF + pid)
        Ks = tl.load(SK + pid)
        cs = tl.arange(0, R)
        r64 = row[:, None].to(tl.int64)
        acc = tl.zeros((BM, R), dtype=tl.float32)
        for k in range(0, Ks):
            ptr = base + local * Ks + k
            j = tl.load(NBR + ptr, mask=rmask, other=0).to(tl.int32)
            a = tl.load(VAL + ptr, mask=rmask, other=0.0).to(tl.float32)
            xj = tl.load(X + j[:, None] * R + cs[None, :],
                         mask=rmask[:, None], other=0.0).to(tl.float32)
            acc += a[:, None] * xj
        rhs = tl.load(RHS + r64 * R + cs[None, :], mask=rmask[:, None],
                      other=0.0).to(tl.float32)
        res = rhs - acc                                        # (BM, R)
        xi = tl.load(X + r64 * R + cs[None, :], mask=rmask[:, None],
                     other=0.0).to(tl.float32)
        upd = tl.zeros((BM, R), dtype=tl.float32)
        for bb in range(0, R):                                 # sum_b W[:,:,b] res[:,b]
            wcol = tl.load(W + r64 * (R * R) + cs[None, :] * R + bb,
                           mask=rmask[:, None], other=0.0).to(tl.float32)
            rb = tl.sum(tl.where(cs[None, :] == bb, res, 0.0), axis=1)
            upd += wcol * rb[:, None]
        tl.store(OUT + r64 * R + cs[None, :], xi + upd, mask=rmask[:, None])

    @triton.jit
    def _sell_resid_lr_kernel(X, RHS, W, PERM, OFF, SK, NBR, VAL, OUT,
                              n, R: tl.constexpr, BM: tl.constexpr):
        """out[i,a] = sum_b W[i,a,b] (rhs[i,b] - sum_j A[i,j] x[j,b])."""
        pid = tl.program_id(0)
        local = tl.arange(0, BM)
        gid = pid * BM + local
        row = tl.load(PERM + gid).to(tl.int32)
        rmask = row < n
        row = tl.where(rmask, row, 0)
        base = tl.load(OFF + pid)
        Ks = tl.load(SK + pid)
        cs = tl.arange(0, R)
        r64 = row[:, None].to(tl.int64)
        acc = tl.zeros((BM, R), dtype=tl.float32)
        for k in range(0, Ks):
            ptr = base + local * Ks + k
            j = tl.load(NBR + ptr, mask=rmask, other=0).to(tl.int32)
            a = tl.load(VAL + ptr, mask=rmask, other=0.0).to(tl.float32)
            xj = tl.load(X + j[:, None] * R + cs[None, :],
                         mask=rmask[:, None], other=0.0).to(tl.float32)
            acc += a[:, None] * xj
        rhs = tl.load(RHS + r64 * R + cs[None, :], mask=rmask[:, None],
                      other=0.0).to(tl.float32)
        res = rhs - acc
        out = tl.zeros((BM, R), dtype=tl.float32)
        for bb in range(0, R):
            wcol = tl.load(W + r64 * (R * R) + cs[None, :] * R + bb,
                           mask=rmask[:, None], other=0.0).to(tl.float32)
            rb = tl.sum(tl.where(cs[None, :] == bb, res, 0.0), axis=1)
            out += wcol * rb[:, None]
        tl.store(OUT + r64 * R + cs[None, :], out, mask=rmask[:, None])


def sell_spmm(sell, x, n_out):
    """A x with A in sliced-ELL form. x: (n_in, R) -> (n_out, R)."""
    R = x.shape[1]
    out = torch.zeros(n_out, R, device=x.device, dtype=x.dtype)
    _sell_spmm_kernel[(sell["nsl"],)](
        x, sell["perm"], sell["off"], sell["K"], sell["nbr"], sell["val"], out,
        sell["n"], R=R, BM=sell["BM"], num_warps=8, num_stages=2)
    return out


def sell_smooth_lr(x, rhs, W, sell):
    out = torch.empty_like(x)
    _sell_smooth_lr_kernel[(sell["nsl"],)](
        x, rhs, W, sell["perm"], sell["off"], sell["K"], sell["nbr"], sell["val"],
        out, sell["n"], R=x.shape[1], BM=sell["BM"], num_warps=4, num_stages=2)
    return out


def sell_resid_lr(x, rhs, W, sell):
    out = torch.empty_like(x)
    _sell_resid_lr_kernel[(sell["nsl"],)](
        x, rhs, W, sell["perm"], sell["off"], sell["K"], sell["nbr"], sell["val"],
        out, sell["n"], R=x.shape[1], BM=sell["BM"], num_warps=4, num_stages=2)
    return out


# --------------------------------------------------------------- prolongation
if HAVE_TRITON:
    @triton.jit
    def _sell_prolong_lr_kernel(X, XC, W, PERM, OFF, SK, NBR, VAL, OUT,
                                n, R: tl.constexpr, BM: tl.constexpr):
        """out[i,a] = x[i,a] + sum_b W[i,a,b] (sum_j P[i,j] xc[j,b])."""
        pid = tl.program_id(0)
        local = tl.arange(0, BM)
        gid = pid * BM + local
        row = tl.load(PERM + gid).to(tl.int32)
        rmask = row < n
        row = tl.where(rmask, row, 0)
        base = tl.load(OFF + pid)
        Ks = tl.load(SK + pid)
        cs = tl.arange(0, R)
        r64 = row[:, None].to(tl.int64)
        acc = tl.zeros((BM, R), dtype=tl.float32)
        for k in range(0, Ks):
            ptr = base + local * Ks + k
            j = tl.load(NBR + ptr, mask=rmask, other=0).to(tl.int32)
            a = tl.load(VAL + ptr, mask=rmask, other=0.0).to(tl.float32)
            xj = tl.load(XC + j[:, None] * R + cs[None, :],
                         mask=rmask[:, None], other=0.0).to(tl.float32)
            acc += a[:, None] * xj
        xi = tl.load(X + r64 * R + cs[None, :], mask=rmask[:, None],
                     other=0.0).to(tl.float32)
        upd = tl.zeros((BM, R), dtype=tl.float32)
        for bb in range(0, R):
            wcol = tl.load(W + r64 * (R * R) + cs[None, :] * R + bb,
                           mask=rmask[:, None], other=0.0).to(tl.float32)
            ab = tl.sum(tl.where(cs[None, :] == bb, acc, 0.0), axis=1)
            upd += wcol * ab[:, None]
        tl.store(OUT + r64 * R + cs[None, :], xi + upd, mask=rmask[:, None])


def sell_prolong_lr(x, xc, W, sell):
    out = torch.empty_like(x)
    _sell_prolong_lr_kernel[(sell["nsl"],)](
        x, xc, W, sell["perm"], sell["off"], sell["K"], sell["nbr"], sell["val"],
        out, sell["n"], R=x.shape[1], BM=sell["BM"], num_warps=4, num_stages=2)
    return out


# --------------------------------------------------------------------- dispatch
# Sliced ELL serves operators too wide for padded ELL, up to this maximum degree;
# beyond it cuSPARSE is faster.
SELL_MAX_DEG = 1024


def maybe_sell(csr, n_rows, max_deg=SELL_MAX_DEG):
    """Sliced-ELL handle if the operator's max degree is within max_deg, else None."""
    try:
        indptr = csr.crow_indices()
        deg = indptr.diff()
        if deg.numel() == 0:
            return None
        if int(deg.max()) > max_deg:
            return None
        return build_sell(csr, n_rows)
    except Exception:
        return None


# ------------------------------------------------------------------ lift / head
# The cycle starts with a0 = (b/||b||) * lift and ends with
# y = (a . head) * out_scale * ||b||. One fused kernel for each replaces several
# PyTorch passes.
if HAVE_TRITON:
    @triton.jit
    def _lift_kernel(B, L, OUT, INV, n, R: tl.constexpr, BM: tl.constexpr):
        # INV is a device pointer, not a Python float, to avoid a host sync, which
        # CUDA-graph capture does not allow.
        pid = tl.program_id(0)
        rows = pid * BM + tl.arange(0, BM)
        m = rows < n
        cs = tl.arange(0, R)
        inv_scale = tl.load(INV)
        b = tl.load(B + rows, mask=m, other=0.0).to(tl.float32) * inv_scale
        l = tl.load(L + rows[:, None] * R + cs[None, :], mask=m[:, None],
                    other=0.0).to(tl.float32)
        tl.store(OUT + rows[:, None] * R + cs[None, :], b[:, None] * l,
                 mask=m[:, None])

    @triton.jit
    def _head_kernel(A, H, OUT, SC, n, R: tl.constexpr, BM: tl.constexpr):
        pid = tl.program_id(0)
        rows = pid * BM + tl.arange(0, BM)
        m = rows < n
        cs = tl.arange(0, R)
        scale = tl.load(SC)
        a = tl.load(A + rows[:, None] * R + cs[None, :], mask=m[:, None],
                    other=0.0).to(tl.float32)
        h = tl.load(H + rows[:, None] * R + cs[None, :], mask=m[:, None],
                    other=0.0).to(tl.float32)
        tl.store(OUT + rows, tl.sum(a * h, axis=1) * scale, mask=m)


def fused_lift(b, L, inv_scale, out=None):
    """a0[i,:] = b[i] * inv_scale * L[i,:].  `inv_scale` is a 0-d/1-element tensor."""
    n, R = L.shape
    if out is None:
        out = torch.empty(n, R, device=b.device, dtype=L.dtype)
    BM = 64
    _lift_kernel[(triton.cdiv(n, BM),)](b.contiguous(), L, out,
                                        inv_scale.reshape(1).contiguous(), n,
                                        R=R, BM=BM, num_warps=4, num_stages=2)
    return out


def fused_head(a, H, scale, out=None):
    """y[i] = (sum_r a[i,r] H[i,r]) * scale.  `scale` is a 0-d/1-element tensor."""
    n, R = a.shape
    if out is None:
        out = torch.empty(n, device=a.device, dtype=a.dtype)
    BM = 64
    _head_kernel[(triton.cdiv(n, BM),)](a.contiguous(), H, out,
                                        scale.reshape(1).contiguous(), n,
                                        R=R, BM=BM, num_warps=4, num_stages=2)
    return out
