#!/usr/bin/env python3
"""Column-major sliced-ELL kernels used by the fast V-cycle.
"""
from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:                                   # pragma: no cover
    HAVE_TRITON = False

SELL_BM = 32
# Row-sorting window (the sigma of SELL-C-sigma). Sorting by degree reduces
# padding; limiting it to a window keeps neighbouring rows close, for cache
# locality.
SELL_SIGMA = int(os.environ.get("MGGO_SELL_SIGMA", "8192"))


# --------------------------------------------------------------------------- build
def build_sell2(csr, n_rows, BM=SELL_BM, vdtype=torch.float32):
    """CSR -> sliced ELL with k-major storage inside each slice.

    `vdtype` is the storage type of the values. The kernels accumulate in fp32, so
    reduced precision affects only the stored operator (a preconditioner).
    Returns a dict of device tensors, or None if degenerate.
    """
    dev = csr.values().device
    indptr, indices, data = csr.crow_indices(), csr.col_indices(), csr.values()
    deg = indptr.diff()
    if deg.numel() == 0 or n_rows == 0:
        return None
    if deg.numel() != n_rows:
        deg = torch.nn.functional.pad(deg, (0, n_rows - deg.numel()))
    if SELL_SIGMA and SELL_SIGMA < n_rows:
        # windowed (sigma-limited) sort: order by (window, -degree) so rows never move
        # further than SELL_SIGMA from where they started
        win = torch.arange(n_rows, device=dev) // SELL_SIGMA
        key = win.to(torch.int64) * (int(deg.max()) + 1) + (int(deg.max()) - deg.long())
        perm = torch.argsort(key).to(torch.int32)
    else:
        perm = torch.argsort(deg, descending=True).to(torch.int32)
    dsorted = deg[perm.long()]
    nsl = (n_rows + BM - 1) // BM
    pad_rows = nsl * BM - n_rows
    if pad_rows:
        perm = torch.cat([perm, torch.full((pad_rows,), n_rows,
                                           dtype=torch.int32, device=dev)])
        dsorted = torch.cat([dsorted, torch.zeros(pad_rows, dtype=dsorted.dtype,
                                                  device=dev)])
    sliceK = dsorted.view(nsl, BM).max(dim=1).values.to(torch.int32)
    sizes = sliceK.long() * BM
    off = torch.zeros(nsl + 1, dtype=torch.int64, device=dev)
    off[1:] = torch.cumsum(sizes, 0)
    total = int(off[-1].item())
    if total == 0:
        return None
    nbr = torch.zeros(total, dtype=torch.int32, device=dev)
    val = torch.zeros(total, dtype=vdtype, device=dev)
    row_deg = dsorted.long()
    src_row = perm.long().clamp(max=n_rows - 1)
    gid = torch.arange(nsl * BM, device=dev)
    sl = gid // BM
    lc = gid % BM
    src_base = indptr[src_row].long()
    nz = int(row_deg.sum().item())
    if nz == 0:
        return None
    rep = torch.repeat_interleave(gid, row_deg)
    within = torch.arange(nz, device=dev) - torch.repeat_interleave(
        torch.cumsum(row_deg, 0) - row_deg, row_deg)
    # k-major: (local, k) -> off[slice] + k * BM + local
    dst = off[sl[rep]] + within * BM + lc[rep]
    src = src_base[rep] + within
    nbr[dst] = indices[src].to(torch.int32)
    val[dst] = data[src].to(vdtype)
    return {"perm": perm, "off": off, "K": sliceK, "nbr": nbr, "val": val,
            "n": int(n_rows), "nsl": int(nsl), "BM": int(BM),
            "maxK": int(sliceK.max().item()), "vdtype": vdtype}


if HAVE_TRITON:
    @triton.jit
    def _smooth2_kernel(X, RHS, W, PERM, OFF, SK, NBR, VAL, OUT,
                        n, R: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
                        RESID: tl.constexpr):
        """out = x + W (rhs - A x); with RESID, out = W (rhs - A x) instead."""
        pid = tl.program_id(0)
        local = tl.arange(0, BM)
        row = tl.load(PERM + pid * BM + local).to(tl.int32)
        rmask = row < n
        row = tl.where(rmask, row, 0)
        base = tl.load(OFF + pid)
        Ks = tl.load(SK + pid)
        cs = tl.arange(0, R)
        ks = tl.arange(0, BK)
        r64 = row[:, None].to(tl.int64)
        acc = tl.zeros((BM, R), dtype=tl.float32)
        for k0 in range(0, Ks, BK):
            kk = k0 + ks
            m = rmask[:, None] & (kk[None, :] < Ks)
            ptr = base + kk[None, :].to(tl.int64) * BM + local[:, None]
            j = tl.load(NBR + ptr, mask=m, other=0).to(tl.int32)
            a = tl.load(VAL + ptr, mask=m, other=0.0).to(tl.float32)
            xj = tl.load(X + j[:, :, None].to(tl.int64) * R + cs[None, None, :],
                         mask=m[:, :, None], other=0.0).to(tl.float32)
            acc += tl.sum(a[:, :, None] * xj, axis=1)
        rhs = tl.load(RHS + r64 * R + cs[None, :], mask=rmask[:, None],
                      other=0.0).to(tl.float32)
        res = rhs - acc
        out = tl.zeros((BM, R), dtype=tl.float32)
        if not RESID:
            out = tl.load(X + r64 * R + cs[None, :], mask=rmask[:, None],
                          other=0.0).to(tl.float32)
        for bb in range(0, R):
            wcol = tl.load(W + r64 * (R * R) + cs[None, :] * R + bb,
                           mask=rmask[:, None], other=0.0).to(tl.float32)
            rb = tl.sum(tl.where(cs[None, :] == bb, res, 0.0), axis=1)
            out += wcol * rb[:, None]
        tl.store(OUT + r64 * R + cs[None, :], out, mask=rmask[:, None])

    @triton.jit
    def _spmm2_kernel(X, PERM, OFF, SK, NBR, VAL, OUT,
                      n, R: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
        """out = A x, A in k-major sliced ELL."""
        pid = tl.program_id(0)
        local = tl.arange(0, BM)
        row = tl.load(PERM + pid * BM + local).to(tl.int32)
        rmask = row < n
        row = tl.where(rmask, row, 0)
        base = tl.load(OFF + pid)
        Ks = tl.load(SK + pid)
        cs = tl.arange(0, R)
        ks = tl.arange(0, BK)
        acc = tl.zeros((BM, R), dtype=tl.float32)
        for k0 in range(0, Ks, BK):
            kk = k0 + ks
            m = rmask[:, None] & (kk[None, :] < Ks)
            ptr = base + kk[None, :].to(tl.int64) * BM + local[:, None]
            j = tl.load(NBR + ptr, mask=m, other=0).to(tl.int32)
            a = tl.load(VAL + ptr, mask=m, other=0.0).to(tl.float32)
            xj = tl.load(X + j[:, :, None].to(tl.int64) * R + cs[None, None, :],
                         mask=m[:, :, None], other=0.0).to(tl.float32)
            acc += tl.sum(a[:, :, None] * xj, axis=1)
        tl.store(OUT + row[:, None].to(tl.int64) * R + cs[None, :], acc,
                 mask=rmask[:, None])

    @triton.jit
    def _prolong2_kernel(XF, XC, W, PERM, OFF, SK, NBR, VAL, OUT,
                         n, R: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
        """out = xf + W (P xc), P in k-major sliced ELL over the FINE rows."""
        pid = tl.program_id(0)
        local = tl.arange(0, BM)
        row = tl.load(PERM + pid * BM + local).to(tl.int32)
        rmask = row < n
        row = tl.where(rmask, row, 0)
        base = tl.load(OFF + pid)
        Ks = tl.load(SK + pid)
        cs = tl.arange(0, R)
        ks = tl.arange(0, BK)
        r64 = row[:, None].to(tl.int64)
        acc = tl.zeros((BM, R), dtype=tl.float32)
        for k0 in range(0, Ks, BK):
            kk = k0 + ks
            m = rmask[:, None] & (kk[None, :] < Ks)
            ptr = base + kk[None, :].to(tl.int64) * BM + local[:, None]
            j = tl.load(NBR + ptr, mask=m, other=0).to(tl.int32)
            a = tl.load(VAL + ptr, mask=m, other=0.0).to(tl.float32)
            xj = tl.load(XC + j[:, :, None].to(tl.int64) * R + cs[None, None, :],
                         mask=m[:, :, None], other=0.0).to(tl.float32)
            acc += tl.sum(a[:, :, None] * xj, axis=1)
        out = tl.load(XF + r64 * R + cs[None, :], mask=rmask[:, None],
                      other=0.0).to(tl.float32)
        for bb in range(0, R):
            wcol = tl.load(W + r64 * (R * R) + cs[None, :] * R + bb,
                           mask=rmask[:, None], other=0.0).to(tl.float32)
            rb = tl.sum(tl.where(cs[None, :] == bb, acc, 0.0), axis=1)
            out += wcol * rb[:, None]
        tl.store(OUT + r64 * R + cs[None, :], out, mask=rmask[:, None])


def _cfg(se, cfg):
    BK, nw, ns = cfg
    return dict(BM=se["BM"], BK=BK, num_warps=nw, num_stages=ns)


def smooth2(x, rhs, W, se, cfg=(8, 4, 3), resid=False, out=None):
    if out is None:
        out = torch.empty_like(x)
    c = _cfg(se, cfg)
    _smooth2_kernel[(se["nsl"],)](
        x, rhs, W, se["perm"], se["off"], se["K"], se["nbr"], se["val"], out,
        se["n"], R=x.shape[1], BM=c["BM"], BK=c["BK"], RESID=resid,
        num_warps=c["num_warps"], num_stages=c["num_stages"])
    return out


def spmm2(se, x, n_out, cfg=(8, 4, 3), out=None):
    if out is None:
        # the kernel stores every row it owns, so the buffer needs no pre-zeroing
        out = torch.empty(n_out, x.shape[1], device=x.device, dtype=x.dtype)
    c = _cfg(se, cfg)
    _spmm2_kernel[(se["nsl"],)](
        x, se["perm"], se["off"], se["K"], se["nbr"], se["val"], out,
        se["n"], R=x.shape[1], BM=c["BM"], BK=c["BK"],
        num_warps=c["num_warps"], num_stages=c["num_stages"])
    return out


def prolong2(xf, xc, W, se, cfg=(8, 4, 3), out=None):
    if out is None:
        out = torch.empty_like(xf)
    c = _cfg(se, cfg)
    _prolong2_kernel[(se["nsl"],)](
        xf, xc, W, se["perm"], se["off"], se["K"], se["nbr"], se["val"], out,
        se["n"], R=xf.shape[1], BM=c["BM"], BK=c["BK"],
        num_warps=c["num_warps"], num_stages=c["num_stages"])
    return out


# ------------------------------------------------------------------------ filtering
def filter_csr(csr, tau, lump=True):
    """Drop off-diagonal entries with |a| <= tau (A_hat has a unit diagonal).

    Galerkin products carry many negligible entries that still cost bandwidth. With
    `lump`, dropped values are added to the diagonal, which preserves row sums and
    hence the action on constants. Returns (csr, number dropped).
    """
    ip = csr.crow_indices()
    col = csr.col_indices()
    val = csr.values()
    n = csr.shape[0]
    dev = val.device
    rows = torch.repeat_interleave(torch.arange(n, device=dev), ip.diff())
    diag = rows == col
    keep = (val.abs() > tau) | diag
    if not bool((~keep).any()):
        return csr, 0
    if lump:
        drop_mass = torch.zeros(n, dtype=val.dtype, device=dev)
        drop_mass.index_add_(0, rows[~keep], val[~keep])
        add = torch.zeros_like(val)
        add[diag] = drop_mass[rows[diag]]
        val = val + add
    ncol, nval, nrows = col[keep], val[keep], rows[keep]
    counts = torch.bincount(nrows, minlength=n)
    nip = torch.zeros(n + 1, dtype=ip.dtype, device=dev)
    nip[1:] = torch.cumsum(counts, 0)
    out = torch.sparse_csr_tensor(nip, ncol, nval, size=csr.shape)
    return out, int((~keep).sum())
