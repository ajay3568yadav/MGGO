#!/usr/bin/env python3
"""Fused Triton kernels for smoothing, residual and prolongation on padded ELL.
"""
from __future__ import annotations

import numpy as np
import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:                                    # pragma: no cover
    HAVE_TRITON = False

ELL_MAX_DEG = 96          # largest row degree stored as padded ELL; wider
                          # rows are mostly padding, which the kernel still
                          # has to read, and CSR is then faster
_ELL_MAX_DEG_LEGACY = 384 # unused


def build_ell(csr_indptr, csr_indices, csr_data, n, device, dtype=torch.float32):
    """CSR -> padded ELL (nbr, val, K); nbr and val are (n, K), K the max row degree.

    Padding entries have index 0 and value 0. Returns None if K > ELL_MAX_DEG.
    """
    deg = np.diff(csr_indptr)
    K = int(deg.max()) if len(deg) else 1
    if K > ELL_MAX_DEG:
        return None
    # Pad with index 0, not the row index: P and PT are rectangular, so a row index
    # can be out of bounds for the vector gathered from.
    nbr = np.zeros((n, K), dtype=np.int32)
    val = np.zeros((n, K), dtype=np.float32)
    rows = np.repeat(np.arange(n), deg)
    slot = np.arange(len(csr_indices)) - np.repeat(csr_indptr[:-1], deg)
    nbr[rows, slot] = csr_indices.astype(np.int32)
    val[rows, slot] = csr_data.astype(np.float32)
    return (torch.from_numpy(nbr).to(device),
            torch.from_numpy(val).to(device).to(dtype), K)


if HAVE_TRITON:
    @triton.jit
    def _fused_smooth_kernel(
        X, RHS, W, NBR, VAL, MIX, OUT,
        n, C: tl.constexpr, K: tl.constexpr, BM: tl.constexpr,
    ):
        """out[i,:] = x[i,:] + w[i,:] * ( (rhs[i,:] - sum_j A[i,j] x[j,:]) @ MIX )"""
        pid = tl.program_id(0)
        rows = pid * BM + tl.arange(0, BM)
        rmask = rows < n
        cs = tl.arange(0, C)

        # A x, accumulated over the padded neighbour list
        acc = tl.zeros((BM, C), dtype=tl.float32)
        for k in range(K):
            j = tl.load(NBR + rows * K + k, mask=rmask, other=0).to(tl.int32)
            a = tl.load(VAL + rows * K + k, mask=rmask, other=0.0).to(tl.float32)
            xj = tl.load(X + j[:, None] * C + cs[None, :],
                         mask=rmask[:, None], other=0.0).to(tl.float32)
            acc += a[:, None] * xj

        # Inputs are cast to fp32 after loading, so arithmetic stays fp32 even with
        # reduced-precision storage.
        rhs = tl.load(RHS + rows[:, None] * C + cs[None, :],
                      mask=rmask[:, None], other=0.0).to(tl.float32)
        r = rhs - acc                                        # residual, stays in registers
        m = tl.load(MIX + cs[:, None] * C + cs[None, :]).to(tl.float32)
        t = tl.dot(r, m)                                     # channel mixing
        x = tl.load(X + rows[:, None] * C + cs[None, :],
                    mask=rmask[:, None], other=0.0).to(tl.float32)
        w = tl.load(W + rows[:, None] * C + cs[None, :],
                    mask=rmask[:, None], other=0.0).to(tl.float32)
        tl.store(OUT + rows[:, None] * C + cs[None, :], x + w * t, mask=rmask[:, None])


def fused_smooth(x, rhs, w, ell, mix):
    """x, rhs, w: (n, C).  ell: (nbr, val, K).  mix: (C, C).  -> (n, C)"""
    n, C = x.shape
    nbr, val, K = ell
    out = torch.empty_like(x)
    # tuned block size and warp count
    BM = 32
    _fused_smooth_kernel[(triton.cdiv(n, BM),)](
        x, rhs, w, nbr, val, mix, out, n, C=C, K=K, BM=BM,
        num_warps=8, num_stages=2,
    )
    return out


if HAVE_TRITON:
    @triton.jit
    def _fused_resid_kernel(X, RHS, RW, NBR, VAL, OUT,
                            n, C: tl.constexpr, K: tl.constexpr, BM: tl.constexpr):
        """out[i,:] = rw[i,:] * (rhs[i,:] - sum_j A[i,j] x[j,:]), before restriction."""
        pid = tl.program_id(0)
        rows = pid * BM + tl.arange(0, BM)
        rmask = rows < n
        cs = tl.arange(0, C)
        acc = tl.zeros((BM, C), dtype=tl.float32)
        for k in range(K):
            j = tl.load(NBR + rows * K + k, mask=rmask, other=0).to(tl.int32)
            a = tl.load(VAL + rows * K + k, mask=rmask, other=0.0).to(tl.float32)
            xj = tl.load(X + j[:, None] * C + cs[None, :],
                         mask=rmask[:, None], other=0.0).to(tl.float32)
            acc += a[:, None] * xj
        rhs = tl.load(RHS + rows[:, None] * C + cs[None, :],
                      mask=rmask[:, None], other=0.0).to(tl.float32)
        # rw is (n, C): per node and per channel
        rw = tl.load(RW + rows[:, None] * C + cs[None, :],
                     mask=rmask[:, None], other=0.0).to(tl.float32)
        tl.store(OUT + rows[:, None] * C + cs[None, :], rw * (rhs - acc),
                 mask=rmask[:, None])

    @triton.jit
    def _ell_spmm_kernel(X, NBR, VAL, OUT,
                         n, C: tl.constexpr, K: tl.constexpr, BM: tl.constexpr):
        """out = A x for a padded-ELL A, used for the inter-grid transfers."""
        pid = tl.program_id(0)
        rows = pid * BM + tl.arange(0, BM)
        rmask = rows < n
        cs = tl.arange(0, C)
        acc = tl.zeros((BM, C), dtype=tl.float32)
        for k in range(K):
            j = tl.load(NBR + rows * K + k, mask=rmask, other=0).to(tl.int32)
            a = tl.load(VAL + rows * K + k, mask=rmask, other=0.0).to(tl.float32)
            xj = tl.load(X + j[:, None] * C + cs[None, :],
                         mask=rmask[:, None], other=0.0).to(tl.float32)
            acc += a[:, None] * xj
        tl.store(OUT + rows[:, None] * C + cs[None, :], acc, mask=rmask[:, None])


def fused_resid(x, rhs, rw, ell):
    """rw * (rhs - A x), one pass. x, rhs, rw all (n, C)."""
    n, C = x.shape
    nbr, val, K = ell
    out = torch.empty_like(x)
    BM = 32
    _fused_resid_kernel[(triton.cdiv(n, BM),)](
        x, rhs, rw, nbr, val, out, n, C=C, K=K, BM=BM, num_warps=8, num_stages=2)
    return out


def ell_spmm(ell, x, n_out, out=None):
    """A x with A in padded-ELL form. x: (n_in, C) -> (n_out, C)."""
    nbr, val, K = ell
    C = x.shape[1]
    if out is None:
        out = torch.empty(n_out, C, device=x.device, dtype=x.dtype)
    BM = 32
    _ell_spmm_kernel[(triton.cdiv(n_out, BM),)](
        x, nbr, val, out, n_out, C=C, K=K, BM=BM, num_warps=8, num_stages=2)
    return out


def build_ell_torch(csr, n_rows):
    """Padded ELL built on device from a torch CSR, avoiding a host round-trip.

    CPU tensors go through the numpy path. Returns (nbr, val, K), or None if the
    maximum degree exceeds ELL_MAX_DEG.
    """
    dev = csr.values().device
    if dev.type != "cuda":
        return build_ell_from_torch_csr(csr, n_rows)
    indptr, indices, data = csr.crow_indices(), csr.col_indices(), csr.values()
    deg = indptr.diff()
    if deg.numel() == 0:
        return None
    K = int(deg.max())
    if K > ELL_MAX_DEG or K <= 0:
        return None
    nnz = indices.numel()
    rows = torch.repeat_interleave(torch.arange(n_rows, device=dev), deg)
    slot = torch.arange(nnz, device=dev) - torch.repeat_interleave(indptr[:-1], deg)
    flat = rows * K + slot
    nbr = torch.zeros(n_rows * K, dtype=torch.int32, device=dev)
    val = torch.zeros(n_rows * K, dtype=torch.float32, device=dev)
    nbr[flat] = indices.to(torch.int32)
    val[flat] = data.float()
    return (nbr.view(n_rows, K), val.view(n_rows, K).to(csr.dtype), K)


def build_ell_from_torch_csr(csr, n_rows):
    """Padded-ELL from a torch sparse CSR tensor (used for P and PT)."""
    ind = csr.crow_indices().detach().cpu().numpy()
    col = csr.col_indices().detach().cpu().numpy()
    val = csr.values().detach().float().cpu().numpy()
    return build_ell(ind, col, val, n_rows, csr.device, csr.dtype)


# ---------------------------------------------------------------- low-rank smoother
# With the channels folded to rank r (solver/lowrank.py), the mixing matrix W[i]
# is per node, (r, r). One kernel keeps it in registers instead of materialising
# an (n, r, r) temporary.
if HAVE_TRITON:
    @triton.jit
    def _fused_smooth_lr_kernel(
        X, RHS, W, NBR, VAL, OUT,
        n, R: tl.constexpr, K: tl.constexpr, BM: tl.constexpr,
    ):
        """out[i,a] = x[i,a] + sum_b W[i,a,b] * (rhs[i,b] - sum_j A[i,j] x[j,b])"""
        pid = tl.program_id(0)
        rows = pid * BM + tl.arange(0, BM)
        rmask = rows < n
        cs = tl.arange(0, R)

        acc = tl.zeros((BM, R), dtype=tl.float32)
        for k in range(K):
            j = tl.load(NBR + rows * K + k, mask=rmask, other=0).to(tl.int32)
            a = tl.load(VAL + rows * K + k, mask=rmask, other=0.0).to(tl.float32)
            xj = tl.load(X + j[:, None] * R + cs[None, :],
                         mask=rmask[:, None], other=0.0).to(tl.float32)
            acc += a[:, None] * xj

        rhs = tl.load(RHS + rows[:, None] * R + cs[None, :],
                      mask=rmask[:, None], other=0.0).to(tl.float32)
        res = rhs - acc                                   # (BM, R), in registers
        x = tl.load(X + rows[:, None] * R + cs[None, :],
                    mask=rmask[:, None], other=0.0).to(tl.float32)
        # W is (n, R, R) row-major. Accumulate one output component at a time, so
        # the (BM, R, R) tile never has to exist.
        out = x
        for a in range(R):
            wa = tl.load(W + rows[:, None] * (R * R) + a * R + cs[None, :],
                         mask=rmask[:, None], other=0.0).to(tl.float32)
            upd = tl.sum(wa * res, axis=1)                # (BM,)
            out = tl.where(cs[None, :] == a, out + upd[:, None], out)
        tl.store(OUT + rows[:, None] * R + cs[None, :], out, mask=rmask[:, None])


def fused_smooth_lr(x, rhs, W, ell, out=None):
    """x, rhs: (n, r).  W: (n, r, r).  ell: (nbr, val, K).  -> (n, r)"""
    n, R = x.shape
    nbr, val, K = ell
    if out is None:
        out = torch.empty_like(x)
    BM = 64
    _fused_smooth_lr_kernel[(triton.cdiv(n, BM),)](
        x, rhs, W, nbr, val, out, n, R=R, K=K, BM=BM, num_warps=4, num_stages=2)
    return out


if HAVE_TRITON:
    @triton.jit
    def _fused_resid_lr_kernel(X, RHS, W, NBR, VAL, OUT,
                               n, R: tl.constexpr, K: tl.constexpr, BM: tl.constexpr):
        """out[i,a] = sum_b W[i,a,b] * (rhs[i,b] - sum_j A[i,j] x[j,b])"""
        pid = tl.program_id(0)
        rows = pid * BM + tl.arange(0, BM)
        rmask = rows < n
        cs = tl.arange(0, R)
        acc = tl.zeros((BM, R), dtype=tl.float32)
        for k in range(K):
            j = tl.load(NBR + rows * K + k, mask=rmask, other=0).to(tl.int32)
            a = tl.load(VAL + rows * K + k, mask=rmask, other=0.0).to(tl.float32)
            xj = tl.load(X + j[:, None] * R + cs[None, :],
                         mask=rmask[:, None], other=0.0).to(tl.float32)
            acc += a[:, None] * xj
        rhs = tl.load(RHS + rows[:, None] * R + cs[None, :],
                      mask=rmask[:, None], other=0.0).to(tl.float32)
        res = rhs - acc
        out = tl.zeros((BM, R), dtype=tl.float32)
        for a in range(R):
            wa = tl.load(W + rows[:, None] * (R * R) + a * R + cs[None, :],
                         mask=rmask[:, None], other=0.0).to(tl.float32)
            upd = tl.sum(wa * res, axis=1)
            out = tl.where(cs[None, :] == a, out + upd[:, None], out)
        tl.store(OUT + rows[:, None] * R + cs[None, :], out, mask=rmask[:, None])


def fused_resid_lr(x, rhs, W, ell, out=None):
    """W (rhs - A x) in one pass. x, rhs: (n, r); W: (n, r, r). -> (n, r)"""
    n, R = x.shape
    nbr, val, K = ell
    if out is None:
        out = torch.empty_like(x)
    BM = 64
    _fused_resid_lr_kernel[(triton.cdiv(n, BM),)](
        x, rhs, W, nbr, val, out, n, R=R, K=K, BM=BM, num_warps=4, num_stages=2)
    return out


if HAVE_TRITON:
    @triton.jit
    def _fused_prolong_lr_kernel(X, XC, W, NBR, VAL, OUT,
                                 n, R: tl.constexpr, K: tl.constexpr,
                                 BM: tl.constexpr):
        """out[i,a] = x[i,a] + sum_b W[i,a,b] * (sum_j P[i,j] xc[j,b])

        Prolongation, per-node gain and fine-level update in one pass.
        """
        pid = tl.program_id(0)
        rows = pid * BM + tl.arange(0, BM)
        rmask = rows < n
        cs = tl.arange(0, R)
        acc = tl.zeros((BM, R), dtype=tl.float32)
        for k in range(K):
            j = tl.load(NBR + rows * K + k, mask=rmask, other=0).to(tl.int32)
            a = tl.load(VAL + rows * K + k, mask=rmask, other=0.0).to(tl.float32)
            xj = tl.load(XC + j[:, None] * R + cs[None, :],
                         mask=rmask[:, None], other=0.0).to(tl.float32)
            acc += a[:, None] * xj
        out = tl.load(X + rows[:, None] * R + cs[None, :],
                      mask=rmask[:, None], other=0.0).to(tl.float32)
        for a in range(R):
            wa = tl.load(W + rows[:, None] * (R * R) + a * R + cs[None, :],
                         mask=rmask[:, None], other=0.0).to(tl.float32)
            upd = tl.sum(wa * acc, axis=1)
            out = tl.where(cs[None, :] == a, out + upd[:, None], out)
        tl.store(OUT + rows[:, None] * R + cs[None, :], out, mask=rmask[:, None])


def fused_prolong_lr(x, xc, W, ell, out=None):
    """x: (n, r) fine state; xc: (nc, r) coarse; W: (n, r, r); ell over P. -> (n, r)"""
    n, R = x.shape
    nbr, val, K = ell
    if out is None:
        out = torch.empty_like(x)
    BM = 64
    _fused_prolong_lr_kernel[(triton.cdiv(n, BM),)](
        x, xc, W, nbr, val, out, n, R=R, K=K, BM=BM, num_warps=4, num_stages=2)
    return out
