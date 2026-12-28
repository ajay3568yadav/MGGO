#!/usr/bin/env python3
"""GPU construction of the evolution-strength smoothed-aggregation hierarchy.

Strength, prolongation and Galerkin products run on the device; aggregation uses
PyAMG on the host. The result is the item dict that features.to_device consumes.
"""
from __future__ import annotations


import os
import numpy as np
import scipy.sparse as sp
import torch


_SQRT_EPS = float(np.sqrt(np.finfo(float).eps))
# intermediate nonzeros above which a single SpGEMM is chunked instead
_SPGEMM_NNZ_BUDGET = 3e8
# If the predicted A^2 intermediate of the next strength measure exceeds this,
# stop coarsening, provided the level can be inverted densely.
_STRENGTH_WORK_BUDGET = 5e8
# largest coarsest level we are willing to invert densely
_MAX_DENSE_COARSE = 12288


# ─────────────────────────── CSR helpers on device ───────────────────────────
def csr_to_torch(A, dev="cuda", dtype=torch.float64):
    A = sp.csr_matrix(A)
    A.sort_indices()
    return torch.sparse_csr_tensor(
        torch.as_tensor(A.indptr, dtype=torch.int64, device=dev),
        torch.as_tensor(A.indices, dtype=torch.int64, device=dev),
        torch.as_tensor(A.data, dtype=dtype, device=dev), size=A.shape)


def torch_to_csr(T):
    T = T.to_sparse_csr()
    return sp.csr_matrix(
        (T.values().detach().cpu().numpy(),
         T.col_indices().detach().cpu().numpy(),
         T.crow_indices().detach().cpu().numpy()), shape=tuple(T.shape))


def _rows_of(indptr, nnz, dev):
    n = indptr.numel() - 1
    return torch.repeat_interleave(torch.arange(n, device=dev), indptr.diff())


def _keys(rows, cols, ncols):
    return rows.to(torch.int64) * int(ncols) + cols.to(torch.int64)


def _gather_at_pattern(src, rows_q, cols_q, ncols):
    """Values of `src` (CSR) at the (rows_q, cols_q) positions; 0 where absent.

    Both sides are row-major sorted, so a single global searchsorted over
    row*ncols+col keys resolves every lookup at once.
    """
    s_rows = _rows_of(src.crow_indices(), src.values().numel(), src.values().device)
    s_keys = _keys(s_rows, src.col_indices(), ncols)
    q_keys = _keys(rows_q, cols_q, ncols)
    pos = torch.searchsorted(s_keys, q_keys)
    pos_c = pos.clamp(max=max(s_keys.numel() - 1, 0))
    hit = (pos < s_keys.numel()) & (s_keys[pos_c] == q_keys)
    out = torch.zeros_like(q_keys, dtype=src.values().dtype)
    out[hit] = src.values()[pos_c[hit]]
    return out


def _build_csr(rows, cols, vals, shape, dev):
    """COO -> CSR with duplicate summation, dropping exact zeros."""
    keep = vals != 0
    rows, cols, vals = rows[keep], cols[keep], vals[keep]
    T = torch.sparse_coo_tensor(torch.stack([rows, cols]), vals, shape,
                                device=dev).coalesce()
    return T.to_sparse_csr()


def spectral_radius_gpu(DA, maxiter=30, tol=1e-4, seed=0):
    """Largest eigenvalue of D^-1 A (passed as `DA`) by `maxiter` power iterations.

    D^-1 A is similar to the symmetric D^-1/2 A D^-1/2, so its spectrum is real.
    `tol` is unused.
    """
    n = DA.shape[0]
    g = torch.Generator(device=DA.values().device).manual_seed(seed)
    v = torch.randn(n, 1, dtype=DA.values().dtype, device=DA.values().device,
                    generator=g)
    v = v / v.norm()
    # no convergence test: each one would cost a device-to-host sync
    lam = torch.zeros((), dtype=v.dtype, device=v.device)
    for _ in range(maxiter):
        w = torch.sparse.mm(DA, v)
        nw = w.norm()
        lam = nw
        v = w / nw.clamp_min(1e-300)
    lam = float(lam)
    return lam if np.isfinite(lam) and lam > 0 else 1.0


# ── fixed-pattern machinery ──────────────────────────────────────────────────
# Every value-producing step of the strength measure stays inside the sparsity
# pattern of A: the strength matrix is a masked product, and A is structurally
# symmetric, so symmetrisation needs no union. The transpose permutation and
# diagonal index are therefore computed once per level and reused.

def _pattern_index(indptr, indices, n, dev):
    """Row ids, diagonal mask and positions, transpose permutation and its validity."""
    rows = _rows_of(indptr, indices.numel(), dev)
    keys = _keys(rows, indices, n)
    isdiag = rows == indices
    diag_pos = torch.full((n,), -1, dtype=torch.int64, device=dev)
    dp = torch.nonzero(isdiag).ravel()
    diag_pos[rows[dp]] = dp
    # position of (c, r) for each entry (r, c); `ok` is False where the pattern
    # has no transposed entry
    tkeys = _keys(indices, rows, n)
    tpos = torch.searchsorted(keys, tkeys).clamp(max=keys.numel() - 1)
    ok = keys[tpos] == tkeys
    tpos = torch.where(ok, tpos, torch.arange(keys.numel(), device=dev))
    return rows, isdiag, diag_pos, tpos, ok


def _compact_csr(indptr, indices, data, keep, n, dev):
    """Drop the masked-out entries WITHOUT sorting: the survivors stay row-ordered."""
    idx = indices[keep]
    val = data[keep]
    rows = _rows_of(indptr, data.numel(), dev)[keep]
    counts = torch.bincount(rows, minlength=n)
    new_indptr = torch.zeros(n + 1, dtype=torch.int64, device=dev)
    torch.cumsum(counts, 0, out=new_indptr[1:])
    return torch.sparse_csr_tensor(new_indptr, idx, val, size=(n, n))


# ─────────────────────────── evolution strength ──────────────────────────────


def _csr_transpose(T):
    """A^T as CSR, via the COO transpose (much faster than rebuilding it)."""
    return T.to_sparse_coo().t().coalesce().to_sparse_csr()


def _csr_row_slice(T, r0, r1):
    """Rows [r0, r1) of a CSR tensor, as a CSR tensor with r1-r0 rows."""
    crow = T.crow_indices()
    start, end = int(crow[r0]), int(crow[r1])
    return torch.sparse_csr_tensor(crow[r0:r1 + 1] - crow[r0],
                                   T.col_indices()[start:end],
                                   T.values()[start:end],
                                   size=(r1 - r0, T.shape[1]))


def _masked_spgemm(At, rows_q, cols_q, n, chunk=None):
    """(At @ At) evaluated only at the (rows_q, cols_q) pattern.

    The full product is formed and then masked. When it is too large for one call,
    rows are processed in chunks, which bounds the intermediate and gives the same
    result.
    """
    dev = At.values().device
    if chunk is None:
        # Predict the intermediate size, the sum over nonzeros (i,k) of
        # nnz(row k), instead of letting cuSPARSE fail first.
        rowlen = At.crow_indices().diff()
        est = int(rowlen[At.col_indices()].sum())
        if est > _SPGEMM_NNZ_BUDGET:
            chunk = max(256, min(n, int(n * _SPGEMM_NNZ_BUDGET / max(est, 1))))
        else:
            try:
                prod = (At @ At).to_sparse_csr()
                v = _gather_at_pattern(prod, rows_q, cols_q, n)
                del prod
                torch.cuda.empty_cache()
                return v
            except (RuntimeError, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
                chunk = max(256, n // 8)
    out = torch.zeros(rows_q.numel(), dtype=At.values().dtype, device=dev)
    if chunk is None:
        chunk = max(256, n // 8)
    r0 = 0
    while r0 < n:
        r1 = min(n, r0 + chunk)
        try:
            blk = _csr_row_slice(At, r0, r1)
            prod = (blk @ At).to_sparse_csr()
        except (RuntimeError, torch.cuda.OutOfMemoryError):
            torch.cuda.empty_cache()
            if chunk <= 64:
                raise
            chunk = max(64, chunk // 4)
            continue
        sel = (rows_q >= r0) & (rows_q < r1)
        if sel.any():
            out[sel] = _gather_at_pattern(prod, rows_q[sel] - r0, cols_q[sel], n)
        del prod, blk
        torch.cuda.empty_cache()
        r0 = r1
    return out


def evolution_strength_gpu(A_t, epsilon=4.0, k=2, return_rho=False):
    """PyAMG's evolution strength measure (B = ones), on device, on A's pattern.

    `epsilon` is the drop tolerance and `k`, a power of two, the number of time
    steps. With `return_rho`, also returns the spectral radius of D^-1 A, which the
    caller reuses for the prolongation smoother.
    """
    dev = A_t.values().device
    n = A_t.shape[0]
    indptr, indices, data = A_t.crow_indices(), A_t.col_indices(), A_t.values()
    rows, isdiag, diag_pos, tpos, thit = _pattern_index(indptr, indices, n, dev)

    # D^-1 A
    diag = torch.where(diag_pos >= 0, data[diag_pos.clamp(min=0)],
                       torch.ones(n, dtype=data.dtype, device=dev))
    dinv = torch.where(diag.abs() > 0, 1.0 / diag, torch.ones_like(diag))
    DA = torch.sparse_csr_tensor(indptr, indices, data * dinv[rows], size=(n, n))
    rho = spectral_radius_gpu(DA)

    # one ODE step, transposed: Atilde = (I - (1/rho) D^-1 A)^T
    at_vals = -(1.0 / rho) * DA.values() + isdiag.to(data.dtype)
    At = _csr_transpose(torch.sparse_csr_tensor(indptr, indices, at_vals, size=(n, n)))

    # (Atilde^T)^2 restricted to pattern(A)
    for _ in range(max(int(np.log2(k)) - 1, 0)):
        At = (At @ At).to_sparse_csr()
    vals = _masked_spgemm(At, rows, indices, n)
    del At

    # ---- NullDim == 1 shortcut, B = 1 : Strength(i,j) = |1 - diag_i / z_ij|
    DAtil = torch.where(diag_pos >= 0, vals[diag_pos.clamp(min=0)],
                        torch.zeros(n, dtype=vals.dtype, device=dev))
    scaled = DAtil[rows]
    nz = vals != 0
    ratio = torch.where(nz, scaled / torch.where(nz, vals, torch.ones_like(vals)),
                        torch.zeros_like(vals))
    out = (1.0 - ratio).abs()
    out = torch.where((ratio.abs() < 1e-4) | ((scaled * vals) < 0) | (~nz),
                      torch.zeros_like(out), out)
    out = torch.where((out != 0) & (out < _SQRT_EPS), torch.full_like(out, 1e-4), out)

    # ---- distance filter: drop off-diagonals above epsilon x the row minimum
    if np.isfinite(epsilon):
        offd = (~isdiag) & (out != 0)
        big = torch.where(offd, out, torch.full_like(out, float("inf")))
        rmin = torch.full((n,), float("inf"), dtype=out.dtype, device=dev)
        rmin.scatter_reduce_(0, rows, big, reduce="amin", include_self=True)
        out = torch.where(offd & (out > epsilon * rmin[rows]),
                          torch.zeros_like(out), out)

    # ---- symmetrise on the fixed pattern, then unit diagonal, invert, row-scale
    sym = 0.5 * (out + torch.where(thit, out[tpos], torch.zeros_like(out)))
    sym = torch.where(isdiag, torch.ones_like(sym), sym)
    keep = sym != 0
    inv = torch.where(keep, 1.0 / torch.where(keep, sym, torch.ones_like(sym)),
                      torch.zeros_like(sym))
    rmax = torch.zeros(n, dtype=inv.dtype, device=dev)
    rmax.scatter_reduce_(0, rows, inv.abs(), reduce="amax", include_self=True)
    inv = inv / torch.where(rmax > 0, rmax, torch.ones_like(rmax))[rows]
    C = _compact_csr(indptr, indices, inv, keep, n, dev)
    return (C, rho) if return_rho else C


# ─────────────────────────── one hierarchy level ─────────────────────────────
def truncate_prolongation_gpu(P_t, theta):
    """Device version of hierarchy.evolution.truncate_prolongation.

    Drops entries below `theta` times the row maximum, then rescales so that each
    row sum is unchanged and P still interpolates the constant (the near-null
    space). Rows whose kept entries nearly cancel are not rescaled. theta <= 0
    returns P unchanged.
    """
    if theta <= 0.0:
        return P_t
    indptr, indices, data = P_t.crow_indices(), P_t.col_indices(), P_t.values()
    n = P_t.shape[0]
    if data.numel() == 0:
        return P_t
    dev = data.device
    deg = indptr.diff()
    rows = torch.repeat_interleave(torch.arange(n, device=dev), deg)
    d = data.double()
    absd = d.abs()
    rowmax = torch.zeros(n, dtype=torch.float64, device=dev)
    rowmax.scatter_reduce_(0, rows, absd, reduce="amax", include_self=True)
    before = torch.zeros(n, dtype=torch.float64, device=dev).index_add_(0, rows, d)
    keep = absd >= theta * rowmax[rows]
    d2 = torch.where(keep, d, torch.zeros_like(d))
    after = torch.zeros(n, dtype=torch.float64, device=dev).index_add_(0, rows, d2)
    safe = after.abs() > 1e-12 * before.abs().clamp_min(1e-300)
    scale = torch.ones(n, dtype=torch.float64, device=dev)
    scale[safe] = before[safe] / after[safe]
    vals = (d2 * scale[rows])
    nzm = vals != 0
    if bool((~nzm).any()):                      # compact, as eliminate_zeros() does
        ncol = indices[nzm]
        counts = torch.zeros(n, dtype=indptr.dtype, device=dev)
        counts.index_add_(0, rows[nzm], torch.ones(int(nzm.sum()), dtype=indptr.dtype,
                                                   device=dev))
        nip = torch.zeros(n + 1, dtype=indptr.dtype, device=dev)
        nip[1:] = torch.cumsum(counts, 0)
        return torch.sparse_csr_tensor(nip, ncol, vals[nzm].to(data.dtype),
                                       size=P_t.shape)
    return torch.sparse_csr_tensor(indptr, indices, vals.to(data.dtype), size=P_t.shape)


def galerkin_gpu(P_t, A_t):
    """P^T A P on device."""
    PT = _csr_transpose(P_t)
    return ((PT @ A_t).to_sparse_csr() @ P_t).to_sparse_csr()


def smoothed_p_gpu(A_t, par, nc, lam):
    """P = (I - (4/(3 lam)) D^-1 A) P_tentative.

    P_tentative maps node i to aggregate par[i]; lam is the spectral radius of D^-1 A.
    """
    dev = A_t.values().device
    n = A_t.shape[0]
    indptr, indices, data = A_t.crow_indices(), A_t.col_indices(), A_t.values()
    rows = _rows_of(indptr, data.numel(), dev)
    diag = _gather_at_pattern(A_t, torch.arange(n, device=dev),
                              torch.arange(n, device=dev), n)
    dinv = torch.where(diag.abs() > 0, 1.0 / diag, torch.ones_like(diag))
    w = 4.0 / (3.0 * max(lam, 1e-12))
    Pt = torch.sparse_csr_tensor(
        torch.arange(n + 1, device=dev, dtype=torch.int64), par,
        torch.ones(n, dtype=data.dtype, device=dev), size=(n, nc))
    AP = (A_t @ Pt).to_sparse_csr()
    ap_rows = _rows_of(AP.crow_indices(), AP.values().numel(), dev)
    corr_r, corr_c = ap_rows, AP.col_indices()
    corr_v = -(w * dinv[ap_rows]) * AP.values()
    return _build_csr(torch.cat([torch.arange(n, device=dev), corr_r]),
                      torch.cat([par, corr_c]),
                      torch.cat([torch.ones(n, dtype=data.dtype, device=dev), corr_v]),
                      (n, nc), dev)


# ── item construction on the device ───────────────────────────────────────────
# GPU counterpart of features.build_cached: it reuses the operators already on
# the device instead of recomputing them on the host.

def level_features_gpu(A_t):
    """graph.level_features on device: the same seven features."""
    dev = A_t.values().device
    n = A_t.shape[0]
    indptr, indices, data = A_t.crow_indices(), A_t.col_indices(), A_t.values()
    rows = _rows_of(indptr, data.numel(), dev)
    diag_pos = torch.full((n,), -1, dtype=torch.int64, device=dev)
    dp = torch.nonzero(rows == indices).ravel()
    diag_pos[rows[dp]] = dp
    d = torch.where(diag_pos >= 0, data[diag_pos.clamp(min=0)],
                    torch.zeros(n, dtype=data.dtype, device=dev)).clamp_min(1e-30)

    off = rows != indices
    r, v = rows[off], data[off].abs()
    p = v / d[r]
    deg = torch.bincount(r, minlength=n)
    psum = torch.zeros(n, dtype=p.dtype, device=dev).index_add_(0, r, p)
    pmax = torch.zeros(n, dtype=p.dtype, device=dev)
    pmax.scatter_reduce_(0, r, p, reduce="amax", include_self=True)
    pmin = torch.full((n,), float("inf"), dtype=p.dtype, device=dev)
    pmin.scatter_reduce_(0, r, p, reduce="amin", include_self=True)
    pmin = torch.where(deg > 0, pmin, torch.zeros_like(pmin))
    pmax = torch.where(deg > 0, pmax, torch.zeros_like(pmax))

    q = p / psum[r].clamp_min(1e-30)
    ent = torch.zeros(n, dtype=p.dtype, device=dev).index_add_(
        0, r, -(q * torch.log(q.clamp_min(1e-30))))
    ent = ent / torch.log(deg.to(p.dtype).clamp_min(2))
    pad_frac = (1.0 - psum).clamp(0.0, 1.0)
    return torch.stack([
        pad_frac,
        (pad_frac > 1e-9).to(p.dtype),
        torch.log10(1.0 + deg.to(p.dtype)) / 2.0,
        pmax, pmin, ent,
        pmin / pmax.clamp_min(1e-30),
    ], 1).to(torch.float32)


def _scaled_csr(A_t, dinv):
    """Ahat = D^-1/2 A D^-1/2, as float32 values on A's own pattern."""
    dev = A_t.values().device
    indptr, indices, data = A_t.crow_indices(), A_t.col_indices(), A_t.values()
    rows = _rows_of(indptr, data.numel(), dev)
    return (data * dinv[rows] * dinv[indices]).to(torch.float32)


def _lmax_scaled(indptr, indices, vals, n, iters=20, cap=None):
    """lambda_max of the scaled operator by power iteration, clipped to [1e-3, cap]."""
    dev = vals.device
    Ah = torch.sparse_csr_tensor(indptr, indices, vals.double(), size=(n, n))
    g = torch.Generator(device=dev).manual_seed(0)
    v = torch.randn(n, 1, dtype=torch.float64, device=dev, generator=g)
    v = v / v.norm().clamp_min(1e-30)
    lm = torch.zeros((), dtype=torch.float64, device=dev)
    for _ in range(iters):
        w = torch.sparse.mm(Ah, v)
        nw = w.norm()
        lm = nw
        v = w / nw.clamp_min(1e-300)
    lm = float(lm)
    if not np.isfinite(lm) or lm <= 0:
        lm = 1.0
    if cap is None:
        cap = float(_pt_lmax_cap())
    return float(np.clip(lm, 1e-3, cap))


def _pt_lmax_cap():
    from mggo import features as _pt
    return getattr(_pt, "_LMAX_CAP", 2.0)


def _stop_coarsening(A_t, stop_below):
    """Whether to stop coarsening at A_t.

    True at or below `stop_below` rows, or when the next strength measure is
    predicted to be too expensive and A_t is small enough to invert densely. Judging
    predicted work is more robust than a row-count threshold alone.
    """
    n = A_t.shape[0]
    if stop_below and n <= stop_below:
        return True
    rowlen = A_t.crow_indices().diff()
    est = int(rowlen[A_t.col_indices()].sum())
    return est > _STRENGTH_WORK_BUDGET and n <= _MAX_DENSE_COARSE


def build_item_gpu(src, levels_A, levels_P, parents, sizes, dev="cuda",
                   case=None, rhos=None):
    """Build the dict features.to_device consumes from device-resident operators.

    `levels_A`, `levels_P` and `parents` come from build_hierarchy_and_item. `rhos`
    optionally maps level -> spectral radius of D^-1 A. No reference solution is
    computed here, so x and x_hat are zero.
    """
    from mggo.graph import load_case
    if case is None:
        case = load_case(src)
    K = len(levels_A)

    indptrs, indices_l, vals_l, feats, pars = [], [], [], [], []
    dinvs, lmax = [], []
    for k in range(K):
        A_t = levels_A[k]
        n = A_t.shape[0]
        ip, ic, dt = A_t.crow_indices(), A_t.col_indices(), A_t.values()
        rows = _rows_of(ip, dt.numel(), dev)
        diag_pos = torch.full((n,), -1, dtype=torch.int64, device=dev)
        dp = torch.nonzero(rows == ic).ravel()
        diag_pos[rows[dp]] = dp
        d = torch.where(diag_pos >= 0, dt[diag_pos.clamp(min=0)],
                        torch.zeros(n, dtype=dt.dtype, device=dev)).clamp_min(1e-30)
        dinv = 1.0 / torch.sqrt(d)
        dinvs.append(dinv)
        v32 = _scaled_csr(A_t, dinv)
        indptrs.append(ip.to(torch.int32)); indices_l.append(ic.to(torch.int32))
        vals_l.append(v32)
        feats.append(level_features_gpu(A_t))
        # D^-1/2 A D^-1/2 is similar to D^-1 A, so the radius already computed by
        # the strength measure can be reused.
        r_k = None if rhos is None else rhos.get(k)
        cap_ = float(_pt_lmax_cap())
        lmax.append(float(np.clip(r_k, 1e-3, cap_)) if r_k is not None
                    else _lmax_scaled(ip, ic, v32, n))
        if k > 0:
            pars.append(parents[k].to(torch.int32))

    pptr, pind, pval, pnnz = [], [], [], []
    for k in range(1, K):
        P = levels_P.get(k)
        if P is None:
            pnnz.append(0); continue
        df = 1.0 / dinvs[k - 1]
        dc = dinvs[k]
        ip, ic, dt = P.crow_indices(), P.col_indices(), P.values()
        rr = _rows_of(ip, dt.numel(), dev)
        pptr.append(ip.to(torch.int32)); pind.append(ic.to(torch.int32))
        pval.append((dt * df[rr] * dc[ic]).to(torch.float32))
        pnnz.append(int(dt.numel()))

    d0 = dinvs[0]
    n0 = levels_A[0].shape[0]
    b_ir = torch.as_tensor(np.asarray(case["b_ir"], np.float64), device=dev)
    u = torch.zeros(n0, dtype=torch.float64, device=dev)
    cat = lambda xs, dt_: (torch.cat(xs) if xs else
                           torch.zeros(0, dtype=dt_, device=dev))
    return {
        "sizes": np.asarray(sizes[:K], dtype=np.int64),
        "nnz": np.asarray([int(v.numel()) for v in vals_l], dtype=np.int64),
        "indptr": cat(indptrs, torch.int32),
        "indices": cat(indices_l, torch.int32),
        "val": cat(vals_l, torch.float32),
        "feat": torch.cat(feats, 0),
        "parent": cat(pars, torch.int32),
        "pnnz": np.asarray(pnnz, dtype=np.int64),
        "lmax": np.asarray(lmax, dtype=np.float32),
        "pptr": cat(pptr, torch.int32),
        "pind": cat(pind, torch.int32),
        "pval": cat(pval, torch.float32),
        "b_hat": (b_ir * d0).to(torch.float32),
        "x_hat": (u / d0).to(torch.float32),
        "x": u.to(torch.float32),
        "dinv_sqrt": d0.to(torch.float32),
        "gid": torch.zeros(n0, dtype=torch.int32, device=dev),
        "n": int(n0),
    }


# Prolongation truncation is applied only to large grids. Smaller ones are
# launch-latency bound, so dropping weights costs iterations without saving time.
THETA_AUTO_NODES = int(os.environ.get("MGGO_THETA_NODES", "1000000"))
THETA_AUTO = float(os.environ.get("MGGO_THETA", "0.3"))


def build_hierarchy_and_item(src, min_coarse=48, max_levels=14, theta=None,
                             stop_below=0, dev="cuda", case=None):
    """Build the hierarchy on the device and return the solver's item dict.

    The system is always loaded from `src`. theta is the prolongation truncation
    threshold; if None it is picked from the size of the `case` argument (0 when
    none is given). Returns None if no coarse level could be built.
    """
    if theta is None:
        n0 = int(case["A"].shape[0]) if case is not None and "A" in case else 0
        theta = THETA_AUTO if n0 >= THETA_AUTO_NODES else 0.0
    import pyamg
    from mggo.graph import load_case

    case = load_case(src)
    A = sp.csr_matrix(case["A"]).astype(np.float64)
    A_t = csr_to_torch(A, dev)
    levels_A, levels_P, parents, rhos = [A_t], {}, {}, {}
    sizes = [A.shape[0]]
    k = 1
    while A_t.shape[0] > min_coarse and k < max_levels:
        C_t, rho = evolution_strength_gpu(A_t, epsilon=4.0, k=2, return_rho=True)
        rhos[k - 1] = rho
        C = torch_to_csr(C_t)
        Agg, _ = pyamg.aggregation.standard_aggregation(C.tocsr())
        Agg = Agg.tocsr()
        if Agg.shape[1] < 2 or Agg.shape[1] >= A_t.shape[0]:
            break
        n = A_t.shape[0]
        par = np.zeros(n, dtype=np.int64)
        rr = np.repeat(np.arange(Agg.shape[0]), np.diff(Agg.indptr))
        par[rr] = Agg.indices
        nc = int(Agg.shape[1])
        lam = rho                       # same rho(D^-1 A) the strength measure used
        par_t = torch.as_tensor(par, dtype=torch.int64, device=dev)
        P_t = smoothed_p_gpu(A_t, par_t, nc, lam)
        if theta > 0.0:
            P_t = truncate_prolongation_gpu(P_t, theta)
        A_t = galerkin_gpu(P_t, A_t)
        levels_A.append(A_t); levels_P[k] = P_t; parents[k] = par_t
        sizes.append(nc); k += 1
        if len(sizes) >= 3 and _stop_coarsening(A_t, stop_below):
            break
    if len(sizes) < 2:
        return None
    return build_item_gpu(src, levels_A, levels_P, parents, sizes, dev,
                          case=case, rhos=rhos)
