"""Torch packaging of a PDN case: Jacobi-scaled sparse operators and node features.

The working matrix is D^-1/2 A D^-1/2, which has a unit diagonal, so the absolute
conductance scale of a technology does not reach the network.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from mggo.graph import load_case, prepare

# Upper clip on the per-level lambda_max estimate (see build_cached). Jacobi-scaled
# Galerkin coarse operators can exceed 2; the package __init__ sets 4.0.
_LMAX_CAP = float(os.environ.get("MGGO_LMAX_CAP", "2.0"))


def _flag(name):
    return os.environ.get(name, "0") not in ("0", "", "false", "False")


# Optional extra node features. All derive from A alone, never from b, so the
# network stays linear in b:
#   MGGO_PHYS_FEAT=1  lambda_max of the level and the per-node contraction of one
#                     damped-Jacobi sweep on a fixed random vector.
#   MGGO_FEAT_NORM=1  standardise features per design and level; this removes
#                     distribution shift but also their absolute level.
#   MGGO_PROBE=<k>    solve Ahat y = 1 with k classical V-cycles; add |y| per node
#                     and the log10 probe gain per design.
_PHYS_FEAT = _flag("MGGO_PHYS_FEAT")
_FEAT_NORM = _flag("MGGO_FEAT_NORM")
_PROBE = int(os.environ.get("MGGO_PROBE", "0"))
# Probes that fell back to plain Jacobi, which leaves the probe features
# uninformative. Check this if they look constant.
_PROBE_FALLBACKS = []


def feat_dim(base=7):
    """Encoder input width implied by the active feature flags."""
    return (base + (2 if _PHYS_FEAT else 0) + (2 if _PROBE > 0 else 0)
            + (1 if (_PROBE > 0 and _INTERP_ERR) else 0))


# MGGO_INTERP_ERR=1 (needs MGGO_PROBE>0) adds a per-node interpolation error of the
# probe map y, |y - P(P^T y) / P(P^T 1)|, divided by its level mean. It marks
# where the coarse grid cannot represent the smooth error.
_INTERP_ERR = _flag("MGGO_INTERP_ERR")

# Treatment of the coarsest level: "none" (no correction), "smooth" (relax) or
# "exact" (dense inverse). The package __init__ defaults it to "exact".
# Checkpoints record it, and evaluation.load_arm refuses a mismatch.
_COARSE = os.environ.get("MGGO_COARSE", "none").lower()
assert _COARSE in ("none", "smooth", "exact"), f"MGGO_COARSE={_COARSE}"


def _augment_features(feat, csr, n, lmax, device):
    """Append the MGGO_PHYS_FEAT channels and apply MGGO_FEAT_NORM."""
    if _PHYS_FEAT:
        w = 4.0 / (3.0 * max(lmax, 1e-12))
        # fixed seed: the feature must be identical between runs on the same design
        g = torch.Generator(device="cpu").manual_seed(1234)
        v = torch.randn(n, 1, generator=g).to(device=device, dtype=feat.dtype)
        Av = torch.sparse.mm(csr, v.contiguous())
        # Ahat has a unit diagonal, so the Jacobi sweep needs no divide
        contract = (v - w * Av).abs() / v.abs().clamp_min(1e-12)
        cols = [feat,
                torch.full((n, 1), lmax, device=device, dtype=feat.dtype),
                contract.clamp(0.0, 4.0)]
        feat = torch.cat(cols, dim=1)
    if _FEAT_NORM:
        mu = feat.mean(0, keepdim=True)
        sd = feat.std(0, keepdim=True).clamp_min(1e-6)
        feat = (feat - mu) / sd
    return feat


def build_cached(phys_path, hier_path):
    """Load a case and its cached hierarchy and build the per-level operators.

    Numpy-only, so it can run inside DataLoader workers. `hier_path` holds the parent
    maps, and optionally smoothed prolongations P, written by
    mggo.hierarchy.evolution. Galerkin operators and
    features are recomputed here.

    Returns level-concatenated CSR buffers and features, the scaled right-hand side
    b_hat and the reference IR drop x (x_hat in scaled coordinates).
    """
    from mggo.graph import coarsen_operator, prepare

    case = load_case(phys_path)
    h = np.load(hier_path)
    K = int(h["n_levels"])

    from scipy.sparse import csr_matrix

    levels = [{"A": case["A"], "n": case["A"].shape[0], "kind": "fine"}]
    for k in range(1, K):
        parent = h[f"parent_{k}"].astype(np.int64)
        n_c = int(h["sizes"][k])
        if f"P_indptr_{k}" in h:
            # Galerkin operator from the same smoothed P the model transfers with; a
            # mismatch between the two makes the V-cycle converge poorly or diverge.
            P = csr_matrix((h[f"P_data_{k}"].astype(np.float64),
                            h[f"P_indices_{k}"].astype(np.int64),
                            h[f"P_indptr_{k}"].astype(np.int64)),
                           shape=(levels[-1]["A"].shape[0], n_c))
            Ac = (P.T @ levels[-1]["A"] @ P).tocsr()
        else:
            P = None
            Ac, _ = coarsen_operator(levels[-1]["A"], parent, n_c)
        levels.append({"A": Ac, "n": n_c, "parent": parent, "kind": "cached",
                       "P_raw": P})
    prepare(case, levels)

    # Concatenate all levels into a few large buffers, so to_device needs only a
    # few pinned transfers. int32 indices keep the bytes moved down.
    indptrs, indices, vals, feats, pars = [], [], [], [], []
    for L in levels:
        S = L["A"].tocsr()
        S.sort_indices()
        dinv = L["dinv_sqrt"]
        rowrep = np.repeat(np.arange(S.shape[0]), np.diff(S.indptr))
        indptrs.append(S.indptr.astype(np.int32))
        indices.append(S.indices.astype(np.int32))
        vals.append((S.data * dinv[rowrep] * dinv[S.indices]).astype(np.float32))
        feats.append(L["feat"])
        if "parent" in L:
            pars.append(L["parent"].astype(np.int32))

    # Prolongation in Jacobi-scaled coordinates: since xhat = D^1/2 x,
    # Phat = D_f^1/2 P D_c^-1/2.
    pptr, pind, pval, pnnz, pshape = [], [], [], [], []
    for k in range(1, len(levels)):
        Praw = levels[k].get("P_raw")
        if Praw is None:
            pnnz.append(0)
            continue
        df = 1.0 / levels[k - 1]["dinv_sqrt"]      # D_f^{1/2}
        dc = levels[k]["dinv_sqrt"]                # D_c^{-1/2}
        Ph = Praw.tocsr()
        rr = np.repeat(np.arange(Ph.shape[0]), np.diff(Ph.indptr))
        Ph = csr_matrix((Ph.data * df[rr] * dc[Ph.indices], Ph.indices, Ph.indptr),
                        shape=Ph.shape)
        Ph.sort_indices()
        pptr.append(Ph.indptr.astype(np.int32))
        pind.append(Ph.indices.astype(np.int32))
        pval.append(Ph.data.astype(np.float32))
        pnnz.append(Ph.nnz)
        pshape.append((Ph.shape[0], Ph.shape[1]))

    # lambda_max of the scaled operator per level (20 power iterations). It sets
    # the reference smoothing weight 4/(3*lambda_max).
    lmax = []
    for L in levels:
        S = L["A"].tocsr()
        dv = L["dinv_sqrt"]
        rr = np.repeat(np.arange(S.shape[0]), np.diff(S.indptr))
        Ah = csr_matrix((S.data * dv[rr] * dv[S.indices], S.indices, S.indptr),
                        shape=S.shape)
        v = np.random.default_rng(0).standard_normal(S.shape[0])
        v /= max(np.linalg.norm(v), 1e-30)
        lm = 1.0
        for _ in range(20):
            w_ = Ah @ v
            lm = np.linalg.norm(w_)
            if lm < 1e-30:
                lm = 1.0
                break
            v = w_ / lm
        # Clipped at _LMAX_CAP. Under-estimating lambda_max makes the reference
        # weight too large, and the smoother can then amplify.
        lmax.append(float(np.clip(lm, 1e-3, _LMAX_CAP)))

    d0 = levels[0]["dinv_sqrt"]
    u = h["u"].astype(np.float64)
    return {
        "sizes": np.array([L["n"] for L in levels], dtype=np.int64),
        "nnz": np.array([len(v) for v in vals], dtype=np.int64),
        "indptr": np.concatenate(indptrs),
        "indices": np.concatenate(indices),
        "val": np.concatenate(vals),
        "feat": np.concatenate(feats, 0),
        "parent": np.concatenate(pars) if pars else np.zeros(0, np.int32),
        "pnnz": np.asarray(pnnz, dtype=np.int64),
        "lmax": np.asarray(lmax, dtype=np.float32),
        "pptr": np.concatenate(pptr) if pptr else np.zeros(0, np.int32),
        "pind": np.concatenate(pind) if pind else np.zeros(0, np.int32),
        "pval": np.concatenate(pval) if pval else np.zeros(0, np.float32),
        "b_hat": (case["b_ir"] * d0).astype(np.float32),
        "x_hat": (u / d0).astype(np.float32),
        "x": u.astype(np.float32),
        "dinv_sqrt": d0.astype(np.float32),
        "n": int(case["A"].shape[0]),
        "layer": case["layer"].astype(np.int16),
        "coords": case["coords"].astype(np.float32),
    }


def merge(items):
    """Turn a training batch into one system. Only one design per batch is supported."""
    if len(items) != 1:
        raise ValueError("training takes one design per batch (--graphs 1)")
    it = dict(items[0])
    it["gid"] = np.zeros(it["n"], np.int32)
    it["n_graphs"] = 1
    return it


TENSOR_KEYS = ("indptr", "indices", "val", "feat", "parent",
               "pptr", "pind", "pval",
               "b_hat", "x_hat", "x", "dinv_sqrt", "gid")


def as_tensors(item):
    """numpy -> CPU tensors, so the DataLoader can pin them."""
    item = dict(item)
    item.setdefault("gid", np.zeros(item["n"], np.int32))
    out = {k: torch.from_numpy(np.ascontiguousarray(item[k])) for k in TENSOR_KEYS}
    out["sizes"] = item["sizes"]
    out["nnz"] = item["nnz"]
    out["pnnz"] = item.get("pnnz", np.zeros(0, np.int64))
    out["lmax"] = item.get("lmax", np.ones(len(item["sizes"]), np.float32))
    out["n"] = item["n"]
    out["n_graphs"] = item.get("n_graphs", 1)
    return out


def _probe_vcycle(levels, k, x, rhs, nu=2):
    """Classical V-cycle (omega = 4/(3*lmax), nothing learned) used by the probe."""
    L = levels[k]
    Ah = L["Ahat"]["csr"]
    w = 4.0 / (3.0 * max(float(L.get("lmax", 1.0)), 1e-12))
    for _ in range(nu):
        x = x + w * (rhs - torch.sparse.mm(Ah, x.contiguous()))
    # Transfers between levels k and k+1 are stored on level k+1:
    # levels[k+1]["P"] has shape (n_k, n_{k+1}), as in MGGO._vcycle.
    nxt = levels[k + 1] if k + 1 < len(levels) else None
    P = nxt.get("P") if nxt is not None else None
    PT = nxt.get("PT") if nxt is not None else None
    if P is None or PT is None:
        return x
    r = rhs - torch.sparse.mm(Ah, x.contiguous())
    rc = torch.sparse.mm(PT, r.contiguous())
    xc = _probe_vcycle(levels, k + 1, torch.zeros_like(rc), rc, nu)
    x = x + torch.sparse.mm(P, xc.contiguous())
    for _ in range(nu):
        x = x + w * (rhs - torch.sparse.mm(Ah, x.contiguous()))
    return x


def _attach_probe(levels, k_cycles, device):
    """Solve Ahat y = 1 with `k_cycles` classical V-cycles and append probe features.

    The right-hand side is all ones, not the design's currents, so the features
    depend on A alone and the network stays linear in b. Only the fine level is
    solved; the map is restricted to coarser levels with PT, which is much cheaper.

    Appended on each level: |y| / mean|y| (per node), log10(||y|| / sqrt(n)) of the
    fine level (per design) and, with MGGO_INTERP_ERR, the interpolation error.
    """
    K = len(levels)
    dt0 = levels[0]["feat"].dtype
    n0 = levels[0]["n"]
    rhs0 = torch.ones(n0, 1, device=device, dtype=dt0)
    y0 = torch.zeros_like(rhs0)
    try:
        for _ in range(k_cycles):
            y0 = _probe_vcycle(levels, 0, y0, rhs0)
    except Exception as e:
        # Fall back to damped Jacobi, keeping the input width, and record it:
        # Jacobi barely touches the smallest modes, so the feature is then
        # uninformative.
        _PROBE_FALLBACKS.append((0, type(e).__name__, str(e)[:120]))
        Ah = levels[0]["Ahat"]["csr"]
        w = 4.0 / (3.0 * max(float(levels[0].get("lmax", 1.0)), 1e-12))
        for _ in range(4 * k_cycles):
            y0 = y0 + w * (rhs0 - torch.sparse.mm(Ah, y0.contiguous()))

    gain = float(y0.abs().norm().item() / max(n0 ** 0.5, 1e-30))
    log_gain = float(np.log10(max(gain, 1e-30)))

    # restrict the fine map down with the same PT the V-cycle uses
    maps = [y0.abs()]
    for k in range(1, K):
        PT = levels[k].get("PT")
        if PT is None:
            maps.append(torch.ones(levels[k]["n"], 1, device=device, dtype=dt0))
        else:
            maps.append(torch.sparse.mm(PT, maps[-1].contiguous()).abs())

    # per-node interpolation error of the probe map (see _INTERP_ERR)
    ierr = [None] * K
    if _INTERP_ERR:
        for k in range(K):
            nxt = levels[k + 1] if k + 1 < K else None
            P = nxt.get("P") if nxt is not None else None
            PT = nxt.get("PT") if nxt is not None else None
            if P is None or PT is None:
                ierr[k] = torch.zeros(levels[k]["n"], 1, device=device, dtype=dt0)
                continue
            y = maps[k]
            ones = torch.ones_like(y)
            num = torch.sparse.mm(P, torch.sparse.mm(PT, y.contiguous()).contiguous())
            den = torch.sparse.mm(P, torch.sparse.mm(PT, ones.contiguous()).contiguous())
            back = num / den.clamp_min(1e-30)
            e = (y - back).abs()
            # Also keep the unnormalised global error ||e|| / ||y||, since dividing
            # the per-node map by its mean removes this magnitude.
            _yn = float(y.norm().item())
            gie = float(e.norm().item()) / _yn if _yn > 1e-20 else 0.0
            if not np.isfinite(gie):
                gie = 0.0
            levels[k]["interp_err_global"] = gie
            ierr[k] = e / e.mean().clamp_min(1e-30)

    for k in range(K):
        n = levels[k]["n"]
        dt = levels[k]["feat"].dtype
        node = maps[k].to(dt)
        node = node / node.mean().clamp_min(1e-30)
        if _FEAT_NORM:
            # Standardise the per-node map only: the gain column is constant across
            # nodes, so standardising it would zero it out.
            node = (node - node.mean()) / node.std().clamp_min(1e-6)
        gcol = torch.full((n, 1), log_gain, device=device, dtype=dt)
        levels[k]["probe_gain"] = gain
        cols = [levels[k]["feat"], node.clamp(-50, 50), gcol]
        if _INTERP_ERR:
            ie = ierr[k].to(dt)
            levels[k]["interp_err_mean"] = float(ie.mean().item())
            if _FEAT_NORM:
                ie = (ie - ie.mean()) / ie.std().clamp_min(1e-6)
            cols.append(ie.clamp(-50, 50))
        levels[k]["feat"] = torch.cat(cols, 1)


# Largest coarsest level inverted densely, and a record of skipped inversions.
_COARSE_CAP = int(os.environ.get("MGGO_COARSE_CAP", "8192"))
_COARSE_SKIPS = []


def _attach_coarse_inverse(levels):
    """Attach the dense inverse of the coarsest level's Ahat as levels[-1]["Ainv"].

    Without it (or coarse smoothing) the coarsest level contributes no correction,
    although it carries the smooth, near-null-space part of the solution. Computed
    in float64 by Cholesky (Ahat is SPD). If the level is too large or the
    factorisation fails, nothing is attached and the reason is recorded, rather
    than substituting a pseudo-inverse. Block-diagonal batches need no special case.
    """
    L = levels[-1]
    n = int(L["n"])
    if n > _COARSE_CAP:
        _COARSE_SKIPS.append(("too_large", n))
        return
    try:
        A = L["Ahat"]["csr"].to_dense().double()
        I = torch.eye(n, device=A.device, dtype=A.dtype)
        L["Ainv"] = torch.cholesky_solve(
            I, torch.linalg.cholesky(A)).to(L["Ahat"]["csr"].dtype)
    except Exception as exc:                       # degenerate coarsest operator
        _COARSE_SKIPS.append((type(exc).__name__, n))


def to_device(item, device, non_blocking=True):
    """Move an item to `device` and slice it into per-level operators and features.

    Attaches the probe features and the coarse inverse when enabled. Returns a dict
    with "levels", b_hat, x_hat, x, dinv_sqrt, gid, n and n_graphs.
    """
    if not torch.is_tensor(item.get("val")):
        item = as_tensors(item)
    t = {k: item[k].to(device, non_blocking=non_blocking) for k in TENSOR_KEYS}

    sizes, nnz = item["sizes"], item["nnz"]
    pnnz = item.get("pnnz", np.zeros(0, np.int64))

    levels, eo, no, po, io = [], 0, 0, 0, 0
    ppo = peo = 0
    for k, n in enumerate(sizes):
        n = int(n)
        e = int(nnz[k])
        csr = torch.sparse_csr_tensor(
            t["indptr"][io:io + n + 1], t["indices"][eo:eo + e],
            t["val"][eo:eo + e], size=(n, n),
        )
        lmax_k = float(item["lmax"][k]) if "lmax" in item else 1.0
        feat = t["feat"][no:no + n]
        if _PHYS_FEAT or _FEAT_NORM:
            feat = _augment_features(feat, csr, n, lmax_k, device)
        lv = {
            "n": n,
            "lmax": lmax_k,
            "Ahat": {"n": n, "csr": csr},
            "feat": feat,
            "parent": None,
        }
        if k > 0:
            prev = int(sizes[k - 1])
            lv["parent"] = t["parent"][po:po + prev].long()
            po += prev
            # scaled prolongation Phat: (prev x n).  Present only for
            # hierarchies built with an explicit smoothed P.
            pe = int(pnnz[k - 1]) if len(pnnz) >= k else 0
            if pe > 0:
                lv["P"] = torch.sparse_csr_tensor(
                    t["pptr"][ppo:ppo + prev + 1], t["pind"][peo:peo + pe],
                    t["pval"][peo:peo + pe], size=(prev, n))
                # restriction is the transpose of the same operator; caching it
                # avoids rebuilding a CSR transpose inside every V-cycle
                lv["PT"] = lv["P"].t().to_sparse_csr()
                ppo += prev + 1
                peo += pe
        levels.append(lv)
        eo += e
        no += n
        io += n + 1

    if _PROBE > 0:
        _attach_probe(levels, _PROBE, device)
    if _COARSE == "exact":
        _attach_coarse_inverse(levels)

    out = {"levels": levels, "n": int(item["n"]),
           "n_graphs": int(item.get("n_graphs", 1)), "gid": t["gid"].long()}
    levels[0]["gid"] = out["gid"]
    levels[0]["n_graphs"] = out["n_graphs"]
    for k in ("b_hat", "x_hat", "x", "dinv_sqrt"):
        out[k] = t[k]
    return out
