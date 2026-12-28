"""SPICE netlist to reduced conductance system.

Eliminating the pad nodes of G V = J leaves the SPD system A x = b. Near-short
resistors are contracted before the system is formed.
"""
from __future__ import annotations

import os

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components

# ── short-circuit contraction ────────────────────────────────────────────────
# Near-zero-resistance branches make A extremely ill-conditioned and stall
# iterative solvers, so their end nodes are merged. The error introduced is the
# voltage across the branch, I/g. A branch is contracted when its conductance
# exceeds PDN_SHORT_RATIO times the median (relative, because the absolute scale
# depends on the technology). A ratio <= 0 disables this.
SHORT_RATIO = float(os.environ.get("PDN_SHORT_RATIO", "1e4"))


def contract_shorts(N, ei, ej, eg, J, pad_idx, pad_v, coords, layer,
                    ratio=None):
    """Merge nodes joined by near-zero-resistance branches.

    Parallel branches and node currents are summed, merged pads take the highest
    voltage, coordinates are averaged and the lowest layer index is kept. Returns
    the reduced (N, ei, ej, eg, J, pad_idx, pad_v, coords, layer) and `lab`, the
    original-to-merged node map (identity if nothing was merged).
    """
    ratio = SHORT_RATIO if ratio is None else ratio
    lab = np.arange(N, dtype=np.int64)
    pos = eg > 0
    if ratio <= 0 or not pos.any():
        return N, ei, ej, eg, J, pad_idx, pad_v, coords, layer, lab
    thr = ratio * float(np.median(eg[pos]))
    hot = eg > thr
    if not hot.any():
        return N, ei, ej, eg, J, pad_idx, pad_v, coords, layer, lab

    # equivalence classes are the connected components of the short-branch graph
    sub = coo_matrix((np.ones(int(hot.sum())), (ei[hot], ej[hot])), shape=(N, N))
    ncomp, lab = connected_components(sub, directed=False)
    m = int(ncomp)

    ri, rj = lab[ei], lab[ej]
    keep = ri != rj                       # contracted branches disappear
    ri, rj, rg = ri[keep], rj[keep], eg[keep]
    # parallel branches between the same pair of classes add in conductance
    key = np.minimum(ri, rj).astype(np.int64) * m + np.maximum(ri, rj)
    uk, inv = np.unique(key, return_inverse=True)
    gg = np.bincount(inv, weights=rg)
    ni, nj = (uk // m).astype(np.int64), (uk % m).astype(np.int64)

    Jm = np.bincount(lab, weights=J, minlength=m)
    pm = {}
    for k, v in zip(lab[pad_idx], pad_v):
        pm[int(k)] = max(pm.get(int(k), -np.inf), float(v))
    pi = np.array(sorted(pm), dtype=np.int64)
    pv = np.array([pm[int(k)] for k in pi], dtype=np.float64)

    cnt = np.maximum(np.bincount(lab, minlength=m).astype(np.float64), 1.0)
    cx = np.bincount(lab, weights=coords[:, 0], minlength=m) / cnt
    cy = np.bincount(lab, weights=coords[:, 1], minlength=m) / cnt
    lay = np.full(m, np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(lay, lab, layer)        # a merged class takes its lowest layer index
    return (m, ni, nj, gg, Jm, pi, pv,
            np.column_stack([cx, cy]).astype(np.float64), lay, lab)


# ── level 0: the reduced system ───────────────────────────────────────────────
def load_case(npz_path):
    """Read a case .npz and return the reduced SPD system plus node annotations.

    Pads are eliminated, and isolated nodes and components without a pad are
    dropped (they would make A singular). `b_ir` is the right-hand side for the IR
    drop, `b` the one for node voltages; `free` indexes the kept nodes of the
    (merged) netlist.
    """
    d = np.load(npz_path)
    N = int(d["N"])
    ei = d["ei"].astype(np.int64)
    ej = d["ej"].astype(np.int64)
    eg = d["eg"].astype(np.float64)
    J = d["J"].astype(np.float64)
    coords_raw = d["coords"].astype(np.float64)
    layer_raw = d["layer"].astype(np.int64)
    pad_i_raw = d["pad_idx"].astype(np.int64)
    pad_v_raw = d["pad_v"].astype(np.float64)

    # Contract shorts before pad elimination, so that hierarchy, features and
    # solvers all see the same operator.
    N, ei, ej, eg, J, pad_i_raw, pad_v_raw, coords_raw, layer_raw, merge_lab = \
        contract_shorts(N, ei, ej, eg, J, pad_i_raw, pad_v_raw, coords_raw, layer_raw)

    pad_map = {}
    for k, v in zip(pad_i_raw, pad_v_raw):
        pad_map[int(k)] = float(v)
    pad_idx = np.array(sorted(pad_map), dtype=np.int64)
    pad_v = np.array([pad_map[int(k)] for k in pad_idx], dtype=np.float64)

    deg = np.bincount(ei, weights=eg, minlength=N) + np.bincount(ej, weights=eg, minlength=N)
    idx = np.arange(N)
    G = coo_matrix(
        (np.concatenate([-eg, -eg, deg]),
         (np.concatenate([ei, ej, idx]), np.concatenate([ej, ei, idx]))),
        shape=(N, N),
    ).tocsr()

    adj = coo_matrix((np.ones_like(eg), (ei, ej)), shape=(N, N))
    _, comp = connected_components(adj, directed=False)
    grounded = np.zeros(comp.max() + 1, dtype=bool)
    grounded[comp[pad_idx]] = True
    is_pad = np.zeros(N, dtype=bool)
    is_pad[pad_idx] = True

    free = np.flatnonzero(grounded[comp] & ~is_pad & (deg > 0))
    A = G[free][:, free].tocsr()
    b = J[free] - G[free][:, pad_idx] @ pad_v

    # A*1 is each node's conductance to the pads, so when all pads are at one
    # voltage V_pad the IR drop u = V_pad - V satisfies A u = -J exactly.
    # Solving for u removes the large constant offset from the target.
    return {
        "A": A,
        "b": b,
        "b_ir": -J[free],
        "layer": layer_raw[free],
        "coords": coords_raw[free],
        "J": J[free],
        "deg": deg[free],
        "free": free,
        "pad_idx": pad_idx,
        "pad_v": pad_v,
        "N_total": N,
        # original-node -> merged-node map; identity unless shorts were contracted.
        # A caller that must report per-ORIGINAL-node values scatters with
        #     u_orig = u_merged_full[merge_lab]
        "merge_lab": merge_lab,
        # row sums of the free-to-pad block (negated conductance to the pads)
        "pad_coupling": np.asarray(G[free][:, pad_idx] @ np.ones(pad_idx.size)).ravel(),
    }


def coarsen_operator(A, parent, n_coarse):
    """Galerkin coarse operator R A R^T for the piecewise-constant R implied by
    `parent`; it stays SPD. Returns (A_c, R)."""
    n = A.shape[0]
    R = csr_matrix(
        (np.ones(n), (parent, np.arange(n))), shape=(n_coarse, n)
    )
    return (R @ A @ R.T).tocsr(), R


N_FEAT = 7


def level_features(Ak):
    """Seven dimensionless features of each node's local circuit, (n, 7) float32.

    Built from p_ij = |A_ij| / A_ii, the shares to the neighbours (what is left of
    one is the share to the pads), so scaling all conductances leaves them
    unchanged. Position in the hierarchy, coordinates and layer index are
    deliberately excluded, so that features transfer across designs.
    """
    S = Ak.tocsr()
    n = S.shape[0]
    row = np.repeat(np.arange(n), np.diff(S.indptr))
    keep = row != S.indices
    r, v = row[keep], np.abs(S.data[keep])
    d = np.maximum(Ak.diagonal(), 1e-30)
    p = v / d[r]

    deg = np.bincount(r, minlength=n)
    psum = np.bincount(r, weights=p, minlength=n)
    # CSR rows are contiguous, so reduceat applies (faster than ufunc.at)
    starts = np.concatenate([[0], np.cumsum(deg)[:-1]])
    ok = deg > 0
    pmax = np.zeros(n)
    pmin = np.zeros(n)
    if ok.any():
        pmax[ok] = np.maximum.reduceat(p, starts[ok])
        pmin[ok] = np.minimum.reduceat(p, starts[ok])

    q = p / np.maximum(psum[r], 1e-30)
    ent = -np.bincount(r, weights=q * np.log(np.maximum(q, 1e-30)), minlength=n)
    ent /= np.log(np.maximum(deg, 2))

    pad_frac = np.clip(1.0 - psum, 0.0, 1.0)
    return np.stack([
        pad_frac,                              # share of conductance tied to a pad
        (pad_frac > 1e-9).astype(np.float64),  # Dirichlet-adjacent at all
        np.log10(1.0 + deg) / 2.0,             # how many ways out
        pmax,                                  # strongest single connection
        pmin,                                  # weakest
        ent,                                   # how evenly current can spread
        pmin / np.maximum(pmax, 1e-30),        # anisotropy: rail vs stub
    ], 1).astype(np.float32)


def prepare(case, levels):
    """Attach per-level invariant features and the Jacobi scaling."""
    for L in levels:
        Ak = L["A"]
        L["feat"] = level_features(Ak)
        d = np.maximum(Ak.diagonal(), 1e-30)
        L["dinv_sqrt"] = (1.0 / np.sqrt(d)).astype(np.float64)
    return levels
