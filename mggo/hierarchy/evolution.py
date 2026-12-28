#!/usr/bin/env python3
"""Multigrid hierarchy from evolution strength of connection, on the CPU (PyAMG).

Usage:  python -m mggo.hierarchy.evolution --sets <corpus> [<corpus> ...]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags
from mggo.config import ROOT


PHYS = ROOT / "data/physics_cache"
OUT = ROOT / "data/hier_evo"


def _lam_max(A, dinv, iters=25):
    """Largest eigenvalue of D^-1 A by power iteration (dinv is 1/diag(A))."""
    v = np.random.default_rng(0).standard_normal(A.shape[0])
    v /= np.linalg.norm(v)
    lam = 1.0
    for _ in range(iters):
        w = dinv * (A @ v)
        lam = np.linalg.norm(w)
        if lam < 1e-300:
            return 1.0
        v = w / lam
    return float(lam)


def truncate_prolongation(P, theta):
    """Drop small interpolation weights row-wise, then rescale to preserve row sums.

    Smoothing fills in the prolongation; with a very wide conductance spread it can
    become denser than A, with tiny weights, and coarsening stalls. Entries below
    `theta` times the row's largest are dropped. Preserving row sums keeps P
    interpolating the constant, the near-null space of a grounded Laplacian.
    theta <= 0 returns P unchanged.
    """
    if theta <= 0.0:
        return P
    P = P.tocsr()
    n = P.shape[0]
    d = P.data.astype(np.float64)
    ip = P.indptr
    nz = np.diff(ip)
    if d.size == 0:
        return P
    rows = np.repeat(np.arange(n), nz)
    absd = np.abs(d)
    # per-row max via reduceat over the starts of non-empty rows (empty rows would
    # break the segment boundaries)
    rowmax = np.zeros(n)
    ne = nz > 0
    if ne.any():
        rowmax[ne] = np.maximum.reduceat(absd, ip[:-1][ne])
    before = np.bincount(rows, weights=d, minlength=n)
    keep = absd >= theta * rowmax[rows]
    d2 = np.where(keep, d, 0.0)
    after = np.bincount(rows, weights=d2, minlength=n)
    # rows whose kept entries nearly cancel are not rescaled (it would amplify noise)
    safe = np.abs(after) > 1e-12 * np.maximum(np.abs(before), 1e-300)
    scale = np.ones(n)
    scale[safe] = before[safe] / after[safe]
    out = csr_matrix((d2 * scale[rows], P.indices.copy(), ip.copy()), shape=P.shape)
    out.eliminate_zeros()
    return out


def build_one(args):
    """Build and cache one hierarchy.

    args = (src, dst, min_coarse, max_levels, theta). Returns (status, seconds).
    """
    src, dst, min_coarse, max_levels, theta = args
    if Path(dst).exists():
        return "skip", 0.0
    t0 = time.time()
    try:
        import pyamg
        from scipy.sparse.linalg import spsolve
        from mggo.graph import load_case

        case = load_case(src)
        A = case["A"].tocsr()
        u = spsolve(A.tocsc(), case["b_ir"])
        if not np.all(np.isfinite(u)):
            return "bad", time.time() - t0
        resid = np.linalg.norm(A @ u - case["b_ir"]) / max(
            np.linalg.norm(case["b_ir"]), 1e-300)

        sizes = [A.shape[0]]
        parents, Ps = {}, {}
        Ak = A
        k = 1
        while Ak.shape[0] > min_coarse and k < max_levels:
            # strength of connection from how test vectors evolve under Ak, falling
            # back to the symmetric measure if that fails
            try:
                C = pyamg.strength.evolution_strength_of_connection(
                    Ak.tocsr(), epsilon=4.0)
            except Exception:
                C = pyamg.strength.symmetric_strength_of_connection(Ak.tocsr())
            Agg, _ = pyamg.aggregation.standard_aggregation(C.tocsr())
            # Agg is n x n_coarse, one 1 per row: recover the parent index
            Agg = Agg.tocsr()
            if Agg.shape[1] < 2 or Agg.shape[1] >= Ak.shape[0]:
                break
            par = np.zeros(Ak.shape[0], dtype=np.int64)
            rows = np.repeat(np.arange(Agg.shape[0]), np.diff(Agg.indptr))
            par[rows] = Agg.indices
            nc = int(Agg.shape[1])

            # Smoothed prolongation, and the Galerkin operator built from that same
            # P: the two must agree for the V-cycle to converge well.
            d = np.maximum(Ak.diagonal(), 1e-30)
            dinv = 1.0 / d
            lm = _lam_max(Ak, dinv)
            w = 4.0 / (3.0 * max(lm, 1e-12))
            P = csr_matrix((np.ones(Ak.shape[0]), (np.arange(Ak.shape[0]), par)),
                           shape=(Ak.shape[0], nc)).tocsr()
            P = (P - diags(w * dinv) @ (Ak @ P)).tocsr()
            P.eliminate_zeros()
            # truncate before the Galerkin product, so A_c and the transfer share P
            P = truncate_prolongation(P, theta)
            Ac = (P.T @ Ak @ P).tocsr()

            parents[k] = par.astype(np.int32)
            Ps[k] = P
            sizes.append(nc)
            Ak = Ac
            k += 1

        if len(sizes) < 3:
            return "bad", time.time() - t0
        payload = {"u": u.astype(np.float32), "resid": np.float32(resid),
                   "n_levels": np.int32(len(sizes)),
                   "sizes": np.asarray(sizes, dtype=np.int64)}
        for kk, v in parents.items():
            payload[f"parent_{kk}"] = v
        # store the smoothed P so the model transfers with the same operator the
        # coarse matrices were built from
        for kk, P in Ps.items():
            payload[f"P_indptr_{kk}"] = P.indptr.astype(np.int32)
            payload[f"P_indices_{kk}"] = P.indices.astype(np.int32)
            payload[f"P_data_{kk}"] = P.data.astype(np.float32)
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dst, **payload)
        return "ok", time.time() - t0
    except Exception:
        return "err", time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", default=["contest_real_test_hidden"])
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min-coarse", type=int, default=48)
    ap.add_argument("--max-levels", type=int, default=14)
    # 0 disables truncation
    ap.add_argument("--trunc", type=float, default=0.0,
                    help="relative row threshold for prolongation truncation")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    jobs = []
    for s in args.sets:
        ps = sorted((PHYS / s).glob("*.npz"))
        if args.limit:
            ps = ps[:args.limit]
        for p in ps:
            jobs.append((str(p), str(Path(args.out) / s / p.name),
                         args.min_coarse, args.max_levels, args.trunc))
    print(f"{len(jobs)} cases -> {args.out}   truncation theta={args.trunc}", flush=True)

    from multiprocessing import Pool
    tally = {"ok": 0, "skip": 0, "err": 0, "bad": 0}
    t0 = time.time()
    with Pool(args.workers) as pool:
        for i, (st, _) in enumerate(pool.imap_unordered(build_one, jobs, 8), 1):
            tally[st] += 1
            if i % 200 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}  {tally}  "
                      f"{i/max(time.time()-t0,1e-9):.1f}/s", flush=True)
    print(f"done in {(time.time()-t0)/60:.1f} min: {tally}")


if __name__ == "__main__":
    main()
