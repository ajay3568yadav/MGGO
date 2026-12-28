#!/usr/bin/env python3
"""Parse and directly solve a SPICE power grid.

build_physics_cache.py imports parse_netlist_fast. Run directly, it solves <case_dir>/netlist.sp
and compares with <case_dir>/ir_drop_groundtruth.csv if present; nothing is written.

Usage:  python data_prep/physics_oracle.py data/normalized/contest_real/test_hidden/testcase7
"""
import re
import sys
import time
import numpy as np
from pathlib import Path
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

VDD = 1.1
NODE_RE = re.compile(r"_m(\d+)_(\d+)_(\d+)")


def parse_netlist_fast(text):
    """Vectorized parse of a SPICE PDN netlist string.

    Returns a dict with N, edges (i, j, g), dense J, pad indices and voltages, coords and
    layer. Node indices are assigned with np.unique.
    """
    R_a, R_b, R_r = [], [], []
    I_n, I_v = [], []
    V_n, V_v = [], []
    for ln in text.split("\n"):
        if not ln:
            continue
        c = ln[0]
        if c in "RrIiVv":
            t = ln.split()
            if len(t) < 4:
                continue
            if c in "Rr":
                R_a.append(t[1]); R_b.append(t[2]); R_r.append(t[3])
            elif c in "Ii":
                I_n.append(t[1]); I_v.append(t[3])
            else:
                V_n.append(t[1]); V_v.append(t[3])

    all_names = np.array(R_a + R_b + I_n + V_n)
    uniq, inv = np.unique(all_names, return_inverse=True)
    N = len(uniq)
    nR, nI, nV = len(R_a), len(I_n), len(V_n)
    ra = inv[:nR]
    rb = inv[nR:2 * nR]
    i_idx = inv[2 * nR:2 * nR + nI]
    v_idx = inv[2 * nR + nI:]

    g = 1.0 / np.asarray(R_r, dtype=np.float64)
    good = np.isfinite(g) & (g > 0)
    ei, ej, eg = ra[good], rb[good], g[good]

    # J: load current drawn from node -> injection negative
    Jvec = np.zeros(N, dtype=np.float64)
    if nI:
        np.add.at(Jvec, i_idx, -np.asarray(I_v, dtype=np.float64))

    pad_idx = v_idx.astype(np.int64)
    pad_v = np.asarray(V_v, dtype=np.float64)

    coords = np.zeros((N, 2), dtype=np.float64)
    layer = np.zeros(N, dtype=np.int32)
    for k, name in enumerate(uniq):
        m = NODE_RE.search(name)
        if m:
            layer[k] = int(m.group(1))
            coords[k, 0] = float(m.group(2))
            coords[k, 1] = float(m.group(3))

    return {
        "N": N,
        "edges": (ei.astype(np.int64), ej.astype(np.int64), eg),
        "J": Jvec,
        "pad_idx": pad_idx,
        "pad_v": pad_v,
        "coords": coords,
        "layer": layer,
    }


def parse_netlist(path):
    """Return node bookkeeping + circuit elements from a SPICE netlist."""
    node_id = {}

    def gid(name):
        idx = node_id.get(name)
        if idx is None:
            idx = len(node_id)
            node_id[name] = idx
        return idx

    edges_i, edges_j, edges_g = [], [], []
    Jdict = {}
    pads = {}

    with open(path) as fh:
        for line in fh:
            t = line.split()
            if len(t) < 4:
                continue
            typ = t[0][0].upper()
            if typ == "R":
                R = float(t[3])
                if R <= 0:
                    continue
                a, b = gid(t[1]), gid(t[2])
                edges_i.append(a)
                edges_j.append(b)
                edges_g.append(1.0 / R)
            elif typ == "I":
                # SPICE load: current drawn from node -> ground. Injection = -val.
                a = gid(t[1])
                Jdict[a] = Jdict.get(a, 0.0) - float(t[3])
            elif typ == "V":
                # Dirichlet pad held at given voltage.
                a = gid(t[1])
                pads[a] = float(t[3])

    N = len(node_id)
    coords = np.zeros((N, 2), dtype=np.float64)
    layer = np.zeros(N, dtype=np.int32)
    for name, idx in node_id.items():
        m = NODE_RE.search(name)
        if m:
            layer[idx] = int(m.group(1))
            coords[idx, 0] = float(m.group(2))  # x
            coords[idx, 1] = float(m.group(3))  # y

    return {
        "N": N,
        "edges": (np.asarray(edges_i), np.asarray(edges_j), np.asarray(edges_g)),
        "J": Jdict,
        "pads": pads,
        "coords": coords,
        "layer": layer,
    }


def assemble_G(N, edges):
    ei, ej, eg = edges
    # off-diagonals (-g) symmetric, plus diagonal = sum of incident conductances
    ii = np.concatenate([ei, ej])
    jj = np.concatenate([ej, ei])
    vv = np.concatenate([-eg, -eg])
    deg = np.bincount(ei, weights=eg, minlength=N) + np.bincount(ej, weights=eg, minlength=N)
    ii = np.concatenate([ii, np.arange(N)])
    jj = np.concatenate([jj, np.arange(N)])
    vv = np.concatenate([vv, deg])
    return coo_matrix((vv, (ii, jj)), shape=(N, N)).tocsr()


def solve_system(sys_d):
    N = sys_d["N"]
    G = assemble_G(N, sys_d["edges"])
    Jvec = np.zeros(N)
    for k, v in sys_d["J"].items():
        Jvec[k] = v
    pad_idx = np.array(sorted(sys_d["pads"].keys()), dtype=np.int64)
    pad_v = np.array([sys_d["pads"][k] for k in pad_idx], dtype=np.float64)

    free = np.setdiff1d(np.arange(N, dtype=np.int64), pad_idx)
    G_FF = G[free][:, free]
    rhs = Jvec[free] - (G[free][:, pad_idx] @ pad_v)

    V = np.zeros(N)
    V[pad_idx] = pad_v
    V[free] = spsolve(G_FF.tocsc(), rhs)
    return V, pad_idx, free


def bilinear(grid, gx, gy):
    H, W = grid.shape
    x0 = np.clip(np.floor(gx).astype(int), 0, W - 1)
    y0 = np.clip(np.floor(gy).astype(int), 0, H - 1)
    x1 = np.clip(x0 + 1, 0, W - 1)
    y1 = np.clip(y0 + 1, 0, H - 1)
    fx = gx - x0
    fy = gy - y0
    v00 = grid[y0, x0]
    v01 = grid[y0, x1]
    v10 = grid[y1, x0]
    v11 = grid[y1, x1]
    return (v00 * (1 - fx) * (1 - fy) + v01 * fx * (1 - fy)
            + v10 * (1 - fx) * fy + v11 * fx * fy)


def compare_to_gt(ir, coords, layer, gt):
    """Compare solved IR-drop at m1 nodes vs GT under 4 axis orientations."""
    H, W = gt.shape
    m1 = np.where(layer == 1)[0]
    x, y = coords[m1, 0], coords[m1, 1]
    ir_m1 = ir[m1]
    nx = (x - x.min()) / (x.max() - x.min())
    ny = (y - y.min()) / (y.max() - y.min())

    best = None
    for name, (gx, gy) in {
        "x->col, y->row": (nx * (W - 1), ny * (H - 1)),
        "x->row, y->col": (ny * (W - 1), nx * (H - 1)),
        "x->col, y->row (flipY)": (nx * (W - 1), (1 - ny) * (H - 1)),
        "x->row, y->col (flipX)": ((1 - ny) * (W - 1), nx * (H - 1)),
    }.items():
        gt_at = bilinear(gt, gx, gy)
        corr = np.corrcoef(ir_m1, gt_at)[0, 1]
        rmse = float(np.sqrt(np.mean((ir_m1 - gt_at) ** 2)))
        if best is None or corr > best["corr"]:
            best = {"orient": name, "corr": corr, "rmse": rmse, "gt_at": gt_at}
    return ir_m1, best


def main():
    cases = sys.argv[1:]
    if not cases:
        print("usage: physics_oracle.py <case_dir> [...]")
        return
    for cdir in cases:
        cdir = Path(cdir)
        net = cdir / "netlist.sp"
        gt_path = cdir / "ir_drop_groundtruth.csv"
        if not net.exists():
            print(f"[SKIP] {cdir}: no netlist")
            continue
        t0 = time.time()
        sys_d = parse_netlist(net)
        V, pad_idx, free = solve_system(sys_d)
        ir = VDD - V
        dt = time.time() - t0

        print(f"\n=== {cdir.name} ===")
        print(f"  nodes={sys_d['N']}  pads={len(pad_idx)}  solve={dt:.1f}s")
        print(f"  solved IR(mV): max={ir.max()*1e3:.3f} mean={ir[free].mean()*1e3:.3f}")

        if gt_path.exists():
            gt = np.genfromtxt(str(gt_path), delimiter=",")
            ir_m1, best = compare_to_gt(ir, sys_d["coords"], sys_d["layer"], gt)
            print(f"  GT(mV):        max={gt.max()*1e3:.3f} mean={gt.mean()*1e3:.3f}  grid={gt.shape}")
            print(f"  BEST orient: {best['orient']}")
            print(f"  corr={best['corr']:.5f}   node-RMSE={best['rmse']*1e3:.4f} mV")
            print(f"  solved m1 max={ir_m1.max()*1e3:.3f} mV  vs GT-sampled max={best['gt_at'].max()*1e3:.3f} mV")


if __name__ == "__main__":
    main()
