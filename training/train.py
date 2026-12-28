#!/usr/bin/env python3
"""Train MGGO on cached power grids.

Reads data/physics_cache/<set>/ and the matching hierarchies in data/hier_evo/ (MGGO_HIER
selects another folder); writes <out>/<tag>_best.pt and <out>/<tag>_history.json.

Usage:  python training/train.py --sets contest_real_train --val-sets contest_real_test_hidden --tag run
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from mggo.model import MGGO, seg_sum, spmm
from mggo.graph import N_FEAT
from mggo.features import as_tensors, build_cached, merge, to_device
from mggo.config import ROOT

PHYS = ROOT / "data/physics_cache"
HIER = ROOT / os.environ.get("MGGO_HIER", "data/hier_evo")
VDD = 1.1


class PDNSet(Dataset):
    def __init__(self, sets, limit=0, max_nodes=0):
        self.items = []
        for s in sets:
            for p in sorted((PHYS / s).glob("*.npz")):
                h = HIER / s / p.name
                if h.exists():
                    self.items.append((str(p), str(h)))
        if max_nodes:
            self.items = [(p, h) for p, h in self.items
                          if int(np.load(h)["sizes"][0]) <= max_nodes]
        if limit and limit < len(self.items):
            # random subsample (fixed seed) across sets rather than the first `limit` cases
            pick = np.random.default_rng(1234).choice(len(self.items), limit, replace=False)
            self.items = [self.items[i] for i in sorted(pick)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return build_cached(*self.items[i])

    def meta(self):
        """(level count, node count) per case, read from the npz header."""
        out = []
        for _, h in self.items:
            z = np.load(h)
            out.append((int(z["n_levels"]), int(z["sizes"][0])))
        return out


class BucketSampler(Sampler):
    """Batches of designs that share a level count.

    Block-diagonal batching needs a common number of levels to line the ladders
    up.  Level count tracks design size, so bucketing also keeps each batch
    roughly uniform in cost.
    """

    def __init__(self, meta, batch_size, shuffle=True, seed=0, max_nodes=400_000):
        self.buckets = {}
        for i, (k, n) in enumerate(meta):
            self.buckets.setdefault(k, []).append(i)
        self.n = {i: n for i, (_, n) in enumerate(meta)}
        self.bs = batch_size
        # activations scale with total nodes, so a batch of large designs must
        # hold fewer of them or it will not fit
        self.max_nodes = max_nodes
        self.shuffle = shuffle
        self.epoch = 0
        self.seed = seed

    def _batches(self, rng):
        out = []
        for idx in self.buckets.values():
            idx = list(idx)
            if self.shuffle:
                rng.shuffle(idx)
            cur, tot = [], 0
            for i in idx:
                if cur and (len(cur) >= self.bs or tot + self.n[i] > self.max_nodes):
                    out.append(cur)
                    cur, tot = [], 0
                cur.append(i)
                tot += self.n[i]
            if cur:
                out.append(cur)
        return out

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        out = self._batches(rng)
        if self.shuffle:
            rng.shuffle(out)
        return iter(out)

    def __len__(self):
        return len(self._batches(np.random.default_rng(self.seed)))


def collate(batch):
    return as_tensors(merge(batch))


def sample_rhs(item, k, rng_dev):
    """Random extra right-hand sides for the same graph, stacked as [n, k].

    The model is linear in b and the relative residual needs no reference solution, so
    any b can supervise it. Even columns are sparse non-negative draws (like scattered
    cell currents), odd columns are white noise; all are scaled to the norm of b_hat.
    """
    if k <= 0:
        return None
    n = item["n"]
    nrm = item["b_hat"].norm()
    cols = []
    for i in range(k):
        if i % 2 == 0:
            mask = (torch.rand(n, device=rng_dev) < 0.3).float()
            b = torch.rand(n, device=rng_dev) * mask
        else:
            b = torch.randn(n, device=rng_dev)
        cols.append(b * (nrm / b.norm().clamp_min(1e-30)))
    return torch.stack(cols, 1)


def rhs_batch(item, k, dev):
    """The design's own currents in column 0, random ones after."""
    extra = sample_rhs(item, k, dev)
    b = item["b_hat"].unsqueeze(1)
    return b if extra is None else torch.cat([b, extra], 1)


def residual(x_hat, Ahat, b_hat, item=None):
    """Relative residual ||A x - b|| / ||b||, which needs no reference solution.

    Accepts [n] or [n, R]. Block-diagonally batched designs are scored separately, giving
    [G, R]; a single vector for a single design gives a scalar.
    """
    single = x_hat.dim() == 1
    X = x_hat.unsqueeze(-1) if single else x_hat
    B = b_hat.unsqueeze(-1) if single else b_hat
    gid, G = _seg(item)
    r = spmm(Ahat, X) - B
    num = seg_sum(r * r, gid, G).sqrt()
    den = seg_sum(B * B, gid, G).sqrt().clamp_min(1e-30)
    out = num / den                                  # [G, R]
    return out.reshape(-1)[0] if single and G == 1 else out


def _seg(item):
    if item is None:
        return None, 1
    return item.get("gid"), int(item.get("n_graphs", 1))


def energy_star(b, x_hat, item=None):
    """Energy at the solution, E(x*) = -1/2 b.x* (since A x* = b), per design."""
    gid, G = _seg(item)
    return -0.5 * seg_sum((b * x_hat).unsqueeze(-1), gid, G, torch.float64).squeeze(-1)


def energy_seg(x, Ahat, b, item):
    """E(x) = 1/2 x^T A x - b^T x, reported per design, reduced in float64."""
    gid, G = _seg(item)
    Ax = spmm(Ahat, x.unsqueeze(-1)).squeeze(-1)
    return (0.5 * seg_sum((x * Ax).unsqueeze(-1), gid, G, torch.float64)
            - seg_sum((b * x).unsqueeze(-1), gid, G, torch.float64)).squeeze(-1)


def seg_max(v, gid, G):
    """Per-design maximum of a [n] vector -> [G]."""
    if gid is None or G == 1:
        return v.max().reshape(1)
    out = torch.full((G,), float("-inf"), device=v.device, dtype=v.dtype)
    return out.index_reduce_(0, gid, v, "amax", include_self=False)


def hotspot_f1(u_pred, u_true, gid, G):
    """Hotspot F1 per design (CFIRSTNET convention).

    The threshold is 0.9 * max of the ground truth and is applied to both fields.
    """
    tau = (0.9 * seg_max(u_true, gid, G))
    t = tau if (gid is None or G == 1) else tau[gid]
    hp, ht = u_pred > t, u_true > t
    one = torch.ones_like(u_pred).unsqueeze(-1)
    tp = seg_sum((hp & ht).float().unsqueeze(-1) * one, gid, G).squeeze(-1)
    fp = seg_sum((hp & ~ht).float().unsqueeze(-1) * one, gid, G).squeeze(-1)
    fn = seg_sum((~hp & ht).float().unsqueeze(-1) * one, gid, G).squeeze(-1)
    return (2 * tp / (2 * tp + fp + fn).clamp_min(1e-9))


def hotspot_dice(u_pred, u_true, gid, G, temp=0.05):
    """Soft Dice loss on the hotspot mask, a differentiable surrogate for hotspot F1.

    The hard threshold (0.9 * ground-truth maximum) becomes a sigmoid whose width is
    `temp` times the threshold, so the loss does not depend on the drop magnitude.
    """
    tau = 0.9 * seg_max(u_true, gid, G)
    t = tau if (gid is None or G == 1) else tau[gid]
    p = torch.sigmoid((u_pred - t) / (temp * t).clamp_min(1e-12))
    y = (u_true > t).float()
    inter = seg_sum((p * y).unsqueeze(-1), gid, G).squeeze(-1)
    ps = seg_sum(p.unsqueeze(-1), gid, G).squeeze(-1)
    ys = seg_sum(y.unsqueeze(-1), gid, G).squeeze(-1)
    return (1.0 - 2.0 * inter / (ps + ys).clamp_min(1e-9)).mean()


def metrics(x_pred, item):
    """Report in physical units: relative L2, and IR-drop error in millivolts."""
    x_hat = item["x_hat"]
    A0, b = item["levels"][0]["Ahat"], item["b_hat"]
    gid, G = _seg(item)
    with torch.no_grad():
        # E(x) - E(x*) = 1/2 ||x - x*||_A^2; the norm form avoids cancellation near x*
        e_star = energy_star(b, x_hat, item)
        dx = (x_pred - x_hat).unsqueeze(-1)
        gap = 0.5 * seg_sum(dx * spmm(A0, dx), gid, G, torch.float64).squeeze(-1)
        agap = (gap / (-e_star).clamp_min(1e-30)).mean().item()
        rel = (seg_sum(dx * dx, gid, G).sqrt()
               / seg_sum((x_hat * x_hat).unsqueeze(-1), gid, G).sqrt().clamp_min(1e-30))
        err_mV = ((x_pred - x_hat) * item["dinv_sqrt"]).abs() * 1e3
        # torch.sparse.mm needs contiguous input: a strided view such as X[:, 0] can give
        # a wrong product without raising an error
        res = residual(x_pred.contiguous().unsqueeze(-1), A0,
                       b.contiguous().unsqueeze(-1), item)
        u_pred = (x_pred * item["dinv_sqrt"]) * 1e3
        u_true = (x_hat * item["dinv_sqrt"]) * 1e3
        f1 = hotspot_f1(u_pred, u_true, gid, G)
        peak = (seg_max(u_pred, gid, G) / seg_max(u_true, gid, G).clamp_min(1e-30))
    return {"agap": agap, "rel_l2": rel.mean().item(), "resid": res.mean().item(),
            "max_mV": err_mV.max().item(), "mean_mV": err_mV.mean().item(),
            "f1": f1.mean().item(), "peak_ratio": peak.mean().item()}


def run_eval(model, loader, device, limit=0, rhs_probe=2):
    """Accuracy on each design's own currents, plus the mean relative residual on
    `rhs_probe` random right-hand sides (`resid_rand`)."""
    model.eval()
    acc, probe, seen = [], [], 0
    with torch.no_grad():
        for raw in loader:
            if limit and seen >= limit:
                break
            item = to_device(raw, device)
            B = rhs_batch(item, rhs_probe, device)
            X = model(item["levels"], B)
            m = metrics(X[:, 0], item)
            m["w"] = item["n_graphs"]
            acc.append(m)
            seen += item["n_graphs"]
            if B.shape[1] > 1:
                r = residual(X, item["levels"][0]["Ahat"], B, item)
                probe.extend(r[:, 1:].reshape(-1).tolist())
    model.train()
    if not acc:
        return {}
    w = np.array([a["w"] for a in acc], dtype=float)
    out = {k: float(np.average([a[k] for a in acc], weights=w))
           for k in ("agap", "rel_l2", "resid", "mean_mV", "f1", "peak_ratio")}
    out["max_mV"] = float(np.max([a["max_mV"] for a in acc]))
    out["resid_rand"] = float(np.mean(probe)) if probe else float("nan")
    out["cases"] = int(w.sum())
    return out


def augment_features(item, sigma, gen=None):
    """Randomly scale and shift the node features in place (training only).

    Each feature column of each level gets a factor exp(N(0, sigma^2)) and a shift of
    N(0, (3 sigma)^2) column standard deviations. sigma <= 0 does nothing.
    """
    if sigma <= 0:
        return item
    for L in item["levels"]:
        f = L["feat"]
        C = f.shape[1]
        sd = f.std(0, keepdim=True).clamp_min(1e-6)
        sc = torch.exp(torch.randn(1, C, device=f.device, generator=gen) * sigma)
        sh = torch.randn(1, C, device=f.device, generator=gen) * (3.0 * sigma) * sd
        L["feat"] = f * sc + sh
    return item


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", default=["contest_real_train"])
    ap.add_argument("--val-sets", nargs="*", default=["contest_real_test_hidden"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-nodes", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--channels", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--cycles", type=int, default=2)
    ap.add_argument("--smooth", type=int, default=2)
    ap.add_argument("--loss", choices=["anorm", "energy", "supervised", "both"],
                    default="anorm",
                    help="training objective: normalised A-norm gap (default), energy, supervised or both")
    ap.add_argument("--rhs-samples", type=int, default=2,
                    help="random right-hand sides added per design")
    ap.add_argument("--rhs-weight", type=float, default=1.0)
    ap.add_argument("--res-weight", type=float, default=1.0)
    ap.add_argument("--mag-weight", type=float, default=0.0,
                    help="weight of the field-magnitude term")
    ap.add_argument("--peak-weight", type=float, default=0.0,
                    help="weight of the error at the largest drops")
    ap.add_argument("--peak-k", type=int, default=64,
                    help="number of nodes the peak term covers")
    ap.add_argument("--pkratio-weight", type=float, default=0.0,
                    help="weight of the peak-ratio term")
    ap.add_argument("--dice-weight", type=float, default=0.0,
                    help="weight of the soft hotspot Dice term")
    ap.add_argument("--dice-temp", type=float, default=0.05,
                    help="softness of the hotspot threshold, as a fraction of the design's peak")
    ap.add_argument("--val-frac", type=float, default=0.1,
                    help="fraction of --sets held out for model selection")
    ap.add_argument("--graphs", type=int, default=1,
                    help="designs per batch (only 1 is supported)")
    ap.add_argument("--batch-nodes", type=int, default=400_000,
                    help="cap on the total nodes in a batch")
    ap.add_argument("--init-from", default="",
                    help="checkpoint to warm-start from")
    ap.add_argument("--ema", type=float, default=0.0,
                    help="decay of a moving average of the weights used for evaluation (0 = off)")
    ap.add_argument("--tie-cycles", action="store_true",
                    help="share one set of weights across all V-cycles")
    ap.add_argument("--feat-aug", type=float, default=0.0,
                    help="training-only random scale and shift of the node features (sigma)")
    ap.add_argument("--anchor", type=float, default=0.0,
                    help="bound the smoother weight around the classical value (0 = off)")
    ap.add_argument("--spec-norm", action="store_true",
                    help="scale the smoother weight by the level's spectral radius")
    ap.add_argument("--smooth-interp", action="store_true",
                    help="learn smoothed-aggregation transfer operators")
    ap.add_argument("--checkpoint", action="store_true",
                    help="recompute V-cycles in the backward pass to save memory")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-steps", type=int, default=0,
                    help="also evaluate every N optimizer steps (0 = off)")
    ap.add_argument("--hold-limit", type=int, default=25)
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--tag", default="run")
    args = ap.parse_args()
    # Settings read from the environment change what the weights mean. Store them in the
    # checkpoint args so that evaluation.load_arm can check them.
    from mggo import features as _pt
    args.lmax_cap = _pt._LMAX_CAP
    args.phys_feat = _pt._PHYS_FEAT
    args.feat_norm = _pt._FEAT_NORM
    args.probe = _pt._PROBE
    args.interp_err = _pt._INTERP_ERR
    args.in_dim = _pt.feat_dim(N_FEAT)
    # coarsest-level treatment, see features._attach_coarse_inverse
    args.coarse = _pt._COARSE

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train = PDNSet(args.sets, args.limit, args.max_nodes)
    if not len(train):
        print("No cached cases found: build the hierarchies with "
              "python -m mggo.hierarchy.evolution --sets <set> ...")
        return

    # Model selection uses a held-out fraction of --sets; --val-sets is only reported.
    rng = np.random.default_rng(0)
    order = rng.permutation(len(train))
    n_hold = max(1, int(len(train) * args.val_frac))
    hold = PDNSet.__new__(PDNSet)
    hold.items = [train.items[i] for i in order[:n_hold]]
    train.items = [train.items[i] for i in order[n_hold:]]
    test = PDNSet(args.val_sets, max_nodes=args.max_nodes)
    print(f"train {len(train)} | held-out {len(hold)} | zero-shot {len(test)} | device {device}")

    def mk(ds, shuffle, w, bs=None):
        bs = args.graphs if bs is None else bs
        return DataLoader(ds, num_workers=w, collate_fn=collate,
                          batch_sampler=BucketSampler(ds.meta(), bs, shuffle,
                                                      max_nodes=args.batch_nodes),
                          persistent_workers=w > 0, pin_memory=True,
                          prefetch_factor=4 if w else None)

    tl = mk(train, True, args.workers)
    hl = mk(hold, False, min(args.workers, 4))
    vl = mk(test, False, min(args.workers, 4))

    model = MGGO(in_dim=_pt.feat_dim(N_FEAT), hidden=args.hidden, channels=args.channels,
                 n_cycles=args.cycles, n_smooth=args.smooth,
                 checkpoint=args.checkpoint,
                 smooth_interp=args.smooth_interp,
                 spec_norm=args.spec_norm,
                 tie_cycles=args.tie_cycles,
                 anchor=args.anchor,
                 coarse_smooth=(args.coarse == "smooth")).to(device)
    if args.init_from:
        src = torch.load(ROOT / args.init_from, map_location="cpu",
                         weights_only=False)
        miss, unexp = model.load_state_dict(src["model"], strict=False)
        if miss or unexp:
            raise SystemExit(f"checkpoint shape mismatch: missing {miss}, "
                             f"unexpected {unexp} -- check hidden/channels/"
                             f"smooth_interp match the source run")
        print(f"warm-started from {args.init_from} "
              f"(step {src.get('step')}, zs F1 {src.get('zs', {}).get('f1', float('nan')):.3f})")
    print(f"params {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    hist, best = [], float("inf")
    steps, t_start = 0, time.time()

    ema = ({k: v.detach().clone().float() for k, v in model.state_dict().items()}
           if args.ema else None)

    class _Averaged:
        """Evaluate the averaged weights, then restore the live ones."""

        def __enter__(self):
            if ema is None:
                return
            self.live = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict({k: v.to(self.live[k].dtype) for k, v in ema.items()})

        def __exit__(self, *a):
            if ema is not None:
                model.load_state_dict(self.live)
    outdir = ROOT / args.out
    outdir.mkdir(parents=True, exist_ok=True)

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        # accumulated on device; reading .item() every step would sync the
        # pipeline and stall the next case's transfer
        tot = torch.zeros(3, device=device)
        nb = n_skip = 0
        for raw in tl:
            item = to_device(raw, device)
            # training only: run_eval sees the true features
            if args.feat_aug > 0:
                item = augment_features(item, args.feat_aug)
            A0, b, xs = item["levels"][0]["Ahat"], item["b_hat"], item["x_hat"]

            # one batched forward for the real and random right-hand sides
            B = rhs_batch(item, args.rhs_samples, device)
            X = model(item["levels"], B)
            res = residual(X, A0, B, item)          # [G, R]
            x = X[:, 0]

            gid, G = _seg(item)
            e_star = energy_star(b, xs, item).detach()
            denom = (-e_star).clamp_min(1e-30)
            dx = (x - xs).unsqueeze(-1)

            # l_anorm and l_energy are algebraically equal. E(x) - E(x*) cancels in float32
            # and can turn negative near convergence; the energy-norm form does not subtract.
            # All are normalised per design, then averaged.
            l_anorm = ((0.5 * seg_sum(dx * spmm(A0, dx), gid, G, torch.float64)
                        .squeeze(-1)) / denom).mean()
            l_energy = ((energy_seg(x, A0, b, item) - e_star) / denom).mean()
            l_sup = ((seg_sum(dx * dx, gid, G).sqrt()
                      / seg_sum((xs * xs).unsqueeze(-1), gid, G).sqrt().clamp_min(1e-30))
                     ** 2).mean()
            loss = {"anorm": l_anorm, "energy": l_energy, "supervised": l_sup,
                    "both": l_anorm + l_sup}[args.loss]

            # optional penalty on the norm ratio ||x|| / ||x*||, against under-prediction
            if args.mag_weight:
                nx = seg_sum((x * x).unsqueeze(-1), gid, G).sqrt()
                nt = seg_sum((xs * xs).unsqueeze(-1), gid, G).sqrt().clamp_min(1e-30)
                loss = loss + args.mag_weight * ((nx / nt - 1.0) ** 2).mean()

            if args.pkratio_weight:
                dv = item["dinv_sqrt"]
                pk_p = seg_max(x * dv, gid, G)
                pk_t = seg_max(xs * dv, gid, G).clamp_min(1e-30)
                # L1 rather than squared, so the gradient does not vanish as the peak
                # ratio approaches 1
                loss = loss + args.pkratio_weight * (pk_p / pk_t - 1.0).abs().mean()

            if args.dice_weight:
                dv = item["dinv_sqrt"]
                loss = loss + args.dice_weight * hotspot_dice(
                    x * dv * 1e3, xs * dv * 1e3, gid, G, args.dice_temp)

            # extra relative L1 error on the peak_k highest-drop nodes of the batch
            if args.peak_weight:
                u_p = x * item["dinv_sqrt"]
                u_t = xs * item["dinv_sqrt"]
                k = min(args.peak_k, u_t.numel())
                top = torch.topk(u_t, k).indices
                loss = loss + args.peak_weight * (
                    (u_p[top] - u_t[top]).abs().sum()
                    / u_t[top].abs().sum().clamp_min(1e-30))

            # Residual of the design's own b and of the random ones. It needs no solution
            # and equals 1 at x = 0. It enters linearly, not squared, so that the gradient
            # does not grow with the residual when the residual is large.
            loss = loss + args.res_weight * res[:, 0].mean()
            if res.shape[1] > 1:
                loss = loss + args.rhs_weight * res[:, 1:].mean(0).sum()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            # skip the step if the gradient is not finite
            if torch.isfinite(gn):
                opt.step()
                if ema is not None:
                    # ramp the decay up from 0.1 so that the average does not stay
                    # dominated by the initial weights
                    dk = min(args.ema, (1.0 + steps) / (10.0 + steps))
                    with torch.no_grad():
                        for k, v in model.state_dict().items():
                            ema[k].mul_(dk).add_(v.float(), alpha=1 - dk)
            else:
                n_skip += 1

            with torch.no_grad():
                rel = (seg_sum(dx * dx, gid, G).sqrt()
                       / seg_sum((xs * xs).unsqueeze(-1), gid, G).sqrt().clamp_min(1e-30))
                tot += torch.stack([loss.detach(), l_anorm.detach().float(), rel.mean()])
            nb += 1
            steps += 1

            if args.eval_steps and steps % args.eval_steps == 0:
                with _Averaged():
                    z = run_eval(model, vl, device)
                    h = run_eval(model, hl, device, limit=args.hold_limit)
                    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
                rec = {"step": steps, "epoch": ep, "mins": (time.time() - t_start) / 60,
                       "hold": h, "zs": z}
                hist.append(rec)
                print(f"it {steps:>6}  {rec['mins']:>6.1f}min  "
                      f"| zs F1 {z['f1']:.3f} peak {z['peak_ratio']:.3f} "
                      f"relL2 {z['rel_l2']:.4f} max {z['max_mV']:.3f}mV "
                      f"res {z['resid']:.3f}  "
                      f"| hold F1 {h['f1']:.3f} peak {h['peak_ratio']:.3f} "
                      f"relL2 {h['rel_l2']:.4f}", flush=True)
                # select on held-out F1, never on the zero-shot set
                if -h["f1"] < best:
                    best = -h["f1"]
                    # save exactly the weights that produced this score
                    torch.save({"model": sd, "args": vars(args),
                                "step": steps, "zs": z, "hold": h},
                               outdir / f"{args.tag}_best.pt")
                with open(outdir / f"{args.tag}_history.json", "w") as f:
                    json.dump({"args": vars(args), "history": hist}, f, indent=2)
        sched.step()

        tot = (tot / max(nb, 1)).tolist()
        rec = {"epoch": ep, "lr": sched.get_last_lr()[0], "secs": time.time() - t0,
               "loss": tot[0], "agap": tot[1], "rel_l2": tot[2]}
        if ep % args.eval_every == 0 or ep == args.epochs:
            rec["hold"] = run_eval(model, hl, device, limit=args.hold_limit)
            rec["zs"] = run_eval(model, vl, device)
            if rec["hold"] and rec["hold"]["rel_l2"] < best:
                best = rec["hold"]["rel_l2"]
                torch.save({"model": model.state_dict(), "args": vars(args),
                            "epoch": ep, "hold": rec["hold"], "zs": rec["zs"]},
                           outdir / f"{args.tag}_best.pt")
        hist.append(rec)

        msg = (f"ep {ep:>4}  loss {rec['loss']:.5f}  agap {rec['agap']:.5f}  "
               f"relL2 {rec['rel_l2']:.4f}  {rec['secs']:.1f}s")
        for tag in ("hold", "zs"):
            v = rec.get(tag)
            if v:
                msg += (f"  | {tag} relL2 {v['rel_l2']:.4f} agap {v['agap']:.4f} "
                        f"res {v['resid']:.4f} resRnd {v['resid_rand']:.4f} "
                        f"max {v['max_mV']:.2f}mV")
        print(msg, flush=True)

        with open(outdir / f"{args.tag}_history.json", "w") as f:
            json.dump({"args": vars(args), "history": hist}, f, indent=2)


if __name__ == "__main__":
    main()
