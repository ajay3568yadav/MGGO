#!/usr/bin/env python3
"""Optional CUDA-graph capture of one preconditioner application (MGGO_CUDA_GRAPH=1).
"""
from __future__ import annotations

import torch

CACHE_RELEASE_BYTES = 2 << 30      # release the caching allocator only above 2 GB idle


class GraphedCycle:
    """Replay a captured `LowRankCycle.__call__` instead of relaunching its kernels."""

    def __init__(self, cycle, n, device="cuda", dtype=torch.float32, warmup=3,
                 clone=True):
        self.cycle = cycle
        self.clone = clone
        self.enabled = False
        self.static_in = torch.zeros(n, dtype=dtype, device=device)
        try:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(warmup):
                    cycle(self.static_in)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            # Capture reserves its own memory pool and is much slower when the
            # caching allocator holds most of the device. Releasing the cache costs
            # warm-up on the next design, so only do it when the idle reserve is large.
            idle = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            if idle > CACHE_RELEASE_BYTES:
                torch.cuda.empty_cache()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.static_out = cycle(self.static_in)
            self.enabled = True
        except Exception:
            # capture can fail (unsupported op, no memory pool): use the plain cycle
            self.enabled = False

    def __call__(self, b):
        if not self.enabled:
            return self.cycle(b)
        self.static_in.copy_(b.reshape(-1))
        self.graph.replay()
        return self.static_out.clone() if self.clone else self.static_out


def maybe_graph(cycle, n, device="cuda", enable=None, **kw):
    """Return (GraphedCycle, True) if capture is enabled and succeeds, else (cycle, False).

    Capture is a one-time per-design cost that pays off only with many right-hand
    sides per grid, so it is off unless `enable` is set or MGGO_CUDA_GRAPH=1.
    """
    import os
    if enable is None:
        enable = os.environ.get("MGGO_CUDA_GRAPH", "0") not in ("0", "false", "")
    if not enable or not torch.cuda.is_available():
        return cycle, False
    g = GraphedCycle(cycle, n, device=device, **kw)
    return (g, True) if g.enabled else (cycle, False)
