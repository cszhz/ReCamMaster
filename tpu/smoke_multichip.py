"""Minimal multi-chip sanity on TPU v7x: xmp.spawn one process per chip, then
all_reduce a per-rank value and check the collective sum. Proves multiprocess
PJRT + cross-chip communication work with env-tpu.sh.

Run:  source env-tpu.sh && python /tmp/smoke_multichip.py
"""
import torch
import torch_xla
import torch_xla.core.xla_model as xm
import torch_xla.runtime as xr
import torch_xla.distributed.xla_multiprocessing as xmp


def _fn(index):
    dev = torch_xla.device()
    world = xr.world_size()
    rank = xr.global_ordinal()
    t = torch.tensor([float(rank + 1)], device=dev)
    s = xm.all_reduce(xm.REDUCE_SUM, t)
    xm.mark_step()
    expected = world * (world + 1) // 2
    print(f"[rank {rank}/{world}] dev={dev} all_reduce_sum={s.item():.0f} "
          f"expected={expected} {'OK' if int(s.item()) == expected else 'MISMATCH'}",
          flush=True)


if __name__ == "__main__":
    xmp.spawn(_fn, args=())
