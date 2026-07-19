"""
DiT forward smoke test on TPU (v7x) — no video / dataset needed.

Loads the REAL Wan2.1-1.3B DiT + ReCamMaster cam_encoder/projector + step20000.ckpt,
moves it onto the XLA (TPU) device, and runs one forward pass on random latents /
context / camera tensors. Proves the ported model compiles and executes on v7x.

Run:
    source /data/nio-poc/ReCamMaster-tpu/env-tpu.sh
    python tpu/smoke_dit_forward.py

Shapes are pinned to the DiT's hardcoded geometry: DiTBlock adds the camera
embedding broadcast over a 30x52 patch grid (see wan_video_dit.py), so the latent
MUST patchify to h=30, w=52 (i.e. H_lat=60, W_lat=104, the 480x832 training res).
Frames are kept tiny (cam F=2 -> x frames=4) to keep attention cheap for a smoke run.
"""
import os, time
import torch

import torch_xla
import torch_xla.core.xla_model as xm
import torch_xla.runtime as xr

from diffsynth import ModelManager, WanVideoReCamMasterPipeline
from diffsynth.pipelines.wan_video_recammaster import model_fn_wan_video
import torch.nn as nn

DIT_PATH  = "models/Wan-AI/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors"
CKPT_PATH = "models/ReCamMaster/checkpoints/step20000.ckpt"
DTYPE = torch.bfloat16


def build_model():
    print("[smoke] loading DiT (bf16, CPU) ...", flush=True)
    mm = ModelManager(torch_dtype=DTYPE, device="cpu")
    mm.load_models([DIT_PATH])
    pipe = WanVideoReCamMasterPipeline.from_model_manager(mm)

    # ReCamMaster model surgery — identical to train_recammaster.py.
    dim = pipe.dit.blocks[0].self_attn.q.weight.shape[0]
    for block in pipe.dit.blocks:
        block.cam_encoder = nn.Linear(12, dim)
        block.projector = nn.Linear(dim, dim)
        block.cam_encoder.weight.data.zero_()
        block.cam_encoder.bias.data.zero_()
        block.projector.weight = nn.Parameter(torch.eye(dim))
        block.projector.bias = nn.Parameter(torch.zeros(dim))

    if os.path.exists(CKPT_PATH):
        print(f"[smoke] loading trained ckpt {CKPT_PATH} (strict) ...", flush=True)
        sd = torch.load(CKPT_PATH, map_location="cpu")
        pipe.dit.load_state_dict(sd, strict=True)
    else:
        print("[smoke] WARNING: ckpt not found, using base weights", flush=True)

    pipe.dit = pipe.dit.to(DTYPE)
    pipe.dit.eval()
    return pipe, dim


@torch.no_grad()
def main():
    dev = torch_xla.device()
    print(f"[smoke] TPU devices visible: {xr.global_runtime_device_count()}", flush=True)
    print(f"[smoke] xla device: {dev}", flush=True)

    pipe, dim = build_model()
    print("[smoke] moving DiT to TPU ...", flush=True)
    pipe.dit = pipe.dit.to(dev)
    pipe.device = dev
    pipe.torch_dtype = DTYPE

    # ---- random inputs (real training geometry, tiny frames) ----
    F = 2                       # camera frames; x frames = 2F (target + source)
    b = 1
    x = torch.randn(b, 16, 2 * F, 60, 104, dtype=DTYPE, device=dev)   # latent
    timestep = torch.tensor([500], dtype=DTYPE, device=dev)
    text_dim = pipe.dit.text_embedding[0].weight.shape[1]             # 4096 for umt5
    context = torch.randn(b, 32, text_dim, dtype=DTYPE, device=dev)   # fake text emb
    cam_emb = torch.randn(b, F, 12, dtype=DTYPE, device=dev)

    print(f"[smoke] x={tuple(x.shape)} context={tuple(context.shape)} "
          f"cam_emb={tuple(cam_emb.shape)} text_dim={text_dim}", flush=True)

    print("[smoke] forward #1 (includes XLA compile) ...", flush=True)
    t0 = time.time()
    out = model_fn_wan_video(pipe.dit, x, timestep=timestep, cam_emb=cam_emb, context=context)
    torch_xla.sync()
    _ = out.cpu()
    t1 = time.time()
    print(f"[smoke] forward #1 done in {t1 - t0:.1f}s  out={tuple(out.shape)}", flush=True)

    print("[smoke] forward #2 (compiled) ...", flush=True)
    t0 = time.time()
    out = model_fn_wan_video(pipe.dit, x, timestep=timestep, cam_emb=cam_emb, context=context)
    torch_xla.sync()
    o = out.float().cpu()
    t1 = time.time()
    print(f"[smoke] forward #2 done in {t1 - t0:.2f}s", flush=True)
    print(f"[smoke] out stats: shape={tuple(o.shape)} "
          f"mean={o.mean().item():.4f} std={o.std().item():.4f} "
          f"finite={torch.isfinite(o).all().item()}", flush=True)
    print("SMOKE OK" if torch.isfinite(o).all() else "SMOKE FAIL: non-finite output")


if __name__ == "__main__":
    main()
