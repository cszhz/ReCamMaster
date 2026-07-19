"""
Training-path smoke test on TPU (v7x) — no dataset needed.

Validates that ReCamMaster's actual training computation runs on TPU: forward +
MSE loss + backward + AdamW step, using the real 1.3B DiT (+ cam_encoder/projector
+ step20000.ckpt) and the real FlowMatch scheduler math from train_recammaster.py's
training_step. Inputs are SYNTHETIC and small (cam F frames -> latent 2F frames) so
attention stays tractable; the real training seq len (65520) would OOM plain SDPA on
one chip (needs flash attention — separate MFU work).

Run:
    source /data/nio-poc/ReCamMaster-tpu/env-tpu.sh
    python tpu/smoke_train_step.py

Goal: confirm the loop compiles (2-step warmup), then runs at steady state with a
finite, changing loss and real gradient updates — i.e. TPU training is viable.
"""
import os, copy, time
import torch
import torch.nn as nn

import torch_xla
import torch_xla.core.xla_model as xm
import torch_xla.runtime as xr

from diffsynth import ModelManager, WanVideoReCamMasterPipeline

DIT_PATH  = "models/Wan-AI/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors"
CKPT_PATH = "models/ReCamMaster/checkpoints/step20000.ckpt"
DTYPE = torch.bfloat16
F = 2          # camera frames; latent frames = 2F (target + condition)
STEPS = 6
LR = 1e-5


def build(dev):
    print("[train-smoke] loading DiT + surgery + ckpt ...", flush=True)
    mm = ModelManager(torch_dtype=DTYPE, device="cpu")
    mm.load_models([DIT_PATH])
    pipe = WanVideoReCamMasterPipeline.from_model_manager(mm)
    pipe.scheduler.set_timesteps(1000, training=True)

    dim = pipe.dit.blocks[0].self_attn.q.weight.shape[0]
    for blk in pipe.dit.blocks:
        blk.cam_encoder = nn.Linear(12, dim)
        blk.projector = nn.Linear(dim, dim)
        blk.cam_encoder.weight.data.zero_(); blk.cam_encoder.bias.data.zero_()
        blk.projector.weight = nn.Parameter(torch.eye(dim))
        blk.projector.bias = nn.Parameter(torch.zeros(dim))
    if os.path.exists(CKPT_PATH):
        pipe.dit.load_state_dict(torch.load(CKPT_PATH, map_location="cpu"), strict=True)

    # freeze all, then train cam_encoder / projector / self_attn (as train_recammaster.py)
    pipe.requires_grad_(False)
    pipe.eval()
    pipe.dit.train()
    n_train = 0
    for name, module in pipe.dit.named_modules():
        if any(k in name for k in ["cam_encoder", "projector", "self_attn"]):
            for p in module.parameters():
                p.requires_grad = True
    for p in pipe.dit.parameters():
        if p.requires_grad:
            n_train += p.numel()
    print(f"[train-smoke] trainable params: {n_train/1e6:.1f}M", flush=True)

    pipe.dit = pipe.dit.to(DTYPE).to(dev)
    pipe.device = dev
    pipe.torch_dtype = DTYPE
    # scheduler tensors on the same device to avoid CPU/XLA mismatch in add_noise
    pipe.scheduler.sigmas = pipe.scheduler.sigmas.to(dev)
    pipe.scheduler.timesteps = pipe.scheduler.timesteps.to(dev)
    pipe.scheduler.linear_timesteps_weights = pipe.scheduler.linear_timesteps_weights.to(dev)
    return pipe


def add_noise(sched, latents, noise, timestep):
    # device-consistent version of FlowMatchScheduler.add_noise (no .cpu()).
    tid = torch.argmin((sched.timesteps - timestep).abs())
    sigma = sched.sigmas[tid]
    return (1 - sigma) * latents + sigma * noise


def main():
    dev = torch_xla.device()
    print(f"[train-smoke] TPU devices: {xr.global_runtime_device_count()}  dev={dev}", flush=True)
    pipe = build(dev)

    text_dim = pipe.dit.text_embedding[0].weight.shape[1]
    # synthetic fixed batch (reused every step so only data-independent recompiles show)
    latents = torch.randn(1, 16, 2 * F, 60, 104, dtype=DTYPE, device=dev)
    cam_emb = torch.randn(1, F, 12, dtype=DTYPE, device=dev)
    context = torch.randn(1, 512, text_dim, dtype=DTYPE, device=dev)

    opt = torch.optim.AdamW([p for p in pipe.dit.parameters() if p.requires_grad], lr=LR)
    sched = pipe.scheduler

    print(f"[train-smoke] latent={tuple(latents.shape)} cam={tuple(cam_emb.shape)} "
          f"context={tuple(context.shape)}  seq={2*F*30*52}", flush=True)

    for step in range(STEPS):
        t0 = time.time()
        opt.zero_grad()

        noise = torch.randn_like(latents)
        tid = torch.randint(0, sched.num_train_timesteps, (1,), device=dev)
        timestep = sched.timesteps[tid].to(dtype=DTYPE)
        origin = latents  # (no deepcopy of leaf needed; not modified in-place below)
        noisy = add_noise(sched, latents, noise, timestep)
        tgt_len = noisy.shape[2] // 2
        # condition half stays clean (ReCamMaster)
        noisy = torch.cat([noisy[:, :, :tgt_len], origin[:, :, tgt_len:]], dim=2)
        target = sched.training_target(latents, noise, timestep)

        pred = pipe.dit(noisy, timestep=timestep, cam_emb=cam_emb, context=context,
                        use_gradient_checkpointing=False)
        loss = torch.nn.functional.mse_loss(
            pred[:, :, :tgt_len].float(), target[:, :, :tgt_len].float())
        w = sched.training_weight(timestep)
        loss = loss * w

        loss.backward()
        opt.step()
        torch_xla.sync()
        lv = loss.item()
        print(f"[train-smoke] step {step}: loss={lv:.5f}  {time.time()-t0:6.2f}s", flush=True)

    print("TRAIN SMOKE OK")


if __name__ == "__main__":
    main()
