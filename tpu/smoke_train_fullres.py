"""FULL-RESOLUTION training smoke on TPU (v7x) — the real seq len (65520).

Combines everything: real 1.3B DiT + step20000.ckpt, forward+backward+AdamW, at the
real training geometry (latent 42 frames = target+condition, 30x52 grid -> seq 65520).
This is only viable because of two fixes now in place:
  - Pallas flash attention (in wan_video_dit.py) — else self-attn OOMs (~206GB).
  - copy_-buffer scalars for timestep/sigma/weight — else every step recompiles.

Synthetic data (no real multi-view dataset yet); the point is to prove the full-res
training path fits + is fast after warmup + backprops.

Run:  source env-tpu.sh && python tpu/smoke_train_fullres.py
"""
import os, time, torch, random
import torch.nn as nn
import torch_xla, torch_xla.runtime as xr
from diffsynth import ModelManager, WanVideoReCamMasterPipeline

DIT="models/Wan-AI/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors"
CKPT="models/ReCamMaster/checkpoints/step20000.ckpt"
D=torch.bfloat16; F=21; LR=1e-5; STEPS=6   # F=21 -> latent 2F=42 -> seq 42*30*52=65520

dev=torch_xla.device()
print(f"[fullres] TPU devices: {xr.global_runtime_device_count()}  seq={2*F*30*52}", flush=True)
mm=ModelManager(torch_dtype=D, device="cpu"); mm.load_models([DIT])
pipe=WanVideoReCamMasterPipeline.from_model_manager(mm); pipe.scheduler.set_timesteps(1000, training=True)
dim=pipe.dit.blocks[0].self_attn.q.weight.shape[0]
for blk in pipe.dit.blocks:
    blk.cam_encoder=nn.Linear(12,dim); blk.projector=nn.Linear(dim,dim)
    blk.cam_encoder.weight.data.zero_(); blk.cam_encoder.bias.data.zero_()
    blk.projector.weight=nn.Parameter(torch.eye(dim)); blk.projector.bias=nn.Parameter(torch.zeros(dim))
pipe.dit.load_state_dict(torch.load(CKPT,map_location="cpu"),strict=True)
pipe.requires_grad_(False); pipe.dit.train()
for name,m in pipe.dit.named_modules():
    if any(k in name for k in ["cam_encoder","projector","self_attn"]):
        for p in m.parameters(): p.requires_grad=True
pipe.dit=pipe.dit.to(D).to(dev)
s=pipe.scheduler
sigmas_cpu=s.sigmas.clone(); weights_cpu=s.linear_timesteps_weights.clone(); timesteps_cpu=s.timesteps.clone()

text_dim=pipe.dit.text_embedding[0].weight.shape[1]
latents=torch.randn(1,16,2*F,60,104,dtype=D,device=dev)
cam=torch.randn(1,F,12,dtype=D,device=dev)
ctx=torch.randn(1,512,text_dim,dtype=D,device=dev)
opt=torch.optim.AdamW([p for p in pipe.dit.parameters() if p.requires_grad], lr=LR)

# persistent device buffers for step-varying scalars (recompile fix)
ts_buf=torch.zeros(1, dtype=D, device=dev)
sigma_buf=torch.zeros((), dtype=D, device=dev)
w_buf=torch.zeros((), dtype=D, device=dev)

def step():
    opt.zero_grad()
    idx=random.randrange(s.num_train_timesteps)
    ts_buf.copy_(timesteps_cpu[idx:idx+1]); sigma_buf.copy_(sigmas_cpu[idx]); w_buf.copy_(weights_cpu[idx])
    noise=torch.randn_like(latents)
    noisy=(1-sigma_buf)*latents+sigma_buf*noise
    tl=noisy.shape[2]//2
    noisy=torch.cat([noisy[:,:,:tl], latents[:,:,tl:]],dim=2)   # condition half clean
    target=noise-latents                                        # flow-match target
    pred=pipe.dit(noisy, timestep=ts_buf, cam_emb=cam, context=ctx, use_gradient_checkpointing=True)
    loss=torch.nn.functional.mse_loss(pred[:,:,:tl].float(), target[:,:,:tl].float())*w_buf
    loss.backward(); opt.step(); torch_xla.sync()
    return loss.item()

for i in range(STEPS):
    t0=time.time(); lv=step(); print(f"[fullres] step {i}: {time.time()-t0:7.2f}s  loss={lv:.4f}", flush=True)
print("FULLRES TRAIN SMOKE OK")
