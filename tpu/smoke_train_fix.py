"""Test the fix for per-step training recompilation.

Hypothesis: recompiles come from re-deriving the timestep index via
torch.argmin((timesteps - timestep).abs()) each step (data-dependent, XLA-hostile).
Fix: sample the index ONCE on CPU (python int), use it to gather sigma / weight /
timestep as device tensors directly — no argmin, no per-step scalar materialization.

FIX_ON=True uses the fix; compare step times (expect steps 2+ ~0.7s if fixed).
"""
import os, time, torch, random
import torch.nn as nn
import torch_xla, torch_xla.runtime as xr
from diffsynth import ModelManager, WanVideoReCamMasterPipeline

DIT="models/Wan-AI/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors"
CKPT="models/ReCamMaster/checkpoints/step20000.ckpt"
D=torch.bfloat16; F=2; LR=1e-5

dev=torch_xla.device()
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
# keep sigmas/weights on device; timesteps stays on CPU (indexed by python int only)
sigmas_dev=s.sigmas.to(dev)
weights_dev=s.linear_timesteps_weights.to(dev)
timesteps_cpu=s.timesteps.clone()   # CPU

text_dim=pipe.dit.text_embedding[0].weight.shape[1]
latents=torch.randn(1,16,2*F,60,104,dtype=D,device=dev)
cam=torch.randn(1,F,12,dtype=D,device=dev)
ctx=torch.randn(1,512,text_dim,dtype=D,device=dev)
opt=torch.optim.AdamW([p for p in pipe.dit.parameters() if p.requires_grad], lr=LR)

def step_fixed_idx():
    opt.zero_grad()
    # sample index on CPU as a python int (varies every step)
    idx = random.randrange(s.num_train_timesteps)
    # timestep as a device tensor INPUT (value varies, but it's a graph input, not folded)
    timestep = timesteps_cpu[idx:idx+1].to(device=dev, dtype=D)
    sigma = sigmas_dev[idx].to(D)       # 0-dim device scalar (no dtype promotion)
    w = weights_dev[idx].to(D)
    noise = torch.randn_like(latents)
    noisy = (1-sigma)*latents + sigma*noise
    tl = noisy.shape[2]//2
    noisy = torch.cat([noisy[:,:,:tl], latents[:,:,tl:]], dim=2)
    target = noise - latents
    pred = pipe.dit(noisy, timestep=timestep, cam_emb=cam, context=ctx, use_gradient_checkpointing=False)
    loss = torch.nn.functional.mse_loss(pred[:,:,:tl].float(), target[:,:,:tl].float()) * w
    loss.backward(); opt.step(); torch_xla.sync()
    return loss.item()

for i in range(6):
    t0=time.time(); lv=step_fixed_idx(); print(f"[fix] step {i}: {time.time()-t0:6.2f}s  loss={lv:.4f}", flush=True)
print("FIX TEST DONE")
