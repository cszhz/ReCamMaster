"""Diagnose per-step recompilation in the training path.

Runs the train step three ways to isolate the cause, counting XLA compilations:
  A) fully fixed: constant timestep, fixed noise            -> baseline graph
  B) random noise only (fixed timestep)                     -> does RNG recompile?
  C) random timestep via argmin-indexing (like training)    -> does dyn-index recompile?
"""
import os, time, torch
import torch.nn as nn
import torch_xla, torch_xla.runtime as xr
import torch_xla.debug.metrics as met
from diffsynth import ModelManager, WanVideoReCamMasterPipeline

DIT="models/Wan-AI/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors"
CKPT="models/ReCamMaster/checkpoints/step20000.ckpt"
D=torch.bfloat16; F=2; LR=1e-5

def ncompile():
    v=met.counter_value('CompileTime'); return int(v) if v else 0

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
s.sigmas=s.sigmas.to(dev); s.timesteps=s.timesteps.to(dev); s.linear_timesteps_weights=s.linear_timesteps_weights.to(dev)

text_dim=pipe.dit.text_embedding[0].weight.shape[1]
latents=torch.randn(1,16,2*F,60,104,dtype=D,device=dev)
cam=torch.randn(1,F,12,dtype=D,device=dev)
ctx=torch.randn(1,512,text_dim,dtype=D,device=dev)
noise_fixed=torch.randn_like(latents)
opt=torch.optim.AdamW([p for p in pipe.dit.parameters() if p.requires_grad], lr=LR)

def one_step(mode):
    opt.zero_grad()
    noise = noise_fixed if mode=="A" else torch.randn_like(latents)
    if mode=="C":
        tid=torch.randint(0,s.num_train_timesteps,(1,),device=dev)
        timestep=s.timesteps[tid].to(dtype=D)
        tid2=torch.argmin((s.timesteps-timestep).abs()); sigma=s.sigmas[tid2]
        w=s.linear_timesteps_weights[torch.argmin((s.timesteps-timestep.to(s.timesteps.device)).abs())]
    else:
        timestep=s.timesteps[500].to(dtype=D).reshape(1)
        sigma=s.sigmas[500]; w=s.linear_timesteps_weights[500]
    noisy=(1-sigma)*latents+sigma*noise
    tl=noisy.shape[2]//2
    noisy=torch.cat([noisy[:,:,:tl], latents[:,:,tl:]],dim=2)
    target=noise-latents
    pred=pipe.dit(noisy,timestep=timestep,cam_emb=cam,context=ctx,use_gradient_checkpointing=False)
    loss=torch.nn.functional.mse_loss(pred[:,:,:tl].float(),target[:,:,:tl].float())*w
    loss.backward(); opt.step(); torch_xla.sync()
    return loss.item()

for mode in ["A","A","A","A","B","B","B","C","C","C"]:
    t0=time.time(); lv=one_step(mode); dt=time.time()-t0
    print(f"[diag] mode {mode}: {dt:6.2f}s  compiles={ncompile()}  loss={lv:.4f}", flush=True)
print("DIAG DONE")
