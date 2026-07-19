"""Fix attempt #2: feed step-varying scalars via PERSISTENT device buffers + copy_().

torch_xla bakes a freshly-created device scalar (from .to(dev) or device gather) as a
compile-time CONSTANT -> recompiles every step when the value changes. Canonical fix:
allocate the timestep / sigma / weight buffers ONCE on device; each step copy_() the
new values in. The buffer is stable device *data* (a graph input), so the value can
change without changing the graph.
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
sigmas_cpu=s.sigmas.clone(); weights_cpu=s.linear_timesteps_weights.clone(); timesteps_cpu=s.timesteps.clone()

text_dim=pipe.dit.text_embedding[0].weight.shape[1]
latents=torch.randn(1,16,2*F,60,104,dtype=D,device=dev)
cam=torch.randn(1,F,12,dtype=D,device=dev)
ctx=torch.randn(1,512,text_dim,dtype=D,device=dev)
opt=torch.optim.AdamW([p for p in pipe.dit.parameters() if p.requires_grad], lr=LR)

# persistent device buffers (allocated ONCE)
timestep_buf=torch.zeros(1, dtype=D, device=dev)
sigma_buf=torch.zeros((), dtype=D, device=dev)
w_buf=torch.zeros((), dtype=D, device=dev)

def step():
    opt.zero_grad()
    idx=random.randrange(s.num_train_timesteps)
    # update buffers in-place from CPU values (stable graph inputs)
    timestep_buf.copy_(timesteps_cpu[idx:idx+1])
    sigma_buf.copy_(sigmas_cpu[idx])
    w_buf.copy_(weights_cpu[idx])
    noise=torch.randn_like(latents)
    noisy=(1-sigma_buf)*latents+sigma_buf*noise
    tl=noisy.shape[2]//2
    noisy=torch.cat([noisy[:,:,:tl], latents[:,:,tl:]],dim=2)
    target=noise-latents
    pred=pipe.dit(noisy,timestep=timestep_buf,cam_emb=cam,context=ctx,use_gradient_checkpointing=False)
    loss=torch.nn.functional.mse_loss(pred[:,:,:tl].float(),target[:,:,:tl].float())*w_buf
    loss.backward(); opt.step(); torch_xla.sync()
    return loss.item()

for i in range(6):
    t0=time.time(); lv=step(); print(f"[fix2] step {i}: {time.time()-t0:6.2f}s  loss={lv:.4f}", flush=True)
print("FIX2 TEST DONE")
