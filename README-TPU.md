# ReCamMaster — TPU port (torch_xla / PJRT)

ReCamMaster 的 TPU 工作副本。底层模型是 **Wan2.1-T2V-1.3B**(很小,单 TPU 芯片放得下,
**无需分片**)。本副本把训练 / 推理从 GPU(CUDA + DeepSpeed)移植到 **TPU v7x
(Ironwood, `tpu7x-8`,单 host **4 芯片 × 2 core = 8 个 XLA device**)**,走 `torch_xla` / PJRT。

代码移植、RoPE 数值对齐、TPU 实跑冒烟(前向 / 训练 / 全分辨率)均已完成并验证 —— 见
下文「验证结果」。

---

## 环境(已就位)

工作栈(torch_xla venv,下称 `venv-recam`):

| 组件 | 版本 | 说明 |
|------|------|------|
| torch | 2.9.0+cpu | 计算在 TPU 上,host 侧用 cpu wheel |
| torch_xla | 2.10.0 (nightly) | v7x 的 PJRT API 0.113 需要 2.10(2.9 不匹配) |
| libtpu | 0.0.43 | v7x(Ironwood)专用 |
| lightning | 2.6.5 | |
| transformers | 4.46.2 | |

每次跑 TPU 前,在仓库根目录 source 环境脚本:

```bash
source env-tpu.sh                    # 自动找 ./venv-recam 或 ../venv-recam
# 或指定 venv 位置:
VENV=/path/to/venv source env-tpu.sh
```

`env-tpu.sh` 负责:激活 venv、设 `PJRT_DEVICE=TPU`,并用环境变量喂 TPU 拓扑
(`TPU_SKIP_MDS_QUERY=1` 绕过 v7x 上 torch_xla 解析不了的新 `tpu-env` metadata key)。

---

## 改动清单

### 新增
- **`env-tpu.sh`** —— TPU 环境变量 + venv 激活。
- **`README-TPU.md`** —— 本文件。
- **`tpu/`** —— 冒烟 / 诊断脚本(见「验证结果」)。

### 1. RoPE 改写为实数 float32 —— `diffsynth/models/wan_video_dit.py`
原实现用**复数(complex64)+ float64**,torch_xla/TPU 对二者支持差。改成数值等价的
**实数 interleaved 旋转(float32)**:
- `sinusoidal_embedding_1d`:float64 → float32
- `precompute_freqs_cis`:不再用 `torch.polar` 返回 complex,改返回实数旋转**角度**`(end, dim//2)` float32
- `rope_apply`:用 `cos/sin` 做 interleaved 旋转(`out0=x0·cos−x1·sin`,`out1=x0·sin+x1·cos`)
- `WanModel.forward` 的 freqs 拼接逻辑不变(现在拼的是实数角度)

**数值对齐已验证**:与原复数实现在 fp32 下 `max_abs ≈ 6.6e-6`(≪ 1e-4),预训练权重 +
`step20000.ckpt` 继续可用。

### 2. Pallas flash attention —— `diffsynth/models/wan_video_dit.py`
真实训练序列长(seq=65520)下,普通 SDPA 的注意力矩阵会 OOM(~206GB)。self-attn 走
**torch_xla Pallas flash attention**;不装 flash_attn 时其余路径仍有 SDPA fallback。

### 3. 训练脚本 TPU 化 —— `train_recammaster.py`
- `pl.Trainer`:`accelerator="gpu"` → **`"tpu"`**;`strategy` DeepSpeed → **`auto`/`xla`**
  (DeepSpeed 是 GPU/NCCL 专用,TPU 不支持;1.3B 无需分片,用普通数据并行)
- `precision="32-true"`:模型在 `__init__` 里显式转 bf16(见下),不用 Lightning 的
  bf16-true —— 后者在 XLA 上会设 `XLA_USE_BF16`,而 Pallas flash kernel 拒绝该标志
- DiT + cam_encoder/projector 显式 `.to(bfloat16)`,避免 float32 projector 输出污染
  隐状态导致 attention 混精度
- **每步重编译修复**(关键):原 `training_step` 每步 `scheduler.timesteps[randint].to(dev)`
  新建 device 标量 → torch_xla 常量折叠 → **每步全量重编译(~30s/step 浪费)**;且
  `add_noise`/`training_weight` 内部用 `torch.argmin` 反推索引(数据依赖动态索引,XLA 有害)。
  改为:**持久 device buffer + `copy_()` 原地更新**(`_ts_buf`/`_sigma_buf`/`_w_buf` 只分配
  一次,之后每步写值),并直接按采样出的 `idx` 索引 sigma/weight/timestep,彻底绕过
  `argmin`。数值不变,只有开头 ~2 次 warmup 编译。
- `--use_gradient_checkpointing_offload`:TPU 上强制关闭(`save_on_cpu` 在 XLA 惰性执行下
  不可用),保留普通 `--use_gradient_checkpointing`
- `--data_process_accelerator`:一次性 VAE/文本编码的 accelerator,默认 `cpu`(本 VM 无 GPU)

### 4. VAE 负索引修复 —— `diffsynth/models/wan_video_vae.py`
cache 切片 `x[:, :, -CACHE_T:, ...]` 在帧数 < CACHE_T 时是负索引,XLA 惰性形状下不稳。
改成 `x[:, :, max(0, x.shape[2]-CACHE_T):, ...]`(6 处)。

### 5. 推理 TPU 化 —— `inference_recammaster.py`
- 新增 `get_device()`:优先 `torch_xla.device()`,回退 CUDA / CPU
- pipeline / 模型搬到该设备;新增 `--num_inference_steps`、`--max_videos`(冒烟用)

### 6. Prompt 编码设备 —— `diffsynth/pipelines/wan_video_recammaster.py`
`encode_prompt(...)` 传入 `device=self.device`,避免文本编码固定在 cuda。

### 未改动
- 模型权重(用 `--dit_path` 指回原目录)
- ReCamMaster 的模型手术(cam_encoder/projector、latent 拼接、位姿 pipeline)—— 逻辑不变

---

## 运行步骤

### 0. 环境(在仓库根目录)
```bash
source env-tpu.sh
```

### 1. 数据预处理(一次性,CPU;VAE/文本编码 → 缓存 `.tensors.pth`)
```bash
python train_recammaster.py --task data_process --dataset_path <dataset> \
  --text_encoder_path <...umt5...> --vae_path <...VAE.pth> --tiled \
  --num_frames 81 --height 480 --width 832 --data_process_accelerator cpu
```

### 2. 冒烟(推荐先按顺序跑一遍,见「验证结果」)
```bash
python tpu/test_rope_parity.py        # CPU,RoPE 数值对齐
python tpu/smoke_dit_forward.py       # TPU 前向(单 device)
python tpu/smoke_train_step.py        # TPU 训练 step(单 device,小 seq)
python tpu/smoke_train_fullres.py     # TPU 全分辨率(单 device,seq=65520,flash attn)
python tpu/smoke_multichip.py         # 多卡:8-way xmp.spawn + all_reduce
```

### 3. 真实训练(Lightning,TPU 数据并行)
```bash
python train_recammaster.py --task train \
  --dataset_path <dataset> --output_path ./train_output \
  --dit_path models/Wan-AI/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors \
  --resume_ckpt_path models/ReCamMaster/checkpoints/step20000.ckpt \
  --steps_per_epoch 5 --max_epochs 1 --use_gradient_checkpointing \
  --training_strategy auto --devices auto
```
- `--devices 1` 单 device 调试;`auto` 用全部 8 个 device 数据并行(4 芯片 × 2 core)。

### 4. 推理
```bash
python inference_recammaster.py --num_inference_steps 50 --max_videos 1
```

---

## 验证结果

全部在 TPU v7x(`tpu7x-8`)实测通过。

| 测试 | 目的 | 结果 |
|------|------|------|
| `tpu/test_rope_parity.py` (CPU) | 实数 RoPE ≟ 复数原版 | ✅ PARITY PASS,fp32 `max_abs≈6.6e-6` |
| `tpu/smoke_dit_forward.py` | DiT 前向在 TPU 上跑通 | ✅ 输出有限值(编译 23s → 复用 19.6s) |
| `tpu/smoke_train_step.py` | 小 seq 训练 step(fwd+loss+bwd+AdamW) | ✅ loss 有限且变化 |
| `tpu/smoke_train_diag.py` | 定位每步重编译来源 | ✅ 确认是 `argmin` 动态 timestep 索引 |
| `tpu/smoke_train_fix2.py` | copy_ 持久 buffer 修复 | ✅ 稳态 **0.82s/step**(修复前 ~68s/step) |
| `tpu/smoke_train_fullres.py` | 真实几何 seq=65520 + flash attn | ✅ 稳态 **27.6s/step**,无每步重编译 |
| `tpu/smoke_multichip.py` | 多卡:8-way `xmp.spawn` + `all_reduce` | ✅ 8 进程(rank 0–7),`all_reduce_sum=36` 全 OK |

- 重编译诊断(`smoke_train_diag.py`):固定 timestep 稳态 0.8s/step;仅当用 `argmin` 动态
  取随机 timestep 时每步卡 ~70s → 定位到根因,已在 `train_recammaster.py` 落地修复。
- bf16 下 RoPE 误差 ~1.5e-2,来自 float64→float32 舍入,属预期。

---

## 已解决的坑

- **`TPU_WORKER_HOSTNAMES` INVALID_ARGUMENT**:`TPU_SKIP_MDS_QUERY=1` 下 libtpu 仍去自动
  探测 worker hostname,失败后把警告字符串塞回 `TPU_WORKER_HOSTNAMES`,后续校验又拒绝它。
  单 host 直接钉死 `export TPU_WORKER_HOSTNAMES=localhost`(已写入 `env-tpu.sh`)绕过整个
  自动探测路径。多 host 时改成逗号分隔的各 worker IP/hostname。

- **多进程 `Mismatch barrier id ... PRE_START_SESSION_BARRIER`**:早期 `env-tpu.sh` 硬
  `export CLOUD_TPU_TASK_ID=0`(单进程需要),但多进程(`xmp.spawn` / Lightning
  `--devices auto`)下 torch_xla `configure_topology()` 用 `os.environ.setdefault(
  CLOUD_TPU_TASK_ID, worker_id*local_world_size+local_rank)` 给每进程派**不同** task id;
  被 export 钉死后 `setdefault` 失效 → 8 进程全是 task 0 → 初始化 barrier 冲突。修法:
  **`env-tpu.sh` 不再 export `CLOUD_TPU_TASK_ID`**(单进程 fallback 到 `TPU_WORKER_ID=0`),
  单/多进程通用。已用 `smoke_multichip.py` 验证 8-way 通信正常。

- **芯片数认知**:torch_xla 的 `num_available_chips` 对 v7x 报 8、`cores_per_chip` 硬编码
  为 1,但物理是 **4 芯片 × 2 core**(lspci `Device 0076` 为 4 个 endpoint × 2 function;
  v7 拓扑用 `TPU_PROCESS_BOUNDS` 末尾额外 `,2` 维表达双 core)。可寻址 XLA device 数 = 8,
  数据并行按 8 个 device 铺。`env-tpu.sh` 的 `TPU_CHIPS_PER_HOST_BOUNDS=2,2,1`(=4 芯片)
  本来就正确。

## 后续(待做)
- 用真实多视角数据集端到端跑满 `--task train`(当前用合成数据验证了训练路径可行)。
- MFU 调优:Pallas flash attention 参数、mesh / 数据并行布局。
- 多 device 数据并行下随机数种子一致性(`torch.randint`)。
- DiffSynth `ModelManager`/pipeline 的 CPU offload 在 XLA 下若触发换入换出需禁用,让模型
  常驻 TPU。
