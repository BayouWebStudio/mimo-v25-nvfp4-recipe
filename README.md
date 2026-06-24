# MiMo-V2.5-NVFP4 — Two DGX Spark Deployment Recipe

**Model:** `lukealonso/MiMo-V2.5-NVFP4` (~170GB, ModelOpt NVFP4 quant)
**Serving:** vLLM 0.23.0+ via Ray cluster (TP=2)
**Nodes:** Two DGX Sparks (GB10, 128GB unified memory each)
**Network:** `enP7s7` Ethernet for Gloo/NCCL, NCCL IB disabled, TCP only

---

## Why Two Sparks?

MiMo-V2.5-NVFP4 is ~170GB — too large for a single Spark's 128GB. Tensor parallelism across two Sparks distributes the model weights (85GB each), with room for KV cache and activation memory.

---

## Prerequisites (do once per node)

### 1. Download the model (170GB) to both nodes

```bash
# On both .120 and .183
mkdir -p ~/models/mimo-v25-nvfp4
huggingface-cli download lukealonso/MiMo-V2.5-NVFP4 \
  --local-dir ~/models/mimo-v25-nvfp4
```

### 2. Install vLLM (0.23.0+) in a virtual env on both nodes

```bash
# On both nodes
python -m venv ~/vllm-env
source ~/vllm-env/bin/activate
pip install vllm>=0.23.0
```

### 3. Install flash-attn (CRITICAL: MAX_JOBS=2)

Without `MAX_JOBS=2`, the compiler uses all cores and OOMs the Spark's unified memory. Takes ~15-20 min per node.

```bash
# On both nodes
source ~/vllm-env/bin/activate
MAX_JOBS=2 pip install flash-attn --no-build-isolation
```

### 4. Copy custom MiMo config files

XiaomiMiMo patches (chat template, reasoning parser) go into the model directory on both nodes. See `config/` directory in this repo.

---

## Deployment Steps

### Step 1: Clean up leftover state on both nodes

```bash
ssh raulwesche@10.0.0.120 'pkill -9 -f flash-attn; pkill -9 -f ray; pkill -9 -f vllm; rm -rf /tmp/ray /tmp/flash_attn_*'
ssh raulwesche@10.0.0.183 'pkill -9 -f flash-attn; pkill -9 -f ray; pkill -9 -f vllm; rm -rf /tmp/ray /tmp/flash_attn_*'
```

### Step 2: Start Ray cluster

```bash
# On .120 (head node)
ssh raulwesche@10.0.0.120 'source ~/vllm-env/bin/activate && ray start --head --port=6379 --block &'

# Wait ~5s, then on .183 (worker)
ssh raulwesche@10.0.0.183 'source ~/vllm-env/bin/activate && ray start --address=10.0.0.120:6379 --block &'
```

Verify Ray cluster sees both nodes:
```bash
ssh raulwesche@10.0.0.120 'source ~/vllm-env/bin/activate && ray status'
# Should show 2 nodes, ~256GB total memory
```

### Step 3: Launch vLLM on the head node (TP=2 via Ray)

```bash
ssh raulwesche@10.0.0.120 'source ~/vllm-env/bin/activate && \
  GLOO_SOCKET_IFNAME=enP7s7 \
  NCCL_SOCKET_IFNAME=enP7s7 \
  NCCL_IB_DISABLE=1 \
  VLLM_HOST_IP=10.0.0.120 \
  vllm serve /home/raulwesche/models/mimo-v25-nvfp4 \
    --served-model-name MiMo-V2.5-NVFP4 \
    --trust-remote-code \
    --dtype auto \
    --tensor-parallel-size 2 \
    --distributed-executor-backend ray \
    --kv-cache-dtype fp8_e4m3 \
    --gpu-memory-utilization 0.84 \
    --max-model-len 131072 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 4 \
    --enable-prefix-caching \
    --enable-chunked-prefill \
    --host 0.0.0.0 --port 8000 &'
```

### Step 4: Wait for model to load

Loading ~170GB across two Sparks takes 5-10 minutes.

```bash
watch -n 30 'curl -s http://10.0.0.120:8000/health'
```

### Step 5: Verify it's serving

```bash
curl http://10.0.0.120:8000/v1/models
curl http://10.0.0.120:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"MiMo-V2.5-NVFP4","messages":[{"role":"user","content":"Hello"}],"max_tokens":50}'
```

### Step 6: Teardown

```bash
ssh raulwesche@10.0.0.120 'pkill -f vllm; ray stop'
ssh raulwesche@10.0.0.183 'ray stop'
```

---

## Configuration Reference

| Setting | Value | Why |
|---------|-------|-----|
| **Tensor Parallel** | 2 | Splits 170GB model across both Sparks' GB10 GPUs |
| **Distributed Backend** | Ray | vLLM distributed executor, manages cross-node communication |
| **KV Cache** | `fp8_e4m3` | Halves KV cache memory, critical for fitting context |
| **GPU Memory Util** | 0.84 (84%) | Leaves headroom for activation memory; higher risks OOM |
| **Max Model Len** | 131072 (128K) | Full native context. Reduce if OOM during long sequences |
| **Batched Tokens** | 4096 | Conservative for 2-Spark setup; higher can cause instability |
| **Max Sequences** | 4 | Limits concurrent requests to prevent memory pressure |
| **Network Interface** | `enP7s7` | Spark's Ethernet. InfiniBand (NCCL IB) disabled — not reliable for TB-level sync |
| **flash-attn** | `MAX_JOBS=2` | Prevents OOM during compilation. Without this, build will fail |

---

## Key Environment Variables

```bash
GLOO_SOCKET_IFNAME=enP7s7    # Gloo collective communication over Ethernet
NCCL_SOCKET_IFNAME=enP7s7    # NCCL over Ethernet
NCCL_IB_DISABLE=1             # Disable InfiniBand (Spark IB not reliable for this)
VLLM_HOST_IP=10.0.0.120      # Head node IP for Ray
```

---

## Troubleshooting

### flash-attn compile OOM
Symptom: `Killed` during `pip install flash-attn`
Fix: `MAX_JOBS=2 pip install flash-attn --no-build-isolation`
Time: ~15-20 min per node

### Ray worker can't connect to head
Symptom: Worker node shows `ConnectionRefused` on port 6379
Fix: Ensure head node started fully before starting worker. Check firewall:
```bash
ssh raulwesche@10.0.0.120 'ufw status'  # port 6379 should be open
```

### vLLM OOM during loading
Symptom: `CUDA out of memory` or `RuntimeError: memory allocation failed`
Fix: Reduce `--gpu-memory-utilization` to 0.78, reduce `--max-model-len` to 65536

### Model loads but requests hang
Symptom: `/health` returns OK but `/v1/chat/completions` hangs
Fix: Reduce `--max-num-seqs` to 2, reduce `--max-num-batched-tokens` to 2048

---

## Alternative: 3-Spark TP=3 Deployment (Advanced)

For higher throughput (e.g., multimodal/omni variants), a TP=3 deployment was also tested across three Sparks (`.229`, `.109`, `.120`) using a custom Docker container. This requires additional patches:

1. **Virtual-head TP=3 padding** — MiMo's attention head count isn't divisible by 3, requiring virtual head padding
2. **Mixed-precision MXFP8 dispatch** — for ModelOpt-quantized weights at TP=3
3. **MoE zero-padding** — NVFP4 MoE weights need zero-init at TP=3
4. **MTP speculative decoding** — `--speculative-config '{"method":"mtp","num_speculative_tokens":2}'`

The TP=2 recipe above is simpler and recommended for most use cases.

---

## Hardware Reference

| Node | IP | Role | Notes |
|------|-----|------|-------|
| .120 | 10.0.0.120 | Head | Ray head + vLLM server |
| .183 | 10.0.0.183 | Worker | Ray worker only |
| .229 | 10.0.0.229 | (Optional 3rd) | For TP=3 variant |

All nodes are NVIDIA DGX Spark (DGX-1 / GB10), 128GB unified memory, Ampere GPU.

---

*Tested with vLLM 0.23.0, flash-attn 2.x, Ray 2.x on NVIDIA DGX Spark.*
