# Chameleon setup for the real-vLLM evaluation

Lease: `a100-reservation-vllm-test` at **CHI@UC**, project `CHI-261731`, 1 × `compute_gigaio` node (`gigaio-compute-07`, A100 80GB).
It runs from **2026-12-09 23:59 UTC to 2026-12-12 22:20 UTC**, which is 2026-12-09 18:59 EST to 2026-12-12 17:20 EST.
The instance is `frontier-vllm` at floating IP **192.5.86.155**.
The node's disk is wiped when the lease ends, so copy results back regularly (step 9).

Goal: run FCFS, the three SJF baselines and the best PPO checkpoint (`ppo_pure_e2e_w1/best.pt`, "pure e2e+1h @20") inside real vLLM 0.10.2 on the TraceLab and FreeInference c8/c10 workloads.
The code is in the vLLM fork, branch `rl-scheduler`. Its runbook is `../vllm/benchmarks/rl_sessions/README.md`.

The environment has to match the one Frontier's A100 profile was measured on, recorded in `data/profiling/compute/a100/llama3.1-8b/README.md`:

| | Profiled with | Required here |
|---|---|---|
| GPU | A100 80GB **PCIe** | Same model. An SXM part runs at different speeds. |
| NVIDIA driver | 595.99.02 | ≥ 570, which is needed for CUDA 12.8 (step 5) |
| CUDA (torch wheel + nvcc) | 12.8 | 12.8 |
| torch / vLLM / FlashInfer | 2.8.0 / 0.10.2 / 0.3.1 | Exactly these versions |
| Attention backend | FlashInfer | `VLLM_ATTENTION_BACKEND=FLASHINFER`, which `serve.sh` sets |
| KV blocks | 28,318 | 28,318 usable. `serve.sh` passes override 28,319 and the scheduler checks the count. |

---

## 0. Before the lease starts

### Hugging Face access to Llama 3.1. Do this first, because approval is not instant.

1. Log in at huggingface.co and open https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct.
   Fill in the license form and submit it. Approval usually takes minutes but can take hours.
   Your request status is under *Settings → Gated repositories*.
2. Create a token under *Settings → Access Tokens*. Use either type:
   - **Read** (classic);
   - **Fine-grained**, with "Read access to contents of all public gated repos you can access" checked.
3. Keep the token handy for step 7. Do not commit it or paste it into any file in the repo.

### Laptop: OpenStack pointed at CHI@UC

The previous lease was at CHI@TACC. This one is at **CHI@UC**, and keypairs are per-site, so register your key again:

```bash
cd ~/cse598-les/Frontier && source .venv/bin/activate
export OS_CLOUD=uc          # clouds.yaml entry for CHI@UC
openstack keypair create --public-key ~/.ssh/id_ed25519.pub mykey   # once per site; "already exists" is fine
```

The first `openstack` command opens a browser window for the Chameleon login (`v3chameleonoidc`).
If the command seems to hang, finish the login in the browser.

---

## 1. Lease and reservation ID

```bash
openstack reservation lease show a100-reservation-vllm-test
# Wait for status ACTIVE (after 18:59 EST on 2026-12-09), then grab the reservation id:
RES_ID=$(openstack reservation lease show a100-reservation-vllm-test -f json \
  | python3 -c 'import json,re,sys; r=json.load(sys.stdin)["reservations"]; print(re.search(r"[\"'"'"']id[\"'"'"']: *[\"'"'"']([0-9a-f-]{36})", r if isinstance(r,str) else json.dumps(r)).group(1))')
echo "$RES_ID"
```

If the one-liner fails, copy the `id` from the `reservations` field by hand.
Use that `id`, not the lease's own `id`.

## 2. Launch the instance

Use a Chameleon **CUDA** image. It ships the NVIDIA driver, which plain `CC-Ubuntu24.04` does not.

```bash
# Use the image named exactly CC-Ubuntu24.04-CUDA, which is the current build.
# Names with a date suffix (e.g. CC-Ubuntu24.04-CUDA_2026-06-26 ...) are older,
# archived builds. As of 2026-12 even the current build ships driver 560 and
# CUDA 12.6, so steps 5 (driver >= 570) and 6 (nvcc 12.8) are still needed.
openstack server create frontier-vllm \
  --image CC-Ubuntu24.04-CUDA \
  --flavor baremetal \
  --network sharednet1 \
  --key-name mykey \
  --hint reservation="$RES_ID"

# Bare metal takes ~10–15 min. Repeat until ACTIVE:
openstack server show frontier-vllm -c status -f value
```

## 3. Floating IP and SSH

Check first whether the server already has one. Each `floating ip create` allocates a new address, even if it is never attached:

```bash
openstack server show frontier-vllm -c addresses -f value   # the second sharednet1 address, if any, is the floating IP
openstack floating ip list                                   # rows with Fixed IP None are allocated but unattached
```

Only if there is none:

```bash
IP=$(openstack floating ip create public -f value -c floating_ip_address)
openstack server add floating ip frontier-vllm "$IP"
echo "$IP"
ssh cc@"$IP"
```

## 4. Copy code, workloads and checkpoint from the laptop

The code is on GitHub. The workloads and checkpoint are not, so rsync them.
Run these on the **laptop**:

```bash
cd ~/cse598-les/Frontier
# The vLLM fork. Equivalent: on the node, git clone -b rl-scheduler https://github.com/CyrusD123/vllm.git ~/vllm
rsync -avz --exclude .venv --exclude __pycache__ --exclude build ../vllm/ cc@"$IP":~/vllm/
# Exported eval workloads (53 MB). If missing, regenerate first with:
#   .venv/bin/python scripts/rl/export_vllm_workloads.py \
#       --config rl_runs/chameleon/ppo_pure_e2e_w1/config.yaml --output-dir data/vllm_workloads
rsync -avz data/vllm_workloads cc@"$IP":~/
# Best model and the simulator's per-request results, for comparison
# run_eval.sh labels a checkpoint run ckpt_<parent dir>_<file>, so keep the run's directory name
ssh cc@"$IP" mkdir -p ckpt/ppo_pure_e2e_w1
rsync -avz rl_runs/chameleon/ppo_pure_e2e_w1/best.pt cc@"$IP":~/ckpt/ppo_pure_e2e_w1/
rsync -avz rl_runs/chameleon/final_eval18/requests.csv.gz cc@"$IP":~/
```

## 5. Check the GPU and the driver

Run these on the **node**:

```bash
nvidia-smi --query-gpu=name,driver_version,memory.total,mig.mode.current --format=csv
nvidia-smi | head -4          # the header's "CUDA Version" is the newest CUDA the driver supports
```

Expect all four of these:
- `NVIDIA A100 80GB PCIe`;
- driver **≥ 570**, so the header says `CUDA Version: 12.8` or higher;
- about 81920 MiB of memory;
- MIG `Disabled`.

Also check that `nvidia-smi` lists no other processes.
Then turn on persistence mode so the GPU is not reinitialized between server restarts:

```bash
sudo nvidia-smi -pm 1
```

### If the driver is older than 570 (CUDA Version < 12.8)

torch 2.8.0's wheel is built for CUDA 12.8. On an older driver, `torch.cuda.is_available()` is False, or FlashInfer's JIT kernels fail to load.

**Fix A, preferred: upgrade the driver.**

```bash
dpkg -l | grep -E 'nvidia-driver|cuda-drivers'     # is the current driver apt-managed?
sudo apt-get update
sudo apt-get install -y nvidia-driver-570-server   # or a newer -server branch, e.g. 580
#   If the image installed the driver with NVIDIA's .run file (dpkg shows nothing), remove it first:
#   sudo /usr/bin/nvidia-uninstall --silent
sudo reboot                                        # ~10 min on bare metal; the floating IP stays
# afterwards: nvidia-smi should show driver >= 570 and CUDA Version >= 12.8
```

**Fix B, no reboot: CUDA forward compatibility.**
Datacenter GPUs such as the A100 can run a newer CUDA runtime on an older driver through the compat package.

```bash
# (the NVIDIA apt repo from step 6 must be set up first)
sudo apt-get install -y cuda-compat-12-8
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}   # add to ~/.bashrc
```

Fix B leaves the kernel driver older than the profile's. Prefer Fix A, and use B only if the upgrade fails.

## 6. CUDA 12.8 `nvcc` (FlashInfer compiles its kernels at first use)

FlashInfer 0.3.1 JIT-compiles its attention kernels at the first server start, so it needs `nvcc` from CUDA **12.8**, matching torch's CUDA.

```bash
nvcc --version 2>/dev/null | tail -2; ls -d /usr/local/cuda*
```

If there is no `nvcc`, or it is not 12.8, install the 12.8 compiler alongside whatever the image has:

```bash
. /etc/os-release   # ubuntu2404 or ubuntu2204 below
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${VERSION_ID/./}/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb && sudo apt-get update
sudo apt-get install -y cuda-nvcc-12-8 cuda-cudart-dev-12-8 cuda-nvrtc-dev-12-8 libcurand-dev-12-8 libcublas-dev-12-8
# libcurand-dev: FlashInfer's sampling kernels include curand.h; without it the server dies at startup
```

Then point every shell at it:

```bash
# (Ubuntu's .bashrc stops early in non-interactive shells such as `ssh host cmd`: use `bash -ic`.)
cat >> ~/.bashrc <<'EOF'
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
EOF
source ~/.bashrc && nvcc --version | tail -1          # release 12.8
```

## 7. Python environment and Llama 3.1

```bash
sudo apt-get update && sudo apt-get install -y python3-venv python3-dev build-essential tmux htop
python3 -m venv ~/venv && source ~/venv/bin/activate && echo 'source ~/venv/bin/activate' >> ~/.bashrc
pip install -U pip
pip install vllm==0.10.2 flashinfer-python==0.3.1 aiohttp pandas pytest
# vLLM 0.10.2 sets only a lower bound on transformers, so pip picks 5.x, which 0.10.2 predates.
# Pin the 4.56 line it shipped with; drop `kernels`, which only transformers 5 pulls in.
pip install "transformers==4.56.1" && pip uninstall -y kernels; pip check
python ~/vllm/benchmarks/rl_sessions/install_overlay.py   # copies the RL scheduler files into the installed vllm
```

Do not `pip install -e ~/vllm`. Building from source is slow. With `VLLM_USE_PRECOMPILED=1`, 0.10.2 pulls the nightly wheel's kernels instead, which are not the profiled version.

Verify the stack:

```bash
python - <<'EOF'
import torch, vllm, flashinfer
print("torch", torch.__version__, "cuda", torch.version.cuda)       # 2.8.0+cu128, 12.8
print("gpu", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("vllm", vllm.__version__, "flashinfer", flashinfer.__version__)  # 0.10.2, 0.3.1
from vllm.v1.core.sched.rl.scheduler import RLScheduler                # overlay installed
from vllm.v1.sample.logits_processor.forced_tokens import ForcedTokensLogitsProcessor
print("ok")
EOF
```

### Hugging Face login and model download (~16 GB)

```bash
df -h ~                                            # need ~25 GB free
hf auth login                                      # paste the token from step 0; answer "n" to git credential
#   (older huggingface_hub without `hf`: huggingface-cli login)
hf auth whoami                                     # prints your HF username
hf download meta-llama/Llama-3.1-8B-Instruct --exclude "original/*"
#   original/ is a second 16 GB copy in Meta's format that vLLM does not use
```

`403` or `GatedRepoError` means the license request from step 0 has not been approved yet, or the token lacks gated-repo read access.

## 8. Checks before the real runs

```bash
# Unit tests: scheduler, cache-state tracker, checkpoint policy, forced tokens, block guard.
# Run them OUTSIDE ~/vllm: inside it, Python imports the uncompiled source tree instead of
# the installed package. They need the GPU visible (the CUDA build cannot pick a device without one).
mkdir -p ~/rltest && cp ~/vllm/tests/v1/core/test_rl_scheduler.py ~/rltest/ && cd ~/rltest
FRONTIER_RL_CHECKPOINT=~/ckpt/ppo_pure_e2e_w1/best.pt pytest test_rl_scheduler.py -q -p no:cacheprovider
```

Smoke test, about 10 minutes plus a few minutes of FlashInfer JIT on the first start. The kernels are cached in `~/.cache/flashinfer` after that.

Launch the scripts from **outside** `~/vllm` too, e.g. from `~`. At startup vLLM inspects the model in a `python -m` subprocess, which puts the current directory first on the import path. Started inside `~/vllm`, the server dies with `No module named 'vllm._C'`.

```bash
cd ~ && mkdir -p /tmp/smoke
~/vllm/benchmarks/rl_sessions/serve.sh ~/ckpt/ppo_pure_e2e_w1/best.pt /tmp/smoke > /tmp/smoke/server.log 2>&1 &
until curl -sf localhost:8000/health > /dev/null; do sleep 10; done
grep -m1 -E "FlashInfer|FLASHINFER" /tmp/smoke/server.log    # backend is FlashInfer
grep -m1 "Overriding num_gpu_blocks" /tmp/smoke/server.log   # vLLM's own count, see below
grep -m1 "RLScheduler: policy" /tmp/smoke/server.log          # "28318 usable KV blocks"
python ~/vllm/benchmarks/rl_sessions/replay_sessions.py \
    --workload ~/vllm_workloads/tracelab_c10_seed1000000.csv --output-dir /tmp/smoke \
    --think-scale 0.05 --warmup-s 30 --num-scored 40
kill %1
```

What to look for:

- **Backend.** The log names FlashInfer as the attention backend. If it names Flash Attention instead, `VLLM_ATTENTION_BACKEND` was not exported.
- **Block count.** `Overriding num_gpu_blocks=N with num_gpu_blocks_override=28319`: `N` is what vLLM would pick by itself at `--gpu-memory-utilization 0.9`. It should be close to 28,318, as it was on the profiling machine.
  - If `N` is clearly lower, something else is holding GPU memory. Check `nvidia-smi`.
  - The override pins the count either way. A run with `N` below 28,319 can run out of memory on large batches, though.
- **Blocks seen by the scheduler.** `RLScheduler: policy …best.pt, 28318 usable KV blocks`.
  - On any other count the server refuses to start, naming the override to pass.
- **Replay summary.** In `/tmp/smoke/summary.json`, check:
  - `num_errors` is 0;
  - `num_token_mismatches` is 0;
  - `prefix_hit_rate` is about 0.7–0.9.
- **Policy decisions.** `/tmp/smoke/decisions.jsonl` has lines, with `decision_ms` about 1–2.

## 9. Full runs

Each run lasts as long as the simulated episode: about 1.6–1.9 h on average, 4 h at worst. One seed of 5 policies × 4 workloads is about 35 h. The lease is under 3 days (it ends 2026-12-12 22:20 UTC), so run c10 first.

```bash
tmux new -s eval
cd ~
POLICIES="fcfs $HOME/ckpt/ppo_pure_e2e_w1/best.pt sjf_prefill_tokens sjf_prefill_tokens_age200 sjf_prefill_tokens_rel30" \
WORKLOADS="tracelab_c10_seed1000000 freeinference_c10_seed1000000 tracelab_c8_seed1000000 freeinference_c8_seed1000000" \
  ~/vllm/benchmarks/rl_sessions/run_eval.sh ~/vllm_workloads ~/runs 2>&1 | tee ~/run_eval.log
# Detach: Ctrl-b d    Reattach: tmux attach -t eval
```

`run_eval.sh` starts a fresh server for each run and skips runs that already have a `summary.json`. If it dies, rerun the same command.
To see the progress so far, against FCFS and against the simulator:

```bash
cd ~ && python ~/vllm/benchmarks/rl_sessions/compare.py ~/runs --frontier-requests ~/requests.csv.gz
```

Copy the results back from the **laptop** regularly, and in any case before 2026-12-12 17:20 EST (22:20 UTC):

```bash
mkdir -p rl_runs/chameleon/vllm_eval
rsync -avz cc@"$IP":~/runs/ rl_runs/chameleon/vllm_eval/
```

---

## Partner access

Same as Part B of `chameleon_setup.md`. The partner sends their public key, and you append it to `~/.ssh/authorized_keys` on the node.
Then they can `ssh cc@<FLOATING_IP>` and `tmux attach -t eval`.

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `openstack` hangs with no output | It is waiting for the browser login (`v3chameleonoidc`). Finish the login, and check that `OS_CLOUD=uc`. |
| `Lease not found` / reservation errors | Wrong site. This lease is on CHI@UC, so use `OS_CLOUD=uc`, not `tacc`. |
| `defaults.json: No such file or directory` | Run `pip install "openstacksdk==4.22.0"`. |
| `Keypair mykey could not be found` | Keypairs are per site. Run step 0's `keypair create` with `OS_CLOUD=uc`. |
| `nvidia-smi`: "couldn't communicate with the NVIDIA driver" | Run `lspci -nn \| grep 10de`. If nothing prints, the GPU is not attached to the host: `compute_gigaio` GPUs sit behind a GigaIO PCIe fabric, and `/sys/bus/pci/slots/*/adapter` shows 0 for every slot. The driver is not the problem, and a PCI rescan does not help. Ask Chameleon support to attach the GPU. If the GPU is listed, see step 5. |
| `No module named 'vllm._C'` at server start | Started from inside `~/vllm`. `cd ~` and run the script by its full path (step 8). |
| `No module named 'vllm._version'` in tests | Running from inside `~/vllm` imports the source tree. Run from another directory (step 8). |
| `RuntimeError: Failed to infer device type` | No GPU visible to vLLM's CUDA build. Check `lspci -nn \| grep 10de`. |
| `torch.cuda.is_available()` is False | Driver older than 570. See step 5. |
| `fatal error: curand.h: No such file or directory` at server start | `sudo apt-get install -y libcurand-dev-12-8 libcublas-dev-12-8`, then `rm -rf ~/.cache/flashinfer` (step 6). |
| FlashInfer errors such as `nvcc not found` or `unsupported gpu architecture` during startup | No CUDA 12.8 `nvcc`, or `CUDA_HOME` points at another toolkit. See step 6. |
| Server refuses to start: `N usable KV blocks, expected 28318` | Pass the override it names, or unset a conflicting `--num-gpu-blocks-override`. |
| `torch.OutOfMemoryError` at startup | Another process holds GPU memory (`nvidia-smi`). Kill it. |
| `401` / `403` / `GatedRepoError` downloading Llama | License not approved yet, or the token is wrong. Check `hf auth whoami`. |
| `ssh` times out | `$IP` is probably an unattached floating IP. Use the address `openstack server show frontier-vllm -c addresses` lists (step 3). |
| `REMOTE HOST IDENTIFICATION HAS CHANGED` | `ssh-keygen -R <FLOATING_IP>` |
| Server stuck in `ERROR` | `openstack server delete frontier-vllm`, then repeat step 2. |
