<div align="center">

<img src="figs/icon-frontier-transparent.png" alt="Frontier logo" width="300" />

# Frontier

<h4>A Discrete-Event Simulator for Modern LLM Serving</h4>

[![docs](https://img.shields.io/badge/docs-latest-brightgreen.svg?style=flat)](./docs)
[![version](https://img.shields.io/badge/release-pre--v0.4-green)](#latest-news-)
[![license](https://img.shields.io/badge/license-MIT-blue)](./LICENSE)
[![arxiv](https://img.shields.io/badge/arXiv-2605.21312-b31b1b.svg)](https://arxiv.org/abs/2605.21312)

<div align="left">

> **This fork** adds learned request scheduling for agentic, prefix-cache-heavy workloads: an RL stack trained in Frontier and replayed on real vLLM. See [RL Scheduling for Agent Workloads](#rl-scheduling-for-agent-workloads-this-fork).

## Latest News 🎯
📍[2026/10] We released calibration skills for agents ([PR#48](https://github.com/NetX-lab/Frontier/pull/48)), an H200 profiling dataset ([PR#46](https://github.com/NetX-lab/Frontier/pull/46)), and end-to-end accuracy tests against vLLM ([PR#44](https://github.com/NetX-lab/Frontier/pull/44)). We also fixed simulation bugs in request preemption ([PR#38](https://github.com/NetX-lab/Frontier/pull/38)), the DP dummy run under PP+DP ([PR#44](https://github.com/NetX-lab/Frontier/pull/44)), and vLLM's DP load balancing ([PR#35](https://github.com/NetX-lab/Frontier/pull/35)).<br />
📍[2026/09] We've added basic support for AMD accelerators, GDN, and SGLang, see [PR#33](https://github.com/NetX-lab/Frontier/pull/33) and [PR#31](https://github.com/NetX-lab/Frontier/pull/31). Frontier now does a better job expressing complex model structures.<br />
📍[2026/08] Prefill-Decode Disaggregation (PDD) and Attention-FFN Disaggregation (AFD) support is available in the new release.<br />
📍[2026/07] We refactored the operator registration module to improve support and integration for diverse models and attn algorithms. More examples will be provided, including how to use Frontier for end-to-end simulation of a new/customized model.<br />
📍[2026/06] Initial version released, with support for co-located serving and modern optimizations.<br />

## Frontier Overview

Frontier is a discrete-event simulator for modern LLM serving. It is built for serving systems that combine complex parallelism, runtime optimizations, sparse model architectures (MoE), and stateful workloads (reasoning agents, RL rollouts). It currently simulates vLLM-logic serving behavior, and we plan to include other serving engines soon.

Frontier helps researchers and engineers better understand serving system designs and tradeoffs without the time and financial costs of repeatedly deploying on GPU clusters.

<div align="left">
  <img src="figs/arch.png" alt="Frontier system architecture" width="760" />
</div>

### Key Features

- **Co-located & Disaggregated Serving**: This branch supports monolithic co-location, PDD serving, and AFD serving with separate prefill, decode-attention, and decode-FFN roles.
- **Modern Runtime Optimizations**: Frontier captures production techniques such as CUDA Graph, speculative decoding / MTP, prefix caching, quantization, chunked prefill, and hierarchical caching as part of the scheduler-batch-engine loop. These optimizations change batch shape, memory state, and per-request progress, so Frontier models them as runtime behavior rather than simple speedup factors.
- **Fidelity**: Frontier combines calibrated operator, communication, transfer, and KV-cache memory models to make simulation results useful for deployment decisions. This helps users compare configurations under SLA constraints, explore large GPU-scale design spaces ex-situ, and avoid conclusions that would be distorted by coarse average-case models.

## Minimum Hardware Requirements

- **Simulation:** Frontier supports E2E execution entirely on CPU-only machines, leveraging pre-compiled profiling databases.
- **Profiling:** At least **1 GPU** is required exclusively for running the Frontier profiling module to collect operator-level performance metrics on new hardware or software stacks.

## Use Cases

Frontier is designed for what-if studies that would be expensive or slow to run directly on large GPU clusters. The current paper draft demonstrates four use cases.

<table align="center">
  <tr>
    <td width="50%" align="center" valign="top">
      <strong>SLA-Aware Pareto Frontier Search</strong><br />
      Find the best serving architecture and parallelism configuration under TTFT and generation-speed constraints.<br /><br />
      <img src="figs/use_case_pareto_frontier.png" alt="SLA-aware Pareto frontier search" height="220" style="object-fit: contain; max-width: 100%;" />
    </td>
    <td width="50%" align="center" valign="top">
      <strong>Heterogeneous GPU Allocation</strong><br />
      Study when disaggregated role placement can turn cheaper GPU types into real cost efficiency while still meeting SLA targets.<br /><br />
      <img src="figs/use_case_heterogeneous_gpu_allocation.png" alt="Heterogeneous GPU allocation for disaggregated serving" height="220" style="object-fit: contain; max-width: 100%;" />
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <strong>Stateful Reasoning Scheduler Validation</strong><br />
      Validate scheduling policies for multi-round reasoning workloads with hidden planning, tool calls, and prefix-cache continuity.<br /><br />
      <img src="figs/use_case_stateful_reasoning_scheduler.png" alt="Stateful reasoning scheduler validation" height="220" style="object-fit: contain; max-width: 100%;" />
    </td>
    <td width="50%" align="center" valign="top">
      <strong>Dynamic Reconfiguration for RL Rollouts</strong><br />
      Test whether switching parallelism layouts during rollout execution can reduce long-tail makespan before implementing it in a production stack.<br /><br />
      <img src="figs/use_case_rl_rollout_reconfiguration.png" alt="Dynamic parallelism reconfiguration for RL rollouts" height="220" style="object-fit: contain; max-width: 100%;" />
    </td>
  </tr>
</table>

## Quick Start and Examples

Install the release package and test extras from the repository root.


Current release-facing co-location, PDD, and AFD (i.e., pd-af) examples are split by simulation mode and default to the formula-based `analytical` backend for one-click smoke runs:

- `examples/architecture/co-location/online/moe_model_basic_online.sh`
- `examples/architecture/co-location/online/thinking_mode_basic_online.sh`
- `examples/architecture/pdd/offline/dense_model_basic.sh`
- `examples/architecture/pdd/online/dense_model_basic_online.sh`
- `examples/architecture/pd-af-disagg/offline/moe_model_ep.sh`
- `examples/architecture/pd-af-disagg/online/moe_cuda_graph_online.sh`

Dummy analytical smoke runs validate runtime plumbing.

> Currently, only the `h800` and `rtx_pro_6000` datasets contain full-feature format profiles; we highly recommend re-collecting profiling data locally for your specific hardware.

Example fixtures live under:

```text
examples/
├── architecture/
│   ├── pdd/
│   │   ├── run_all.sh
│   │   ├── offline/
│   │   └── online/
│   ├── co-location/
│       ├── run_all.sh
│       ├── offline/
│       └── online/
│   └── pd-af-disagg/
│       ├── run_all.sh
│       ├── offline/
│       └── online/
├── fixtures/
└── profiling/
```

## RL Scheduling for Agent Workloads (this fork)

This fork adds a reinforcement-learning stack that learns **request-scheduling policies** for vLLM's V1 scheduler, trains them entirely in Frontier, and then runs them inside real vLLM. The workloads are closed-loop coding-agent sessions with heavy prefix-cache reuse, built from the FreeInference and TraceLab traces. At every scheduling step, the policy gives each waiting request one of 16 priority levels, and vLLM's priority mode does the rest: admission order and preemption victims.

- **Simulated hardware:** A100 80GB + Llama-3.1-8B, validated against vLLM 0.10.2 (preset `a100_llama31_8b`; see `data/profiling/compute/a100/llama3.1-8b/README.md`). It uses FlashInfer, 2,048-token steps, 256 sequences, 128k context, 28,318 KV blocks, piecewise CUDA graphs, chunked prefill and prefix caching.
- **Results:** `rl_runs/chameleon/RESULTS.md`, with a chronological log of every run in `rl_runs/chameleon/PLAN.md`. The best checkpoint is `rl_runs/chameleon/ppo_pure_e2e_w1/best.pt`, which is committed.
- **Real-vLLM replay:** the companion vLLM fork (`CyrusD123/vllm`, branch `rl-scheduler`) runs these checkpoints and workloads on a GPU. See [Running on real vLLM](#running-on-real-vllm).

### Environment

Use **Python 3.12**: the dataclass CLI breaks on 3.14. The RL stack also needs `torch` and `pyyaml`.

```bash
python3.12 -m venv .venv            # or: uv venv --python 3.12 .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install torch          # CPU wheels are enough; training runs on CPU
.venv/bin/pip install -r requirements-lock.txt
.venv/bin/pip install -e . --no-deps
export PYTHONPATH=$PWD WANDB_DISABLED=true
.venv/bin/pytest tests/rl -q         # the RL stack's tests
```

`requirements-lock.txt` pins the versions used for every run. The pin that matters most is scikit-learn: cached predictors only load with the version that trained them.

- **First run:** Frontier trains its sklearn execution-time predictors from `data/profiling/compute/a100/llama3.1-8b/` and writes them to `cache/`, which is gitignored. This takes a long time, and the parent process looks idle meanwhile.
- **Other machines:** copy `cache/` (about 6 GB) instead of retraining. `chameleon_setup.md` shows the rsync and the setup on a 128-core node.
- **Memory:** each worker spikes to about 3.8 GB while it loads predictors, then settles at about 0.5 GB. On a 16 GB laptop, use 4 workers or fewer. On large nodes, set `share_predictors: true` so workers fork from one process that holds the forests (`frontier/rl/preload.py`).

### Important files

| Path | What it is |
|---|---|
| `frontier/trace_prep/` | Builds session traces with prefix-cache block ids from FreeInference / TraceLab / ShareGPT (`freeinference.py`, `tracelab.py`, `sharegpt.py`, `common.py`), samples workloads from them (`sessions.py`, including `sample_concurrent_workload` for N-agent closed loops), and generates synthetic agent sessions (`synthetic.py`). Its own [README](frontier/trace_prep/README.md) has the full format. |
| `frontier/rl/scheduler.py` | The RL hook in Frontier's vLLM V1 scheduler (`PriorityPolicy`): it re-ranks the waiting queue before admission. |
| `frontier/rl/engine.py` | Simulator setup: `WorkloadSpec`, the `a100_llama31_8b` preset, the `frontier.main` flags, and predictors shared across episodes. |
| `frontier/rl/frontier_env.py`, `env.py` | `FrontierEnv`: runs one episode per (workload, seed), collects decisions, and runs the FCFS reference episodes. |
| `frontier/rl/workload.py` | Workload configs (`SessionTraceRequestGeneratorConfig`) and the trace names (`SESSION_TRACE_FILES`: `tracelab`, `freeinference`, `sharegpt_multiturn`). |
| `frontier/rl/features.py`, `observation.py`, `prefix_cache.py`, `history.py` | What the policy sees: per-request, running-batch and global features, including cached, idle-cached and eviction-distance prefix features. The vLLM fork vendors these files. |
| `frontier/rl/scoring.py` | The score window: each agent's first ⌈num_requests / N⌉ calls after warm-up, so a policy cannot shrink a starved agent's share of the score. |
| `frontier/rl/reward.py` | Reward components (`e2e`, `e2e_normalized`, `ttft_hinge`, `starvation`, …) and their thresholds. |
| `frontier/rl/model.py`, `torch_agent.py` | Transformer encoder over the queue, with an ordinal head over priority levels. |
| `frontier/rl/agents.py`, `teacher.py`, `baselines.py` | Baselines (`fcfs`, `random`, `sjf_<key>[_age<r>][_rel<s>][_cap<s>]`) and the imitation teacher. |
| `frontier/rl/imitation.py` | DAgger imitation of a baseline (entry point). |
| `frontier/rl/train.py`, `ppo.py`, `rollout.py` | PPO with group-relative advantages (entry point `frontier.rl.train`). |
| `frontier/rl/evaluate.py`, `plot_cdfs.py` | Checkpoint evaluation and TTFT / e2e / TBT CDF plots. |
| `frontier/rl/fast_forest.py` | A bit-identical, much faster single-row random-forest predict, installed automatically. Disable it with `VIDUR_FRONTIER_FAST_FOREST=0`. |
| `configs/rl/frontier_concurrency.yaml` | Laptop-sized config for the final setup. Its header records the load calibration and the reasoning behind the reward and teacher. |
| `configs/rl/frontier_concurrency_long.yaml` | The config behind the final results: same workloads, with 18 eval seeds and settings for a 128-core node. |
| `configs/rl/frontier_concurrency_cdf_workloads.yaml` | Eval workloads for CDF plots. |
| `scripts/rl/run_frontier_concurrency.sh` | Laptop pipeline: imitation, then PPO, then CDFs. |
| `scripts/rl/run_chameleon_long.sh` | Node launcher for parallel PPO runs (`ppo <name> imitation\|fcfs\|random <ttft_hinge w>`). |
| `scripts/rl/ttft_tail_anatomy.py` | The multi-seed evaluation behind `final_eval18/`. It writes one row per scored call and also accepts the `cpsjf`, `lpm` and `wmsjf` heuristics. |
| `scripts/rl/export_vllm_workloads.py` | Writes eval workloads as CSVs for the real-vLLM replay. |
| `rl_runs/chameleon/*.py` | Analysis scripts that produced the tables and appendices in `RESULTS.md`. |

Most of `rl_runs/` is gitignored. Only `rl_runs/chameleon/` (results, configs, final checkpoints) is committed.

### Dataset preparation

The processed traces are committed, so you only need these steps to rebuild them:

| File | Calls | Sessions |
|---|---|---|
| `data/processed_traces/tracelab_coding_128k.csv` | 665,166 | 8,040 |
| `data/processed_traces/freeinference_2026-08-30_128k.csv` | 190,382 | 2,043 |

Each row is one LLM call: `session_id`, `step`, the call's timing, `num_prefill_tokens` and `num_decode_tokens`, plus `block_hash_ids`. These are chained ids of the call's 16-token KV blocks, so two calls share a k-block prefix exactly when their first k ids agree. The ids cover the prompt and then the output (`ids_cover_output`), so a session's next call hits the blocks its previous call decoded. They are run-length encoded as `a-b|c`.

**1. Download the raw traces** (both CC BY 4.0) into `data/raw_traces/`, which is untracked. The TraceLab file is over GitHub's 100 MB limit.

- **FreeInference:** from the Hugging Face dataset [`harvardMadsys/freeinference_agentic_trace`](https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace), download `release/<week>/traces/<day>.jsonl.zst` for the week of 2026-08-30 into `data/raw_traces/freeinference_2026-08-30/`.
- **TraceLab:** from the [TraceLab](https://github.com/uw-syfi/TraceLab) GitHub releases, download `syfi_coding_trace.jsonl.gz` into `data/raw_traces/tracelab/`.

**2. Convert them to session traces:**

```bash
.venv/bin/python -m frontier.trace_prep freeinference \
    data/raw_traces/freeinference_2026-08-30/*.jsonl.zst \
    -o data/processed_traces/freeinference_2026-08-30_128k.csv
.venv/bin/python -m frontier.trace_prep tracelab \
    data/raw_traces/tracelab/syfi_coding_trace.jsonl.gz \
    -o data/processed_traces/tracelab_coding_128k.csv
.venv/bin/python -m frontier.trace_prep describe data/processed_traces/tracelab_coding_128k.csv
```

What the converters do:

- **FreeInference** uses the released content hashes (`block_ids`, 16-token o200k blocks) as they are. Subagent sessions become sessions of their own.
- **TraceLab** releases no hashes, so the converter **synthesizes** block ids from the provider's cache reads. A round that continues its predecessor shares that call's prompt and output. Otherwise it shares `prefix_tokens // 16` blocks, which is a lower bound. Every context starts with a per-provider system-prompt chain (Claude 722 blocks, Codex 397).
- **Compaction (both):** agentic prompts have a median of about 130–140k tokens, more than the 128k window. So when a call's prompt + output would pass `--compact-at` (default 120,000), the session's context restarts at `--compact-to` (default 16,384) tokens. The restarted context keeps the shared system prompt and adds a cold summary, as coding agents do. `--max-tokens` (default 131,072) caps this. `--compact-at 0` drops oversized calls instead.

**3. Workloads are sampled at episode time**, so there is nothing to precompute.

- **Closed-loop concurrency workloads** (`simulation.session_concurrency: N` in the YAML): N agent slots each run whole sessions back to back. An agent's next call arrives `think_time` after its previous call completes in the simulation, and think time is capped by `max_think_time` (600 s). Sessions are never reused within an episode, and the seed picks the sessions.
- **Synthetic training workloads** (`trace: synthetic:random`): agent sessions generated by `frontier/trace_prep/synthetic.py`. Each seed draws its own session parameters and a load multiplier (`load_range`). The presets `synthetic:tracelab` and `synthetic:freeinference` are fitted to the real traces. We train on synthetic sessions and evaluate on the real traces.
- **Inspecting one workload:** `python -m frontier.trace_prep sample <trace.csv> -n 500 --qps 2 --seed 0 -o workload.csv` writes an older open-window (qps) workload for inspection.

### The YAML config

`frontier.rl.imitation` and `frontier.rl.train` read one YAML file (`TrainConfig` in `frontier/rl/train.py`). Every key can be overridden on the command line with `--set key.sub=value`. These are the parts you must specify, taken from `configs/rl/frontier_concurrency_long.yaml`:

```yaml
workloads:                       # training workloads, sampled by weight each iteration
- name: synthetic_random
  trace: synthetic:random        # tracelab | freeinference | a CSV path | synthetic:<preset>
  arrivals: sessions             # session-trace replay with prefix-cache block ids
  num_requests: 200              # scored calls per episode (split evenly across agents)
  num_blocks: 28318              # KV blocks: must match the preset (and vLLM, for replay)
  simulation:
    max_tokens: 131072
    session_concurrency: 18      # N closed-loop agents
    session_warmup: 600          # seconds simulated but not scored
    max_think_time: 600          # cap on think time between a session's calls
    load_range: [0.8, 1.25]      # synthetic:random only: scales N per seed (14-22 agents)
  backend: frontier
  frontier: &frontier
    preset: a100_llama31_8b      # hardware/model/scheduler settings (frontier/rl/engine.py)
    prediction_rounding_bits: 5  # rounds predictor inputs so cached predictions hit more often
    enable_prefix_caching: true
eval_workloads:                  # real traces: tracelab_c8/c10, freeinference_c8/c10
- name: tracelab_c10
  trace: tracelab
  arrivals: sessions
  num_requests: 300
  num_blocks: 28318
  simulation: {max_tokens: 131072, session_concurrency: 10, session_warmup: 600, max_think_time: 600}
  backend: frontier
  frontier: *frontier
observation:
  prefix_cache: true             # add the prefix-cache features (required for these workloads)
reward:
  weights: {e2e_normalized: 1.0, ttft_hinge: 0.01}   # the best run used {e2e: 1.0, ttft_hinge: 1.0}
  threshold_mode: reference_window
  calibration_quantile: 0.95     # tau = the FCFS episode's p95 TTFT
  reference_window_requests: 100000
  normalize_by_baselines: [fcfs] # each episode's cost is relative to FCFS on the same seed
model:                           # transformer encoder + ordinal head
  encoder: transformer
  head: ordinal
  d_model: 64
  num_layers: 2
  init_middle_level_prob: 0.25   # untrained policy's level spread (0.25: near uniform)
imitation:                       # DAgger (frontier.rl.imitation)
  teacher: sjf_prefill_tokens_age200
  iterations: 4
ppo:                             # PPO (frontier.rl.train)
  imitation_coef: 0.1            # 0 for pure PPO
  learning_rate: 0.0001
  advantage: group               # group-relative: group_size rollouts per seed
num_priority_levels: 16
iterations: 250
seeds_per_iteration: 6
group_size: 4
num_workers: 24                  # parallel episode workers
eval_every: 10
eval_seeds: [1000000, ..., 1000017]
eval_decodings: [argmax]
select_decoding: argmax          # best.pt = best eval score under argmax decoding
output_dir: rl_runs/chameleon/imitation
```

Notes on the other keys:

- `init_checkpoint` starts PPO from an imitation student. `resume_checkpoint` continues a run.
- `split_groups`, `share_predictors`, `reference_cache_dir` and `prefetch_workers` speed up large nodes, and they are explained in the config header.
- **Load calibration:** `configs/rl/frontier_concurrency.yaml` records the agent-count sweep. At c8 FCFS is close to optimal, c10 has a clear gain from reordering, and c12 and above thrash. Synthetic sessions load the GPU less than real ones at the same agent count, which is why training uses about 1.8× the eval agents. Pick loads where SJF clearly beats FCFS: otherwise PPO has nothing to learn.

### Running training

Run everything from the repo root, with `PYTHONPATH=$PWD`.

```bash
# Laptop pipeline (configs/rl/frontier_concurrency.yaml, 3 eval seeds): imitation, PPO, CDFs
nohup zsh scripts/rl/run_frontier_concurrency.sh > rl_runs/frontier_concurrency.log 2>&1 &

# Or stage by stage:
.venv/bin/python -m frontier.rl.imitation --config configs/rl/frontier_concurrency.yaml
.venv/bin/python -m frontier.rl.train --config configs/rl/frontier_concurrency.yaml \
    --set init_checkpoint=rl_runs/frontier_concurrency/best.pt \
    --set output_dir=rl_runs/frontier_concurrency_ppo
```

The best result came from **pure PPO**: no imitation, starting from the untrained model, with reward `e2e` + 1 × `ttft_hinge`. This is the exact command, from `rl_runs/chameleon/ppo_pure_e2e_w1/command.txt`, which ran on a 128-core node:

```bash
.venv/bin/python -m frontier.rl.train --config configs/rl/frontier_concurrency_long.yaml \
    --set output_dir=rl_runs/chameleon/ppo_pure_e2e_w1 \
    --set ppo.imitation_coef=0 \
    --set reward.weights.e2e=1.0 --set reward.weights.e2e_normalized=0.0 \
    --set reward.weights.ttft_hinge=1.0 \
    --set group_size=8 --set num_workers=48 \
    --set ppo.learning_rate=0.00005 --set ppo.target_kl=0.02
# resume: append --set resume_checkpoint=rl_runs/chameleon/ppo_pure_e2e_w1/latest.pt
```

`scripts/rl/run_chameleon_long.sh ppo <name> random 1.0 --set ...` starts the same kind of run in its own tmux session. Use `imitation` instead of `random` to fine-tune the DAgger student, or `fcfs` to start near FCFS. Starting near FCFS did not work: PPO never left FCFS.

Each run writes these files to its `output_dir`:

- `config.yaml`: the merged config.
- `metrics.jsonl`: per-iteration training stats and eval scores, given as improvement over FCFS.
- `best.pt`: the best eval checkpoint.
- `latest.pt`.
- `checkpoints/`: the eval checkpoints, when `keep_eval_checkpoints` is set.

Wall times:

- **Episodes:** about 45–50 s each on a laptop and about 130–230 s on the node's slower cores.
- **Final run:** one PPO iteration (6 seeds × 8 rollouts on 48 workers) took about 5–10 minutes, plus an 18-seed eval every 10 iterations. The best checkpoint was iteration 20 of the 105 that ran.

### Evaluation

```bash
# Multi-seed eval: one row per scored call, for baselines and checkpoints (this produced final_eval18/)
.venv/bin/python scripts/rl/ttft_tail_anatomy.py --config configs/rl/frontier_concurrency_long.yaml \
    --output rl_runs/myeval/requests.csv --workers 8 --seeds 1000000 1000001 1000002 \
    --policies fcfs sjf_prefill_tokens sjf_prefill_tokens_age200 sjf_prefill_tokens_rel30 \
               cpsjf lpm_age200 ckpt:rl_runs/chameleon/ppo_pure_e2e_w1/best.pt

# CDF plots of TTFT / e2e / TBT / batch size, per eval workload
.venv/bin/python -m frontier.rl.plot_cdfs --config configs/rl/frontier_concurrency_long.yaml \
    --workloads configs/rl/frontier_concurrency_cdf_workloads.yaml \
    --checkpoint rl_runs/chameleon/ppo_pure_e2e_w1/best.pt --output-dir rl_runs/mycdfs \
    --workers 4 --seeds 1000000 1000001 1000002 \
    --policies fcfs sjf_prefill_tokens_age200 policy_argmax --policy-label "PPO"
```

The tables in `RESULTS.md` come from the `rl_runs/chameleon/final_eval_*.py` scripts run on such a `requests.csv`.

- **Seeds:** use at least about 18 eval seeds. With 6 seeds, the gains came out overstated by about 2×.
- **Paired comparisons:** compare policies on the same seeds.

### Running on real vLLM

The vLLM fork (`CyrusD123/vllm`, branch `rl-scheduler`, based on v0.10.2) loads these checkpoints into an `RLScheduler` and replays the same workloads against a real A100. It needs three things from this repo:

1. **The eval workloads**, exported as CSVs plus a `manifest.json` that holds the scoring settings. Each file is exactly the trace that `FrontierEnv` replays for that workload and seed:
   ```bash
   .venv/bin/python scripts/rl/export_vllm_workloads.py \
       --config rl_runs/chameleon/ppo_pure_e2e_w1/config.yaml \
       --output-dir data/vllm_workloads --seeds 1000000 1000001 1000002
   ```
2. **A checkpoint**, for example `rl_runs/chameleon/ppo_pure_e2e_w1/best.pt`.
3. **The policy's feature code.** `frontier/rl/{features,observation,model,history}.py` are vendored into the fork by its `tools/sync_frontier_rl.py`. If you change those files here, re-sync them there.

Optionally, copy `rl_runs/chameleon/final_eval18/requests.csv.gz` as well, to compare simulated and real results with the fork's `compare.py --frontier-requests`.

The runbook is in the fork's `benchmarks/rl_sessions/README.md`. Node setup on Chameleon is described in `chameleon_vllm_setup.md`, and the c10 results are in `RESULTS.md`, section "Real vLLM".

## Communication Backend

The release example suites default to the lightweight formula-based backend for one-click smoke runs:

```bash
--cc_backend_config_type analytical
```

The ASTRA-Sim-inspired topology model remains available for direct CLI experiments:

```bash
--cc_backend_config_type astra_sim_analytical
```

`collective_sim` (i.e., htsim) is optional and is used only when you explicitly select `--cc_backend_config_type collective_sim`.

To enable the optional target-runtime backend:

```bash
git submodule update --init --recursive frontier/cc_backend/backends/collective-sim
cd frontier/cc_backend/backends/collective-sim/sim
make -j"$(nproc)"
```

After building, verify that `frontier/cc_backend/backends/collective-sim/sim/datacenter/htsim_ndp` exists before selecting `--cc_backend_config_type collective_sim`.

If your host C++ runtime reports a GLIBC or GLIBCXX mismatch, rebuild the optional backend in the target runtime:

```bash
make -B -j"$(nproc)"
```

## Environment and Docker

For the standard simulator environment, install from `environment.yml` or use editable `pip` installation. Profiling wrappers use a dedicated environment because vllm and flashinfer can be sensitive to CUDA and Python versions:

```bash
conda env create -f environment_profiling.yml
conda activate frontier-profiling
```

Do not blindly install profiling dependencies into an existing environment unless you have confirmed version compatibility.

Production Docker users can start from the public image:

```bash
docker pull fengyicheng/frontier-env
docker run --rm --gpus all --shm-size 16g \
  --tmpfs /workspace/frontier/outputs \
  --tmpfs /workspace/frontier/cache \
  -v "$PWD":/workspace/frontier \
  -w /workspace/frontier \
  fengyicheng/frontier-env bash
```

## Plan

We will continuously release Frontier's core components to the community. We are actively developing new features and plan to support:

- **Serving Engines Integration**: Support for SGLang and TensorRT-LLM frameworks.
- **Advanced Caching**: Support for `tair-kvcache` as an advanced runtime backend for the Hierarchical Caching feature.
- **Advanced Model Support**: Expanded support for state-of-the-art models such as DeepSeek-V4, Kimi 2.5, and more.
- **Simulation Acceleration**: Introduce more simulation acceleration mechanisms.

## Acknowledgments

Frontier is mainly built on top of Vidur. The following great systems have been referenced or adapted as runtime backends. We sincerely thank all the developers for their contributions to the community!

- [**Vidur**](https://github.com/microsoft/vidur)
- [**ASTRA-Sim**](https://github.com/astra-sim/astra-sim)
- [**htsim**](https://github.com/Broadcom/csg-htsim)
- [**AIConfigurator**](https://github.com/ai-dynamo/aiconfigurator)

## Citation

If you use this repo in your research, please cite our arXiv paper:

```bibtex
@article{feng2026frontier,
  title={Frontier: Towards Comprehensive and Accurate LLM Inference Simulation},
  author={Feng, Yicheng and Tan, Xin and Deng, Yangtao and Jiang, Yimin and Zhu, Yibo and Xu, Hong},
  journal={arXiv preprint arXiv:2605.21312},
  year={2026}
}
```

## Contact

Email **Yicheng Feng** (<yichengfeng@link.cuhk.edu.hk>) or **Hong Xu** (<hongxu@cuhk.edu.hk>) if you have any questions.

Feedback, issues, and PRs are highly welcome. We welcome your contributions!

<div align="left">
  <img src="figs/lark.png" alt="Lark" width="100" />
</div>

## License

This project is licensed under the MIT license - see the [LICENSE](LICENSE) file for details.
