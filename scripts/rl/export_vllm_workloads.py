"""
Write a training config's eval workloads as CSVs for real-vLLM replay
(vllm fork, benchmarks/rl_sessions/replay_sessions.py):

    .venv/bin/python scripts/rl/export_vllm_workloads.py \\
        --config rl_runs/chameleon/ppo_pure_e2e_w1/config.yaml \\
        --output-dir data/vllm_workloads --seeds 1000000 1000001

Each file is <workload>_seed<seed>.csv, the trace FrontierEnv replays for that
workload and seed (FrontierEnv.workload_trace), so the request order (Frontier
request ids) and every call's tokens, block ids and think time match the
simulated eval. manifest.json records the scoring settings the replay needs.
"""

import argparse
import json
import os
import shutil

import pandas as pd
import yaml

from frontier.rl.observation import ObservationConfig
from frontier.rl.reward import RewardConfig
from frontier.rl.rollout import WorkloadConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seeds", type=int, nargs="*", default=None,
                        help="default: the config's eval_seeds")
    parser.add_argument("--workloads", nargs="*", default=None,
                        help="default: every eval workload")
    parser.add_argument("--max-model-len", type=int, default=131072)
    args = parser.parse_args()

    config = yaml.safe_load(open(args.config))
    seeds = args.seeds or config["eval_seeds"]
    os.makedirs(args.output_dir, exist_ok=True)
    manifest = {}
    for raw in config["eval_workloads"]:
        workload = WorkloadConfig(**raw)
        if args.workloads and workload.name not in args.workloads:
            continue
        simulation = workload.simulation
        env = workload.make_env(
            RewardConfig(), ObservationConfig(), config.get("num_priority_levels", 16),
            os.path.join(args.output_dir, ".frontier"),
        )
        for seed in seeds:
            source = env.workload_trace(seed)
            frame = pd.read_csv(source)
            too_long = frame.num_prefill_tokens + frame.num_decode_tokens > args.max_model_len
            assert not too_long.any(), f"{workload.name} seed {seed}: {too_long.sum()} calls too long"
            name = f"{workload.name}_seed{seed}.csv"
            shutil.copy(source, os.path.join(args.output_dir, name))
            manifest[name] = {
                "workload": workload.name,
                "seed": seed,
                "num_scored": workload.num_requests,
                "warmup_s": simulation.get("session_warmup", 0),
                "agents": int(frame.session_id.nunique()),
                "calls": len(frame),
            }
            print(name, manifest[name], flush=True)
    with open(os.path.join(args.output_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)


if __name__ == "__main__":
    main()
