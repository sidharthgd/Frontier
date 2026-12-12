"""
Where the TTFT tail comes from: per-request queueing (arrival -> first
admission) and service (first admission -> first token: chunked prefill,
preemption, recompute), restarts and prompt/cache sizes, for baselines and
checkpoints on the frontier_concurrency eval workloads:

    python scripts/rl/ttft_tail_anatomy.py --config configs/rl/frontier_concurrency_long.yaml \
        --output rl_runs/x/requests.csv --seeds 1000000 ... --workers 8 \
        --policies fcfs sjf_prefill_tokens_age200 ckpt:rl_runs/.../best.pt

Writes one row per scored request (workload, seed, policy, ttft, queue,
service, restarts, prompt, cached, decode, session position, trace row id
and trace session).

Besides baseline names and ckpt:<path>, --policies takes cpsjf[_age<rate>]
(cache-protecting SJF, optionally with absolute aging), wmsjf<fraction> (watermark SJF) and lpm[_age<rate>]
(SGLang-style longest prefix match, optionally with absolute aging).
"""

import argparse
import copy
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())

from frontier.rl.preload import pool_context  # noqa: E402
from frontier.rl.reward import RewardConfig  # noqa: E402
from frontier.rl.train import load_config  # noqa: E402

_STATE = {}


def _init(config_path, output_dir):
    import torch

    torch.set_num_threads(1)
    config = load_config(config_path, [])
    _STATE.update(
        workloads={w.name: w for w in config.eval_workload_configs()},
        observation=config.observation_config(),
        levels=config.num_priority_levels,
        output_dir=output_dir,
        envs={},
        models={},
    )


def _watermark_sjf(watermark):
    """Plain (uncached-prefill) SJF that holds admission when admitting its
    first request would leave less than `watermark` of the KV pool free: it
    then puts the waiting request needing the most blocks first, which does
    not fit, so admission stops (scripts/rl/decision_anatomy.py found the
    pure-PPO policy doing this). A test of that mechanism, not a tuned policy."""
    from math import ceil

    from frontier.rl.agents import OracleAgent, OracleSJFAgent

    class WatermarkSJF(OracleAgent):
        unbounded_priorities = True

        def __init__(self):
            self._sjf = OracleSJFAgent("prefill_tokens", aging=aging)

        def act_oracle(self, obs, waiting, scheduler):
            ranks = np.asarray(self._sjf.act_oracle(obs, waiting, scheduler)[0]) + 1
            pool = scheduler._scheduler._kv_cache_manager.block_pool
            bs = scheduler.block_size
            need = np.array([ceil(r.num_prefill_tokens / bs) - r.num_cached_prefill_tokens // bs
                             for r in waiting])
            first = int(np.argmin(ranks))
            if len(waiting) > 1 and pool.get_num_free_blocks() - need[first] < watermark * scheduler.num_blocks:
                ranks[int(np.argmax(need))] = 0
            return ranks, {}

    return WatermarkSJF()


def _cache_protecting_sjf(aging=0.0):
    """Plain SJF (aged SJF with aging > 0: aging * seconds waited is
    subtracted from each uncached prompt size, as in sjf_..._age<rate>), except the waiting request with the most idle cached prefix
    blocks (cached KV no running request holds, which the next allocations
    evict) goes first. If it does not fit, admission stops, so no other request
    is admitted at the cost of its prefix; scripts/rl/decision_anatomy.py found
    the pure-PPO policy's queue head is this request whenever it holds."""
    from frontier.rl.agents import OracleAgent, OracleSJFAgent
    from frontier.rl.prefix_cache import prefix_cache_view

    class CacheProtectingSJF(OracleAgent):
        unbounded_priorities = True

        def __init__(self):
            self._sjf = OracleSJFAgent("prefill_tokens", aging=aging)

        def act_oracle(self, obs, waiting, scheduler):
            ranks = np.asarray(self._sjf.act_oracle(obs, waiting, scheduler)[0]) + 1
            idle = np.array([prefix_cache_view(scheduler._scheduler, r._request)[1] for r in waiting])
            if idle.max() > 0:
                ranks[int(np.argmax(idle))] = 0
            return ranks, {}

    return CacheProtectingSJF()


def _longest_prefix_match(aging):
    """SGLang's "lpm" schedule policy: waiting requests sorted by the length
    of their prompt's prefix-cache hit, longest first, ties by arrival. The
    hit counts every cached block of the prefix, held by a running request or
    idle. aging > 0 adds aging * (seconds waited) tokens to each request's
    hit, so a cache-cold request eventually moves ahead (SGLang's LPM has no
    aging; this mirrors age200's absolute aging, in tokens/s, the other way
    round)."""
    from frontier.rl.agents import OracleAgent
    from frontier.rl.prefix_cache import prefix_cache_view

    class LongestPrefixMatch(OracleAgent):
        unbounded_priorities = True

        def act_oracle(self, obs, waiting, scheduler):
            hit = np.array([prefix_cache_view(scheduler._scheduler, r._request)[0] for r in waiting], dtype=float)
            key = -(hit + aging * (obs.time - obs.arrival_times))
            order = np.lexsort((obs.request_ids, obs.arrival_times, key))
            ranks = np.empty(len(order), dtype=np.int64)
            ranks[order] = np.arange(len(order))
            return ranks, {}

    return LongestPrefixMatch()


def _trace_sessions(env, seed):
    """Trace session of each trace row (request id) of a closed-loop
    workload, regenerated from the workload's generator config: the replay
    trace keeps only the agent (session_id)."""
    from frontier.rl.frontier_env import _set_workload_seed
    from frontier.rl.workload import generate_requests

    config = copy.deepcopy(env._config.request_generator_config)
    _set_workload_seed(config, seed)
    requests = generate_requests(config)
    # FrontierEnv.workload_trace sorts by arrival (stable): row k is order[k]
    order = np.argsort([r.arrived_at for r in requests], kind="stable")
    return np.array([getattr(requests[i], "trace_session", -1) for i in order])


def _agent(name, seed):
    from frontier.rl.agents import baseline_agent
    from frontier.rl.torch_agent import TorchAgent
    from frontier.rl.train import load_checkpoint

    if name == "cpsjf" or name.startswith("cpsjf_age"):
        return _cache_protecting_sjf(float(name[len("cpsjf_age"):]) if name != "cpsjf" else 0.0)
    if name == "lpm" or name.startswith("lpm_age"):
        return _longest_prefix_match(float(name[len("lpm_age"):]) if name != "lpm" else 0.0)
    if name.startswith("wmsjf"):
        return _watermark_sjf(float(name[len("wmsjf"):]))
    if not name.startswith("ckpt:"):
        return baseline_agent(name, seed=seed)
    path = name[len("ckpt:"):]
    if path not in _STATE["models"]:
        _STATE["models"][path] = load_checkpoint(path)["model_object"]
    return TorchAgent(_STATE["models"][path], seed, "argmax")


def _run(task):
    workload, seed, policies = task
    s = _STATE
    if workload not in s["envs"]:
        s["envs"][workload] = s["workloads"][workload].make_env(
            RewardConfig(), s["observation"], s["levels"],
            os.path.join(s["output_dir"], "sim"),
        )
    env = s["envs"][workload]
    rows = []
    trace_session = _trace_sessions(env, seed)
    for policy in policies:
        episode = env.run_episode(_agent(policy, seed), seed, reward_config=RewardConfig())
        admitted_at = {}
        for t in episode.transitions:
            ids = t.obs.request_ids
            for i in np.flatnonzero(t.admitted):
                admitted_at.setdefault(int(ids[i]), t.time)
        position = {}
        for r in sorted(episode.requests, key=lambda r: r.arrived_at):
            if r.session_id is not None:
                position[r.id] = position.get(("s", r.session_id), 0)
                position[("s", r.session_id)] = position[r.id] + 1
        for r in episode.requests:
            if not r.completed:
                continue
            first = admitted_at.get(r.id, np.nan)
            rows.append(
                {
                    "workload": workload,
                    "seed": seed,
                    "policy": policy,
                    "ttft": r.prefill_completed_at - r.arrived_at,
                    "queue": first - r.arrived_at,
                    "service": r.prefill_completed_at - first,
                    "e2e": r.completed_at - r.arrived_at,
                    "restarts": r.num_restarts,
                    "prompt": r.num_prefill_tokens,
                    "cached": r.num_cached_prefill_tokens,
                    "decode": r.num_decode_tokens,
                    "session_position": position.get(r.id, -1),
                    "session": -1 if r.session_id is None else r.session_id,
                    "arrived": r.arrived_at,
                    "id": r.id,
                    "trace_session": trace_session[r.id],
                }
            )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--policies", nargs="+", required=True)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    out_dir = os.path.dirname(args.output)
    os.makedirs(out_dir, exist_ok=True)
    config = load_config(args.config, [])
    # one task per (workload, seed, policy) so many policies still spread
    # over every worker; rows are appended, and finished tasks are skipped on
    # a rerun
    done = set()
    if os.path.exists(args.output):
        old = pd.read_csv(args.output, usecols=["workload", "seed", "policy"])
        done = set(map(tuple, old.drop_duplicates().itertuples(index=False)))
    tasks = [
        (w.name, s, (p,))
        for p in args.policies for w in config.eval_workload_configs() for s in args.seeds
        if (w.name, s, p) not in done
    ]
    if not tasks:
        return
    ctx = pool_context(config.eval_workload_configs(), os.path.join(out_dir, "preload"))
    with ctx.Pool(min(args.workers, len(tasks)), _init, (args.config, out_dir)) as pool:
        for i, result in enumerate(pool.imap_unordered(_run, tasks)):
            header = not os.path.exists(args.output)
            pd.DataFrame(result).to_csv(args.output, mode="a", header=header, index=False)
            print(f"done {i + 1}/{len(tasks)}", flush=True)

if __name__ == "__main__":
    main()
