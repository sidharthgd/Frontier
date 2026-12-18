"""Data loading and paired seed-bootstrap statistics for the report's figures and tables.

Every interval here is a paired seed bootstrap: seeds are resampled with replacement, the drawn
seeds' calls (or sessions) are pooled, and each policy's statistic and FCFS's are recomputed on the
same draw. The seed is the resampling unit because calls within an episode share sessions, arrival
order and cache state, so they are not independent.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "out"
PPO = "ckpt:rl_runs/chameleon/ppo_pure_e2e_w1/best.pt"
CPSJF = "cpsjf"
POLICIES = [  # (id, display name), display order
    ("fcfs", "FCFS"),
    ("sjf_prefill_tokens", "SJF"),
    ("sjf_prefill_tokens_age200", "SJF + aging"),
    ("sjf_prefill_tokens_rel30", "Relative aging"),
    ("lpm", "LPM"),
    ("lpm_age200", "LPM + aging"),
    (PPO, "Ours (PPO)"),
]
NAMES = dict(POLICIES) | {CPSJF: "Cache-protecting SJF"}
MAIN = [p for p, _ in POLICIES]
WL = {"tracelab_c10": "TraceLab c10", "freeinference_c10": "FreeInference c10",
      "tracelab_c8": "TraceLab c8", "freeinference_c8": "FreeInference c8"}
VLLM_NAMES = {"FCFS": "fcfs", "plain SJF": "sjf_prefill_tokens", "age200": "sjf_prefill_tokens_age200",
              "rel30": "sjf_prefill_tokens_rel30", "PPO (pure e2e+1h @20)": PPO}
N_BOOT = 2000
LEVEL = 0.95


def load_calls(c8=True):
    """One row per scored call of the 18-seed evals, every hit rate counted at first admission."""
    parts = [
        pd.read_csv(ROOT / "final_eval_c10_firsthit/requests.csv"),
        pd.read_csv(ROOT / "final_eval_c10_firsthit/requests_more.csv"),
        pd.read_csv(ROOT / "lpm18/requests.csv"),
    ] + ([pd.read_csv(ROOT / "final_eval_c8_firsthit/requests.csv")] if c8 else [])
    d = pd.concat(parts, ignore_index=True)
    if not c8:
        d = d[d.workload.str.endswith("_c10")]
    d = d[d.policy.isin(set(MAIN) | {CPSJF})].copy()
    d["completed"] = d.arrived + d.e2e
    n = d.groupby(["workload", "policy"]).seed.nunique()
    assert (n == 18).all(), n[n != 18]
    return d


def load_vllm():
    d = pd.read_csv(ROOT / "vllm_eval_c10/calls.csv.gz")
    d["policy"] = d.policy.map(VLLM_NAMES)
    assert d.policy.notna().all()
    return d


def _ci(rel):
    a = (1 - LEVEL) / 2
    return np.nanquantile(rel, a, axis=0), np.nanquantile(rel, 1 - a, axis=0)


def _rows(wl, pols, point, boot, stats, ref="fcfs", extra=None):
    """point[p] -> array of stats; boot[p] -> (n_boot, n_stats)."""
    out = []
    for p in pols:
        rel = boot[p] / boot[ref] - 1
        lo, hi = _ci(rel)
        for j, s in enumerate(stats):
            r = dict(workload=wl, policy=p, stat=s, value=point[p][j], fcfs=point[ref][j],
                     change=point[p][j] / point[ref][j] - 1, lo=lo[j], hi=hi[j])
            if extra:
                r.update(extra)
            out.append(r)
    return out


QS = {"p50": 0.5, "p90": 0.9, "p95": 0.95, "p99": 0.99, "p100": 1.0}


def latency_stats(d, metric, stats=("mean", "p50", "p95", "p99", "p100"), seed=0, ref="fcfs"):
    """Pooled per-call statistics of `metric` per workload and policy, with the change vs FCFS."""
    rng = np.random.default_rng(seed)
    out = []
    qs = [QS[s] for s in stats if s != "mean"]

    def f(x):
        q = np.quantile(x, qs)
        return np.array([x.mean() if s == "mean" else q[[k for k in stats if k != "mean"].index(s)] for s in stats])

    for wl, g in d.groupby("workload"):
        seeds = np.sort(g.seed.unique())
        draws = rng.integers(0, len(seeds), size=(N_BOOT, len(seeds)))
        per = {p: dict(tuple(gp.groupby("seed")[metric])) for p, gp in g.groupby("policy")}
        per = {p: [v[s].to_numpy() for s in seeds] for p, v in per.items()}
        point = {p: f(np.concatenate(a)) for p, a in per.items()}
        boot = {p: np.array([f(np.concatenate([a[i] for i in idx])) for idx in draws]) for p, a in per.items()}
        out += _rows(wl, list(per), point, boot, list(stats), ref=ref)
    return pd.DataFrame(out)


def _system(g):
    """Throughput and cache statistics of a set of calls (one or more episodes)."""
    ep = g.groupby("seed")
    window = (ep.completed.max() - ep.arrived.min()).sum()
    n_seeds = g.seed.nunique()
    return np.array([
        len(g) / window * 60,                        # calls/min
        g.decode.sum() / window,                     # output tok/s
        g.prompt.sum() / window,                     # prompt tok/s
        g.cached.sum() / g.prompt.sum() * 100,       # hit rate %
        (g.prompt - g.cached).sum() / n_seeds / 1e6,  # uncached prompt tokens per episode, M
        (g.restarts > 0).mean() * 100,               # % calls preempted at least once
        g.restarts.mean(),                           # preemptions per call
    ])


SYSTEM_STATS = ["calls_per_min", "output_tok_s", "prompt_tok_s", "hit_rate", "uncached_m", "preempted", "restarts"]


def system_stats(d, seed=1, by=("workload",)):
    rng = np.random.default_rng(seed)
    out = []
    for key, g in d.groupby(list(by)):
        wl = key if isinstance(key, str) else key[-1]
        extra = {} if len(by) == 1 else {b: k for b, k in zip(by[:-1], key[:-1])}
        seeds = np.sort(g.seed.unique())
        per = {p: {s: h for s, h in gp.groupby("seed")} for p, gp in g.groupby("policy")}
        point = {p: _system(gp) for p, gp in g.groupby("policy")}
        draws = rng.integers(0, len(seeds), size=(N_BOOT, len(seeds))) if len(seeds) > 3 else None
        if draws is None:  # too few seeds for an interval
            boot = {p: np.full((1, len(SYSTEM_STATS)), np.nan) for p in per}
            boot["fcfs"] = np.ones((1, len(SYSTEM_STATS)))
        else:
            boot = {}
            for p, h in per.items():
                rows = []
                for idx in draws:
                    parts = [h[seeds[i]].assign(seed=k) for k, i in enumerate(idx)]  # relabel duplicates
                    rows.append(_system(pd.concat(parts)))
                boot[p] = np.array(rows)
        out += _rows(wl, list(per), point, boot, SYSTEM_STATS, extra=extra)
    return pd.DataFrame(out)


def agent_times(d, agent="session"):
    """Per-agent span (first scored arrival to last scored completion) and summed e2e.
    In the simulator's per-call files the agent slot is the `session` column."""
    a = d.groupby(["workload", "seed", "policy", agent]).agg(
        start=("arrived", "min"), end=("completed", "max"), latency=("e2e", "sum"))
    a["duration"] = a.end - a.start
    return a.reset_index()


def session_stats(s, metric, stats=("mean", "p50", "p90", "p99", "p100"), seed=2):
    """Whole-session statistics on the sessions complete under every policy, per seed."""
    rng = np.random.default_rng(seed)
    qs = [QS[k] for k in stats if k != "mean"]
    qk = [k for k in stats if k != "mean"]

    def f(x):
        q = np.quantile(x, qs)
        return np.array([x.mean() if k == "mean" else q[qk.index(k)] for k in stats])

    out = []
    for wl, g in s.groupby("workload"):
        pols = g.policy.unique()
        common = g.groupby(["seed", "trace_session"]).policy.nunique()
        common = common[common == len(pols)].index
        g = g.set_index(["seed", "trace_session"]).loc[common].reset_index()
        seeds = np.sort(g.seed.unique())
        per = {p: [gp[gp.seed == sd][metric].to_numpy() for sd in seeds] for p, gp in g.groupby("policy")}
        point = {p: f(np.concatenate(a)) for p, a in per.items()}
        draws = rng.integers(0, len(seeds), size=(N_BOOT, len(seeds)))
        boot = {p: np.array([f(np.concatenate([a[i] for i in idx])) for idx in draws]) for p, a in per.items()}
        out += _rows(wl.replace("_sessions", ""), list(per), point, boot, list(stats),
                     extra=dict(n_sessions=len(common), metric=metric))
    return pd.DataFrame(out)
