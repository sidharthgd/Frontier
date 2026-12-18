"""Compute every statistic the report's figures and tables use, into out/stats/*.csv.

    .venv/bin/python rl_runs/chameleon/paper_figs/stats.py [sim|sessions|vllm ...]
"""
import sys
import numpy as np
import pandas as pd
import data
from data import OUT, ROOT

S = OUT / "stats"


def sim(c8=True):
    d = data.load_calls(c8)
    for m in ("e2e", "ttft"):
        data.latency_stats(d, m).to_csv(S / f"sim_{m}.csv", index=False)
    data.system_stats(d).to_csv(S / "sim_system.csv", index=False)
    # cache-protecting SJF against our policy, paired (c10 only: the section is about c10)
    h = d[d.policy.isin([data.CPSJF, data.PPO]) & d.workload.str.endswith("_c10")]
    data.latency_stats(h, "e2e", ref=data.PPO).to_csv(S / "cpsjf_vs_ppo.csv", index=False)
    # per-call samples for the CCDF figure
    d[["workload", "seed", "policy", "ttft", "e2e"]].to_csv(S / "sim_calls.csv.gz", index=False)


def sim_draft():
    """Before the c8 first-hit rerun finishes: c10 as in sim(), plus c8 latencies from the original c8 eval.
    Latencies are identical in the rerun (only the hit-rate count changes), so the c8 cache table waits."""
    sim(c8=False)
    old = pd.concat([pd.read_csv(ROOT / "final_eval18/requests.csv.gz"), pd.read_csv(ROOT / "cpsjf18/requests.csv"),
                     pd.read_csv(ROOT / "lpm18/requests.csv")], ignore_index=True)
    old = old[old.workload.str.endswith("_c8") & old.policy.isin(set(data.MAIN) | {data.CPSJF})]
    assert (old.groupby(["workload", "policy"]).seed.nunique() == 18).all()
    for m in ("e2e", "ttft"):
        c10 = pd.read_csv(S / f"sim_{m}.csv")
        pd.concat([c10, data.latency_stats(old, m)]).to_csv(S / f"sim_{m}.csv", index=False)
    calls = pd.read_csv(S / "sim_calls.csv.gz")
    pd.concat([calls, old[["workload", "seed", "policy", "ttft", "e2e"]]]).to_csv(S / "sim_calls.csv.gz", index=False)


def sessions():
    s = pd.read_csv(ROOT / "sessions18/sessions.csv")
    parts = [data.session_stats(s, m) for m in ("duration", "e2e_sum", "max_ttft")]
    pd.concat(parts).to_csv(S / "sessions.csv", index=False)
    # mean session latency by session length (thirds of the common sessions by calls)
    rows = []
    for wl, g in s.groupby("workload"):
        pols = g.policy.unique()
        c = g.groupby(["seed", "trace_session"]).policy.nunique()
        g = g.set_index(["seed", "trace_session"]).loc[c[c == len(pols)].index].reset_index()
        calls = g[g.policy == "fcfs"].set_index(["seed", "trace_session"]).calls
        cuts = np.quantile(calls, [1 / 3, 2 / 3])
        g["third"] = pd.cut(g.calls, [0, np.floor(cuts[0]), np.floor(cuts[1]), np.inf], labels=["short", "medium", "long"])
        for (p, t), h in g.groupby(["policy", "third"], observed=True):
            rows.append(dict(workload=wl.replace("_sessions", ""), policy=p, third=t, mean=h.e2e_sum.mean(),
                             lo_calls=h.calls.min(), hi_calls=h.calls.max(), n=len(h)))
    b = pd.DataFrame(rows)
    f = b[b.policy == "fcfs"].set_index(["workload", "third"])["mean"]
    b["change"] = b["mean"] / b.set_index(["workload", "third"]).index.map(f).to_numpy() - 1
    b.to_csv(S / "sessions_by_length.csv", index=False)


def vllm():
    data.N_BOOT = 10  # no intervals are reported for 3 seeds
    v = data.load_vllm()
    lat, sysr, agent = [], [], []
    for scope in ("pooled", "seed"):
        groups = v.groupby("source") if scope == "pooled" else v.groupby(["source", "seed"])
        for key, g in groups:
            src, sd = (key, "all") if scope == "pooled" else key
            tag = dict(source=src, seed=sd)
            for m in ("e2e", "ttft"):
                r = data.latency_stats(g, m)
                lat.append(r.assign(metric=m, **tag))
            sysr.append(data.system_stats(g).assign(**tag))
            a = data.agent_times(g, agent="agent")
            for m in ("duration", "latency"):
                x = a.groupby(["workload", "policy"])[m].agg(
                    mean="mean", p50="median", p90=lambda y: np.quantile(y, 0.9), p100="max").reset_index()
                x = x.melt(["workload", "policy"], var_name="stat", value_name="value")
                f = x[x.policy == "fcfs"].set_index(["workload", "stat"]).value
                x["fcfs"] = x.set_index(["workload", "stat"]).index.map(f).to_numpy()
                x["change"] = x.value / x.fcfs - 1
                agent.append(x.assign(metric=m, **tag))
    # three seeds are too few for a bootstrap interval: drop the columns rather than report them
    pd.concat(lat).drop(columns=["lo", "hi"]).to_csv(S / "vllm_latency.csv", index=False)
    pd.concat(sysr).drop(columns=["lo", "hi"]).to_csv(S / "vllm_system.csv", index=False)
    pd.concat(agent).to_csv(S / "vllm_agent.csv", index=False)
    # policy cost: section 6 of the generated vLLM appendix (the per-call p99 came from the raw logs)
    rows = []
    for line in (ROOT / "vllm_eval_c10/appendix_vllm.md").read_text().splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) == 9 and c[0] in ("TraceLab c10", "FreeInference c10") and "/" in c[3]:
            mean, p50, p99 = (float(x) for x in c[3].split("/"))
            rows.append(dict(workload=c[0].split()[0].lower() + "_c10", policy=c[1], ran=c[2], call_ms_mean=mean,
                             call_ms_p50=p50, call_ms_p99=p99, skipped_ms=float(c[4]), amortized_ms=float(c[5]),
                             hook_ms_per_s=float(c[6]), pct_wall=float(c[7].rstrip("%")), gap_ms=float(c[8])))
    assert len(rows) == 10, rows
    pd.DataFrame(rows).to_csv(S / "vllm_overhead.csv", index=False)


if __name__ == "__main__":
    S.mkdir(parents=True, exist_ok=True)
    for job in sys.argv[1:] or ["sim", "sessions", "vllm"]:
        if job == "sim_c10":  # draft before the c8 first-hit rerun finishes
            sim(c8=False)
        elif job == "sim_draft":
            sim_draft()
        else:
            globals()[job]()
        print("done", job)
