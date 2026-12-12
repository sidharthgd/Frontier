"""Throughput appendix for RESULTS.md: scored calls, output tokens and prompt
tokens per second for every policy on every eval workload, from
final_eval18/requests.csv, with the change vs FCFS and a paired seed-bootstrap
90% interval.

An episode's scored window runs from its first scored arrival (the end of the
600 s warm-up) to its last scored completion. System throughput is the scored
work over that window, pooled over the 18 seeds (total work / total window).
Per-agent throughput is each agent's quota of scored calls over its own span
(first scored arrival to last scored completion), averaged over all agents.

    .venv/bin/python rl_runs/chameleon/final_eval_throughput.py
writes final_eval18/appendix_throughput.md and final_eval18/throughput.csv.
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(ROOT, "final_eval18")
W = ["tracelab_c10", "freeinference_c10", "tracelab_c8", "freeinference_c8"]
SHORT = {"tracelab_c8": "TraceLab c8", "freeinference_c8": "FreeInference c8",
         "tracelab_c10": "TraceLab c10", "freeinference_c10": "FreeInference c10"}
BASE = {"fcfs": "FCFS", "sjf_prefill_tokens": "plain SJF",
        "sjf_prefill_tokens_age200": "age200", "sjf_prefill_tokens_rel30": "rel30",
        "cpsjf": "cache-protecting SJF", "lpm": "LPM (SGLang)", "lpm_age200": "LPM + age200",
        "cpsjf_age200": "cache-protecting SJF + age200"}
# heuristics run after the final eval, on the same 18 seeds (cpsjf18/, lpm18/, cpsjf_age18/)
EXTRA_RUNS = ["cpsjf18", "lpm18", "cpsjf_age18"]
RUN = {"imitation": "imitation", "ppo_w0.01": "imit+PPO h0.01", "ppo_w0.02": "imit+PPO h0.02",
       "ppo_w0.04": "imit+PPO h0.04", "ppo_w0.01_lr3e-5": "imit+PPO h0.01 lr3e-5",
       "ppo_w0.02_lr3e-5": "imit+PPO h0.02 lr3e-5", "ppo_imit_e2e_w2": "imit+PPO e2e+2h",
       "ppo_pure_e2e_w1": "pure e2e+1h", "ppo_pure_e2e_w1_seed1": "pure e2e+1h s1",
       "ppo_pure_e2e_w2": "pure e2e+2h", "ppo_pure_e2e_w6": "pure e2e+6h",
       "ppo_pure_e2e_sq0.01": "pure e2e+0.01sq", "ppo_pure_e2e_sq0.02": "pure e2e+0.02sq",
       "ppo_pure_e2e_sq0.05": "pure e2e+0.05sq"}
ORDER = {"baseline": 0, "best": 1, "latest": 2, "other": 3}
iters = {}
for line in open(os.path.join(D, "checkpoint_iterations.txt")):
    path, it, _ = line.split()
    iters[path] = int(it)


def label(policy):
    if policy in BASE:
        return BASE[policy], "baseline"
    path = policy[len("ckpt:"):]
    run, f = path.split("/")[-2:]
    if f == "cdfs_iter10.pt":
        return f"{RUN[run]} @10", "other"
    return f"{RUN[run]} @{iters.get(path, '?')}", f[:-3]


def main():
    src = os.path.join(D, "requests.csv")
    cols = ["workload", "seed", "policy", "e2e", "prompt", "decode", "session", "arrived"]
    d = pd.concat([pd.read_csv(p, usecols=cols)
                   for p in [src if os.path.exists(src) else src + ".gz"]
                   + [os.path.join(ROOT, r, "requests.csv") for r in EXTRA_RUNS]
                   if os.path.exists(p)], ignore_index=True)
    d["done"] = d.arrived + d.e2e

    # per episode: scored work and window
    ep = d.groupby(["workload", "policy", "seed"]).agg(
        calls=("e2e", "size"), decode=("decode", "sum"), prompt=("prompt", "sum"),
        start=("arrived", "min"), end=("done", "max"))
    ep["window"] = ep.end - ep.start
    # per agent: calls / span; per episode, the sum and count of agent rates
    ag = d.groupby(["workload", "policy", "seed", "session"]).agg(
        calls=("e2e", "size"), start=("arrived", "min"), end=("done", "max"))
    ag["rate"] = ag.calls / (ag.end - ag.start) * 60
    ep["agent_rate_sum"] = ag.rate.groupby(["workload", "policy", "seed"]).sum()
    ep["agents"] = ag.rate.groupby(["workload", "policy", "seed"]).size()

    seeds = np.sort(d.seed.unique())
    rng = np.random.default_rng(0)
    boot = rng.integers(0, len(seeds), size=(1000, len(seeds)))

    # metric -> (numerator column, denominator column, scale)
    METRICS = {"calls_per_min": ("calls", "window", 60.0),
               "output_tok_s": ("decode", "window", 1.0),
               "prompt_tok_s": ("prompt", "window", 1.0),
               "agent_calls_per_min": ("agent_rate_sum", "agents", 1.0)}


    def pooled(e, num, den, scale, idx=None):
        """Pooled ratio sum(num)/sum(den); with idx (bootstrap draws x seeds), one value per draw."""
        n, m = e[num].to_numpy(), e[den].to_numpy()
        if idx is None:
            return scale * n.sum() / m.sum()
        return scale * n[idx].sum(1) / m[idx].sum(1)


    rows = []
    for w in W:
        fe = ep.loc[(w, "fcfs")].loc[seeds]
        for policy in ep.loc[w].index.get_level_values(0).unique():
            e = ep.loc[(w, policy)].loc[seeds]
            name, kind = label(policy)
            row = dict(workload=w, policy=policy, label=name, ckpt=kind)
            for m, (num, den, scale) in METRICS.items():
                v, fv = pooled(e, num, den, scale), pooled(fe, num, den, scale)
                b = pooled(e, num, den, scale, boot) / pooled(fe, num, den, scale, boot) - 1
                row[m] = v
                row[f"d_{m}"] = v / fv - 1
                row[f"d_{m}_lo"], row[f"d_{m}_hi"] = np.quantile(b, [0.05, 0.95])
            row["mean_window_s"] = e.window.mean()
            rows.append(row)
    t = pd.DataFrame(rows)
    t["order"] = t.ckpt.map(ORDER)
    t["is_fcfs"] = t.policy != "fcfs"
    t = t.sort_values(["workload", "is_fcfs", "order", "label"], key=lambda c: c.map(W.index) if c.name == "workload" else c)
    t = t.drop(columns=["order", "is_fcfs"])
    t.to_csv(os.path.join(D, "throughput.csv"), index=False)


    def cell(r, m, fmt):
        v = fmt.format(r[m])
        if r["policy"] == "fcfs":
            return v
        return f"{v} ({100 * r['d_' + m]:+.1f}% [{100 * r['d_' + m + '_lo']:+.1f}, {100 * r['d_' + m + '_hi']:+.1f}])"


    out = ["# Appendix: throughput, every policy (18 seeds)", "",
           "Scored work per unit of wall-clock (simulated) time, pooled over the 18 eval seeds: total work over total window "
           "(sum over seeds of each quantity, then the ratio). An episode's window runs from its first scored arrival "
           "(the end of the 600 s warm-up) to its last scored completion. **Per-agent** is each agent's fixed quota "
           "of scored calls (30 at c10, 38 at c8) over its own span, averaged over the 180 (c10) or 144 (c8) agents. "
           "Percentages are the change vs FCFS on the same workload, from unrounded values; brackets are 90% paired "
           "seed-bootstrap intervals (1,000 resamples). Higher is better everywhere. `best` / `latest` / @N as in "
           "`appendix.md`. Generated by `final_eval_throughput.py` from `final_eval18/requests.csv.gz`; raw numbers, "
           "including the mean window, in `final_eval18/throughput.csv`. Cache-protecting SJF and the LPM baselines "
           "were run later on the same seeds (`cpsjf18/`, `lpm18/`, `cpsjf_age18/`).", "",
           "How to read these numbers:", "",
           "- **The workloads are closed-loop.** Each agent waits for its call to finish, then thinks, then sends the next "
           "call, and the total scored work is fixed per seed. So throughput is not an independent axis from latency: a "
           "policy raises throughput only by finishing the same calls sooner. Per-agent calls/min is the inverse of the "
           "per-agent completion time in `RESULTS.md`, averaged the other way.",
           "- **System throughput is set by the last agent to finish.** The window ends at the last scored completion, "
           "so one straggler (a starved call, or an agent with a long session) lengthens it for every token. Per-agent "
           "throughput does not have this problem and is the steadier of the two measures.",
           "- **Token totals differ slightly between policies on the same seed** (under 1% on average). Each agent's "
           "scored calls are the first 30 / 38 after the warm-up, and how far an agent got during the warm-up depends "
           "on the policy. That is why the token rates and the calls rate can move by different amounts.",
           ""]
    HEAD = ["fcfs", "sjf_prefill_tokens", "sjf_prefill_tokens_age200", "sjf_prefill_tokens_rel30",
            "lpm", "lpm_age200", "cpsjf", "cpsjf_age200",
            "ckpt:rl_runs/chameleon/ppo_pure_e2e_w1/best.pt", "ckpt:rl_runs/chameleon/ppo_pure_e2e_w1_seed1/best.pt"]
    out += ["## Headline: heuristics vs the headline PPO policy (pure e2e+1h, both training seeds)", "",
            "Calls/min (system) and per-agent calls/min. Each cell is the value, then for the non-FCFS rows the "
            "change vs FCFS with the 90% interval.", "",
            "| policy | " + " | ".join(f"{SHORT[w]} system | {SHORT[w]} per-agent" for w in W) + " |",
            "|---|" + "---|---|" * len(W)]
    for policy in [p for p in HEAD if p in set(t.policy)]:
        cells = []
        for w in W:
            r = t[(t.workload == w) & (t.policy == policy)].iloc[0].to_dict()
            for m, fmt in (("calls_per_min", "{:.2f}"), ("agent_calls_per_min", "{:.3f}")):
                cells.append(cell(r, m, fmt))
        name, kind = label(policy)
        out.append(f"| {name}{'' if kind == 'baseline' else ' ' + kind} | " + " | ".join(cells) + " |")
    out.append("")
    for w in W:
        out += [f"## {SHORT[w]}", "",
                "| policy | ckpt | calls/min | output tok/s | prompt tok/s | per-agent calls/min |",
                "|---|---|---|---|---|---|"]
        for r in t[t.workload == w].itertuples(index=False):
            r = r._asdict()
            ck = "" if r["ckpt"] == "baseline" else r["ckpt"]
            out.append(f"| {r['label']} | {ck} | {cell(r, 'calls_per_min', '{:.2f}')} | "
                       f"{cell(r, 'output_tok_s', '{:.1f}')} | {cell(r, 'prompt_tok_s', '{:,.0f}')} | "
                       f"{cell(r, 'agent_calls_per_min', '{:.3f}')} |")
        out.append("")
    open(os.path.join(D, "appendix_throughput.md"), "w").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
