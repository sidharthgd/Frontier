"""Real-vLLM eval vs Frontier: tables for RESULTS.md and its appendix.

Real runs: rl_runs/chameleon/vllm_eval/<workload>_seed<s>/<policy>/ (synced from
the Chameleon A100 node; ../vllm benchmarks/rl_sessions/run_eval.sh), one run
per (workload, seed, policy): calls.csv from the replay client, decisions.jsonl
from RLScheduler. Frontier: the same seeds and policies in
final_eval_c10_firsthit/requests.csv.gz (hit counted at first admission, as
vLLM reports it).

Definitions (as in final_eval18/ appendices):
- scored calls: each agent's first 30 calls after the 600 s warm-up; real
  calls that failed client-side (ServerDisconnectedError, before the server saw
  them) are left out of every metric.
- hit rate: cached prompt tokens / prompt tokens over scored calls.
- preempted: a scored call preempted at least once. Real: a request admitted
  more than once in the decision log; Frontier: restarts > 0.
- throughput: scored work over the episode's window (first scored arrival to
  last scored completion), pooled over seeds (total work / total window);
  per-agent calls/min is each agent's 30 calls over its own span, averaged.
- agent time: one agent's 30 scored calls, first arrival to last completion;
  agent latency: the sum of their e2e.
- policy overhead (real only): decision_ms in decisions.jsonl, the time
  RLScheduler's hook takes at a scheduler step with a non-empty waiting queue:
  ordering the queue, the prefix-cache lookups, the exact skip check and, when
  the policy runs, request views, observation and policy (features + forward
  pass for the checkpoint). FCFS runs the same hook with no model, so PPO minus
  FCFS is the model's own cost.

    .venv/bin/python rl_runs/chameleon/vllm_eval_analysis.py
writes vllm_eval_c10/appendix_vllm.md, vllm_eval_c10/calls.csv.gz (both
sources, one row per scored call), vllm_eval_c10/overhead.csv and prints the
summary tables used in RESULTS.md.
"""

import collections
import glob
import json
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "vllm_eval")
SIM = os.path.join(HERE, "final_eval_c10_firsthit", "requests.csv.gz")
OUT = os.path.join(HERE, "vllm_eval_c10")

PPO = "ckpt:rl_runs/chameleon/ppo_pure_e2e_w1/best.pt"
POLICIES = [  # (run directory, Frontier policy, label)
    ("fcfs", "fcfs", "FCFS"),
    ("sjf_prefill_tokens", "sjf_prefill_tokens", "plain SJF"),
    ("sjf_prefill_tokens_age200", "sjf_prefill_tokens_age200", "age200"),
    ("sjf_prefill_tokens_rel30", "sjf_prefill_tokens_rel30", "rel30"),
    ("ckpt_ppo_pure_e2e_w1_best", PPO, "PPO (pure e2e+1h @20)"),
]
LABEL = {d: l for d, _, l in POLICIES}
LABEL.update({s: l for _, s, l in POLICIES})
ORDER = [l for _, _, l in POLICIES]
WORKLOADS = [("tracelab_c10", "TraceLab c10"), ("freeinference_c10", "FreeInference c10")]
SOURCES = ["vLLM", "Frontier"]
Q = (50, 95, 99, 100)


# -- loading ---------------------------------------------------------------

def restarts_by_call(calls: pd.DataFrame, decisions: str) -> pd.Series:
    """Times each sent call was preempted, from the decision log. Log ids are
    the engine's arrival order, which skips calls that failed before reaching
    the server, so calls are matched to ids by original prompt length (the
    first one logged: a preempted request's prompt grows by its kept output),
    in arrival order within a length."""
    first, admissions = {}, collections.Counter()
    with open(decisions) as f:
        for line in f:
            d = json.loads(line)
            for w in d.get("waiting", ()):
                first.setdefault(w["id"], w["prompt"])
            for i in d.get("admitted", ()):
                admissions[i] += 1
    ids_by_prompt = collections.defaultdict(list)
    for i in sorted(first):
        ids_by_prompt[first[i]].append(i)
    out = pd.Series(np.nan, index=calls.index)
    reached = calls[~calls.failed].sort_values("arrived")
    for prompt, group in reached.groupby("num_prompt", sort=False):
        ids = ids_by_prompt.get(prompt, [])
        for idx, i in zip(group.index, ids):
            out[idx] = max(admissions.get(i, 1) - 1, 0)
    return out


def overhead(decisions: str) -> dict:
    ranked, skipped, times = [], [], []
    with open(decisions) as f:
        for line in f:
            d = json.loads(line)
            times.append(d["time"])
            (skipped if "skipped" in d else ranked).append(d["decision_ms"])
    ranked, skipped, times = np.array(ranked), np.array(skipped), np.array(times)
    gaps = np.diff(times) * 1e3
    return {
        "logged_steps": len(times), "ranked_steps": len(ranked),
        "ranked_ms_sum": ranked.sum(), "skipped_ms_sum": skipped.sum(),
        "ranked_ms": ranked, "skipped_ms": skipped,
        "span_s": times[-1] - times[0], "gap_ms_p50": float(np.median(gaps)),
    }


def load_real():
    rows, costs = [], []
    for path in sorted(glob.glob(os.path.join(RUNS, "*_seed*", "*", "calls.csv"))):
        run = os.path.dirname(path)
        policy = os.path.basename(run)
        if policy not in LABEL:
            continue
        workload, seed = re.match(r"(.+)_seed(\d+)$", os.path.basename(os.path.dirname(run))).groups()
        c = pd.read_csv(path)
        c = c[c.arrived.notna()].copy()
        c["failed"] = c.error.notna() & (c.error.astype(str) != "")
        decisions = os.path.join(run, "decisions.jsonl")
        c["restarts"] = restarts_by_call(c, decisions)
        c = c[c.scored & ~c.failed]
        rows.append(pd.DataFrame({
            "source": "vLLM", "workload": workload, "seed": int(seed), "policy": LABEL[policy],
            "agent": c.slot, "arrived": c.arrived, "completed": c.completed,
            "ttft": c.ttft, "e2e": c.e2e, "prompt": c.num_prompt, "decode": c.num_output,
            "cached": c.cached_tokens.clip(lower=0), "restarts": c.restarts,
        }))
        o = overhead(decisions)
        summary = json.load(open(os.path.join(run, "summary.json")))
        o.update(workload=workload, seed=int(seed), policy=LABEL[policy],
                 wall_s=summary["wall_s"], errors=summary["num_errors"])
        costs.append(o)
    return pd.concat(rows, ignore_index=True), costs


def load_sim(seeds):
    s = pd.read_csv(SIM)
    s = s[s.policy.isin([p for _, p, _ in POLICIES]) & s.seed.isin(seeds)]
    return pd.DataFrame({
        "source": "Frontier", "workload": s.workload, "seed": s.seed, "policy": s.policy.map(LABEL),
        "agent": s.session, "arrived": s.arrived, "completed": s.arrived + s.e2e,
        "ttft": s.ttft, "e2e": s.e2e, "prompt": s.prompt, "decode": s.decode,
        "cached": s.cached, "restarts": s.restarts,
    })


# -- metrics ---------------------------------------------------------------

def group_metrics(g: pd.DataFrame) -> dict:
    m = {"calls": len(g), "mean_e2e": g.e2e.mean(), "mean_ttft": g.ttft.mean()}
    for col in ("ttft", "e2e"):
        for q in Q:
            m[f"{col}_p{q}"] = np.percentile(g[col], q)
    m["hit"] = g.cached.sum() / g.prompt.sum()
    m["uncached_M"] = (g.prompt - g.cached).sum() / 1e6 / g.seed.nunique()
    m["preempted"] = (g.restarts > 0).mean()
    m["restarts"] = g.restarts.mean()
    m["unmapped"] = int(g.restarts.isna().sum())
    ep = g.groupby("seed").agg(start=("arrived", "min"), end=("completed", "max"),
                               decode=("decode", "sum"), prompt=("prompt", "sum"), n=("e2e", "size"))
    window = (ep.end - ep.start).sum()
    m["calls_per_min"] = 60 * ep.n.sum() / window
    m["output_tok_s"] = ep.decode.sum() / window
    m["prompt_tok_s"] = ep.prompt.sum() / window
    m["uncached_tok_s"] = (g.prompt - g.cached).sum() / window
    agents = g.groupby(["seed", "agent"]).agg(start=("arrived", "min"), end=("completed", "max"),
                                              n=("e2e", "size"), latency=("e2e", "sum"))
    span = agents.end - agents.start
    m["agent_calls_per_min"] = (60 * agents.n / span).mean()
    m["agent_mean"], m["agent_p50"] = span.mean(), span.median()
    m["agent_p90"], m["agent_max"] = span.quantile(0.9), span.max()
    m["agent_latency_mean"] = agents.latency.mean()
    return m


def table(calls: pd.DataFrame, keys) -> pd.DataFrame:
    rows = []
    for k, g in calls.groupby(keys, sort=False):
        rows.append({**dict(zip(keys, k)), **group_metrics(g)})
    t = pd.DataFrame(rows)
    t["_k"] = t.policy.map(ORDER.index)
    return t.sort_values([c for c in keys if c != "policy"] + ["_k"]).drop(columns="_k")


def with_change(t: pd.DataFrame, keys, cols) -> pd.DataFrame:
    """Adds <col>_d: change vs FCFS within the same keys (fraction; points for rates)."""
    ref = t[t.policy == "FCFS"].set_index(keys)
    t = t.copy()
    for col in cols:
        base = t.set_index(keys).index.map(ref[col])
        if col in ("hit", "preempted"):
            t[col + "_d"] = t[col].to_numpy() - np.asarray(base)
        else:
            t[col + "_d"] = t[col].to_numpy() / np.asarray(base) - 1
    return t


# -- formatting --------------------------------------------------------------

def pc(x):
    return f"{100 * x + 0.0:+.1f}%" if round(100 * x, 1) != 0 else "+0.0%"


def pts(x):
    return f"{100 * x + 0.0:+.1f}" if round(100 * x, 1) != 0 else "+0.0"


def decimals(values, ref):
    """3 significant figures of FCFS's value, more if a changed value would
    otherwise read the same as FCFS's (final_eval_appendix.py)."""
    d = max(0, 2 - int(np.floor(np.log10(abs(ref))))) if ref else 2
    changed = [v for v in values if abs(v / ref - 1) >= 0.0005]
    while d < 4 and any(round(v, d) == round(ref, d) for v in changed):
        d += 1
    return d


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


def value_table(t: pd.DataFrame, cols, rate_cols=(), fmt=None):
    """Rows per policy: value (change vs FCFS); rates in % with change in points."""
    ref = t[t.policy == "FCFS"].iloc[0]
    dec = {c: decimals(t[c].tolist(), ref[c]) for c in cols if c not in rate_cols}
    rows = []
    for r in t.itertuples():
        cells = []
        for c in cols:
            v = getattr(r, c)
            if c in rate_cols:
                s = f"{100 * v:.1f}%"
                cells.append(s if r.policy == "FCFS" else f"{s} ({pts(v - ref[c])})")
            else:
                d = fmt.get(c, dec[c]) if fmt else dec[c]
                s = f"{v:,.{d}f}"
                cells.append(s if r.policy == "FCFS" else f"{s} ({pc(v / ref[c] - 1)})")
        rows.append([r.policy] + cells)
    return rows


# -- report ------------------------------------------------------------------

def main():
    real, costs = load_real()
    seeds = sorted(real.seed.unique())
    calls = pd.concat([real, load_sim(seeds)], ignore_index=True)
    os.makedirs(OUT, exist_ok=True)
    calls.to_csv(os.path.join(OUT, "calls.csv.gz"), index=False)

    pooled = table(calls, ["workload", "source", "policy"])
    per_seed = table(calls, ["workload", "seed", "source", "policy"])
    pooled.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    per_seed.to_csv(os.path.join(OUT, "summary_per_seed.csv"), index=False)

    num_runs = len(costs)
    errors = sum(c["errors"] for c in costs)
    unmapped = int(real.restarts.isna().sum())
    md = ["# Appendix: real vLLM vs Frontier, c10 (3 seeds)", "",
          f"{num_runs} real-vLLM runs: 2 workloads (TraceLab c10, FreeInference c10) × seeds "
          f"{', '.join(map(str, seeds))} × 5 policies, on a Chameleon A100 80GB with vLLM 0.10.2 "
          "(fork `rl-scheduler`, priority-preemption fix 220a6bdd55) serving Llama-3.1-8B-Instruct. The Frontier rows are the "
          "same seeds and policies from `final_eval_c10_firsthit/`. Each cell pools the 300 scored calls of each of the "
          "3 seeds (900 calls per policy and source). Percentages are the change vs FCFS within the same source and "
          "workload, from unrounded values. Rates are in %, with their change in points. Three seeds are too few for "
          "useful bootstrap intervals, so the per-seed values are listed instead (last section).", "",
          f"Data quality: {errors} calls in {num_runs} runs failed client-side with `ServerDisconnectedError` before reaching "
          "the server (a pooled keep-alive connection the server had just closed; fixed in the replay client, ede30746ba, "
          "from TraceLab seed 1000001 rel30 on). They are left out; the scored ones are under 1% of a run's 300. "
          f"{unmapped} scored calls could not be matched to the decision log for the preemption count.", "",
          "Generated by `vllm_eval_analysis.py`; one row per scored call (both sources) in `vllm_eval_c10/calls.csv.gz`, "
          "aggregates in `summary.csv` / `summary_per_seed.csv`, policy cost per run in `overhead.csv`.", ""]

    # 1. pooled quantiles
    md += ["## 1. TTFT and e2e, pooled (s)", ""]
    qcols = [f"{c}_p{q}" for c in ("ttft", "e2e") for q in Q] + ["mean_e2e"]
    header = ["policy"] + [f"{c.upper() if c == 'ttft' else c} p{q}" for c in ("ttft", "e2e") for q in Q] + ["e2e mean"]
    for w, wname in WORKLOADS:
        for src in SOURCES:
            t = pooled[(pooled.workload == w) & (pooled.source == src)]
            md += [f"### {wname}, {src}", ""] + md_table(header, value_table(t, qcols)) + [""]

    # 2. real vs sim: change vs FCFS side by side
    md += ["## 2. Change vs FCFS, real vLLM next to Frontier", "",
           "Each cell: vLLM / Frontier.", ""]
    dcols = [("e2e_p50", "e2e p50"), ("e2e_p95", "e2e p95"), ("e2e_p99", "e2e p99"), ("mean_e2e", "e2e mean"),
             ("ttft_p50", "TTFT p50"), ("ttft_p99", "TTFT p99"), ("ttft_p100", "TTFT p100"),
             ("hit", "hit rate (pts)"), ("calls_per_min", "calls/min"), ("agent_p50", "agent time p50")]
    ch = with_change(pooled, ["workload", "source"], [c for c, _ in dcols])
    for w, wname in WORKLOADS:
        rows = []
        for p in ORDER[1:]:
            cells = []
            for c, _ in dcols:
                v = [ch[(ch.workload == w) & (ch.source == s) & (ch.policy == p)][c + "_d"].iloc[0] for s in SOURCES]
                f = pts if c == "hit" else pc
                cells.append(f"{f(v[0])} / {f(v[1])}")
            rows.append([p] + cells)
        md += [f"### {wname}", ""] + md_table(["policy"] + [n for _, n in dcols], rows) + [""]

    # 3. cache and preemption
    md += ["## 3. Prefix-cache hit rate and preemption", "",
           "Uncached prompt tokens are per seed (mean over the 3 seeds), in millions. Preempted: share of scored calls "
           "preempted at least once; restarts: preemptions per scored call.", ""]
    for w, wname in WORKLOADS:
        rows = []
        for p in ORDER:
            r = {s: pooled[(pooled.workload == w) & (pooled.source == s) & (pooled.policy == p)].iloc[0] for s in SOURCES}
            rows.append([p] + [f"{100 * r[s].hit:.1f}%" for s in SOURCES]
                        + [f"{r[s].uncached_M:.2f}M" for s in SOURCES]
                        + [f"{100 * r[s].preempted:.1f}%" for s in SOURCES]
                        + [f"{r[s].restarts:.3f}" for s in SOURCES])
        md += [f"### {wname}", ""] + md_table(
            ["policy", "hit vLLM", "hit Frontier", "uncached vLLM", "uncached Frontier",
             "preempted vLLM", "preempted Frontier", "restarts vLLM", "restarts Frontier"], rows) + [""]

    # 4. throughput
    md += ["## 4. Throughput", "",
           "Scored work over the episode window (first scored arrival to last scored completion), pooled over seeds. "
           "The workloads are closed-loop, so throughput rises only by finishing the same calls sooner (see "
           "`final_eval18/appendix_throughput.md`). Uncached tok/s is the prompt tokens the GPU actually prefilled.", ""]
    tcols = ["calls_per_min", "output_tok_s", "prompt_tok_s", "uncached_tok_s", "agent_calls_per_min"]
    theader = ["policy", "calls/min", "output tok/s", "prompt tok/s", "uncached prompt tok/s", "per-agent calls/min"]
    for w, wname in WORKLOADS:
        for src in SOURCES:
            t = pooled[(pooled.workload == w) & (pooled.source == src)]
            md += [f"### {wname}, {src}", ""] + md_table(theader, value_table(t, tcols)) + [""]

    # 5. agent time
    md += ["## 5. Agent time (session length)", "",
           "One agent's 30 scored calls, first arrival to last completion; 30 agents per workload (10 per seed), so p90 "
           "is the 3rd slowest agent and max is one agent. Agent latency is the sum of the 30 calls' e2e: think time is "
           "fixed by the trace, so it is the part the policy changes.", ""]
    acols = ["agent_mean", "agent_p50", "agent_p90", "agent_max", "agent_latency_mean"]
    aheader = ["policy", "mean", "p50", "p90", "max", "agent latency (mean)"]
    for w, wname in WORKLOADS:
        for src in SOURCES:
            t = pooled[(pooled.workload == w) & (pooled.source == src)]
            md += [f"### {wname}, {src} (s)", ""] + md_table(aheader, value_table(t, acols, fmt={c: 0 for c in acols})) + [""]

    # 6. overhead
    cost = pd.DataFrame([{k: v for k, v in c.items() if not k.endswith("_ms")} for c in costs])
    cost.to_csv(os.path.join(OUT, "overhead.csv"), index=False)
    md += ["## 6. Policy overhead in real vLLM", "",
           "Measured in the engine-core process on the node's CPU (AMD EPYC, PyTorch on CPU, unbatched), while vLLM "
           "served the run. `decision_ms` is logged at every scheduler step with a non-empty waiting queue (steps with "
           "an empty queue never call the hook). **Policy call**: the step's ranking ran (the policy was invoked). "
           "**Skipped**: the exact skip check found that no order admits anything (blocked or nofit), so the policy "
           "did not run. **Amortized** spreads the total hook time over every logged step. **% of wall time** is hook "
           "time over the run's span. Stock vLLM (no hook) costs 0; FCFS runs the hook (queue order, prefix-cache "
           "lookups, skip check, request views) with no model, so the PPO row minus the FCFS row is the model's own cost "
           "(features + forward pass).", ""]
    rows = []
    for w, wname in WORKLOADS:
        for p in ORDER:
            sel = [c for c in costs if c["workload"] == w and c["policy"] == p]
            ranked = np.concatenate([c["ranked_ms"] for c in sel])
            skipped = np.concatenate([c["skipped_ms"] for c in sel])
            steps = sum(c["logged_steps"] for c in sel)
            total = ranked.sum() + skipped.sum()
            span = sum(c["span_s"] for c in sel)
            gap = np.median([c["gap_ms_p50"] for c in sel])
            rows.append([wname, p, f"{len(ranked) / steps:.0%}",
                         f"{ranked.mean():.2f} / {np.median(ranked):.2f} / {np.percentile(ranked, 99):.2f}",
                         f"{skipped.mean():.3f}" if len(skipped) else "-",
                         f"{total / steps:.2f}", f"{total / span:.2f}", f"{100 * total / span / 1e3:.2f}%",
                         f"{gap:.0f}"])
    md += md_table(["workload", "policy", "steps where the policy ran", "policy call ms (mean / p50 / p99)",
                    "skipped step ms", "amortized ms / step", "hook ms per second", "% of wall time",
                    "median gap between logged steps (ms)"], rows) + [""]

    # 7. per seed
    md += ["## 7. Per seed", "",
           "Each seed's 300 scored calls. Mean and p99 e2e in s, with the change vs FCFS on that seed and source; the "
           "hit rate and the preempted share in %.", ""]
    ps = with_change(per_seed, ["workload", "seed", "source"], ["mean_e2e", "e2e_p50", "e2e_p99"])
    for w, wname in WORKLOADS:
        rows = []
        for seed in seeds:
            for p in ORDER:
                r = {s: ps[(ps.workload == w) & (ps.seed == seed) & (ps.source == s) & (ps.policy == p)].iloc[0]
                     for s in SOURCES}
                cells = []
                for s in SOURCES:
                    x = r[s]
                    if p == "FCFS":
                        cells += [f"{x.mean_e2e:.1f}", f"{x.e2e_p50:.1f}", f"{x.e2e_p99:.0f}"]
                    else:
                        cells += [f"{x.mean_e2e:.1f} ({pc(x.mean_e2e_d)})", f"{x.e2e_p50:.1f} ({pc(x.e2e_p50_d)})",
                                  f"{x.e2e_p99:.0f} ({pc(x.e2e_p99_d)})"]
                cells += [f"{100 * r['vLLM'].hit:.1f} / {100 * r['Frontier'].hit:.1f}",
                          f"{100 * r['vLLM'].preempted:.1f} / {100 * r['Frontier'].preempted:.1f}"]
                rows.append([str(seed), p] + cells)
        md += [f"### {wname}", ""] + md_table(
            ["seed", "policy", "vLLM mean", "vLLM p50", "vLLM p99", "Frontier mean", "Frontier p50", "Frontier p99",
             "hit % (vLLM / Frontier)", "preempted % (vLLM / Frontier)"], rows) + [""]

    # spread of the PPO-vs-FCFS mean change across seeds, both sources
    md += ["### Spread across seeds: change in mean e2e vs FCFS", "",
           "Each cell: the three seeds' values, then their mean.", ""]
    rows = []
    for w, wname in WORKLOADS:
        for p in ORDER[1:]:
            cells = []
            for s in SOURCES:
                v = ps[(ps.workload == w) & (ps.source == s) & (ps.policy == p)].sort_values("seed").mean_e2e_d
                cells.append(", ".join(pc(x) for x in v) + f" (mean {pc(v.mean())})")
            rows.append([wname, p] + cells)
    md += md_table(["workload", "policy", "vLLM", "Frontier"], rows) + [""]

    with open(os.path.join(OUT, "appendix_vllm.md"), "w") as f:
        f.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
