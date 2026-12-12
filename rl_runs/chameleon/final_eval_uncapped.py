"""Uncapped-think-time appendix: the headline policies with the trace's think
times uncapped (no 600 s cap), at an agent count that matches the capped c10
load, against the same policies on the capped c10 workloads.

Inputs:
- capped c10: final_eval_c10_firsthit/requests{,_more}.csv (the final-eval
  rerun with the prefix-cache hit counted at first admission; latencies are
  identical to final_eval18) and lpm18/requests.csv;
- uncapped: uncapped18/requests.csv, at the matched agent counts;
- load calibration: uncapped_calib/requests.csv (FCFS at 10-32 agents).

    .venv/bin/python rl_runs/chameleon/final_eval_uncapped.py
writes uncapped18/appendix_uncapped.md and uncapped18/summary.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from uncapped_load import load_table  # noqa: E402

NAMES = {"fcfs": "FCFS", "sjf_prefill_tokens": "plain SJF", "sjf_prefill_tokens_age200": "age200",
         "sjf_prefill_tokens_rel30": "rel30", "lpm": "LPM (SGLang)", "lpm_age200": "LPM + age200",
         "cpsjf": "cache-protecting SJF",
         "ckpt:rl_runs/chameleon/ppo_pure_e2e_w1/best.pt": "pure e2e+1h @20",
         "ckpt:rl_runs/chameleon/ppo_pure_e2e_w1_seed1/best.pt": "pure e2e+1h s1 @40"}
POLICIES = list(NAMES)


def read(path):
    src = path if os.path.exists(path) else path + ".gz"
    return pd.read_csv(src) if os.path.exists(src) else None


def per_seed(d):
    """(workload, policy) -> {seed: arrays and sums} for the bootstrap."""
    d = d.assign(done=d.arrived + d.e2e)
    out = {}
    for (w, p, s), g in d.groupby(["workload", "policy", "seed"]):
        ag = g.groupby("session").agg(start=("arrived", "min"), end=("done", "max"), n=("e2e", "size"))
        span = (ag.end - ag.start).to_numpy()
        out.setdefault((w, p), {})[s] = dict(
            e2e=g.e2e.to_numpy(), ttft=g.ttft.to_numpy(), span=span, rate=60 * ag.n.to_numpy() / span,
            calls=len(g), decode=g.decode.sum(), window=g.done.max() - g.arrived.min(),
            cached=g.cached.sum(), prompt=g.prompt.sum(), restarted=(g.restarts > 0).sum())
    return out


def _cat(xs, key):
    return np.concatenate([x[key] for x in xs])


def _sum(xs, key):
    return sum(x[key] for x in xs)


# name -> (function of a list of per-seed dicts, format, higher is better)
METRICS = {
    "e2e mean": (lambda xs: _cat(xs, "e2e").mean(), "{:.1f} s"),
    "e2e p50": (lambda xs: np.median(_cat(xs, "e2e")), "{:.1f} s"),
    "e2e p99": (lambda xs: np.quantile(_cat(xs, "e2e"), 0.99), "{:,.0f} s"),
    "TTFT p50": (lambda xs: np.median(_cat(xs, "ttft")), "{:.2f} s"),
    "TTFT p99": (lambda xs: np.quantile(_cat(xs, "ttft"), 0.99), "{:,.0f} s"),
    "TTFT p100": (lambda xs: _cat(xs, "ttft").max(), "{:,.0f} s"),
    "calls/min": (lambda xs: 60 * _sum(xs, "calls") / _sum(xs, "window"), "{:.2f}"),
    "output tok/s": (lambda xs: _sum(xs, "decode") / _sum(xs, "window"), "{:.1f}"),
    "per-agent calls/min": (lambda xs: _cat(xs, "rate").mean(), "{:.3f}"),
    "agent time mean": (lambda xs: _cat(xs, "span").mean(), "{:,.0f} s"),
    "agent time p50": (lambda xs: np.median(_cat(xs, "span")), "{:,.0f} s"),
    "hit rate": (lambda xs: _sum(xs, "cached") / _sum(xs, "prompt"), "pct"),
    "preempted": (lambda xs: _sum(xs, "restarted") / _sum(xs, "calls"), "pct"),
}
NO_CI = {"TTFT p100", "hit rate", "preempted"}
TABLES = [("Latency", ["e2e mean", "e2e p50", "e2e p99", "TTFT p50", "TTFT p99", "TTFT p100"]),
          ("Throughput and agent time", ["calls/min", "output tok/s", "per-agent calls/min",
                                         "agent time mean", "agent time p50"]),
          ("Cache and preemption", ["hit rate", "preempted"])]


def summarize(data, workload, policies, boot_n=1000, base="fcfs"):
    seeds = sorted(set.intersection(*(set(data[(workload, p)]) for p in policies + [base])))
    rng = np.random.default_rng(0)
    boot = rng.integers(0, len(seeds), size=(boot_n, len(seeds)))
    fx = [data[(workload, base)][s] for s in seeds]
    rows = []
    for p in policies:
        px = [data[(workload, p)][s] for s in seeds]
        row = {"workload": workload, "policy": p, "seeds": len(seeds)}
        for m, (f, _) in METRICS.items():
            v, fv = f(px), f(fx)
            row[m] = v
            if p == base:
                continue
            row[f"d {m}"] = v - fv if m in ("hit rate", "preempted") else v / fv - 1
            if m not in NO_CI:
                draws = [f([px[i] for i in b]) / f([fx[i] for i in b]) - 1 for b in boot]
                row[f"d {m} lo"], row[f"d {m} hi"] = np.quantile(draws, [0.05, 0.95])
        rows.append(row)
    return pd.DataFrame(rows)


def cell(r, m, base="fcfs"):
    fmt = METRICS[m][1]
    v = f"{100 * r[m]:.1f}%" if fmt == "pct" else fmt.format(r[m])
    if r["policy"] == base:
        return v
    if m in ("hit rate", "preempted"):
        return f"{v} ({100 * r['d ' + m]:+.1f} pt)"
    if m in NO_CI:
        return f"{v} ({100 * r['d ' + m]:+.0f}%)"
    return f"{v} ({100 * r['d ' + m]:+.1f}% [{100 * r['d ' + m + ' lo']:+.0f}, {100 * r['d ' + m + ' hi']:+.0f}])"


def main():
    capped = pd.concat([x for x in (read(os.path.join(ROOT, "final_eval_c10_firsthit", f)) for f in
                                    ("requests.csv", "requests_more.csv")) if x is not None]
                       + [x[x.workload.str.endswith("c10")] for x in [read(os.path.join(ROOT, "lpm18", "requests.csv"))]
                          if x is not None], ignore_index=True)
    capped = capped[capped.policy.isin(POLICIES)]
    unc = read(os.path.join(ROOT, "uncapped18", "requests.csv"))
    calib = read(os.path.join(ROOT, "uncapped_calib", "requests.csv"))
    data = per_seed(pd.concat([capped, unc], ignore_index=True))

    out_dir = os.path.join(ROOT, "uncapped18")
    pairs = []
    for trace, short in (("tracelab", "TraceLab"), ("freeinference", "FreeInference")):
        uw = sorted(w for w in unc.workload.unique() if w.startswith(trace))
        pairs += [(f"{trace}_c10", f"{short} c10, capped at 600 s")] + [
            (w, f"{short} {w.split('_u')[1]} agents, uncapped"
                + (" (same agent count, lighter)" if w.endswith("_u10") else " (at or above capped c10 load)"))
            for w in uw]

    out = ["# Appendix: uncapped think times (18 seeds)", "",
           "The eval workloads cap each think gap between an agent's calls at 600 s (`max_think_time: 600`). The "
           "traces' own gaps are mostly seconds, but 1-2.5% of them are longer than 10 minutes, up to 7 days on "
           "TraceLab and about a day on FreeInference. The cap keeps an agent's prefix more likely to still be "
           "cached when its next call comes, so it could flatter the cache-aware policies. Here the same policies "
           "run with the trace's think times uncapped.",
           "",
           "**Load matching.** Uncapping also lightens the load: an agent in a long gap sends nothing, so 10 "
           "uncapped agents put less work on the GPU than 10 capped ones (at c8 every policy is within about 2% of "
           "FCFS, so a lighter load alone would shrink the gains). The load rises very steeply with the agent "
           "count, though: 16 uncapped agents already thrash (FCFS hit rate 10-20%, half the calls preempted). "
           "No whole number of agents reproduces capped c10's FCFS load exactly, so each trace runs at two "
           "points that bracket it: the same 10 agents (lighter), and the first count at or above capped c10's "
           "load, 11 agents on TraceLab and 12 on FreeInference (heavier). Matching uses FCFS's per-call TTFT, "
           "preempted share and e2e on the calibration seeds, not the hit rate, since the hit rate is the quantity "
           "the cap might inflate. Each agent still has a quota of 30 scored calls after a 600 s warm-up.",
           ""]
    if calib is not None:
        lt = load_table(pd.concat([calib, capped[capped.policy == "fcfs"]], ignore_index=True)).reset_index()
        lt = lt[lt.policy == "fcfs"]
        out += ["FCFS load by agent count (calibration on 3 seeds, 1000000-1000002; capped c10 rows are the "
                "18-seed final eval):", "",
                "| workload | seeds | calls in flight | calls/min | preempted | TTFT mean | TTFT p50 | TTFT p99 | "
                "e2e mean | hit rate |", "|---|---|---|---|---|---|---|---|---|---|"]
        lt["order"] = lt.workload.map(lambda w: (w.split("_")[0], 0 if w.endswith("c10") else int(w.split("_u")[1])))
        for r in lt.sort_values("order").to_dict("records"):
            out.append(f"| {r['workload']} | {r['seeds']} | {r['in_flight']:.2f} | {r['calls_per_min']:.2f} | "
                       f"{100 * r['preempted']:.1f}% | {r['ttft_mean']:.1f} s | {r['ttft_p50']:.2f} s | "
                       f"{r['ttft_p99']:.0f} s | {r['e2e_mean']:.1f} s | {100 * r['hit_rate']:.1f}% |")
        out += ["", "Calls in flight is the time-averaged number of scored calls queued or running over the scored "
                "window; uncapped windows include long stretches where most agents are idle in a long think gap "
                "(one TraceLab 10-agent seed ran 77,000 s), which pulls it down, so the per-call measures (TTFT, "
                "preempted, e2e) are the better guide. Seeds differ a lot: on the same 3 seeds, capped c10 FCFS "
                "has mean TTFT 16.0 s (TL) / 15.8 s (FI), 17% / 13% preempted and mean e2e 76 s / 77 s, heavier "
                "than its 18-seed row.", ""]

    summary = []
    for w, title in pairs:
        pol = [p for p in POLICIES if (w, p) in data]
        summary.append(summarize(data, w, pol))
    summary = pd.concat(summary, ignore_index=True)
    os.makedirs(out_dir, exist_ok=True)
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)

    out += ["Each setting is compared with its own FCFS: values, then the change vs FCFS with the 90% paired "
            "seed-bootstrap interval (hit rate and preempted share: change in percentage points; TTFT p100: no "
            "interval). Lower is better except for throughput and hit rate.", ""]
    for name, ms in TABLES:
        out += [f"## {name}", ""]
        for w, title in pairs:
            t = summary[summary.workload == w]
            out += [f"**{title}** ({t.seeds.iloc[0]} seeds)", "", "| policy | " + " | ".join(ms) + " |",
                    "|---|" + "---|" * len(ms)]
            for r in t.to_dict("records"):
                out.append(f"| {NAMES[r['policy']]} | " + " | ".join(cell(r, m) for m in ms) + " |")
            out.append("")
        if name.startswith("Throughput"):
            out += ["Uncapped, calls/min and output tok/s over the whole window are set mostly by the agents' long "
                    "think gaps, not by the GPU, so no policy can move them much; agent time (first scored call "
                    "to last completion, per agent) includes those gaps too.", ""]

    ppo, lpm = "ckpt:rl_runs/chameleon/ppo_pure_e2e_w1/best.pt", "lpm_age200"
    ms = ["e2e mean", "e2e p50", "e2e p99", "TTFT p99", "TTFT p100", "agent time mean"]
    out += ["## Head to head: PPO vs LPM + age200", "",
            "PPO (pure e2e+1h @20) compared directly with LPM + age200, the strongest production heuristic in the "
            "capped eval: LPM + age200's value, then PPO's value and its change vs LPM + age200 with the 90% "
            "paired interval. Negative favours PPO.", "",
            "| setting | " + " | ".join(ms) + " |", "|---|" + "---|" * len(ms)]
    for w, title in pairs:
        if (w, ppo) not in data or (w, lpm) not in data:
            continue
        t = summarize(data, w, [lpm, ppo], base=lpm).set_index("policy")
        out.append(f"| {title.split(' (')[0]} | " + " | ".join(
            f"{cell(t.loc[lpm].to_dict() | {'policy': lpm}, m, lpm)} → "
            f"{cell(t.loc[ppo].to_dict() | {'policy': ppo}, m, lpm)}" for m in ms) + " |")
    out.append("")
    open(os.path.join(out_dir, "appendix_uncapped.md"), "w").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
