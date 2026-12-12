"""Session-time appendix for RESULTS.md: how long each agent's scored quota
and each whole trace session take under every policy, from
final_eval18/requests.csv (+ cpsjf18/, lpm18/, cpsjf_age18/), with the change vs FCFS and
paired seed-bootstrap 90% intervals.

Two units:
- agent: one closed-loop agent's fixed quota of scored calls (30 at c10, 38 at
  c8), first scored arrival to last scored completion. This is the "per-agent
  completion time" in RESULTS.md.
- session: one trace session (one agent task, a run of calls chained by think
  time), first call's arrival to last call's completion, for the sessions
  whose calls are all scored. The per-call output records only the agent, so
  each scored call's trace session is recovered by regenerating the workload
  (deterministic per seed) and matching each agent's scored (prompt, decode)
  sequence to its calls; runs that record trace_session use it directly.
  A session's think time is fixed by the trace (each call arrives its think
  time after its predecessor completes), so session time = think time + the
  sum of its calls' e2e, and only the second part depends on the policy.

Sessions are compared on a common set per workload and seed: those complete
under every policy in the table (which ones are complete depends a little on
how far each agent got during the warm-up).

    .venv/bin/python rl_runs/chameleon/final_eval_sessions.py
writes final_eval18/appendix_sessions.md and final_eval18/sessions.csv;

    .venv/bin/python rl_runs/chameleon/final_eval_sessions.py sessions18
writes the whole-session appendix of a run scored on whole sessions
(session_score_horizon) to sessions18/appendix_sessions.md.
"""
import copy
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(ROOT))
sys.path.insert(0, REPO)
sys.path.insert(0, ROOT)

COLS = ["workload", "seed", "policy", "e2e", "ttft", "prompt", "decode", "session", "session_position", "arrived"]


def regenerate(workload_config, seed):
    """Trace rows of one eval workload and seed, in request-id order: agent
    (slot), prompt, decode, think time and trace session."""
    from frontier.rl.frontier_env import _set_workload_seed
    from frontier.rl.workload import generate_requests, make_simulation_config

    w = workload_config
    config = make_simulation_config(
        qps=w.qps, trace_file=w.trace, arrivals=w.arrivals, num_blocks=w.num_blocks,
        num_requests=w.num_requests, num_priority_levels=16, output_dir="/tmp/frontier_unused",
        **w.simulation)
    generator = copy.deepcopy(config.request_generator_config)
    _set_workload_seed(generator, seed)
    requests = generate_requests(generator)
    order = np.argsort([r.arrived_at for r in requests], kind="stable")
    return pd.DataFrame({
        "slot": [requests[i].session_id for i in order],
        "prompt": [requests[i].num_prefill_tokens for i in order],
        "decode": [requests[i].num_decode_tokens for i in order],
        "think": [requests[i].think_time if requests[i].think_time is not None else np.nan for i in order],
        "trace_session": [requests[i].trace_session for i in order],
    })


def attach_sessions(d, workload_configs):
    """Add id, trace_session and think to rows of a per-call frame (all
    policies), matching rows that carry no id to the regenerated trace."""
    out = []
    for (w, seed), g in d.groupby(["workload", "seed"], sort=False):
        trace = regenerate(workload_configs[w], seed)
        if "id" in g and g["id"].notna().all():
            g = g.copy()
            g["id"] = g["id"].astype(int)
        else:
            g = g.sort_values(["policy", "session", "session_position"]).copy()
            ids = np.empty(len(g), dtype=int)
            pos = 0
            slot_rows = {s: (np.flatnonzero(trace.slot.to_numpy() == s)) for s in trace.slot.unique()}
            seqs = trace[["prompt", "decode"]].to_numpy()
            for (_, slot), calls in g.groupby(["policy", "session"], sort=False):
                rows = slot_rows[slot]
                seq = calls[["prompt", "decode"]].to_numpy()
                n = len(seq)
                hits = [o for o in range(len(rows) - n + 1)
                        if (seqs[rows[o:o + n]] == seq).all()]
                assert len(hits) == 1, (w, seed, slot, hits)
                ids[pos:pos + n] = rows[hits[0]:hits[0] + n]
                pos += n
            g["id"] = ids
        g["trace_session"] = trace.trace_session.to_numpy()[g["id"]]
        g["think"] = trace.think.to_numpy()[g["id"]]
        # calls each trace session has in the workload (to tell complete ones)
        g["session_calls"] = trace.trace_session.value_counts().reindex(g.trace_session).to_numpy()
        out.append(g)
    return pd.concat(out, ignore_index=True)


def session_table(d):
    """One row per (workload, seed, policy, trace session) whose calls are all
    scored: duration, summed e2e and think, calls."""
    d = d.assign(done=d.arrived + d.e2e)
    s = d.groupby(["workload", "seed", "policy", "trace_session"]).agg(
        start=("arrived", "min"), end=("done", "max"), e2e_sum=("e2e", "sum"),
        ttft_sum=("ttft", "sum"), calls=("e2e", "size"), total=("session_calls", "first"),
        session=("session", "first"))
    s = s[s.calls == s.total].drop(columns="total")
    s["duration"] = s.end - s.start
    s["think"] = s.duration - s.e2e_sum
    return s.reset_index()


def agent_table(d):
    """One row per (workload, seed, policy, agent): its scored quota's span."""
    d = d.assign(done=d.arrived + d.e2e)
    a = d.groupby(["workload", "seed", "policy", "session"]).agg(
        start=("arrived", "min"), end=("done", "max"), e2e_sum=("e2e", "sum"), calls=("e2e", "size"))
    a["span"] = a.end - a.start
    return a.reset_index()


STATS = {"mean": np.mean, "p50": lambda x: np.quantile(x, 0.5), "p90": lambda x: np.quantile(x, 0.9),
         "p99": lambda x: np.quantile(x, 0.99), "max": np.max}


def compare(t, policies, seeds, boot, stats):
    """Per policy, each stat over the units of t (one column per policy,
    indexed by (seed, unit...), already restricted to a common set), with the
    change vs FCFS and a paired seed bootstrap."""
    values = t[policies].to_numpy()
    seed_of = t.index.get_level_values(0).to_numpy()
    rows_of = [np.flatnonzero(seed_of == s) for s in seeds]
    fi = policies.index("fcfs")
    point = {m: np.array([STATS[m](values[:, j]) for j in range(len(policies))]) for m in stats}
    draws = {m: [] for m in stats}
    for b in boot:
        x = values[np.concatenate([rows_of[i] for i in b])]
        for m in stats:
            v = np.array([STATS[m](x[:, j]) for j in range(len(policies))])
            draws[m].append(v / v[fi] - 1)
    rows = []
    for j, policy in enumerate(policies):
        row = {"policy": policy}
        for m in stats:
            row[m] = point[m][j]
            if policy != "fcfs":
                row[f"d_{m}"] = point[m][j] / point[m][fi] - 1
                row[f"d_{m}_lo"], row[f"d_{m}_hi"] = np.quantile(np.array(draws[m])[:, j], [0.05, 0.95])
        rows.append(row)
    return pd.DataFrame(rows)


def fmt_cell(r, m):
    v = r[m]
    s = f"{v:,.0f} s" if v >= 100 else f"{v:.1f} s"
    if r["policy"] == "fcfs" or f"d_{m}" not in r or pd.isna(r.get(f"d_{m}")):
        return s
    if m == "max":  # one agent: a bootstrap interval of it means little
        return f"{s} ({100 * r['d_' + m]:+.1f}%)"
    return f"{s} ({100 * r['d_' + m]:+.1f}% [{100 * r['d_' + m + '_lo']:+.0f}, {100 * r['d_' + m + '_hi']:+.0f}])"


def load_requests(paths):
    frames = []
    for p in paths:
        src = p if os.path.exists(p) else p + ".gz"
        if not os.path.exists(src):
            print(f"skipping missing {p}", file=sys.stderr)
            continue
        header = pd.read_csv(src, nrows=0).columns
        frames.append(pd.read_csv(src, usecols=[c for c in COLS + ["id", "trace_session"] if c in header]))
    d = pd.concat(frames, ignore_index=True)
    return d.drop(columns=[c for c in ("trace_session",) if c in d])


def main():
    from final_eval_throughput import BASE, label  # noqa: F401 (labels as in the other appendices)
    from frontier.rl.train import load_config

    D = os.path.join(ROOT, "final_eval18")
    config = load_config(os.path.join(REPO, "configs/rl/frontier_concurrency_long.yaml"), [])
    wcs = {w.name: w for w in config.eval_workload_configs()}
    d = load_requests([os.path.join(D, "requests.csv"), os.path.join(ROOT, "cpsjf18", "requests.csv"),
                       os.path.join(ROOT, "lpm18", "requests.csv"),
                       os.path.join(ROOT, "cpsjf_age18", "requests.csv")])
    d = attach_sessions(d, wcs)
    s = session_table(d)
    a = agent_table(d)
    s.to_csv(os.path.join(D, "sessions.csv"), index=False)
    write_appendix(s, a, d, os.path.join(D, "appendix_sessions.md"), W_ORDER, extra_labels=EXTRA)


W_ORDER = ["tracelab_c10", "freeinference_c10", "tracelab_c8", "freeinference_c8"]
SHORT = {"tracelab_c8": "TraceLab c8", "freeinference_c8": "FreeInference c8",
         "tracelab_c10": "TraceLab c10", "freeinference_c10": "FreeInference c10"}
EXTRA = {"cpsjf": "cache-protecting SJF", "lpm": "LPM (SGLang)", "lpm_age200": "LPM + age200",
         "cpsjf_age200": "cache-protecting SJF + age200"}
HEAD = ["fcfs", "sjf_prefill_tokens", "sjf_prefill_tokens_age200", "sjf_prefill_tokens_rel30",
        "lpm", "lpm_age200", "cpsjf", "cpsjf_age200",
        "ckpt:rl_runs/chameleon/ppo_pure_e2e_w1/best.pt", "ckpt:rl_runs/chameleon/ppo_pure_e2e_w1_seed1/best.pt"]


def name_of(policy, extra_labels):
    from final_eval_throughput import label
    if policy in extra_labels:
        return extra_labels[policy]
    n, kind = label(policy)
    return n if kind in ("baseline", "other") else f"{n} {kind}"


INTRO = [
    "How long an agent takes to get its work done. The workloads are closed-loop: each agent sends a call, waits "
    "for it, thinks, and sends the next, so an agent's time is its calls' latency plus its think time.",
    "",
    "- **Agent time** (the main unit): one agent's fixed quota of scored calls (30 at c10, 38 at c8), from its "
    "first scored arrival to its last scored completion. This is the per-agent completion time in `RESULTS.md`. "
    "180 agents per workload at c10, 144 at c8. The same agent (seed and slot) is compared across policies; its "
    "quota is the same calls up to a shift of a call or two (where the warm-up ended under that policy).",
    "- **Agent latency:** the sum of e2e over the agent's quota. Think time is fixed by the trace (each call "
    "arrives its think time after its predecessor completes, capped at 600 s), so agent time = think time + agent "
    "latency, and only the latency depends on the policy. It shows the policy's effect without the think time "
    "diluting it.",
    "- **Whole trace sessions** (one agent task, a run of calls chained by think time) are mostly *longer* than the "
    "quota: the median session has 34-50 calls at c10 (FreeInference / TraceLab) and over 90% of calls belong to "
    "sessions of more than 30 calls. The few sessions that fit inside a quota are short ones, so they get a "
    "secondary table at the end of each section, on the sessions complete under every policy listed.",
    "",
    "Percentages are the change vs FCFS from unrounded values; brackets are 90% paired seed-bootstrap "
    "intervals (seeds resampled, 1,000 draws). Lower is better everywhere. With 144-180 agents, the max is one "
    "agent and p90 is the 15th-18th slowest. Generated by `final_eval_sessions.py`; one row per (workload, "
    "seed, policy, complete trace session) in `final_eval18/sessions.csv`.",
    "",
]


def write_appendix(s, a, d, path, workloads, extra_labels, short=SHORT, head=HEAD, title=None, intro=None,
                   every_policy=True):
    rng = np.random.default_rng(0)
    out = [title or "# Appendix: agent and session time, every policy (18 seeds)", ""]
    out += intro or INTRO
    seeds = np.sort(d.seed.unique())
    boot = rng.integers(0, len(seeds), size=(1000, len(seeds)))
    policies_all = list(d.policy.unique())
    head = [p for p in head if p in policies_all]

    def common(t, keys, value, policies):
        w = t[t.policy.isin(policies)].pivot_table(index=["seed"] + keys, columns="policy", values=value)
        return w.dropna()[policies]

    def table(title_, t, ms):
        r = compare(t, head, seeds, boot, ms)
        rows = [f"**{title_}**", "", "| policy | " + " | ".join(ms) + " |", "|---|" + "---|" * len(ms)]
        for row in r.to_dict("records"):
            rows.append(f"| {name_of(row['policy'], extra_labels)} | " + " | ".join(fmt_cell(row, m) for m in ms) + " |")
        return rows + [""]

    # headline: agent time, every workload
    out += ["## Headline: mean / p50 / p90 agent time", "",
            "| policy | " + " | ".join(short[w] for w in workloads) + " |", "|---|" + "---|" * len(workloads)]
    per_w = {w: compare(common(a[a.workload == w], ["session"], "span", head), head, seeds, boot, ["mean", "p50", "p90"])
             for w in workloads}
    for j, p in enumerate(head):
        cells = []
        for w in workloads:
            row = per_w[w].iloc[j].to_dict()
            vals = " / ".join(f"{row[m]:,.0f}" for m in ("mean", "p50", "p90")) + " s"
            if p != "fcfs":
                vals += "<br>" + " / ".join(f"{100 * row['d_' + m]:+.1f}%" for m in ("mean", "p50", "p90"))
            cells.append(vals)
        out.append(f"| {name_of(p, extra_labels)} | " + " | ".join(cells) + " |")
    out += ["", "Intervals for these are in the per-workload tables below.", ""]

    for w in workloads:
        sw, aw = s[s.workload == w], a[a.workload == w]
        ca = common(aw, ["session"], "span", head)
        cl = common(aw, ["session"], "e2e_sum", head)
        think = (ca["fcfs"] - cl["fcfs"])
        out += [f"## {short[w]}", "",
                f"{len(ca)} agents. Under FCFS an agent's think time is {think.mean():,.0f} s on average "
                f"(median {think.median():,.0f} s), {100 * think.sum() / ca['fcfs'].sum():.0f}% of its time.", ""]
        out += table("Agent time (quota span)", ca, ["mean", "p50", "p90", "max"])
        out += table("Agent latency (sum of the quota's call e2e, no think time)", cl, ["mean", "p50", "p90", "max"])
        out += ["**Per-agent change vs FCFS, same agent:** share of agents whose latency is lower / higher by more "
                "than 1%, and the per-agent latency ratio to FCFS (p10 / median / p90 / worst).", "",
                "| policy | faster | slower | ratio p10 | median | p90 | worst |", "|---|---|---|---|---|---|---|"]
        for p in head[1:]:
            ratio = cl[p] / cl["fcfs"]
            out.append(f"| {name_of(p, extra_labels)} | {100 * (ratio < 0.99).mean():.0f}% | {100 * (ratio > 1.01).mean():.0f}% | "
                       f"{ratio.quantile(0.1):.3f} | {ratio.median():.3f} | {ratio.quantile(0.9):.3f} | {ratio.max():.3f} |")
        out.append("")
        cs = common(sw, ["trace_session"], "duration", head)
        cls = common(sw, ["trace_session"], "e2e_sum", head)
        if len(cs) >= 20:
            calls = common(sw, ["trace_session"], "calls", head)["fcfs"]
            out += [f"**Whole trace sessions that fit in a quota** ({len(cs)} sessions, {len(cs) / len(seeds):.1f} per seed, "
                    f"median {calls.median():.0f} calls: short sessions only). Session time, then session latency "
                    "(summed e2e):", ""]
            r1 = compare(cs, head, seeds, boot, ["mean", "p50", "p90"])
            r2 = compare(cls, head, seeds, boot, ["mean", "p50", "p90"])
            out += ["| policy | time mean | time p50 | time p90 | latency mean | latency p50 | latency p90 |",
                    "|---|---|---|---|---|---|---|"]
            for x, y in zip(r1.to_dict("records"), r2.to_dict("records")):
                out.append(f"| {name_of(x['policy'], extra_labels)} | " + " | ".join(fmt_cell(x, m) for m in ("mean", "p50", "p90"))
                           + " | " + " | ".join(fmt_cell(y, m) for m in ("mean", "p50", "p90")) + " |")
            out.append("")
        else:
            out += [f"Only {len(cs)} whole trace sessions fit in a quota under every policy listed, too few for a table.", ""]

    if every_policy:
        out += ["## Every policy: agent time and agent latency, mean / p50, change vs FCFS", "",
                "| policy | " + " | ".join(f"{short[w]} time | {short[w]} latency" for w in workloads) + " |",
                "|---|" + "---|---|" * len(workloads)]
        for p in [x for x in policies_all if x != "fcfs"]:
            cells = []
            for w in workloads:
                for value in ("span", "e2e_sum"):
                    c = common(a[a.workload == w], ["session"], value, ["fcfs", p])
                    cells.append("" if c.empty else
                                 f"{100 * (c[p].mean() / c.fcfs.mean() - 1):+.1f}% / {100 * (c[p].median() / c.fcfs.median() - 1):+.1f}%")
            out.append(f"| {name_of(p, extra_labels)} | " + " | ".join(cells) + " |")
        out.append("")
    open(path, "w").write("\n".join(out))
    print("\n".join(out))


def whole_sessions(run="sessions18"):
    """Appendix for a run scored on whole trace sessions (session_score_horizon):
    every scored call belongs to a session that started after the warm-up and
    finished within the horizon."""
    D = os.path.join(ROOT, run)
    # the run may be split over several processes (requests.csv, requests_b.csv, ...);
    # episodes are deterministic, so one written twice is kept once
    parts = [pd.read_csv(os.path.join(D, f)) for f in sorted(os.listdir(D))
             if f.startswith("requests") and f.endswith((".csv", ".csv.gz"))
             and not (f.endswith(".gz") and os.path.exists(os.path.join(D, f[:-3])))]
    seen, keep = set(), []
    for part in parts:
        episodes = part[["workload", "seed", "policy"]].apply(tuple, axis=1)
        new = ~episodes.isin(seen)
        keep.append(part[new])
        seen |= set(episodes[new])
    d = pd.concat(keep, ignore_index=True)
    d["session_calls"] = d.groupby(["workload", "seed", "policy", "trace_session"]).e2e.transform("size")
    d["think"] = np.nan
    s = session_table(d)
    s["max_ttft"] = d.groupby(["workload", "seed", "policy", "trace_session"]).ttft.max().to_numpy()
    s.to_csv(os.path.join(D, "sessions.csv"), index=False)
    seeds = np.sort(d.seed.unique())
    rng = np.random.default_rng(0)
    boot = rng.integers(0, len(seeds), size=(1000, len(seeds)))
    policies = [p for p in HEAD if p in set(d.policy)]
    workloads = [w for w in ("tracelab_c10_sessions", "freeinference_c10_sessions") if w in set(d.workload)]
    short = {"tracelab_c10_sessions": "TraceLab c10", "freeinference_c10_sessions": "FreeInference c10"}
    out = ["# Appendix: whole-session time at c10 (18 seeds, 4 h horizon)", "",
           "The per-agent quota in the main evaluation rarely holds a whole trace session (most calls are in sessions "
           "far longer than the 30-call quota), so this run scores whole sessions instead: each episode runs "
           "4 h of simulated time after the 600 s warm-up, and a session is scored when its first call arrives "
           "after the warm-up and its last call completes within the 4 h. Sessions still running at the horizon "
           "are censored, so the longest sessions are under-represented. Same eval traces, agents (10), think-time "
           "cap (600 s) and seeds as the final evaluation; only the scoring window differs.",
           "",
           "- **Session time:** first call's arrival to last call's completion.",
           "- **Session latency:** the sum of the session's call e2e. Think time is fixed by the trace, so session "
           "time = think time + session latency and only the latency depends on the policy.",
           "- **Worst TTFT:** the longest TTFT of any call in the session (how long the agent was ever stuck "
           "waiting for a first token).",
           "",
           "Policies are compared on the sessions complete under every policy listed, per seed (the same calls "
           "everywhere). Percentages are the change vs FCFS; brackets are 90% paired seed-bootstrap intervals; the "
           "max has no interval. Generated by `final_eval_sessions.py sessions18`; one row per (workload, seed, "
           "policy, complete session) in `sessions18/sessions.csv`.", ""]

    def common(t, value):
        w = t.pivot_table(index=["seed", "trace_session"], columns="policy", values=value)
        return w.dropna()[policies]

    for w in workloads:
        sw = s[s.workload == w]
        cs = common(sw, "duration")
        cl = common(sw, "e2e_sum")
        ct = common(sw, "max_ttft")
        calls = common(sw, "calls")["fcfs"]
        think = cs["fcfs"] - cl["fcfs"]
        n_by = sw.groupby("policy").size()
        from frontier.rl.train import load_config
        wc = {x.name: x for x in load_config(os.path.join(D, "config.yaml"), []).eval_workload_configs()}[w]
        # session sizes in the generated workload, without each agent's last
        # session (cut short when the workload's calls run out)
        sizes = []
        for seed in seeds:
            r = regenerate(wc, seed)
            r = r[~r.trace_session.isin(r.groupby("slot").trace_session.last().to_numpy())]
            sizes.append(r.trace_session.value_counts().to_numpy())
        all_calls = pd.Series(np.concatenate(sizes))
        weighted = np.median(np.repeat(all_calls.to_numpy(), all_calls.to_numpy()))
        out += [f"## {short[w]}", "",
                f"{len(cs)} sessions complete under every policy ({len(cs) / len(seeds):.1f} per seed); per policy "
                + ", ".join(f"{name_of(p, EXTRA)} {n_by.get(p, 0)}" for p in policies) + ". "
                f"Median {calls.median():.0f} calls per session (mean {calls.mean():.1f}, max {calls.max():.0f}); "
                f"think time is {100 * think.sum() / cs['fcfs'].sum():.0f}% of FCFS's session time. "
                f"**Censoring:** the workload's sessions have a median of {all_calls.median():.0f} calls (mean "
                f"{all_calls.mean():.0f}), but the long ones hold most of the calls: half of all calls are in "
                f"sessions of {weighted:.0f} calls or more. The scored sessions have a median of "
                f"{calls.median():.0f}: the 4 h window keeps short and medium sessions and loses most long ones, "
                f"which are scored only when they start early.", ""]
        for title_, t, ms in (("Session time", cs, ["mean", "p50", "p90", "p99", "max"]),
                              ("Session latency (summed e2e, no think time)", cl, ["mean", "p50", "p90", "p99", "max"]),
                              ("Worst TTFT in the session", ct, ["mean", "p50", "p90", "p99", "max"])):
            r = compare(t, policies, seeds, boot, ms)
            out += [f"**{title_}**", "", "| policy | " + " | ".join(ms) + " |", "|---|" + "---|" * len(ms)]
            for row in r.to_dict("records"):
                out.append(f"| {name_of(row['policy'], EXTRA)} | " + " | ".join(fmt_cell(row, m) for m in ms) + " |")
            out.append("")
        out += ["**Per-session change vs FCFS, same session:** share of sessions whose latency is lower / higher "
                "by more than 1%, and the per-session latency ratio to FCFS.", "",
                "| policy | faster | slower | ratio p10 | median | p90 | worst |", "|---|---|---|---|---|---|---|"]
        for p in policies[1:]:
            ratio = cl[p] / cl["fcfs"]
            out.append(f"| {name_of(p, EXTRA)} | {100 * (ratio < 0.99).mean():.0f}% | {100 * (ratio > 1.01).mean():.0f}% | "
                       f"{ratio.quantile(0.1):.3f} | {ratio.median():.3f} | {ratio.quantile(0.9):.3f} | {ratio.max():.3f} |")
        out.append("")
        # by session length: do long sessions gain or lose?
        bins = pd.qcut(calls, 3, labels=["short", "medium", "long"])
        out += ["**By session length** (thirds of the common sessions by number of calls): mean session latency, "
                "change vs FCFS.", "", "| policy | " + " | ".join(
                    f"{b} ({calls[bins == b].min():.0f}-{calls[bins == b].max():.0f} calls)" for b in bins.cat.categories) + " |",
                "|---|" + "---|" * 3]
        for p in policies:
            cells = []
            for b in bins.cat.categories:
                x = cl[bins == b]
                cells.append(f"{x[p].mean():,.0f} s" + ("" if p == "fcfs" else f" ({100 * (x[p].mean() / x.fcfs.mean() - 1):+.1f}%)"))
            out.append(f"| {name_of(p, EXTRA)} | " + " | ".join(cells) + " |")
        out.append("")
    open(os.path.join(D, "appendix_sessions.md"), "w").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        whole_sessions(sys.argv[1])
    else:
        main()
