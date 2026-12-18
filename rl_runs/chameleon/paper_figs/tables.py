"""LaTeX tables and appendix for the report, from out/stats/*.csv, into out/tex/.

    .venv/bin/python rl_runs/chameleon/paper_figs/tables.py

Uses only booktabs and core LaTeX (no multirow, siunitx or makecell). The two helper macros are
defined with \\providecommand at the top of each file, so pasting a table twice is harmless.
"""
import numpy as np
import pandas as pd
from data import POLICIES, NAMES, PPO, CPSJF, WL, OUT

S, T = OUT / "stats", OUT / "tex"
MACROS = r"""% Helpers for the tables below (core LaTeX + booktabs only).
% \vc{top}{bottom}: a value with a smaller second line under it.
\providecommand{\vc}[2]{\begin{tabular}[c]{@{}c@{}}#1\\[-2pt]{\scriptsize #2}\end{tabular}}
"""
MAIN = [p for p, _ in POLICIES]
VPOL = ["fcfs", "sjf_prefill_tokens", "sjf_prefill_tokens_age200", "sjf_prefill_tokens_rel30", PPO]


# ---------- number formatting ----------
def num(x, signed=False, dec=None):
    """A number in math mode, with a real minus sign and thousands separators."""
    if dec is None:
        a = abs(x)
        dec = 2 if a < 10 else (1 if a < 100 else 0)
    s = f"{x:+,.{dec}f}" if signed else f"{x:,.{dec}f}"
    s = s.replace(",", "{,}").replace("-", "-")
    return f"${s}$"


def secs(x):
    return num(x)


def pct(x, dec=1):
    """Fractional change -> signed percent."""
    return num(100 * x, signed=True, dec=dec) + r"\%"


def ci(lo, hi, dec=1):
    if np.isnan(lo):
        return ""
    return rf"[{num(100 * lo, True, dec)}, {num(100 * hi, True, dec)}]"


def chg_ci(r, dec=1):
    return pct(r.change, dec) + (r" " + ci(r.lo, r.hi, dec) if "lo" in r and not np.isnan(r.lo) else "")


def bold(s, on):
    # Times (mathptmx, as in the USENIX template) has no bold math font, so \boldmath does nothing:
    # set a bold cell's number in text mode instead
    if not on:
        return s
    return rf"\textbf{{{s.replace('$-', '$--').replace('$', '')}}}"


def name(p):
    n = NAMES[p]
    return r"\textbf{Ours (PPO)}" if p == PPO else n


def table(body, caption, label, cols, star=True, size=r"\footnotesize", note=None):
    env = "table*" if star else "table"
    out = [MACROS, rf"\begin{{{env}}}[t]", r"\centering", size, rf"\caption{{{caption}}}", rf"\label{{{label}}}",
           r"\setlength{\tabcolsep}{4pt}", rf"\begin{{tabular}}{{{cols}}}", r"\toprule", *body, r"\bottomrule",
           r"\end{tabular}"]
    if note:
        out += [r"\par\smallskip", rf"\parbox{{\linewidth}}{{\scriptsize {note}}}"]
    out += [rf"\end{{{env}}}", ""]
    return "\n".join(out)


def pick(df, **kw):
    for k, v in kw.items():
        df = df[df[k] == v]
    return df


def best(rows, key, lower=True):
    """The policy with the best point estimate among non-FCFS rows."""
    rows = {p: v for p, v in rows.items() if p != "fcfs"}
    return (min if lower else max)(rows, key=rows.get)


# ---------- simulator ----------
def latency_table(res, workloads, metric, label, policies, caption):
    stats = ["mean", "p50", "p95", "p99", "p100"]
    head = r"Policy & " + " & ".join(["Mean", "p50", "p95", "p99", r"p100 (worst)"]) + r" \\"
    body = [head, r"\midrule"]
    for k, wl in enumerate(workloads):
        if k:
            body.append(r"\midrule")
        body.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{WL[wl]}}}}} \\")
        r = pick(res, workload=wl).set_index(["policy", "stat"])
        bests = {st: best({p: r.loc[(p, st)].value for p in policies if p in r.index.get_level_values(0)}, st)
                 for st in stats}
        for p in policies:
            if p == CPSJF:
                body.append(r"\addlinespace[2pt]")
            cells = []
            for st in stats:
                x = r.loc[(p, st)]
                top = bold(secs(x.value) + r"\,s", p == bests[st] and p != CPSJF)
                if p == "fcfs":
                    cells.append(rf"\vc{{{top}}}{{(reference)}}")
                elif st == "p100":
                    cells.append(rf"\vc{{{top}}}{{{pct(x.change)}}}")
                else:
                    cells.append(rf"\vc{{{top}}}{{{chg_ci(x)}}}")
            body.append(name(p) + " & " + " & ".join(cells) + r" \\")
    return table(body, caption, label, "@{}l" + "c" * 5 + "@{}")


def system_table_main(sysr, workloads, label):
    cols = [("calls_per_min", "Calls/min"), ("hit_rate", "Hit rate"), ("preempted", "Preempted")]
    head1 = r"& " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{WL[w]}}}" for w in workloads) + r" \\"
    rules = " ".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(workloads)))
    head2 = "Policy & " + " & ".join(c for _ in workloads for _, c in cols) + r" \\"
    body = [head1, rules, head2, r"\midrule"]
    r = sysr.set_index(["workload", "policy", "stat"])
    bests = {(w, s): best({p: r.loc[(w, p, s)].value for p in MAIN}, s, lower=(s != "calls_per_min" and s != "hit_rate"))
             for w in workloads for s, _ in cols}
    for p in MAIN:
        cells = []
        for w in workloads:
            x = r.loc[(w, p, "calls_per_min")]
            top = bold(num(x.value), p == bests[(w, "calls_per_min")])
            cells.append(rf"\vc{{{top}}}{{{'(reference)' if p == 'fcfs' else chg_ci(x)}}}")
            for s in ("hit_rate", "preempted"):
                x = r.loc[(w, p, s)]
                cells.append(bold(num(x.value, dec=1) + r"\%", p == bests[(w, s)]))
        body.append(name(p) + " & " + " & ".join(cells) + r" \\")
    cap = (r"Throughput and prefix-cache behavior at c10 (18 seeds pooled). \emph{Calls/min} is scored calls over the "
           r"summed episode windows (first scored arrival to last scored completion), with the change vs.\ FCFS and its "
           r"95\% paired seed-bootstrap interval; output and prompt tokens/s move with it (Appendix~\ref{app:sim-c10}). "
           r"\emph{Hit rate}: cached prompt tokens over all prompt tokens, counted at each call's first admission. "
           r"\emph{Preempted}: share of calls preempted at least once. Bold: best point estimate.")
    return table(body, cap, label, "@{}l" + "ccc" * len(workloads) + "@{}")


def system_table_full(sysr, workloads, label, policies, caption):
    cols = [("calls_per_min", "Calls/min", None), ("output_tok_s", "Output tok/s", None),
            ("prompt_tok_s", "Prompt tok/s", 0), ("hit_rate", r"Hit rate (\%)", 1),
            ("uncached_m", r"Uncached (M tok)", 2), ("preempted", r"Preempted (\%)", 1), ("restarts", "Restarts/call", 3)]
    head = "Policy & " + " & ".join(c for _, c, _ in cols) + r" \\"
    body = [head, r"\midrule"]
    r = sysr.set_index(["workload", "policy", "stat"])
    for k, w in enumerate(workloads):
        if k:
            body.append(r"\midrule")
        body.append(rf"\multicolumn{{{len(cols) + 1}}}{{@{{}}l}}{{\textit{{{WL[w]}}}}} \\")
        for p in policies:
            if p == CPSJF:
                body.append(r"\addlinespace[2pt]")
            cells = []
            for s, _, dec in cols:
                x = r.loc[(w, p, s)]
                top = num(x.value, dec=dec)
                if p == "fcfs":
                    cells.append(rf"\vc{{{top}}}{{(reference)}}")
                elif s in ("calls_per_min", "output_tok_s", "prompt_tok_s"):
                    cells.append(rf"\vc{{{top}}}{{{chg_ci(x)}}}")
                else:
                    cells.append(rf"\vc{{{top}}}{{{pct(x.change)}}}")
            body.append(name(p) + " & " + " & ".join(cells) + r" \\")
    return table(body, caption, label, "@{}l" + "c" * len(cols) + "@{}").replace(
        r"\setlength{\tabcolsep}{4pt}", r"\setlength{\tabcolsep}{3.5pt}")


SESSION_LABEL = {"duration": "session time", "e2e_sum": "session latency (summed call E2E)",
                 "max_ttft": "worst TTFT in the session"}


def session_table(ses, metric, label, caption, stats=("mean", "p50", "p90", "p99", "p100"), star=True):
    """Traces as row blocks, statistics as columns (as in the latency tables)."""
    wls = ["tracelab_c10", "freeinference_c10"]
    pols = [p for p in MAIN if p in set(ses.policy)]
    labels = {"mean": "Mean", "p50": "p50", "p90": "p90", "p99": "p99", "p100": "Max"}
    body = ["Policy & " + " & ".join(labels[s] for s in stats) + r" \\", r"\midrule"]
    r = pick(ses, metric=metric).set_index(["workload", "policy", "stat"])
    for k, w in enumerate(wls):
        if k:
            body.append(r"\midrule")
        n = int(pick(ses, workload=w).n_sessions.iloc[0])
        body.append(rf"\multicolumn{{{len(stats) + 1}}}{{@{{}}l}}{{\textit{{{WL[w]}}} ({n} common sessions)}} \\")
        bests = {s: best({q: r.loc[(w, q, s)].value for q in pols}, s) for s in stats}
        for p in pols:
            cells = []
            for s in stats:
                x = r.loc[(w, p, s)]
                top = bold(num(x.value, dec=0 if x.value >= 100 else 1) + r"\,s", p == bests[s])
                if p == "fcfs":
                    cells.append(rf"\vc{{{top}}}{{(reference)}}")
                elif s == "p100":
                    cells.append(rf"\vc{{{top}}}{{{pct(x.change)}}}")
                else:
                    cells.append(rf"\vc{{{top}}}{{{chg_ci(x)}}}")
            body.append(name(p) + " & " + " & ".join(cells) + r" \\")
    return table(body, caption, label, "@{}l" + "c" * len(stats) + "@{}", star=star)


def session_length_table(bl, label):
    wls = ["tracelab_c10", "freeinference_c10"]
    thirds = ["short", "medium", "long"]
    pols = [p for p in MAIN if p in set(bl.policy)]
    r = bl.set_index(["workload", "policy", "third"])
    head1 = "& " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{WL[w]}}}" for w in wls) + r" \\"
    rules = r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}"
    head2 = "Policy & " + " & ".join(
        rf"{t.capitalize()} ({int(r.loc[(w, 'fcfs', t)].lo_calls)}--{int(r.loc[(w, 'fcfs', t)].hi_calls)} calls)"
        for w in wls for t in thirds) + r" \\"
    body = [head1, rules, head2, r"\midrule"]
    for p in pols:
        cells = []
        for w in wls:
            for t in thirds:
                x = r.loc[(w, p, t)]
                top = num(x["mean"], dec=0) + r"\,s"
                cells.append(rf"\vc{{{top}}}{{{'(ref.)' if p == 'fcfs' else pct(x.change)}}}")
        body.append(name(p) + " & " + " & ".join(cells) + r" \\")
    cap = (r"Mean session latency by session length at c10: the common sessions split into thirds by number of calls. "
           r"Long sessions reuse their prefix most and gain most from cache-aware ordering.")
    return table(body, cap, label, "@{}l" + "c" * 6 + "@{}", size=r"\scriptsize")


def cpsjf_table(e2e, ttft, sysr, vs, label):
    wls = ["tracelab_c10", "freeinference_c10"]
    pols = ["fcfs", CPSJF, PPO]
    head = (r"Policy & Mean E2E & p99 E2E & \vc{Worst}{TTFT} & \vc{Hit}{rate} \\")
    body = [head, r"\midrule"]
    for k, w in enumerate(wls):
        if k:
            body.append(r"\midrule")
        body.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{WL[w]}}}}} \\")
        e = pick(e2e, workload=w).set_index(["policy", "stat"])
        t = pick(ttft, workload=w).set_index(["policy", "stat"])
        h = pick(sysr, workload=w, stat="hit_rate").set_index("policy")
        for p in pols:
            cells = []
            for st in ("mean", "p99"):
                x = e.loc[(p, st)]
                cells.append(rf"\vc{{{secs(x.value)}\,s}}{{{'(ref.)' if p == 'fcfs' else pct(x.change) + ' ' + ci(x.lo, x.hi, 0)}}}")
            cells.append(num(t.loc[(p, "p100")].value, dec=0) + r"\,s")
            cells.append(num(h.loc[p].value, dec=1) + r"\%")
            body.append(("Cache-prot.\\ SJF" if p == CPSJF else name(p)) + " & " + " & ".join(cells) + r" \\")
        v = pick(vs, workload=w, policy=CPSJF).set_index("stat")
        body.append(r"\addlinespace[1pt]")
        body.append(r"\multicolumn{1}{@{}l}{\scriptsize Cache-prot.\ vs.\ ours} & "
                    + " & ".join(rf"{{\scriptsize {pct(v.loc[s].change)} {ci(v.loc[s].lo, v.loc[s].hi, 0)}}}" for s in ("mean", "p99")) + r" & & \\")
    cap = (r"Cache-protecting SJF, the rule distilled from our policy's decisions, against our policy and FCFS at c10 "
           r"(18 seeds). It ranks first the waiting request with the most idle cached KV blocks, then orders the rest "
           r"by uncached-prompt SJF. Its first choice matches our policy's at 99.7--99.9\% of the scheduler steps where "
           r"the order can change the batch. Brackets: 95\% paired seed-bootstrap intervals; the last row of each block is "
           r"cache-protecting SJF relative to our policy (negative: cache-protecting SJF is faster).")
    return table(body, cap, label, "@{}lcccc@{}", star=False, size=r"\scriptsize").replace(
        r"\setlength{\tabcolsep}{4pt}", r"\setlength{\tabcolsep}{3pt}")


# ---------- real vLLM ----------
def vllm_latency_table(lat, agent, label, source="vLLM", caption=None):
    wls = ["tracelab_c10", "freeinference_c10"]
    cols = [("e2e", "mean", "Mean"), ("e2e", "p50", "p50"), ("e2e", "p95", "p95"), ("e2e", "p99", "p99"),
            ("ttft", "p50", "p50"), ("ttft", "p99", "p99"), ("ttft", "p100", "Worst"),
            ("agent", "mean", "Mean"), ("agent", "p50", "p50")]
    head1 = (r"& \multicolumn{4}{c}{E2E latency} & \multicolumn{3}{c}{TTFT} & \multicolumn{2}{c}{Agent time} \\")
    rules = r"\cmidrule(lr){2-5} \cmidrule(lr){6-8} \cmidrule(lr){9-10}"
    head2 = "Policy & " + " & ".join(c for _, _, c in cols) + r" \\"
    body = [head1, rules, head2, r"\midrule"]
    L = pick(lat, source=source, seed="all").set_index(["workload", "metric", "policy", "stat"])
    A = pick(agent, source=source, seed="all", metric="duration").set_index(["workload", "policy", "stat"])
    for k, w in enumerate(wls):
        if k:
            body.append(r"\midrule")
        body.append(rf"\multicolumn{{10}}{{@{{}}l}}{{\textit{{{WL[w]}}}}} \\")
        def get(m, st, p):
            return A.loc[(w, p, st)] if m == "agent" else L.loc[(w, m, p, st)]
        bests = {(m, st): best({p: get(m, st, p).value for p in VPOL}, st) for m, st, _ in cols}
        for p in VPOL:
            cells = []
            for m, st, _ in cols:
                x = get(m, st, p)
                top = bold(num(x.value, dec=0 if x.value >= 100 else None) + r"\,s", p == bests[(m, st)])
                cells.append(rf"\vc{{{top}}}{{{'(ref.)' if p == 'fcfs' else pct(x.change)}}}")
            body.append(name(p) + " & " + " & ".join(cells) + r" \\")
    cap = caption or (
        r"Real vLLM 0.10.2 on an A100 80\,GB serving Llama-3.1-8B-Instruct, c10, pooled over 3 seeds "
        r"(900 scored calls per policy). Each cell: the value, then the change vs.\ FCFS. \emph{Agent time}: one "
        r"agent's 30 scored calls, first arrival to last completion (30 agents per workload); whole sessions were not "
        r"replayed on the GPU. Three seeds are too few for bootstrap intervals; Figure~\ref{fig:vllm-seeds} and "
        r"Appendix~\ref{app:vllm} give each seed. Bold: best point estimate.")
    return table(body, cap, label, "@{}l" + "c" * 9 + "@{}", size=r"\scriptsize")


def vllm_system_table(sysr, label, caption=None):
    wls = ["tracelab_c10", "freeinference_c10"]
    head1 = r"& \multicolumn{2}{c}{Hit rate} & \multicolumn{2}{c}{Preempted} & \multicolumn{2}{c}{Calls/min vs.\ FCFS} \\"
    rules = r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}"
    head2 = r"Policy & vLLM & Frontier & vLLM & Frontier & vLLM & Frontier \\"
    body = [head1, rules, head2, r"\midrule"]
    r = pick(sysr, seed="all").set_index(["workload", "source", "policy", "stat"])
    for k, w in enumerate(wls):
        if k:
            body.append(r"\midrule")
        body.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{WL[w]}}}}} \\")
        for p in VPOL:
            cells = []
            for s in ("hit_rate", "preempted"):
                for src in ("vLLM", "Frontier"):
                    cells.append(num(r.loc[(w, src, p, s)].value, dec=1) + r"\%")
            for src in ("vLLM", "Frontier"):
                x = r.loc[(w, src, p, "calls_per_min")]
                cells.append(num(x.value) if p == "fcfs" else pct(x.change))
            body.append(name(p) + " & " + " & ".join(cells) + r" \\")
    cap = caption or (
        r"Prefix-cache hit rate, share of calls preempted at least once, and throughput on real vLLM next to the "
        r"Frontier simulator on the same three seeds (c10, pooled). FCFS's calls/min are absolute; the other rows are the "
        r"change vs.\ FCFS on the same system.")
    return table(body, cap, label, "@{}l" + "c" * 6 + "@{}", star=False, size=r"\scriptsize")


OVH_NAMES = {"FCFS": "FCFS (no model)", "plain SJF": "SJF", "age200": "SJF + aging", "rel30": "Relative aging",
             "PPO (pure e2e+1h @20)": r"\textbf{Ours (PPO)}"}


def overhead_table(o, label, all_policies=False):
    if not all_policies:
        o = o[o.policy.isin(["FCFS", "PPO (pure e2e+1h @20)"])]
    short = {"tracelab_c10": "TL c10", "freeinference_c10": "FI c10"}
    body = [r"Trace & Hook & \vc{ms per call}{mean / p99} & \vc{Amortized}{ms/step} & \vc{Share of}{wall time} \\",
            r"\midrule"]
    for _, x in o.iterrows():
        hook = OVH_NAMES[x.policy]
        body.append(rf"{short[x.workload]} & {hook} & {num(x.call_ms_mean)} / {num(x.call_ms_p99)} & "
                    rf"{num(x.amortized_ms)} & {num(x.pct_wall, dec=2)}\% \\")
    cap = (r"Cost of the scheduling hook in real vLLM, measured in the engine-core process (CPU, PyTorch, unbatched). "
           r"\emph{FCFS} runs the same hook (queue order, prefix-cache lookups, skip check) with no model, so the "
           r"difference is the policy network's cost. \emph{Amortized}: total hook time over every scheduler step with a "
           r"non-empty queue. The median gap between those steps is 46--50\,ms. TL: TraceLab; FI: FreeInference.")
    return table(body, cap, label, "@{}llccc@{}", star=False, size=r"\scriptsize")


def vllm_seed_tables(lat, agent, sysr):
    """Three appendix tables: per-seed latency, agent time, and cache, both sources."""
    wls = ["tracelab_c10", "freeinference_c10"]
    seeds = sorted(s for s in lat.seed.unique() if s != "all")
    out = []
    # latency
    L = lat[lat.seed != "all"].set_index(["workload", "source", "seed", "policy", "metric", "stat"])
    head1 = (r"& & \multicolumn{3}{c}{Real vLLM} & \multicolumn{3}{c}{Frontier} \\")
    rules = r"\cmidrule(lr){3-5} \cmidrule(lr){6-8}"
    head2 = r"Seed & Policy & Mean E2E & p50 E2E & p99 E2E & Mean E2E & p50 E2E & p99 E2E \\"
    for w in wls:
        body = [head1, rules, head2, r"\midrule"]
        for i, sd in enumerate(seeds):
            if i:
                body.append(r"\midrule")
            for j, p in enumerate(VPOL):
                cells = []
                for src in ("vLLM", "Frontier"):
                    for st in ("mean", "p50", "p99"):
                        x = L.loc[(w, src, sd, p, "e2e", st)]
                        top = num(x.value, dec=0 if x.value >= 100 else 1) + r"\,s"
                        cells.append(rf"\vc{{{top}}}{{{'(ref.)' if p == 'fcfs' else pct(x.change)}}}")
                body.append((str(i + 1) if j == 0 else "") + " & " + name(p) + " & " + " & ".join(cells) + r" \\")
        cap = (rf"Per-seed E2E latency on real vLLM and in Frontier, {WL[w]} (300 scored calls per seed and policy). "
               r"Each cell: the value, then the change vs.\ FCFS on the same seed and system.")
        out.append(table(body, cap, f"tab:vllm-seed-e2e-{w.split('_')[0]}", "@{}cl" + "c" * 6 + "@{}", star=False,
                         size=r"\scriptsize"))
    # agent time
    A = agent[agent.seed != "all"].set_index(["workload", "source", "seed", "policy", "metric", "stat"])
    head1 = r"& & \multicolumn{3}{c}{Real vLLM} & \multicolumn{3}{c}{Frontier} \\"
    head2 = r"Seed & Policy & Mean & p50 & Max & Mean & p50 & Max \\"
    for w in wls:
        body = [head1, rules, head2, r"\midrule"]
        for i, sd in enumerate(seeds):
            if i:
                body.append(r"\midrule")
            for j, p in enumerate(VPOL):
                cells = []
                for src in ("vLLM", "Frontier"):
                    for st in ("mean", "p50", "p100"):
                        x = A.loc[(w, src, sd, p, "duration", st)]
                        cells.append(rf"\vc{{{num(x.value, dec=0)}\,s}}{{{'(ref.)' if p == 'fcfs' else pct(x.change)}}}")
                body.append((str(i + 1) if j == 0 else "") + " & " + name(p) + " & " + " & ".join(cells) + r" \\")
        cap = (rf"Per-seed agent time on real vLLM and in Frontier, {WL[w]}: each of the seed's 10 agents' 30 scored "
               r"calls, first arrival to last completion, so p50 and max are over 10 agents.")
        out.append(table(body, cap, f"tab:vllm-seed-agent-{w.split('_')[0]}", "@{}cl" + "c" * 6 + "@{}", star=False,
                         size=r"\scriptsize"))
    # cache
    R = sysr[sysr.seed != "all"].set_index(["workload", "source", "seed", "policy", "stat"])
    head1 = (r"& & \multicolumn{2}{c}{Hit rate} & \multicolumn{2}{c}{Preempted} & \multicolumn{2}{c}{Calls/min} \\")
    rules2 = r"\cmidrule(lr){3-4} \cmidrule(lr){5-6} \cmidrule(lr){7-8}"
    head2 = r"Seed & Policy & vLLM & Frontier & vLLM & Frontier & vLLM & Frontier \\"
    body = [head1, rules2, head2, r"\midrule"]
    for k, w in enumerate(wls):
        if k:
            body.append(r"\midrule")
        body.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\textit{{{WL[w]}}}}} \\")
        for i, sd in enumerate(seeds):
            if i:
                body.append(r"\addlinespace[3pt]")
            for j, p in enumerate(VPOL):
                cells = []
                for s in ("hit_rate", "preempted"):
                    for src in ("vLLM", "Frontier"):
                        cells.append(num(R.loc[(w, src, sd, p, s)].value, dec=1) + r"\%")
                for src in ("vLLM", "Frontier"):
                    cells.append(num(R.loc[(w, src, sd, p, "calls_per_min")].value))
                body.append((str(i + 1) if j == 0 else "") + " & " + name(p) + " & " + " & ".join(cells) + r" \\")
    cap = r"Per-seed prefix-cache hit rate, share of calls preempted, and throughput on real vLLM and in Frontier (c10)."
    out.append(table(body, cap, "tab:vllm-seed-cache", "@{}cl" + "c" * 6 + "@{}", star=False, size=r"\scriptsize"))
    return out


def figure(name, caption, label, star=True, width=None):
    env = "figure*" if star else "figure"
    w = width or (r"\textwidth" if star else r"\columnwidth")
    return "\n".join([rf"\begin{{{env}}}[t]", r"\centering", rf"\includegraphics[width={w}]{{figures/{name}.pdf}}",
                      rf"\caption{{{caption}}}", rf"\label{{{label}}}", rf"\end{{{env}}}", ""])


BOOT_NOTE = (r"Intervals are 95\% paired seed bootstraps (2{,}000 resamples): the 18 evaluation seeds are resampled with "
             r"replacement, the drawn seeds' calls are pooled, and the policy's statistic and FCFS's are recomputed on the "
             r"same draw. The seed, not the call, is the resampling unit, because calls in one episode share sessions, "
             r"arrival order and cache state. The worst call (p100) has no interval: a bootstrap of a maximum is not "
             r"informative.")


def main():
    T.mkdir(parents=True, exist_ok=True)
    e2e, ttft = pd.read_csv(S / "sim_e2e.csv"), pd.read_csv(S / "sim_ttft.csv")
    sysr = pd.read_csv(S / "sim_system.csv")
    vs = pd.read_csv(S / "cpsjf_vs_ppo.csv")
    lat, agent = pd.read_csv(S / "vllm_latency.csv"), pd.read_csv(S / "vllm_agent.csv")
    vsys, ovh = pd.read_csv(S / "vllm_system.csv"), pd.read_csv(S / "vllm_overhead.csv")
    ses = pd.read_csv(S / "sessions.csv") if (S / "sessions.csv").exists() else None
    bl = pd.read_csv(S / "sessions_by_length.csv") if (S / "sessions_by_length.csv").exists() else None
    c10, c8 = ["tracelab_c10", "freeinference_c10"], ["tracelab_c8", "freeinference_c8"]
    have_c8 = set(c8) <= set(e2e.workload)

    # ---------------- figures for the main text ----------------
    figs = ["% ===== Figures for the main text. Copy the PDFs in figures/ into the report's figures/ folder. =====", "",
            "% --- Section 4.4 Simulator Results: per-call E2E latency (the headline figure) ---",
            figure("fig_e2e_c10", r"Per-call E2E latency at c10, change vs.\ FCFS (18 seeds pooled; 5{,}400 calls per "
                   r"policy and trace). Dots are pooled values, bars are 95\% paired seed-bootstrap intervals; panel titles "
                   r"give FCFS's absolute value. The right panel gives the slowest call in seconds.", "fig:e2e-c10"),
            "% --- Section 4.4: TTFT. Pair it with the CCDF below: p50/p95 improve, the tail above ~p98 does not ---",
            figure("fig_ttft_c10", r"Time to first token (TTFT) at c10, change vs.\ FCFS, as in Figure~\ref{fig:e2e-c10}. "
                   r"Every reordering policy improves mean and p95 TTFT; the cost is in p99 and the worst call (right "
                   r"panel, log scale).", "fig:ttft-c10"),
            "% --- Section 4.4 or 4.2 (the TTFT/E2E tradeoff): where the TTFT tail is paid ---",
            figure("fig_ttft_ccdf_c10", r"TTFT tail at c10: the share of calls whose TTFT is at least $x$ (log--log, 18 "
                   r"seeds pooled). The reordering policies beat FCFS up to about p98, then cross it: a small set of large, "
                   r"cache-cold prompts waits longer than FCFS's worst call. Relative aging and LPM + aging have the "
                   r"shortest tails among the reordering policies.", "fig:ttft-ccdf-c10"),
            "% --- Section 4.1 Baselines (or 4.4): one-glance summary of the E2E vs. starvation tradeoff. Column width. ---",
            figure("fig_tradeoff_c10", r"The E2E--starvation tradeoff at c10. Each policy's mean E2E change vs.\ FCFS "
                   r"(bar: 95\% interval) against its worst TTFT. Lower left is better.", "fig:tradeoff-c10", star=False),
            "% --- Section 4.5 Validation on vLLM: sim-to-real agreement ---",
            figure("fig_vllm_vs_frontier", r"Real vLLM (filled) and the Frontier simulator (hollow) on the same three "
                   r"seeds, c10: change vs.\ FCFS for each policy. The learned policy, trained only in the simulator, "
                   r"keeps its E2E gains on the GPU, and both systems agree on where each heuristic gains and loses.",
                   "fig:vllm-vs-sim"),
            "% --- Section 4.5: seed-to-seed spread on real vLLM (with 3 seeds, show every seed instead of an interval) ---",
            figure("fig_vllm_per_seed", r"Real vLLM, change vs.\ FCFS for each of the three seeds (hollow markers) and "
                   r"pooled over all three (diamond). Agent time: one agent's 30 scored calls, first arrival to last "
                   r"completion.", "fig:vllm-seeds"),
            ]
    (T / "main_figures.tex").write_text("\n".join(figs))

    # ---------------- tables for the main text ----------------
    tabs = ["% ===== Tables for the main text =====", "",
            "% --- Section 4.4 Simulator Results: throughput and cache, right after the latency figures ---",
            system_table_main(pick(sysr, policy=None) if False else sysr[sysr.policy.isin(MAIN)], c10, "tab:system-c10")]
    if ses is not None:
        tabs += ["% --- Section 4.4: whole-session time (session time includes the trace's fixed think time) ---",
                 session_table(ses, "duration", "tab:sessions-c10",
                               r"Whole-session time at c10: a session's first call arrival to its last call's completion, "
                               r"think time included (18 seeds; sessions that start after the warm-up and finish within "
                               r"4\,h of simulated time, compared on the sessions complete under every policy). Each cell: "
                               r"the value, then the change vs.\ FCFS with its 95\% paired seed-bootstrap interval. The "
                               r"window under-represents the longest sessions, which gain most "
                               r"(Appendix~\ref{app:sessions}). Bold: best point estimate.",
                               stats=("mean", "p50", "p90", "p99"))]
    tabs += ["% --- Section 4.5 Validation on vLLM: pooled latency and agent time ---",
             vllm_latency_table(lat, agent, "tab:vllm-latency"),
             "% --- Section 4.5: pooled cache behavior and throughput, real vLLM next to the simulator ---",
             vllm_system_table(vsys, "tab:vllm-system"),
             "% --- Section 4.5 Validation on vLLM (the 'overhead + amortization' note): cost of the policy call ---",
             overhead_table(ovh, "tab:overhead"),
             "% --- Section 4.6 What Is the Model Learning?: the distilled rule against our policy ---",
             cpsjf_table(e2e, ttft, sysr, vs, "tab:cpsjf")]
    (T / "main_tables.tex").write_text("\n".join(tabs))

    # ---------------- appendix ----------------
    app = ["% ===== Appendix sections. Paste after the existing Training Process section (still in \\onecolumn). =====",
           MACROS, r"\clearpage",
           r"\section{Simulator Results at c10: Full Tables}", r"\label{app:sim-c10}", "",
           r"These tables back Figures~\ref{fig:e2e-c10}--\ref{fig:tradeoff-c10} and Table~\ref{tab:system-c10}. "
           r"All numbers pool the scored calls of the 18 evaluation seeds (5{,}400 calls per policy and trace). " + BOOT_NOTE
           + r" Cache-protecting SJF (Section~4.6) is listed last for reference.", "",
           latency_table(e2e, c10, "e2e", "tab:app-e2e-c10", MAIN + [CPSJF],
                         r"Per-call E2E latency at c10. Each cell: the value, then the change vs.\ FCFS with its 95\% "
                         r"paired seed-bootstrap interval (p100: change only). Bold: best point estimate."),
           latency_table(ttft, c10, "ttft", "tab:app-ttft-c10", MAIN + [CPSJF],
                         r"Per-call TTFT at c10, as in Table~\ref{tab:app-e2e-c10}."),
           system_table_full(sysr, c10, "tab:app-system-c10", MAIN + [CPSJF],
                             r"Throughput and cache behavior at c10. Rates are scored work over the summed episode "
                             r"windows (first scored arrival to last scored completion). Throughput cells carry the change "
                             r"vs.\ FCFS with its 95\% interval; the cache columns carry the change only. \emph{Uncached}: "
                             r"prompt tokens not found in the prefix cache at first admission, per episode (recompute after "
                             r"preemption excluded). \emph{Restarts/call}: preemptions per scored call. The workloads are "
                             r"closed-loop, so a policy raises throughput only by finishing the same calls sooner."),
           r"\clearpage"]
    if ses is not None:
        app += [r"\section{Whole Sessions}", r"\label{app:sessions}", "",
                r"The main evaluation scores a fixed quota of 30 calls per agent, which rarely covers a whole trace "
                r"session. For Table~\ref{tab:sessions-c10} we rerun the same seeds, traces, agents and think-time cap "
                r"and score whole sessions instead: each episode runs 4\,h of simulated time after the 10-minute warm-up, "
                r"and a session is scored when its first call arrives after the warm-up and its last call completes within "
                r"the 4\,h. Policies are compared on the sessions complete under every policy, per seed, so every policy "
                r"serves the same calls. The window keeps short and medium sessions and loses most long ones (half of all "
                r"trace calls are in sessions of 75 (TraceLab) or 100 (FreeInference) calls or more), and long sessions "
                r"gain most (Table~\ref{tab:app-session-length}), so these numbers probably understate the gain. "
                r"\emph{Session time} includes the trace's think time, which no policy can change; \emph{session latency} "
                r"is the sum of the session's call E2E latencies, the part the scheduler controls. " + BOOT_NOTE, "",
                session_table(ses, "duration", "tab:app-session-time",
                              r"Whole-session time (first arrival to last completion, think time included) at c10."),
                session_table(ses, "e2e_sum", "tab:app-session-latency",
                              r"Whole-session latency (sum of the session's call E2E latencies, no think time) at c10."),
                session_table(ses, "max_ttft", "tab:app-session-ttft",
                              r"Worst TTFT in each session at c10: the longest any agent waited for a first token "
                              r"within one session."),
                session_length_table(bl, "tab:app-session-length"), r"\clearpage"]
    if have_c8:
        app += [r"\section{Light Load (c8)}", r"\label{app:c8}", "",
                r"At 8 concurrent agents the KV cache holds most of every active agent's prefix, so the order of admission "
                r"matters much less: every policy is within a few percent of FCFS on median E2E latency. Same seeds, "
                r"methods and intervals as at c10 (5{,}472 scored calls per policy and trace). Whole sessions were scored "
                r"at c10 only.", "",
                figure("fig_e2e_c8", r"Per-call E2E latency at c8, change vs.\ FCFS, as in Figure~\ref{fig:e2e-c10}.",
                       "fig:e2e-c8"),
                figure("fig_ttft_c8", r"Per-call TTFT at c8, change vs.\ FCFS, as in Figure~\ref{fig:ttft-c10}.",
                       "fig:ttft-c8"),
                figure("fig_ttft_ccdf_c8", r"TTFT tail at c8, as in Figure~\ref{fig:ttft-ccdf-c10}.", "fig:ttft-ccdf-c8"),
                latency_table(e2e, c8, "e2e", "tab:app-e2e-c8", MAIN + [CPSJF],
                              r"Per-call E2E latency at c8, as in Table~\ref{tab:app-e2e-c10}."),
                latency_table(ttft, c8, "ttft", "tab:app-ttft-c8", MAIN + [CPSJF],
                              r"Per-call TTFT at c8, as in Table~\ref{tab:app-e2e-c10}.")]
        if set(c8) <= set(sysr.workload):
            app += [system_table_full(sysr, c8, "tab:app-system-c8", MAIN + [CPSJF],
                                      r"Throughput and cache behavior at c8, as in Table~\ref{tab:app-system-c10}.")]
        else:
            app += ["% (c8 throughput/cache table: added once the c8 first-admission hit-rate rerun finishes)"]
        app += [r"\clearpage"]
    app += [r"\section{Real vLLM: Full Tables}", r"\label{app:vllm}", "",
            r"Thirty real-vLLM runs: two traces (TraceLab and FreeInference at c10) $\times$ three seeds $\times$ five "
            r"policies, on an A100 80\,GB with vLLM 0.10.2 serving Llama-3.1-8B-Instruct. The Frontier rows replay the "
            r"same seeds and policies in the simulator. Nine of the 9{,}000 scored calls failed client-side before reaching "
            r"the server (a closed keep-alive connection) and are excluded. Three seeds are too few for bootstrap "
            r"intervals, so each seed is listed instead.", "",
            vllm_latency_table(lat, agent, "tab:app-vllm-frontier", source="Frontier",
                               caption=r"The Frontier simulator on the same three seeds as Table~\ref{tab:vllm-latency}, "
                                       r"for comparison. Each cell: the value, then the change vs.\ FCFS."),
            *vllm_seed_tables(lat, agent, vsys),
            overhead_table(ovh, "tab:app-overhead", all_policies=True)]
    # in \onecolumn, [t] floats drift above their section heading; keep them in place
    text = "\n".join(app).replace(r"\begin{table*}[t]", r"\begin{table*}[!ht]").replace(
        r"\begin{table}[t]", r"\begin{table}[!ht]").replace(r"\begin{figure*}[t]", r"\begin{figure*}[!ht]")
    (T / "appendix.tex").write_text(text)
    print("tex in", T)


if __name__ == "__main__":
    main()
