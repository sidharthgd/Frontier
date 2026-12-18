"""Report figures, from out/stats/*.csv, into out/figures/*.pdf (+ .png previews).

    .venv/bin/python rl_runs/chameleon/paper_figs/figures.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from data import POLICIES, NAMES, PPO, WL, OUT

S, F = OUT / "stats", OUT / "figures"
OURS, BASE, REF = "#257de0", "#5f5f5f", "#191919"
GRID, TXT, SUB, AXIS = "#e6e6e6", "#191919", "#666666", "#9a9a9a"
# CCDF lines: reference palette slots, ours in slot 1, FCFS in text ink
LINE = {"fcfs": REF, "sjf_prefill_tokens": "#f47230", "sjf_prefill_tokens_age200": "#00b894",
        "sjf_prefill_tokens_rel30": "#f2a600", "lpm": "#ee7fac", "lpm_age200": "#6a4ce2", PPO: OURS}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": TXT,
    "xtick.color": SUB, "ytick.color": TXT, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 0, "xtick.labelsize": 6.8, "ytick.labelsize": 7.2,
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.titlesize": 7.5, "legend.fontsize": 6.8, "legend.frameon": False})
STAT_LABEL = {"mean": "Mean", "p50": "p50", "p90": "p90", "p95": "p95", "p99": "p99", "p100": "p100"}


def secs(v):
    if v < 1:
        return f"{v:.2f} s"
    return f"{v:.2f} s" if v < 10 else (f"{v:,.0f} s" if v >= 100 else f"{v:.1f} s")


def clean(ax, left=False):
    for s in ("top", "right") + (() if left else ("left",)):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def pct_axis(ax, n=4):
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%" if round(v) else "0")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(n, steps=[1, 2, 2.5, 5, 10]))


def save(fig, name):
    F.mkdir(parents=True, exist_ok=True)
    fig.savefig(F / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(F / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def forest(res, workloads, stats, name, metric, policies=None, worst=True, worst_log=True):
    """% change vs FCFS (dot) with the 95% paired seed-bootstrap interval (bar), one panel per
    statistic; a last panel gives the worst call (p100) in seconds, where no interval is meaningful."""
    pols = [p for p in (policies or [p for p, _ in POLICIES]) if p != "fcfs"]
    ncol = len(stats) + int(worst)
    fig, axes = plt.subplots(len(workloads), ncol, figsize=(7.0, 0.32 + len(workloads) * (0.135 * len(pols) + 0.42)),
                             sharey=True, squeeze=False,
                             gridspec_kw=dict(width_ratios=[1] * len(stats) + ([1.15] if worst else [])))
    ys = np.arange(len(pols))[::-1]
    for i, wl in enumerate(workloads):
        for j, st in enumerate(stats):
            ax = axes[i, j]
            r = res[(res.workload == wl) & (res.stat == st)].set_index("policy")
            ax.axvline(0, color=AXIS, lw=0.7, zorder=1)
            for y, p in zip(ys, pols):
                c = OURS if p == PPO else BASE
                ax.plot([r.at[p, "lo"] * 100, r.at[p, "hi"] * 100], [y, y], color=c, lw=1.3, solid_capstyle="round", zorder=2)
                ax.plot(r.at[p, "change"] * 100, y, "o", ms=3.8, color=c, mec="white", mew=0.5, zorder=3)
            lo = min(r.loc[pols, "lo"].min(), 0) * 100; hi = max(r.loc[pols, "hi"].max(), 0) * 100
            pad = 0.07 * (hi - lo); ax.set_xlim(lo - pad, hi + pad)
            pct_axis(ax); clean(ax)
            ax.set_title(f"{STAT_LABEL[st]} (FCFS {secs(r.at['fcfs', 'value'])})", color=TXT, pad=2.5)
        if worst:
            ax = axes[i, -1]
            r = res[(res.workload == wl) & (res.stat == "p100")].set_index("policy")
            f = r.at["fcfs", "value"]
            ax.axvline(f, color=AXIS, lw=0.7, ls=(0, (2, 1.5)), zorder=1)
            for y, p in zip(ys, pols):
                c = OURS if p == PPO else BASE
                v = r.at[p, "value"]
                ax.plot([f, v], [y, y], color=c, lw=0.6, alpha=0.5, zorder=1)
                ax.plot(v, y, "D", ms=3.2, color=c, mec="white", mew=0.5, zorder=3)
                left = v < f  # label on the side away from the FCFS line
                ax.annotate(f"{v:,.0f}", (v, y), xytext=(-4 if left else 4, 0), textcoords="offset points",
                            va="center", ha="right" if left else "left", fontsize=6.2, color=TXT)
            vals = r.loc[pols, "value"]
            if worst_log:
                ax.set_xscale("log")
                ax.set_xlim(min(vals.min(), f) / 1.6, max(vals.max(), f) * 2.4)
                ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([100, 300, 1000, 3000]))
            else:
                lo, hi = min(vals.min(), f), max(vals.max(), f)
                ax.set_xlim(lo - 0.35 * (hi - lo), hi + 0.3 * (hi - lo))
                ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
            ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            clean(ax)
            ax.set_title(f"Worst call, s (FCFS {f:,.0f})", color=TXT, pad=2.5)
        axes[i, 0].set_yticks(ys, [NAMES[p] for p in pols])
        for t, p in zip(axes[i, 0].get_yticklabels(), pols):
            if p == PPO:
                t.set_fontweight("bold"); t.set_color(OURS)
        axes[i, 0].annotate(WL[wl], xy=(0, 1), xycoords="axes fraction", xytext=(-68, 11.5), textcoords="offset points",
                            fontsize=8, fontweight="bold", color=TXT)
    fig.tight_layout(h_pad=1.3, w_pad=0.5)
    fig.text(0.5, -0.012, f"{metric} change vs. FCFS: dot = pooled value, bar = 95% paired seed-bootstrap interval "
             f"(18 seeds). Left of 0 is faster. Worst-call panel: absolute seconds{', log scale' if worst_log else ''}; dashed line = FCFS.",
             ha="center", va="top", fontsize=6.6, color=SUB)
    save(fig, name)


def ccdf(calls, workloads, name, metric="ttft", xmin=5, stacked=False):
    # stacked: one column wide, one trace per row (main paper); else side by side, full width
    if stacked:
        fig, axes = plt.subplots(len(workloads), 1, figsize=(3.4, 4.1), sharex=True)
    else:
        fig, axes = plt.subplots(1, len(workloads), figsize=(7.0, 2.05), sharey=True)
    for ax, wl in zip(axes, workloads):
        g = calls[calls.workload == wl]
        for p, _ in POLICIES:
            x = np.sort(g[g.policy == p][metric].to_numpy())
            n = len(x)
            surv = 1 - np.arange(n) / n  # share of calls with value >= x
            ax.step(x, surv, where="post", color=LINE[p], lw=1.6 if p == PPO else 1.0,
                    ls=(0, (3, 1.5)) if p == "fcfs" else "-", zorder=3 if p == PPO else 2)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(xmin, (calls if stacked else g)[metric].max() * 1.3); ax.set_ylim(0.8 / n, 0.5)
        for q, lab in ((0.05, "p95"), (0.01, "p99"), (0.001, "p99.9")):
            ax.axhline(q, color=GRID, lw=0.6, zorder=0)
            ax.annotate(lab, (1, q), xycoords=("axes fraction", "data"), xytext=(2, 0), textcoords="offset points",
                        va="center", fontsize=6, color=SUB)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=2.5, color=AXIS)
        ax.set_title(WL[wl], fontweight="bold", color=TXT, pad=3)
        if stacked:
            ax.set_ylabel("Share of calls\nat least this slow", color=TXT)
        else:
            ax.set_xlabel(f"{'TTFT' if metric == 'ttft' else 'E2E latency'} (s, log scale)", color=TXT)
    if stacked:
        axes[-1].set_xlabel(f"{'TTFT' if metric == 'ttft' else 'E2E latency'} (s, log scale)", color=TXT)
    else:
        axes[0].set_ylabel("Share of calls at least this slow", color=TXT)
    handles = [Line2D([], [], color=LINE[p], lw=1.6 if p == PPO else 1.0, ls=(0, (3, 1.5)) if p == "fcfs" else "-")
               for p, _ in POLICIES]
    if stacked:
        fig.legend(handles, [n for _, n in POLICIES], ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.01),
                   handlelength=2.0, columnspacing=1.0, fontsize=6.5)
        fig.tight_layout(rect=(0, 0.085, 1, 1), h_pad=1.2)
    else:
        fig.legend(handles, [n for _, n in POLICIES], ncol=7, loc="lower center", bbox_to_anchor=(0.5, -0.02),
                   handlelength=2.2, columnspacing=1.2)
        fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=2.5)
    save(fig, name)


# hand-placed label offsets (points) so names don't collide; keyed by (workload, policy)
TRADE_OFF = {
    ("tracelab_c10", "lpm"): (-5, 2, "right", "bottom"), ("tracelab_c10", PPO): (-5, -2, "right", "top"),
    ("tracelab_c10", "sjf_prefill_tokens_age200"): (3, 4, "left", "bottom"),
    ("tracelab_c10", "lpm_age200"): (0, -5, "center", "top"),
    ("freeinference_c10", "sjf_prefill_tokens"): (5, 0, "left", "center"),
    ("freeinference_c10", "lpm"): (5, 0, "left", "center"),
    ("freeinference_c10", "sjf_prefill_tokens_age200"): (-4, -3, "right", "top"),
    ("freeinference_c10", "lpm_age200"): (0, -5, "center", "top"),
}


def tradeoff(e2e, ttft, workloads, name):
    fig, axes = plt.subplots(1, len(workloads), figsize=(3.4, 2.0), sharey=True)
    for ax, wl in zip(axes, workloads):
        m = e2e[(e2e.workload == wl) & (e2e.stat == "mean")].set_index("policy")
        w = ttft[(ttft.workload == wl) & (ttft.stat == "p100")].set_index("policy")
        for p, n in POLICIES:
            c = OURS if p == PPO else (REF if p == "fcfs" else BASE)
            x, y = m.at[p, "change"] * 100, w.at[p, "value"]
            if p != "fcfs":
                ax.plot([m.at[p, "lo"] * 100, m.at[p, "hi"] * 100], [y, y], color=c, lw=1.0, alpha=0.55, zorder=2)
            ax.plot(x, y, "o", ms=4, color=c, mec="white", mew=0.5, zorder=3)
            dx, dy, ha, va = TRADE_OFF.get((wl, p), (0, 5, "center", "bottom"))
            ax.annotate(n.replace("Ours (PPO)", "Ours"), (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha,
                        va=va, fontsize=6.1, bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.85),
                        color=OURS if p == PPO else TXT, fontweight="bold" if p == PPO else "normal")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_yticks([100, 200, 500, 1000, 2000])
        pct_axis(ax)
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
        ax.set_xlim(-16, 2.5); ax.set_ylim(100, 3200)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=2.5, color=AXIS)
        ax.set_title(WL[wl], fontweight="bold", color=TXT, pad=3, fontsize=7)
        ax.set_xlabel("Mean E2E vs. FCFS", color=TXT, fontsize=6.8)
    axes[0].set_ylabel("Worst TTFT (s, log scale)", color=TXT, fontsize=6.8)
    fig.tight_layout(w_pad=0.6)
    save(fig, name)


VLLM_POL = ["sjf_prefill_tokens", "sjf_prefill_tokens_age200", "sjf_prefill_tokens_rel30", PPO]
VLLM_STATS = [("e2e", "mean"), ("e2e", "p50"), ("e2e", "p95"), ("e2e", "p99"), ("ttft", "p50"), ("ttft", "p99")]


def vllm_vs_frontier(lat, name):
    lat = lat[lat.seed == "all"]
    wls = ["tracelab_c10", "freeinference_c10"]
    fig, axes = plt.subplots(len(wls), len(VLLM_STATS), figsize=(7.0, 2.75), sharey=True, squeeze=False)
    ys = np.arange(len(VLLM_POL))[::-1]
    for i, wl in enumerate(wls):
        for j, (m, st) in enumerate(VLLM_STATS):
            ax = axes[i, j]
            r = lat[(lat.workload == wl) & (lat.metric == m) & (lat.stat == st)].set_index(["source", "policy"])
            ax.axvline(0, color=AXIS, lw=0.7, zorder=1)
            vals = []
            for y, p in zip(ys, VLLM_POL):
                c = OURS if p == PPO else BASE
                v, f = r.at[("vLLM", p), "change"] * 100, r.at[("Frontier", p), "change"] * 100
                vals += [v, f]
                ax.plot([v, f], [y, y], color=c, lw=0.6, alpha=0.45, zorder=1)
                ax.plot(f, y, "o", ms=4.0, mfc="white", mec=c, mew=1.0, zorder=2)
                ax.plot(v, y, "o", ms=4.0, color=c, mec="white", mew=0.4, zorder=3)
            lo, hi = min(min(vals), 0), max(max(vals), 0); pad = 0.1 * (hi - lo)
            ax.set_xlim(lo - pad, hi + pad)
            pct_axis(ax, 3); clean(ax)
            fc = r.at[("vLLM", "fcfs"), "value"]
            ax.set_title(f"{'E2E' if m == 'e2e' else 'TTFT'} {STAT_LABEL[st]}\n(FCFS {secs(fc)})", color=TXT, pad=2.5,
                         fontsize=7, linespacing=1.15)
        axes[i, 0].set_yticks(ys, [NAMES[p] for p in VLLM_POL])
        for t, p in zip(axes[i, 0].get_yticklabels(), VLLM_POL):
            if p == PPO:
                t.set_fontweight("bold"); t.set_color(OURS)
        axes[i, 0].annotate(WL[wl], xy=(0, 1), xycoords="axes fraction", xytext=(-68, 21), textcoords="offset points",
                            fontsize=8, fontweight="bold", color=TXT)
    handles = [Line2D([], [], marker="o", ls="", color=BASE, mec="white", ms=4.5),
               Line2D([], [], marker="o", ls="", mfc="white", mec=BASE, mew=1.0, ms=4.5)]
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=1.0, w_pad=0.4)
    fig.legend(handles, ["Real vLLM on an A100", "Frontier simulator, same seeds"], ncol=2, loc="lower center",
               bbox_to_anchor=(0.5, -0.005))
    fig.text(0.5, -0.035, "Change vs. FCFS on the same system, pooled over 3 seeds (900 calls per policy). "
             "Left of 0 is faster. FCFS values in the titles are real vLLM's.", ha="center", va="top", fontsize=6.6, color=SUB)
    save(fig, name)


def vllm_per_seed(lat, agent, name):
    """Real vLLM only: each seed's change vs FCFS (small dots) and the pooled change (diamond)."""
    src = "vLLM"
    wls = ["tracelab_c10", "freeinference_c10"]
    panels = [("e2e", "mean", "E2E mean"), ("e2e", "p50", "E2E p50"), ("e2e", "p99", "E2E p99"),
              ("agent", "mean", "Agent time, mean")]
    fig, axes = plt.subplots(len(wls), len(panels), figsize=(7.0, 2.55), sharey=True, squeeze=False)
    ys = np.arange(len(VLLM_POL))[::-1]
    seeds = sorted(s for s in lat.seed.unique() if s != "all")
    marks = ["^", "s", "v"]
    for i, wl in enumerate(wls):
        for j, (m, st, title) in enumerate(panels):
            ax = axes[i, j]
            if m == "agent":
                t = agent[(agent.source == src) & (agent.metric == "duration") & (agent.stat == st) & (agent.workload == wl)]
            else:
                t = lat[(lat.source == src) & (lat.metric == m) & (lat.stat == st) & (lat.workload == wl)]
            t = t.set_index(["seed", "policy"])
            ax.axvline(0, color=AXIS, lw=0.7, zorder=1)
            vals = []
            for y, p in zip(ys, VLLM_POL):
                c = OURS if p == PPO else BASE
                for k, sd in enumerate(seeds):
                    v = t.at[(sd, p), "change"] * 100; vals.append(v)
                    ax.plot(v, y + (k - 1) * 0.17, marks[k], ms=3.0, mfc="white", mec=c, mew=0.8, zorder=2)
                v = t.at[("all", p), "change"] * 100; vals.append(v)
                ax.plot(v, y, "D", ms=4.2, color=c, mec="white", mew=0.5, zorder=3)
            lo, hi = min(min(vals), 0), max(max(vals), 0); pad = 0.1 * (hi - lo)
            ax.set_xlim(lo - pad, hi + pad)
            pct_axis(ax); clean(ax)
            ax.set_title(title, color=TXT, pad=2.5)
        axes[i, 0].set_yticks(ys, [NAMES[p] for p in VLLM_POL])
        for tl, p in zip(axes[i, 0].get_yticklabels(), VLLM_POL):
            if p == PPO:
                tl.set_fontweight("bold"); tl.set_color(OURS)
        axes[i, 0].annotate(WL[wl], xy=(0, 1), xycoords="axes fraction", xytext=(-68, 11.5), textcoords="offset points",
                            fontsize=8, fontweight="bold", color=TXT)
    handles = [Line2D([], [], marker=mk, ls="", mfc="white", mec=BASE, mew=0.8, ms=3.5) for mk in marks]
    handles.append(Line2D([], [], marker="D", ls="", color=BASE, mec="white", ms=4.5))
    fig.tight_layout(rect=(0, 0.07, 1, 1), h_pad=1.2, w_pad=0.5)
    fig.legend(handles, [f"Seed {k + 1}" for k in range(len(seeds))] + ["Pooled (3 seeds)"], ncol=4,
               loc="lower center", bbox_to_anchor=(0.5, -0.005))
    save(fig, name)


if __name__ == "__main__":
    e2e, ttft = pd.read_csv(S / "sim_e2e.csv"), pd.read_csv(S / "sim_ttft.csv")
    calls = pd.read_csv(S / "sim_calls.csv.gz")
    c10, c8 = ["tracelab_c10", "freeinference_c10"], ["tracelab_c8", "freeinference_c8"]
    four = ["mean", "p50", "p95", "p99"]
    for wls, tag in ((c10, "c10"), (c8, "c8")):
        if not set(wls) <= set(e2e.workload):
            continue
        forest(e2e, wls, four, f"fig_e2e_{tag}", "E2E latency", worst_log=False)
        forest(ttft, wls, four, f"fig_ttft_{tag}", "TTFT")
        ccdf(calls, wls, f"fig_ttft_ccdf_{tag}", xmin=5 if tag == "c10" else 2)
        if tag == "c10":
            ccdf(calls, wls, "fig_ttft_ccdf_c10_col", xmin=5, stacked=True)
        tradeoff(e2e, ttft, wls, f"fig_tradeoff_{tag}")
    lat, agent = pd.read_csv(S / "vllm_latency.csv"), pd.read_csv(S / "vllm_agent.csv")
    vllm_vs_frontier(lat, "fig_vllm_vs_frontier")
    vllm_per_seed(lat, agent, "fig_vllm_per_seed")
    print("figures in", F)
