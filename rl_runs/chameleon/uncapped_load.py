"""Load of a closed-loop eval run, per workload and policy: the numbers used
to match the uncapped-think-time runs' agent count to the capped c10 load.

- hit rate: cached prompt tokens / prompt tokens at first admission;
- preempted: share of scored calls restarted at least once;
- in flight: mean number of scored calls in the system (sum of e2e over the
  scored window), a time average of queue + running;
- TTFT mean / p50, e2e mean, calls/min over the scored window.

    .venv/bin/python rl_runs/chameleon/uncapped_load.py <requests.csv> [...]
"""
import sys

import numpy as np
import pandas as pd


def load_table(d):
    d = d.assign(done=d.arrived + d.e2e)
    ep = d.groupby(["workload", "policy", "seed"]).agg(
        calls=("e2e", "size"), e2e_sum=("e2e", "sum"), start=("arrived", "min"), end=("done", "max"),
        cached=("cached", "sum"), prompt=("prompt", "sum"), restarted=("restarts", lambda x: (x > 0).sum()))
    ep["window"] = ep.end - ep.start
    g = ep.groupby(["workload", "policy"])
    t = pd.DataFrame({
        "seeds": g.size(),
        "hit_rate": g.cached.sum() / g.prompt.sum(),
        "preempted": g.restarted.sum() / g.calls.sum(),
        "in_flight": g.e2e_sum.sum() / g.window.sum(),
        "calls_per_min": 60 * g.calls.sum() / g.window.sum(),
        "mean_window_s": g.window.mean(),
    })
    q = d.groupby(["workload", "policy"])
    t["ttft_mean"] = q.ttft.mean()
    t["ttft_p50"] = q.ttft.median()
    t["ttft_p99"] = q.ttft.quantile(0.99)
    t["e2e_mean"] = q.e2e.mean()
    return t


if __name__ == "__main__":
    frames = [pd.read_csv(p) for p in sys.argv[1:]]
    d = pd.concat(frames, ignore_index=True)
    pd.set_option("display.width", 200)
    print(load_table(d).round(3).to_string())
