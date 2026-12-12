from types import SimpleNamespace

import pytest

from frontier.rl.scoring import SessionScoreWindow


def _window(time=0.0):
    sim = SimpleNamespace(_time=time, _terminate=False)
    # rows 0-6: agent 0 runs sessions 10 (rows 0-1), 11 (2-3), 12 (6, its last);
    # agent 1 runs session 20 (rows 4-5, its last)
    trace_session = [10, 10, 11, 11, 20, 20, 12]
    agent = [0, 0, 0, 0, 1, 1, 0]
    return sim, SessionScoreWindow(sim, warmup_s=100.0, horizon_s=1000.0, trace_session=trace_session, agent=agent)


def test_scores_whole_sessions_inside_the_window():
    sim, w = _window()
    arrivals = {0: 50.0, 1: 120.0, 2: 200.0, 3: 400.0, 4: 150.0, 5: 300.0, 6: 900.0}
    for i, t in arrivals.items():
        w.saw(SimpleNamespace(id=i, arrived_at=t))
    completed = {0: 60.0, 1: 150.0, 2: 300.0, 3: 500.0, 4: 200.0, 5: 400.0, 6: 950.0}
    w.maybe_stop(completed)
    assert not sim._terminate
    sim._time = 1100.0
    w.maybe_stop(completed)
    assert sim._terminate and w.stopped
    # session 10 started in the warm-up; 12 and 20 are their agents' last
    # sessions (possibly cut short by the workload); only 11 counts
    assert w.final_ids() == {2, 3}


def test_censors_sessions_unfinished_at_the_horizon():
    sim, w = _window(time=1200.0)
    for i, t in {2: 200.0, 3: 1050.0}.items():
        w.saw(SimpleNamespace(id=i, arrived_at=t))
    w.maybe_stop({2: 300.0, 3: 1150.0})
    assert w.final_ids() == set()


def test_warns_when_the_workload_runs_out_before_the_horizon():
    sim, w = _window(time=500.0)
    w.maybe_stop({})
    with pytest.warns(UserWarning, match="ran out of calls"):
        w.final_ids()
