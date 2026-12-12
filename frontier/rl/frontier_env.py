"""
The RL stack (features, rewards, PPO), ported from Vidur, on Frontier's
simulator:

    WorkloadConfig(name="qps20", qps=20, backend="frontier", frontier={...})

FrontierEnv runs episodes on Frontier's vLLM v1 scheduler in priority mode,
through the hook in frontier/rl/scheduler.py. Everything the trainer sees is
built the way the stack's Vidur version built it:

- Requests come from the request generators in workload.py (Vidur's, copied)
  for the workload seed, written to a CSV and replayed by Frontier, with
  request ids 0..N-1 in arrival order.
- Observations are the frontier/rl/features.py features, computed from Frontier's
  scheduler state; FrontierFeatureScheduler keeps the request histories and
  sliding windows that RLVLLMReplicaScheduler keeps.
- Every waiting queue is ranked, but only rankings of at least 2 requests are
  RL decisions (frontier/rl/scheduler.py MIN_WAITING_TO_RECORD),
  a ranking that admitted nothing is undone and dropped, and each kept ranking
  gets admission action bounds.
- Rewards are computed after the episode from request and token timings with
  frontier/rl/reward.py, which gives the numbers its online RewardTracker would.

What stays Frontier's: batch timing (its profiled predictors, CPU overhead),
admission and preemption. Two of those differ from Vidur's scheduler: vLLM
admits a request when its first chunk fits (Vidur: its whole prompt), and in
priority mode it preempts the running request with the largest (priority,
arrival), so a request's priority still matters after admission (Vidur
preempts the most recently admitted one).

Importing frontier/rl/engine.py (which this module does) swaps sklearn's
single-row forest prediction for frontier/rl/fast_forest.py (bit-identical,
~10x faster episodes); set FRONTIER_FAST_FOREST=0 to keep sklearn's.
"""

import copy
import hashlib
from collections import deque
import os
from contextlib import contextmanager
from dataclasses import dataclass
from math import ceil
from typing import Any, Dict, Iterator, List, Optional, Union

import numpy as np
import pandas as pd

from frontier.rl.action import admission_action_bounds
from frontier.rl.agents import BaseAgent, OracleAgent
from frontier.rl.env import (
    Episode,
    SchedulingEnv,
    Transition,
    _act,
    _set_workload_seed,
    _summarize,
)
from frontier.rl.history import (
    WINDOW_METRICS,
    WINDOW_SIZES,
    RequestHistory,
    SlidingWindow,
)
from frontier.rl.observation import ObservationConfig, build_observation
from frontier.rl.reward import (
    RewardConfig,
    episode_cost,
    per_request_reward_components,
    zero_components,
)
from frontier.rl.workload import (
    SimulationConfig,
    generate_requests,
    vidur_num_blocks,
)

from frontier.entities import Request as FrontierRequest
from frontier.rl.engine import (
    FRONTIER_ROOT,
    PRESETS,
    WorkloadSpec,
    _engine_key,
    _RLSimulator,
    _shared_predictors,
    _working_dir,
)
from frontier.rl.engine import make_simulation_config as frontier_config
from frontier.rl.prefix_cache import prefill_target_tokens, prefix_cache_view
from frontier.rl.scoring import ScoreWindow, SessionScoreWindow
from frontier.rl.scheduler import (
    MIN_WAITING_TO_RECORD,
    PriorityPolicy,
    RLVLLMv1EngineReplicaScheduler,
    replica_schedulers,
)
from frontier.scheduler.replica_scheduler.replica_scheduler_registry import (
    ReplicaSchedulerRegistry,
)
from frontier.types import ReplicaSchedulerType
from frontier.utils.random import set_seeds

# WorkloadSpec fields (frontier/rl/engine.py) a workload's `frontier` dict can set.
# Llama-2-7B on H200 is the dense model Frontier has full profiles for (mixed
# and chunked-prefill attention, CPU overhead).
FRONTIER_DEFAULTS: Dict[str, Any] = {
    "model": "llama2_7b_dense_example",
    "device": "h200",
    "network_device": "h200_dgx",
    "tensor_parallel": 1,
    "model_cpu_overhead": True,
    "prediction_rounding_bits": None,
    "enable_prefix_caching": False,
}


# what a frontier preset may not set: the workload and the scheduler sizes,
# which come from the workload config (rollout.WorkloadConfig)
_NOT_FROM_PRESET = ("name", "max_tokens", "max_tokens_in_batch", "batch_size_cap", "num_blocks")


def frontier_settings(frontier: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """WorkloadSpec settings of a workload's `frontier` dict: FRONTIER_DEFAULTS,
    then the engine settings of `preset` (frontier/rl/engine.py PRESETS), then
    the dict's own keys."""
    frontier = dict(frontier or {})
    preset = frontier.pop("preset", None)
    settings = dict(FRONTIER_DEFAULTS)
    if preset is not None:
        assert preset in PRESETS, f"unknown frontier preset {preset!r} (known: {sorted(PRESETS)})"
        settings.update({k: v for k, v in PRESETS[preset].items() if k not in _NOT_FROM_PRESET})
    settings.update(frontier)
    return settings


class FrontierFeatureScheduler(RLVLLMv1EngineReplicaScheduler):
    """
    RLVLLMv1EngineReplicaScheduler plus the per-request histories and
    sliding-window statistics of RLVLLMReplicaScheduler, which the Vidur
    features read. Histories are updated by _BridgePolicy, which sees the
    rankings.
    """

    # admissions the recent prefix-cache hit rate covers
    HIT_RATE_WINDOW = 32
    # Block ids reach Frontier only from SessionTraceRequestGenerator, whose
    # frontier/trace_prep ids are chained: prefix-cache lookups for features
    # can binary search (KVCacheManager.peek_prefix_cache)
    chained_block_hashes = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.history: Dict[int, RequestHistory] = {}
        # (cached, prompt) tokens of recent first admissions
        self._recent_hits: deque = deque(maxlen=self.HIT_RATE_WINDOW)
        self._windows = {
            (metric, window): SlidingWindow(size)
            for metric in WINDOW_METRICS
            for window, size in WINDOW_SIZES.items()
        }

    def window_stats(self, metric: str, window: str):
        return self._windows[(metric, window)].stats()

    def _record(self, metric: str, value: float) -> None:
        for window in WINDOW_SIZES:
            self._windows[(metric, window)].add(value)

    def _get_next_batch(self, is_micro_batch: bool = False):
        self._record(
            "queue_length", len(self._preempted_requests) + len(self._request_queue)
        )
        self._record("free_block_fraction", self.num_free_blocks / self.num_blocks)
        batch = super()._get_next_batch(is_micro_batch)
        if batch:
            self._record("batch_num_tokens", batch.total_num_tokens)
        return batch

    def _schedule_waiting_requests(self, token_budget: int):
        result = super()._schedule_waiting_requests(token_budget)
        for request in result[1]:
            # a first admission (restarts keep their first hit)
            if request.get_total_preemption_count() == 0:
                self._recent_hits.append(
                    (request.num_prefill_tokens_cached, request.num_prefill_tokens)
                )
        return result

    @property
    def recent_prefix_hit_rate(self) -> float:
        """Prompt tokens served from the prefix cache over all prompt tokens,
        for the last HIT_RATE_WINDOW admitted requests (vLLM's
        PrefixCacheStats); 0 before any admission or without caching."""
        cached = sum(c for c, _ in self._recent_hits)
        prompt = sum(p for _, p in self._recent_hits)
        return cached / prompt if prompt else 0.0

    def on_batch_end(self, batch) -> None:
        self._record("batch_time", batch.completed_at - batch.scheduled_at)
        super().on_batch_end(batch)
        for request in batch.requests:
            if request.completed:
                self.history.pop(request.id, None)


@contextmanager
def _feature_scheduler_installed() -> Iterator[None]:
    key = ReplicaSchedulerType.VLLM_V1
    original = ReplicaSchedulerRegistry.get_class(key)
    ReplicaSchedulerRegistry._registry[key] = FrontierFeatureScheduler
    try:
        yield
    finally:
        ReplicaSchedulerRegistry._registry[key] = original


@dataclass
class _RequestView:
    """The Vidur Request attributes frontier/rl/features.py reads."""

    id: int
    arrived_at: float
    num_prefill_tokens: int
    num_processed_tokens: int
    num_processed_prefill_tokens: int
    num_processed_decode_tokens: int
    num_restarts: int
    is_prefill_complete: bool
    prefill_completed_at: float
    # waiting requests: prompt tokens Frontier's prefix cache holds now, how
    # many blocks of that hit no running request holds, and how many blocks
    # will be allocated before the hit loses one (-1: none idle)
    # (RLVLLMv1EngineReplicaScheduler.cache_state)
    num_cached_prefill_tokens: int = 0
    num_idle_cached_blocks: int = 0
    evict_distance_blocks: int = -1


def _view(
    request: FrontierRequest,
    waiting: bool,
    first_token_at: Dict[int, float],
    cache_state=(0, 0, -1),
):
    prompt = request.num_prefill_tokens
    processed = request.num_processed_tokens
    if waiting:
        # Vidur restarts a preempted request with its output folded into the
        # prompt; a Frontier decode victim keeps those tokens as processed
        prompt = max(prompt, processed)
    return _RequestView(
        id=request.id,
        arrived_at=request.arrived_at,
        num_prefill_tokens=prompt,
        num_processed_tokens=processed,
        num_processed_prefill_tokens=min(processed, prompt),
        num_processed_decode_tokens=request.num_processed_decode_tokens,
        num_restarts=request.get_total_preemption_count(),
        is_prefill_complete=request.is_prefill_complete,
        prefill_completed_at=first_token_at.get(request.id, 0.0),
        num_cached_prefill_tokens=int(cache_state[0]),
        num_idle_cached_blocks=int(cache_state[1]),
        evict_distance_blocks=int(cache_state[2]),
    )


class _OracleRequest:
    """A waiting Frontier request as the SJF baselines (history.job_size) see
    it: num_prefill_tokens is what
    admission must compute (for a victim preempted after prefill, prompt plus
    kept output), num_cached_prefill_tokens what the prefix cache holds of it
    now, num_decode_tokens the output still to generate."""

    def __init__(self, request: FrontierRequest, num_cached_prefill_tokens: int) -> None:
        self._request = request
        self.num_cached_prefill_tokens = int(num_cached_prefill_tokens)
        self.num_prefill_tokens = prefill_target_tokens(request)
        self.num_decode_tokens = int(request.remaining_decode_tokens)

    def __getattr__(self, name: str):
        return getattr(self._request, name)


class _SchedulerView:
    """What observation.py, features.py and the baselines read from
    RLVLLMReplicaScheduler, from a FrontierFeatureScheduler."""

    tie_break = "arrival"
    decision_mode = "every_batch"

    def __init__(
        self,
        scheduler: FrontierFeatureScheduler,
        num_priority_levels: int,
        first_token_at: Dict[int, float],
        rank_mask: List[bool],
    ) -> None:
        self._scheduler = scheduler
        self._first_token_at = first_token_at
        self.num_priority_levels = num_priority_levels
        self.rank_mask = rank_mask
        self.current_time = float(scheduler._current_schedule_time)
        self.num_blocks = scheduler.num_blocks
        self.num_free_blocks = scheduler.num_free_blocks
        self.block_size = scheduler.block_size
        self.batch_size_cap = scheduler.batch_size_cap
        self.max_num_batched_tokens = scheduler.max_tokens_in_batch
        # requests holding KV cache, as in Vidur
        self.num_running_requests = len(scheduler._allocation_map)
        self.recent_prefix_hit_rate = scheduler.recent_prefix_hit_rate

    @property
    def running_requests(self) -> List[_RequestView]:
        return [
            _view(r, False, self._first_token_at)
            for r in self._scheduler.running_requests
        ]

    def num_allocated_blocks_of(self, request_id: int) -> int:
        return self._scheduler._allocation_map.get(request_id, 0)

    def request_history(self, request_id: int) -> RequestHistory:
        return self._scheduler.history.setdefault(request_id, RequestHistory())

    def window_stats(self, metric: str, window: str):
        return self._scheduler.window_stats(metric, window)


class _BridgePolicy(PriorityPolicy):
    """
    Vidur's AgentPriorityPolicy and RLVLLMReplicaScheduler ranking logic on
    Frontier's hook, plus a log of request and token timings for the rewards.
    """

    def __init__(
        self,
        agent: BaseAgent,
        observation_config: ObservationConfig,
        num_priority_levels: int,
    ) -> None:
        self._agent = agent
        self._observation_config = observation_config
        self._num_levels = num_priority_levels
        self._pending = None
        self.transitions: List[Transition] = []
        self.requests: Dict[int, FrontierRequest] = {}
        self.first_token_at: Dict[int, float] = {}
        self.completed_at: Dict[int, float] = {}
        self._last_token_at: Dict[int, float] = {}
        self._emitted: Dict[int, int] = {}
        self.token_times: List[float] = []
        self.token_request_ids: List[int] = []
        self.token_gaps: List[float] = []
        # (end time, duration, number of requests) per batch
        self.batches: List[tuple] = []
        # session_concurrency: the calls the episode scores (frontier/rl/scoring.py)
        self.score_window: Optional[Union[ScoreWindow, SessionScoreWindow]] = None

    def get_priorities(self, waiting, scheduler):
        self._pending = None
        if self.score_window is not None:
            for r in waiting:
                self.score_window.saw(r)
        # a lone request is ranked too, but is no RL decision
        # (frontier/rl/scheduler.py MIN_WAITING_TO_RECORD)
        if not waiting:
            return None
        record = len(waiting) >= MIN_WAITING_TO_RECORD
        rank_mask = [True] * len(waiting)
        view = _SchedulerView(scheduler, self._num_levels, self.first_token_at, rank_mask)
        # one prefix-cache lookup per request, shared by features and oracles
        cache_states = [prefix_cache_view(scheduler, r) for r in waiting]
        obs = build_observation(
            [
                _view(r, True, self.first_token_at, state)
                for r, state in zip(waiting, cache_states)
            ],
            view,
            self._observation_config,
        )
        if isinstance(self._agent, OracleAgent):
            oracle_waiting = [
                _OracleRequest(r, state[0]) for r, state in zip(waiting, cache_states)
            ]
        else:
            oracle_waiting = waiting
        action, info = _act(self._agent, obs, oracle_waiting, view)
        assert action.shape == (len(waiting),)
        if self._agent.unbounded_priorities:
            assert action.min() >= 0, action
        else:
            assert action.min() >= 0 and action.max() < self._num_levels, action
        self._pending = (
            obs,
            action,
            info,
            [(r.arrived_at, r.id) for r in waiting],
            [(r, r.priority) for r in waiting],
            scheduler,
            record,
        )
        return action

    def on_admission(self, admitted, boundary):
        if self._pending is None:
            return
        obs, action, info, arrival_keys, previous, scheduler, record = self._pending
        self._pending = None
        ranked = scheduler._ranked_waiting
        if record:
            self._update_history(scheduler, ranked, admitted)

        if not admitted:
            # no effect on this batch: undo it, so it has none on preemption
            for request, priority in previous:
                request.set_priority(priority)
            return
        if not record:
            # a lone request keeps its priority (preemption order), no transition
            return

        admitted_ids = {r.id for r in admitted}
        mask = np.array([i in admitted_ids for i in obs.request_ids], dtype=bool)
        boundary_index = (
            obs.request_ids.index(boundary.id) if boundary is not None else None
        )
        is_prefix = all(r.id in admitted_ids for r in ranked[: len(admitted)])
        if is_prefix:
            low, high = admission_action_bounds(
                action,
                arrival_keys,
                mask,
                boundary_index,
                max(obs.num_priority_levels, int(action.max()) + 1),
            )
        else:
            # admission skipped a request: the exact levels decided it
            low, high = action.copy(), action.copy()
        self.transitions.append(
            Transition(
                obs=obs,
                action=action,
                info=info,
                time=obs.time,
                num_admitted=len(admitted),
                admitted=mask,
                boundary_index=boundary_index,
                action_low=low,
                action_high=high,
            )
        )

    @staticmethod
    def _update_history(scheduler, ranked, admitted) -> None:
        # RLVLLMReplicaScheduler._update_history for a consulted every_batch decision
        admitted_ids = {r.id for r in admitted}
        admitted_arrivals = sorted(r.arrived_at for r in admitted)
        for position, request in enumerate(ranked):
            history = scheduler.history.setdefault(request.id, RequestHistory())
            history.num_decisions_seen += 1
            if admitted:
                history.last_rank_percentile = position / max(1, len(ranked) - 1)
            if request.id in admitted_ids or not admitted:
                continue
            history.times_passed_over += 1
            history.num_overtaken_by += sum(
                1 for arrival in admitted_arrivals if arrival > request.arrived_at
            )

    def on_batch_end(self, batch) -> None:
        time = float(batch.completed_at)
        self.batches.append((time, time - float(batch.scheduled_at), batch.size))
        finished = False
        for request in batch.requests:
            self.requests.setdefault(request.id, request)
            if self.score_window is not None:
                self.score_window.saw(request)
                finished = finished or (request.completed and request.id not in self.completed_at)
            emitted = request.num_emitted_decode_tokens
            if request.id not in self.first_token_at:
                if request.is_prefill_complete:
                    self.first_token_at[request.id] = time
                    self._token(request.id, time, float("nan"))
            elif emitted > self._emitted[request.id]:
                self._token(request.id, time, time - self._last_token_at[request.id])
            self._emitted[request.id] = emitted
            if request.completed and request.id not in self.completed_at:
                self.completed_at[request.id] = float(request.completed_at)
        if finished:
            self.score_window.maybe_stop(self.completed_at)

    def _token(self, request_id: int, time: float, gap: float) -> None:
        self._last_token_at[request_id] = time
        self.token_times.append(time)
        self.token_request_ids.append(request_id)
        self.token_gaps.append(gap)


@dataclass
class RequestRecord:
    """The Vidur Request attributes frontier/rl/reward.py and env.py read."""

    id: int
    arrived_at: float
    num_prefill_tokens: int
    num_decode_tokens: int
    # first token (Vidur's restart() moves prefill_completed_at to the end of
    # the recompute; this is the first token the user saw)
    prefill_completed_at: float
    completed_at: float
    completed: bool
    num_restarts: int
    # agent sessions (session traces): the call's session
    session_id: Optional[int] = None
    # prompt tokens its first admission found in the prefix cache
    num_cached_prefill_tokens: int = 0


def session_metrics(records: List[RequestRecord]) -> Dict[str, float]:
    """Per-session latency over sessions whose calls all completed (from
    agent-sessions-local): session_serving is the sum of a session's calls'
    e2e times (its time waiting on the server; think and tool time are the
    trace's, so differences between policies are scheduling), session_jct its
    first arrival to last completion. Empty without session ids."""
    sessions: Dict[int, List[RequestRecord]] = {}
    for r in records:
        if r.session_id is not None:
            sessions.setdefault(r.session_id, []).append(r)
    done = [calls for calls in sessions.values() if all(r.completed for r in calls)]
    if not done:
        return {}
    serving = np.array([sum(r.completed_at - r.arrived_at for r in calls) for calls in done])
    jct = np.array(
        [max(r.completed_at for r in calls) - min(r.arrived_at for r in calls) for calls in done]
    )
    return {
        "num_sessions": len(done),
        "mean_session_serving": float(serving.mean()),
        "p50_session_serving": float(np.quantile(serving, 0.5)),
        "p99_session_serving": float(np.quantile(serving, 0.99)),
        "mean_session_jct": float(jct.mean()),
        "p99_session_jct": float(np.quantile(jct, 0.99)),
    }


def _drop_warmup(policy: "_BridgePolicy", warmup_ids) -> None:
    """Leave warm-up calls (session_warmup) out of a finished episode: their
    requests and tokens, and every decision and batch before the first scored
    call arrives. They were simulated, so the server (queue, prefix cache)
    the scored calls see is warm; later decisions still see and rank leftover
    warm-up calls, which carry no reward."""
    scored = [i for i in policy.requests if i not in warmup_ids]
    assert scored, "every call is warm-up"
    start = min(float(policy.requests[i].arrived_at) for i in scored)
    policy.requests = {i: policy.requests[i] for i in scored}
    policy.first_token_at = {i: t for i, t in policy.first_token_at.items() if i not in warmup_ids}
    policy.completed_at = {i: t for i, t in policy.completed_at.items() if i not in warmup_ids}
    keep = [k for k, i in enumerate(policy.token_request_ids) if i not in warmup_ids]
    policy.token_times = [policy.token_times[k] for k in keep]
    policy.token_request_ids = [policy.token_request_ids[k] for k in keep]
    policy.token_gaps = [policy.token_gaps[k] for k in keep]
    policy.batches = [b for b in policy.batches if b[0] >= start]
    policy.transitions = [t for t in policy.transitions if t.time >= start]


class FrontierEnv(SchedulingEnv):
    """SchedulingEnv with episodes simulated by Frontier (module docstring)."""

    def __init__(
        self,
        config: SimulationConfig,
        frontier: Optional[Dict[str, Any]] = None,
        reward_config: Optional[RewardConfig] = None,
        observation_config: Optional[ObservationConfig] = None,
        num_priority_levels: int = 16,
    ) -> None:
        cluster_config = config.cluster_config
        assert cluster_config.num_replicas == 1, "Only single-replica is supported"
        scheduler_config = cluster_config.replica_scheduler_config
        assert scheduler_config.tie_break == "arrival"
        assert scheduler_config.decision_mode == "every_batch"
        assert not scheduler_config.long_prefill_token_threshold

        self._config = config
        self._reward_config = reward_config or RewardConfig()
        self._observation_config = observation_config or ObservationConfig()
        self._num_priority_levels = num_priority_levels
        self._execution_time_predictor = None
        self._reference_episodes = {}

        settings = frontier_settings(frontier)
        self._spec_kwargs = dict(
            settings,
            max_tokens_in_batch=scheduler_config.max_num_batched_tokens,
            batch_size_cap=scheduler_config.batch_size_cap,
            num_blocks=vidur_num_blocks(config),
            extra_args=[
                "--vllm_v1_scheduler_config_block_size",
                str(scheduler_config.block_size),
                "--vllm_v1_scheduler_config_watermark_blocks_fraction",
                str(scheduler_config.watermark_blocks_fraction),
            ]
            + list(settings.get("extra_args", [])),
        )
        output_dir = os.path.abspath(config.metrics_config.output_dir)
        self._output_dir = os.path.join(output_dir, "frontier")
        self._trace_dir = os.path.join(output_dir, "frontier_traces")
        os.makedirs(self._trace_dir, exist_ok=True)

        if self._reward_config.needs_calibration:
            self._reward_config = self.calibrate_thresholds(self._reward_config)

    def workload_trace(
        self, workload_seed: Optional[int] = None, request_generator_config=None
    ) -> str:
        """CSV of the requests generated for this workload and seed."""
        generator_config = copy.deepcopy(
            request_generator_config or self._config.request_generator_config
        )
        if workload_seed is not None:
            _set_workload_seed(generator_config, workload_seed)
        # a rebuilt trace file must not reuse workloads sampled from the old one
        trace_file = getattr(generator_config, "trace_file", None)
        signature = ""
        if trace_file and str(trace_file).startswith("synthetic"):
            # generated: the generator's code is the trace
            trace_file = os.path.join(FRONTIER_ROOT, "frontier", "trace_prep", "synthetic.py")
        if trace_file and os.path.exists(trace_file):
            stat = os.stat(trace_file)
            signature = f"{stat.st_size}:{stat.st_mtime_ns}"
        key = hashlib.sha1((repr(generator_config) + signature).encode()).hexdigest()[:16]
        path = os.path.join(self._trace_dir, f"{key}.csv")
        if not os.path.exists(path):
            requests = generate_requests(generator_config)
            columns = {
                "arrived_at": [r.arrived_at for r in requests],
                "num_prefill_tokens": [r.num_prefill_tokens for r in requests],
                "num_decode_tokens": [r.num_decode_tokens for r in requests],
            }
            # session traces (SessionTraceRequestGenerator): prefix cache keys
            for name in ("session_id", "block_hash_ids", "think_time", "ids_cover_output", "warmup", "trace_session"):
                if requests and hasattr(requests[0], name):
                    columns[name] = [getattr(r, name) for r in requests]
            frame = pd.DataFrame(columns).sort_values("arrived_at", kind="stable")
            temporary = f"{path}.{os.getpid()}.tmp"
            frame.to_csv(temporary, index=False)
            os.replace(temporary, path)
        return path

    def build_predictors(self) -> None:
        """Build the execution-time predictors this env's episodes use (once
        per process and engine setting; see frontier/rl/preload.py)."""
        trace = self.workload_trace(0)
        spec = WorkloadSpec(
            name="vidur_workload",
            num_requests=len(pd.read_csv(trace, usecols=["arrived_at"])),
            arrivals="replay",
            replay_trace=trace,
            max_tokens=self._config.request_generator_config.max_tokens,
            **self._spec_kwargs,
        )
        with _working_dir(FRONTIER_ROOT):
            config = frontier_config(spec, 0, self._output_dir, "error")
            with _feature_scheduler_installed(), _shared_predictors(_engine_key(spec)):
                _RLSimulator(config)

    def run_episode(
        self,
        agent: BaseAgent,
        workload_seed: Optional[int] = None,
        request_generator_config=None,
        reward_config: Optional[RewardConfig] = None,
    ) -> Episode:
        reward_config = reward_config or self._reward_config
        context = self.reward_context(
            reward_config, workload_seed, request_generator_config
        )
        trace = self.workload_trace(workload_seed, request_generator_config)
        frame = pd.read_csv(
            trace, usecols=lambda c: c in ("arrived_at", "warmup", "session_id", "trace_session")
        )
        num_requests = len(frame)
        # request ids are trace rows (see below); warm-up calls (session_warmup)
        # are simulated but left out of the episode
        warmup_ids = (
            set(np.flatnonzero(frame["warmup"].to_numpy() > 0).tolist())
            if "warmup" in frame
            else set()
        )
        spec = WorkloadSpec(
            name="vidur_workload",
            num_requests=num_requests,
            arrivals="replay",
            replay_trace=trace,
            max_tokens=self._config.request_generator_config.max_tokens,
            **self._spec_kwargs,
        )
        seed = 0 if workload_seed is None else int(workload_seed)
        policy = _BridgePolicy(
            agent, self._observation_config, self._num_priority_levels
        )
        with _working_dir(FRONTIER_ROOT):
            config = frontier_config(spec, seed, self._output_dir, "error")
            set_seeds(seed)
            # ids 0..N-1 in trace order, so they match across episodes
            FrontierRequest._id = -1
            with _feature_scheduler_installed(), _shared_predictors(_engine_key(spec)):
                simulator = _RLSimulator(config)
            [scheduler] = replica_schedulers(simulator)
            scheduler.set_priority_policy(policy)
            generator_config = request_generator_config or self._config.request_generator_config
            if getattr(generator_config, "session_score_horizon", None):
                assert "trace_session" in frame, "session_score_horizon needs a session_concurrency workload"
                policy.score_window = SessionScoreWindow(
                    simulator,
                    generator_config.session_warmup,
                    generator_config.session_score_horizon,
                    frame["trace_session"].to_numpy(),
                    frame["session_id"].to_numpy(),
                )
            elif getattr(generator_config, "session_concurrency", 0):
                # agents = slots actually sampled (synthetic scales the count)
                num_agents = int(frame["session_id"].nunique())
                policy.score_window = ScoreWindow.for_workload(
                    simulator,
                    generator_config.session_warmup,
                    generator_config.num_requests,
                    num_agents,
                )
            simulator.run()
        end_time = float(simulator._time)
        if policy.score_window is not None:
            # everything outside the scored window is warm-up or spill-over
            warmup_ids = set(policy.requests) - policy.score_window.final_ids()
        return self._episode(policy, end_time, reward_config, context, warmup_ids)

    def _episode(
        self, policy: _BridgePolicy, end_time, reward_config, context, warmup_ids=frozenset()
    ):
        if warmup_ids:
            _drop_warmup(policy, warmup_ids)
        requests = [policy.requests[i] for i in sorted(policy.requests)]
        records = [
            RequestRecord(
                id=r.id,
                arrived_at=float(r.arrived_at),
                num_prefill_tokens=int(r.num_prefill_tokens),
                num_decode_tokens=int(r.num_decode_tokens),
                prefill_completed_at=policy.first_token_at.get(r.id, end_time),
                completed_at=policy.completed_at.get(r.id, end_time),
                completed=r.id in policy.completed_at,
                num_restarts=int(r.get_total_preemption_count()),
                session_id=None if r.session_id is None else int(r.session_id),
                num_cached_prefill_tokens=int(r.num_prefill_tokens_cached),
            )
            for r in requests
        ]
        transitions = policy.transitions
        starts = np.array([t.time for t in transitions])
        ends = np.append(starts[1:], end_time)
        for transition, end in zip(transitions, ends):
            transition.duration = float(end - transition.time)

        episode = Episode(
            transitions=transitions,
            initial_reward_components=zero_components(),
            requests=records,
            num_decode_tokens={r.id: r.num_decode_tokens for r in records},
            token_times=np.array(policy.token_times),
            token_request_ids=np.array(policy.token_request_ids, dtype=np.int64),
            token_gaps=np.array(policy.token_gaps),
            request_thresholds=context.request_thresholds,
            reward_scale=context.scale,
            reference_costs=dict(context.reference_costs),
        )
        episode.batch_sizes = np.array([size for _, _, size in policy.batches])

        # batch_time, credited like tokens: a batch ending at t belongs to the
        # transition whose interval (start, end] holds t
        batch_time = np.zeros(len(transitions))
        for time, duration, _ in policy.batches:
            row = int(np.searchsorted(starts, time, side="left")) - 1
            if row < 0:
                episode.initial_reward_components["batch_time"] += duration
            else:
                batch_time[row] += duration

        if transitions:
            per_request = per_request_reward_components(episode, reward_config)
            for k, transition in enumerate(transitions):
                components = zero_components()
                for name, values in per_request.items():
                    components[name] = float(values[k].sum())
                components["batch_time"] = float(batch_time[k])
                transition.reward_components = components
                transition.reward = context.scale * reward_config.combine(components)

        episode.cost = episode_cost(episode, reward_config)
        episode.summary = _summarize(episode, end_time)
        episode.summary["num_preemptions"] = int(sum(r.num_restarts for r in records))
        episode.summary.update(session_metrics(records))
        prompt = sum(r.num_prefill_tokens for r in records)
        episode.summary["prefix_hit_rate"] = (
            sum(r.num_cached_prefill_tokens for r in records) / prompt if prompt else 0.0
        )
        return episode
