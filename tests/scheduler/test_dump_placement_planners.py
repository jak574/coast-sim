"""Where the planners place a thruster dump relative to an observation
(``thruster_dump.before_observation`` and ``inside_interruptible``), in
every planner kind, planned and rolling."""

import numpy as np
import pytest

from conops import DITL
from conops.config import (
    MissionConfig,
    ObservationTiming,
    SchedulerKind,
    SchedulerMode,
    StoredMomentumConfig,
    ThrusterDumpConfig,
)
from conops.config.observation_categories import ObservationCategory
from conops.targets import Pointing

from .planning_scenario import (
    KIND_OPTIONS,
    KIND_PARAMS,
    MIN,
    MODE_PARAMS,
    T0,
    collection_spans,
    make_config,
    make_target,
    run_kind,
)

CAPACITY = 1.0
LEVEL = 0.5
INTERVAL = 3600.0
"""Seconds of build-up from empty wheels to the planning level."""
FIRING = 120.0
STEP = 60.0
SKY = (105.0, 10.0)


def dump_config(
    hours: int = 4,
    *,
    level: float = LEVEL,
    interruptible: bool = True,
    cleanup: float = 0.0,
    categories: list[ObservationCategory] | None = None,
    **dump: bool,
) -> MissionConfig:
    """An open sky and wheels that fill at a fixed rate, reaching ``level``
    of their capacity ``INTERVAL`` after a dump. Every target is of one
    category, with ``cleanup`` seconds after each collection, unless
    ``categories`` are given."""
    config = make_config(
        hours,
        open_sky=True,
        categories=categories
        or [
            ObservationCategory(
                name="Science",
                obsid_min=1,
                obsid_max=100,
                interruptible=interruptible,
                observation_timing=ObservationTiming(cleanup_seconds=cleanup),
            )
        ],
    )
    config.spacecraft_bus.inertia_tensor_body_kg_m2 = np.diag([1000.0, 1200.0, 800.0])
    config.spacecraft_bus.attitude_control.stored_momentum = StoredMomentumConfig(
        linear_buildup_rate_n_m=level * CAPACITY / INTERVAL,
        capacity_n_m_s=CAPACITY,
        planning_level=level,
        thruster_dump=ThrusterDumpConfig(duration_seconds=FIRING, **dump),
    )
    return config


def dump_spans(run: DITL) -> list[tuple[float, float]]:
    """The begin and end of each dump the run took, in seconds after its start."""
    return [
        (float(e.begin) - run.ustart, float(e.end) - run.ustart)
        for e in run.plan
        if e.desaturation
    ]


def stored(run: DITL, begin: float = 0.0, end: float | None = None) -> np.ndarray:
    """The stored momentum's norm at each step from ``begin`` to ``end``,
    both in seconds after the run's start."""
    norm = np.array(run.telemetry.housekeeping.stored_momentum_norm_n_m_s, dtype=float)
    last = len(norm) if end is None else int(end / run.step_size) + 1
    return norm[int(begin / run.step_size) : last]


def _two_observations(config: MissionConfig) -> list[Pointing]:
    """Two observations of 40 minutes: the level is reached in the second."""
    return [
        make_target(config, 1, *SKY, merit=90, minutes=40),
        make_target(config, 2, *SKY, merit=80, minutes=40),
    ]


def _long_and_short(config: MissionConfig, ss_min: float) -> list[Pointing]:
    """An observation of 100 minutes in snapshots of at least ``ss_min``
    minutes, and one of 10 minutes that cannot begin until the long one has
    had time to finish."""
    return [
        make_target(config, 1, *SKY, merit=90, minutes=100, ss_min=ss_min),
        make_target(
            config, 2, *SKY, merit=80, minutes=10, earliest_start=T0 + 110 * MIN
        ),
    ]


def _run(
    config: MissionConfig,
    kind: SchedulerKind,
    mode: SchedulerMode,
    targets: list[Pointing],
    replan: float,
) -> DITL:
    rolling = mode is SchedulerMode.ROLLING
    return run_kind(
        config, kind, mode, targets, replan_seconds=replan if rolling else None
    )


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_dump_goes_before_an_observation_that_would_reach_the_level(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """The forecast reaches the level in the second observation, and stays
    under it there with the wheels unloaded first. A rolling run replans
    while the dump fires."""
    config = dump_config(before_observation=True)
    run = _run(config, kind, mode, _two_observations(config), replan=44 * MIN)
    first, second = sorted(collection_spans(run, 1) + collection_spans(run, 2))
    assert first[1] - first[0] == pytest.approx(40 * MIN, abs=STEP)
    assert second[1] - second[0] == pytest.approx(40 * MIN, abs=STEP)
    between = [d for d in dump_spans(run) if first[1] <= d[0] and d[1] <= second[0]]
    assert len(between) == 1
    assert stored(run, end=second[1]).max() < LEVEL * CAPACITY


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_no_dump_goes_before_an_observation_longer_than_the_level_allows(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """An unbroken observation of 80 minutes reaches the level from unloaded
    wheels too, so no dump is spent before it and the dump follows it."""
    config = dump_config(before_observation=True, interruptible=False)
    targets = [make_target(config, 1, *SKY, merit=90, minutes=80)]
    run = _run(config, kind, mode, targets, replan=30 * MIN)
    ((begin, end),) = collection_spans(run, 1)
    assert end - begin == pytest.approx(80 * MIN, abs=STEP)
    dumps = dump_spans(run)
    assert not [d for d in dumps if d[0] < end]
    assert dumps[0][0] <= end + 2 * STEP
    assert LEVEL * CAPACITY < stored(run, end=end).max() < CAPACITY


@pytest.mark.parametrize("replan", [50 * MIN, 62 * MIN], ids=["before", "during"])
@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_dump_is_taken_inside_an_interruptible_observation(
    kind: SchedulerKind, mode: SchedulerMode, replan: float
) -> None:
    """The long observation is split where the level is reached, the dump
    fires there, and the observation is taken up again after the dump. A
    rolling run replans before the dump or while it fires."""
    config = dump_config(inside_interruptible=True)
    run = _run(config, kind, mode, _long_and_short(config, ss_min=10), replan)
    spans = collection_spans(run, 1)
    assert all(end - begin >= 10 * MIN for begin, end in spans)
    assert sum(end - begin for begin, end in spans) <= 100 * MIN + STEP
    assert any(
        earlier[1] <= dump[0] and dump[1] <= later[0]
        for dump in dump_spans(run)
        for earlier in spans
        for later in spans
    )
    # No dump waited for an observation to end: each fired within its own
    # length and two steps of the level being reached.
    rate = LEVEL * CAPACITY / INTERVAL
    assert stored(run).max() < LEVEL * CAPACITY + rate * (FIRING + 2 * STEP)


_STAYS_WHOLE = (
    "mip_only plans each stay its program selects as one snapshot of the "
    "stay's length and leaves out a stay that does not fit, so it does not "
    "shorten the observation to end at the reserved dump and plans it again "
    "after the dump, where the next dump falls inside it in turn"
)


@pytest.mark.parametrize(
    "kind",
    [
        pytest.param(
            kind,
            id=kind.value,
            marks=pytest.mark.xfail(strict=True, reason=_STAYS_WHOLE)
            if kind is SchedulerKind.MIP_ONLY
            else (),
        )
        for kind in KIND_OPTIONS
    ],
)
def test_an_interrupted_observation_collects_all_its_exposure(
    kind: SchedulerKind,
) -> None:
    config = dump_config(inside_interruptible=True)
    targets = _long_and_short(config, ss_min=10)
    run = _run(config, kind, SchedulerMode.PLANNED, targets, replan=0.0)
    collected = sum(end - begin for begin, end in collection_spans(run, 1))
    assert collected == pytest.approx(100 * MIN, abs=STEP)


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_dump_waits_for_an_observation_that_cannot_be_split(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """With the setting, an observation whose category is not interruptible
    runs whole and the dump follows it."""
    config = dump_config(inside_interruptible=True, interruptible=False)
    run = _run(config, kind, mode, _long_and_short(config, ss_min=100), 62 * MIN)
    ((begin, end),) = collection_spans(run, 1)
    assert end - begin == pytest.approx(100 * MIN, abs=STEP)
    dumps = dump_spans(run)
    assert not [d for d in dumps if d[0] < end]
    assert dumps[0][0] <= end + 2 * STEP
    assert LEVEL * CAPACITY < stored(run, end=end).max() < CAPACITY


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_cleanup_is_paid_before_a_dump_inside_fires_within_the_capacity(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """With the level at 0.9 of the capacity and ten minutes of cleanup,
    the wheels would pass the capacity if the cleanup and the firing both
    followed the level. The collection ends early enough for the cleanup to
    be paid by the time the dump fires at the level."""
    cleanup = 10 * MIN
    config = dump_config(level=0.9, cleanup=cleanup, inside_interruptible=True)
    run = _run(config, kind, mode, _long_and_short(config, ss_min=10), 50 * MIN)
    spans = collection_spans(run, 1)
    dumps = dump_spans(run)
    split = [
        (earlier, dump)
        for dump in dumps
        for earlier in spans
        for later in spans
        if earlier[1] <= dump[0] and dump[1] <= later[0]
    ]
    assert split
    for begin, _ in dumps:
        before = [span for span in spans if span[1] <= begin]
        if before:
            assert max(span[1] for span in before) <= begin - cleanup + 1.0
    assert stored(run).max() < CAPACITY
