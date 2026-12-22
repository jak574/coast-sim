"""The time-expanded network holds a path to the program's rules: when a
target may be observed, its visits at set times or in a series, its cadence,
and the activities reserved before any science is placed."""

from datetime import timedelta

import numpy as np
import pytest

from conops.config import ObservationCategory, ObservationGroup, TargetConfig
from conops.schedulers import (
    LocalSearchScheduler,
    PriorityScheduler,
    TimeNetwork,
    TimeNetworkScheduler,
    merit_upper_bound,
)
from conops.targets import Pointing, ScheduledActivity, VisitSeries, visit_windows

from .planning_scenario import BEGIN, HOUR, MIN, PATCH, T0, science_entries
from .planning_scenario import make_config as _config
from .planning_scenario import make_target as _target
from .test_battery_constraint import BORESIGHT, _battery_config
from .test_battery_constraint import HOURS as BATTERY_HOURS
from .test_observation_groups import MEMBERS as GROUP_MEMBERS
from .test_observation_groups import _grouped
from .test_observation_groups import _targets as _group_targets
from .test_recorder_constraint import (
    HIGH_RATE,
    LOW_RATE,
    _data_target,
    _recorder_config,
)
from .test_recorder_constraint import HOURS as RECORDER_HOURS

STEP = 60
VISIT = 20 * MIN


def _network(config, targets, hours, **options) -> TimeNetwork:  # type: ignore[no-untyped-def]
    planner = PriorityScheduler(
        config,
        targets,
        BEGIN,
        BEGIN + timedelta(hours=hours),
        step_size=STEP,
        **options,
    )
    planner._reserve_fixed()
    network = TimeNetwork.of(planner)
    assert network is not None
    return network


def _begins(network: TimeNetwork, task: int) -> np.ndarray:  # type: ignore[type-arg]
    """Seconds from the start at which a stay at ``task`` may begin."""
    return np.flatnonzero(network.enter[:, task]) * STEP


def _timed(config, starts, slack) -> Pointing:  # type: ignore[no-untyped-def]
    return Pointing(
        config=config,
        obsid=900,
        name="V900",
        ra=PATCH[0][0],
        dec=PATCH[0][1],
        merit=90.0,
        ss_min=VISIT,
        ss_max=VISIT,
        visit_windows=list(visit_windows(starts, slack)),
    )


def _series(config, count, interval, slack) -> Pointing:  # type: ignore[no-untyped-def]
    target = _target(config, 2, *PATCH[2], merit=90, minutes=VISIT / MIN)
    return Pointing.model_validate(
        {
            **target.model_dump(exclude={"exptime"}),
            "config": config,
            "visit_series": VisitSeries(
                interval_seconds=interval, count=count, slack_seconds=slack
            ),
        }
    )


def test_a_stay_begins_between_a_targets_earliest_start_and_deadline() -> None:
    config = _config(4, open_sky=True)
    target = _target(
        config,
        100,
        *PATCH[0],
        merit=90,
        minutes=30,
        earliest_start=T0 + HOUR,
        deadline=T0 + 2 * HOUR,
    )

    begins = _begins(_network(config, [target], 4), 0)

    assert len(begins)
    assert begins.min() >= HOUR - STEP
    assert begins.max() <= 2 * HOUR


def test_each_visit_at_a_set_time_is_entered_in_its_window() -> None:
    config = _config(12, open_sky=True)
    starts = [T0 + 1 * HOUR, T0 + 4 * HOUR, T0 + 7 * HOUR]
    slack = 30 * MIN
    filler = _target(config, 1, *PATCH[1], merit=50, minutes=600, snapshot=60)
    network = _network(config, [_timed(config, starts, slack), filler], 12)

    assert network.visits == [0, 1, 2, None]
    for task, start in enumerate(starts):
        begins = _begins(network, task) + T0
        assert len(begins)
        assert begins.min() >= start - STEP
        assert begins.max() <= start + slack
    visits = [v for v in network.rollout(network.bound().prices) if v.obsid == 900]
    assert [v.visit for v in visits] == [0, 1, 2]
    assert [v.seconds for v in visits] == [VISIT] * 3


def test_a_series_not_begun_has_every_visit_in_the_ceiling() -> None:
    config = _config(8, open_sky=True)
    series = _series(config, count=3, interval=90 * MIN, slack=20 * MIN)

    network = _network(config, [series], 8)
    bound = merit_upper_bound(
        config, [series], BEGIN, BEGIN + timedelta(hours=8), step_size=STEP
    )

    assert network.visits == [0, 1, 2]
    assert bound.merit_weighted_seconds >= 90.0 * 3 * VISIT
    assert bound.merit_weighted_seconds == pytest.approx(90.0 * 3 * VISIT, rel=0.02)


def test_a_target_with_a_cadence_is_not_revisited_sooner() -> None:
    cadence = ObservationCategory(
        name="Monitor", obsid_min=100, obsid_max=101, cadence_seconds=2 * HOUR
    )
    config = _config(
        8,
        open_sky=True,
        weights=TargetConfig(cadence_weight=1.0),
        categories=[cadence],
    )
    monitor = _target(config, 100, *PATCH[0], merit=90, minutes=120, snapshot=20)
    filler = _target(config, 1, *PATCH[1], merit=50, minutes=600, snapshot=60)
    network = _network(config, [monitor, filler], 8)

    visits = [
        v.release for v in network.rollout(network.bound().prices) if v.obsid == 100
    ]

    assert len(visits) > 1
    assert min(np.diff(visits)) >= 2 * HOUR


def test_nothing_is_collected_while_an_activity_is_reserved() -> None:
    config = _config(4, open_sky=True)
    target = _target(config, 100, *PATCH[0], merit=90, minutes=240, snapshot=60)
    activity = ScheduledActivity(
        name="Engineering", begin=T0 + HOUR, duration_seconds=30 * MIN, obsid=998000
    )

    network = _network(config, [target], 4, activities=[activity])

    during = slice(HOUR // STEP, (HOUR + 30 * MIN) // STEP)
    assert network.usable[during].sum() == 0
    assert network.usable[: HOUR // STEP].sum() > 0
    assert network.usable[(HOUR + 30 * MIN) // STEP :].sum() > 0


def test_a_plan_takes_every_visit_of_a_series_at_its_interval() -> None:
    config = _config(8)
    interval, slack = 90 * MIN, 20 * MIN
    series = _series(config, count=3, interval=interval, slack=slack)
    filler = _target(config, 100, *PATCH[4], merit=10, minutes=600, snapshot=20)

    plan = TimeNetworkScheduler(
        config,
        [series, filler],
        BEGIN,
        BEGIN + timedelta(hours=8),
        step_size=STEP,
        time_limit=0.0,
        seed=1,
    ).schedule()

    visits = sorted(
        float(e.collection_begin)
        for e in science_entries(plan)
        if int(e.obsid) == 2 and e.collection_begin is not None
    )
    assert len(visits) == 3
    for k, begin in enumerate(visits):
        assert visits[0] + k * interval <= begin <= visits[0] + k * interval + slack


def _recorder_scenario():  # type: ignore[no-untyped-def]
    """A small recorder that one snapshot of a high-rate target nearly
    fills, with ten such targets of high merit and thirty that generate a
    tenth as much, of lower merit."""
    config = _recorder_config()
    rng = np.random.default_rng(3)
    targets = [
        _data_target(
            config,
            100 + i,
            100 + rng.uniform(0, 25),
            rng.uniform(0, 25),
            HIGH_RATE,
            merit=90,
            minutes=40,
            snapshot=20,
        )
        for i in range(10)
    ]
    targets += [
        _data_target(
            config,
            200 + i,
            100 + rng.uniform(0, 25),
            rng.uniform(0, 25),
            LOW_RATE,
            merit=60,
            minutes=40,
            snapshot=20,
        )
        for i in range(30)
    ]
    return config, targets, BEGIN + timedelta(hours=RECORDER_HOURS)


def _merit_seconds(plan, targets) -> float:  # type: ignore[no-untyped-def]
    merits = {int(t.obsid): float(t.merit) for t in targets}
    return sum(
        merits[int(e.obsid)] * e.collection_seconds_between(e.begin, e.end)
        for e in science_entries(plan)
        if int(e.obsid) in merits
    )


def test_the_recorder_lowers_the_ceiling_and_plans_stay_below_it() -> None:
    config, targets, end = _recorder_scenario()
    bound = merit_upper_bound(config, targets, BEGIN, end, step_size=STEP)
    config.recorder.planning_limit = None
    free = merit_upper_bound(config, targets, BEGIN, end, step_size=STEP)
    config, targets, end = _recorder_scenario()

    plan = LocalSearchScheduler(
        config, targets, BEGIN, end, step_size=STEP, time_limit=2.0, seed=1
    ).schedule()

    assert bound.merit_weighted_seconds < 0.8 * free.merit_weighted_seconds
    assert 0 < _merit_seconds(plan, targets) <= bound.merit_weighted_seconds


def test_a_path_is_chosen_for_what_the_recorder_holds() -> None:
    """In order of merit the plan fills the recorder with the high-rate
    targets and can then observe nothing until a contact. The network's path
    takes the targets that generate little instead, and collects far more."""
    config, targets, end = _recorder_scenario()
    planner = TimeNetworkScheduler(
        config, targets, BEGIN, end, step_size=STEP, time_limit=0.0, seed=1
    )

    plan = planner.schedule()

    assert planner.network_plan_kept
    assert planner.network_score is not None
    assert planner.network_score > 2 * planner.initial_score
    limit = config.recorder.planning_limit_gb
    assert max(planner._ledger.peaks(planner._volumes)) < limit
    assert _merit_seconds(plan, targets) <= planner.upper_bound_seconds


def _battery_scenario():  # type: ignore[no-untyped-def]
    """A battery whose panel generates only pointed at the Sun, so a plan
    must charge, with forty targets over the sky."""
    config = _battery_config(BORESIGHT)
    rng = np.random.default_rng(4)
    targets = [
        _target(
            config,
            100 + i,
            rng.uniform(0, 360),
            rng.uniform(-60, 60),
            merit=rng.uniform(50, 90),
            minutes=60,
            snapshot=20,
        )
        for i in range(40)
    ]
    return config, targets, BEGIN + timedelta(hours=BATTERY_HOURS)


def test_the_battery_lowers_the_ceiling_and_the_plan_stays_within_both() -> None:
    config, targets, end = _battery_scenario()
    planner = TimeNetworkScheduler(
        config, targets, BEGIN, end, step_size=STEP, time_limit=0.0, seed=1
    )

    plan = planner.schedule()

    config.battery.planning_level = None
    free = merit_upper_bound(config, targets, BEGIN, end, step_size=STEP)
    assert planner.upper_bound_seconds is not None
    assert planner.upper_bound_seconds < 0.97 * free.merit_weighted_seconds
    assert 0 < _merit_seconds(plan, targets) <= planner.upper_bound_seconds
    limit = planner._battery.limit
    assert limit is not None
    assert max(planner._energy_peaks(planner._energy)) <= limit + 1e-6
    assert planner.score >= planner.initial_score


def _order(network: TimeNetwork) -> list[int]:
    """The targets a path with no prices observes, in order, each once."""
    prices = np.zeros(network.count + len(network.pool_limits))
    seen: list[int] = []
    for visit in network.rollout(prices):
        if visit.obsid not in seen:
            seen.append(visit.obsid)
    return seen


def test_a_path_follows_a_group_that_prefers_its_targets_together() -> None:
    """The filler outranks the second and third members of the group. With
    a contiguity weight the path observes the group one target after
    another; without one the filler follows the first member."""
    group = ObservationGroup(name="bin", members=GROUP_MEMBERS)
    config = _grouped(_config(6, open_sky=True), group, group_contiguity_weight=10.0)
    together = _order(_network(config, _group_targets(config), 6))
    config = _grouped(_config(6, open_sky=True), group)
    apart = _order(_network(config, _group_targets(config), 6))

    assert together[0] == 1 and set(together[:3]) == set(GROUP_MEMBERS)
    assert apart[:2] == [1, 100]


def test_a_plan_does_not_observe_at_a_roll_out_of_reach() -> None:
    """A target that asks for a roll further from the power-optimal roll
    than the spacecraft can hold is not usable in the network a plan is
    found on."""
    config = _config(4, open_sky=True)
    config.spacecraft_bus.attitude_control.max_roll_from_optimum_deg = 15.0
    plain = _target(config, 100, *PATCH[0], merit=50, minutes=60)
    planner = PriorityScheduler(
        config, [plain], BEGIN, BEGIN + timedelta(hours=4), step_size=STEP
    )
    planner._reserve_fixed()
    optimum = planner.ctx.optimum_roll(plain, T0)
    far = Pointing.model_validate(
        {
            **_target(config, 101, *PATCH[1], merit=90, minutes=60).model_dump(
                exclude={"exptime"}
            ),
            "config": config,
            "roll_deg": (optimum + 90.0) % 360.0,
        }
    )
    planner = PriorityScheduler(
        config, [plain, far], BEGIN, BEGIN + timedelta(hours=4), step_size=STEP
    )
    planner._reserve_fixed()

    network = TimeNetwork.of(planner, planned=True)

    assert network is not None
    usable = dict(zip(network.obsids, network.usable.sum(axis=0)))
    assert usable[100] > 0
    assert usable[101] == 0


def test_a_path_takes_a_series_from_a_first_visit_it_chooses() -> None:
    config = _config(8, open_sky=True)
    interval, slack = 90 * MIN, 20 * MIN
    series = _series(config, count=3, interval=interval, slack=slack)
    filler = _target(config, 100, *PATCH[4], merit=10, minutes=600, snapshot=20)
    planner = PriorityScheduler(
        config, [series, filler], BEGIN, BEGIN + timedelta(hours=8), step_size=STEP
    )
    planner._reserve_fixed()

    network = TimeNetwork.of(planner, planned=True, whole_series=True)

    assert network is not None
    prices = np.zeros(network.count + len(network.pool_limits))
    visits = [v for v in network.rollout(prices) if v.obsid == 2]
    assert [v.visit for v in visits] == [0, 1, 2]
    for visit in visits[1:]:
        due = visits[0].release + (visit.visit or 0) * interval
        assert due - 10 * MIN <= visit.release <= due + slack + 10 * MIN


def test_the_networks_first_visit_is_placed_outside_the_priority_plans_window() -> None:
    """The priority-first plan begins the series at once and narrows its
    first window to that visit. The path observes a target with an early
    deadline first, and its first visit of the series, later than that
    window, is still one the decoder places."""
    config = _config(8, open_sky=True)
    slack = 10 * MIN
    series = _series(config, count=3, interval=90 * MIN, slack=slack)
    early = _target(config, 50, *PATCH[4], merit=80, minutes=30, deadline=T0 + 40 * MIN)
    filler = _target(config, 100, *PATCH[3], merit=10, minutes=600, snapshot=20)
    scheduler = TimeNetworkScheduler(
        config,
        [series, early, filler],
        BEGIN,
        BEGIN + timedelta(hours=8),
        step_size=STEP,
        time_limit=0.0,
        seed=1,
    )
    found = []
    inner = scheduler._networks_first_visits

    def recorded():  # type: ignore[no-untyped-def]
        blocks = inner()
        found.append([(int(b.entry.obsid), float(b.entry.begin)) for b in blocks])
        return blocks

    scheduler._networks_first_visits = recorded  # type: ignore[method-assign]
    plan = scheduler.schedule()

    assert len(found[0]) == 1
    obsid, begin = found[0][0]
    assert obsid == 2
    assert begin > T0 + slack
    visits = [e.visit for e in science_entries(plan) if int(e.obsid) == 2]
    assert visits == [0, 1, 2]
