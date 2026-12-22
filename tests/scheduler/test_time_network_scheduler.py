"""TimeNetworkScheduler plans along the best path through a time-expanded
network, and reports the ceiling on what any plan could collect."""

from datetime import timedelta

import numpy as np
import pytest

from conops import create_ditl
from conops.config import (
    MissionConfig,
    SchedulerConfig,
    SchedulerKind,
    SchedulerMode,
)
from conops.config.scheduler import ReplanSettings
from conops.ditl import RollingHorizonDITL
from conops.schedulers import (
    PriorityScheduler,
    TimeNetwork,
    TimeNetworkScheduler,
    scheduler_class,
)
from conops.targets import Plan, Pointing

from .planning_scenario import (
    BEGIN,
    CONSTRAINED,
    HOUR,
    MIN,
    PATCH,
    replay,
)
from .planning_scenario import make_config as _config
from .planning_scenario import make_target as _target


def _targets(config: MissionConfig) -> list[Pointing]:
    return [
        _target(config, 100 + i, ra, dec, merit=90 - 7 * i, minutes=60, snapshot=20)
        for i, (ra, dec) in enumerate(PATCH + CONSTRAINED)
    ]


def _random_targets(
    config: MissionConfig, count: int = 40, seed: int = 5
) -> list[Pointing]:
    """Targets over the whole sky, so the order they are observed in decides
    how much of the horizon goes to slews."""
    rng = np.random.default_rng(seed)
    return [
        _target(
            config,
            100 + i,
            rng.uniform(0, 360),
            rng.uniform(-90, 90),
            merit=rng.uniform(10, 100),
            minutes=2000 / 60,
            snapshot=1000 / 60,
            ss_min=5,
        )
        for i in range(count)
    ]


def _value(plan: Plan, targets: list[Pointing]) -> float:
    merits = {int(t.obsid): float(t.merit) for t in targets}
    return sum(
        merits[int(e.obsid)] * e.collection_seconds_between(e.begin, e.end)
        for e in plan
        if int(e.obsid) in merits
    )


def _planner(config, targets, hours, **options):  # type: ignore[no-untyped-def]
    settings = {"time_limit": 0.0, "seed": 1, **options}
    return TimeNetworkScheduler(
        config, targets, BEGIN, BEGIN + timedelta(hours=hours), step_size=60, **settings
    )


@pytest.mark.parametrize(
    ("make", "hours", "options"),
    [
        (_targets, 4, {}),
        (_targets, 12, {"stations": True}),
        (_random_targets, 6, {}),
    ],
)
def test_a_plan_is_no_worse_than_by_priority_and_is_flown_as_planned(  # type: ignore[no-untyped-def]
    make, hours, options
) -> None:
    config = _config(hours, **options)
    targets = make(config)
    planner = _planner(config, targets, hours)

    plan = planner.schedule()

    assert planner.score >= planner.initial_score
    replay(config, plan, end=BEGIN + timedelta(hours=hours))


def test_the_plan_collects_what_it_reports_within_the_ceiling() -> None:
    config = _config(6)
    targets = _random_targets(config)
    planner = _planner(config, targets, 6)

    plan = planner.schedule()

    collected = _value(plan, targets)
    ceiling = planner.upper_bound_seconds
    assert ceiling is not None and planner.gap is not None
    assert planner.merit_weighted_seconds == pytest.approx(collected)
    assert 0 < collected <= ceiling
    assert planner.gap == pytest.approx(1 - collected / ceiling)


def test_the_networks_plan_beats_the_plan_in_order_of_merit() -> None:
    """With targets over the whole sky, the plan in order of merit slews far
    between them; the path through the network takes nearer targets, and
    collects more."""
    config = _config(6)
    targets = _random_targets(config, count=80, seed=7)
    planner = _planner(config, targets, 6)

    planner.schedule()

    assert planner.network_plan_kept
    assert planner.network_score is not None
    assert planner.network_score > planner.initial_score


def test_no_paths_leaves_the_plan_by_priority_and_still_gives_the_ceiling() -> None:
    config = _config(4)
    targets = _targets(config)
    end = BEGIN + timedelta(hours=4)
    planner = _planner(config, targets, 4, paths=0)

    plan = planner.schedule()

    by_priority = PriorityScheduler(config, targets, BEGIN, end, step_size=60)
    assert _value(plan, targets) == pytest.approx(
        _value(by_priority.schedule(), targets)
    )
    assert not planner.network_plan_kept
    assert planner.upper_bound_seconds is not None


def test_a_path_holds_each_target_to_its_exposure() -> None:
    config = _config(6)
    targets = _random_targets(config)
    planner = PriorityScheduler(
        config, targets, BEGIN, BEGIN + timedelta(hours=6), step_size=60
    )
    planner._reserve_fixed()
    network = TimeNetwork.of(planner)
    assert network is not None

    visits = network.rollout(network.bound(iterations=20).prices)

    assert visits
    collected: dict[int, float] = {}
    for visit in visits:
        collected[visit.obsid] = collected.get(visit.obsid, 0.0) + visit.seconds
    limits = dict(zip(network.obsids, network.limits))
    assert all(seconds <= limits[obsid] + 1e-6 for obsid, seconds in collected.items())
    releases = [visit.release for visit in visits]
    assert releases == sorted(releases)


def test_a_stay_is_collected_in_snapshots_no_longer_than_the_longest() -> None:
    config = _config(4, open_sky=True)
    target = _target(config, 100, 110.0, 10.0, minutes=60, snapshot=20, ss_min=5)
    planner = PriorityScheduler(
        config, [target], BEGIN, BEGIN + timedelta(hours=4), step_size=60
    )
    planner._reserve_fixed()
    network = TimeNetwork.of(planner)
    assert network is not None

    (visit,) = network.rollout(np.zeros(1))

    assert visit.seconds == pytest.approx(HOUR)
    assert network.snapshots(visit) == pytest.approx([20 * MIN] * 3)


def test_the_targets_given_are_not_changed() -> None:
    config = _config(3)
    targets = _targets(config)
    before = [(t.exptime, t.exposure) for t in targets]
    _planner(config, targets, 3).schedule()
    assert [(t.exptime, t.exposure) for t in targets] == before


def test_its_settings_are_checked_and_the_configuration_names_it() -> None:
    config = _config(1)
    with pytest.raises(ValueError, match="price_iterations"):
        _planner(config, [], 1, price_iterations=0)
    with pytest.raises(ValueError, match="paths"):
        _planner(config, [], 1, paths=9)

    assert scheduler_class(SchedulerKind.TIME_NETWORK) is TimeNetworkScheduler
    settings = SchedulerConfig(
        mode=SchedulerMode.PLANNED, kind=SchedulerKind.TIME_NETWORK, time_limit=2.0
    )
    assert settings.scheduler_options()["time_limit"] == 2.0
    with pytest.raises(ValueError, match="solver_time_limit"):
        SchedulerConfig(
            mode=SchedulerMode.PLANNED,
            kind=SchedulerKind.TIME_NETWORK,
            solver_time_limit=2.0,
        )


def test_a_rolling_run_plans_with_it_and_flies_the_plan() -> None:
    config = _config(6)
    config.scheduler = SchedulerConfig(
        mode=SchedulerMode.ROLLING,
        kind=SchedulerKind.TIME_NETWORK,
        time_limit=0.0,
        seed=1,
        replanning=ReplanSettings(
            horizon_seconds=3 * 3600, replan_interval_seconds=2 * 3600
        ),
    )
    run = create_ditl(config, _targets(config), BEGIN, BEGIN + timedelta(hours=6))
    assert isinstance(run, RollingHorizonDITL)
    assert run.scheduler is TimeNetworkScheduler
    run.step_size = 60
    assert run.calc()
    assert run.validate_plan_matches_execution() == []
    assert len(run.replans) > 1
