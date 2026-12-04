"""merit_upper_bound gives a ceiling no plan of the schedulers exceeds."""

from datetime import timedelta

import numpy as np
import pytest

from conops.config.observation_categories import ObservationCategory
from conops.schedulers import (
    CpSatScheduler,
    LocalSearchScheduler,
    PriorityScheduler,
    TimeNetwork,
    TimeNetworkScheduler,
    UpperBound,
    merit_upper_bound,
)
from conops.targets import Plan, Pointing

from .planning_scenario import (
    BEGIN,
    CONSTRAINED,
    HOUR,
    MIN,
    PATCH,
    make_config,
    make_target,
)

FAST = {
    PriorityScheduler: {},
    LocalSearchScheduler: {"time_limit": 1.0, "seed": 1},
    CpSatScheduler: {"solver_time_limit": 2.0, "workers": 1, "seed": 1},
    TimeNetworkScheduler: {"time_limit": 1.0, "seed": 1},
}


def _value(plan: Plan, targets: list[Pointing], end: float) -> float:
    """Merit times seconds of science the plan collects in the horizon."""
    merits = {int(t.obsid): float(t.merit) for t in targets}
    start = BEGIN.timestamp()
    return sum(
        merits[int(e.obsid)] * e.collection_seconds_between(start, end)
        for e in plan
        if int(e.obsid) in merits
    )


def _fixed_targets(config) -> list[Pointing]:  # type: ignore[no-untyped-def]
    return [
        make_target(config, 100 + i, ra, dec, merit=90 - 7 * i, minutes=60, snapshot=20)
        for i, (ra, dec) in enumerate(PATCH + CONSTRAINED)
    ]


def _random_targets(config) -> list[Pointing]:  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(5)
    return [
        make_target(
            config,
            100 + i,
            rng.uniform(0, 360),
            rng.uniform(-90, 90),
            merit=rng.uniform(10, 100),
            minutes=2000 / 60,
            snapshot=1000 / 60,
            ss_min=5,
        )
        for i in range(40)
    ]


SCENARIOS = {
    "patch and constrained": (_fixed_targets, 4, {}),
    "with ground passes": (_fixed_targets, 12, {"stations": True}),
    "random sky": (_random_targets, 6, {}),
    # The first three targets share a budget of half an hour, less than the
    # three hours they ask for.
    "time budget": (
        _fixed_targets,
        4,
        {
            "categories": [
                ObservationCategory(
                    name="capped",
                    obsid_min=100,
                    obsid_max=103,
                    time_budget_seconds=1800.0,
                )
            ]
        },
    ),
}


@pytest.mark.parametrize("scheduler", list(FAST), ids=lambda c: c.__name__)
@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_no_plan_collects_more_than_the_ceiling(scheduler, scenario) -> None:  # type: ignore[no-untyped-def]
    if scheduler is CpSatScheduler:
        pytest.importorskip("ortools")
    make, hours, options = SCENARIOS[scenario]
    config = make_config(hours, **options)
    targets = make(config)
    end = BEGIN + timedelta(hours=hours)

    bound = merit_upper_bound(config, targets, BEGIN, end, step_size=60)
    plan = scheduler(
        config, targets, BEGIN, end, step_size=60, **FAST[scheduler]
    ).schedule()

    value = _value(plan, targets, end.timestamp())
    assert value > 0
    assert value <= bound.merit_weighted_seconds * (1 + 1e-9)


def test_one_target_is_held_to_its_exposure() -> None:
    config = make_config(4, open_sky=True)
    target = make_target(config, 100, 110.0, 10.0, merit=40.0, minutes=60)

    bound = merit_upper_bound(
        config, [target], BEGIN, BEGIN + timedelta(hours=4), step_size=60
    )

    assert bound.merit_weighted_seconds >= 40.0 * HOUR
    assert bound.merit_weighted_seconds == pytest.approx(40.0 * HOUR, rel=0.01)


def _two_targets_a_slew_apart():  # type: ignore[no-untyped-def]
    """Two targets 90 degrees apart, each asking for half of a two-hour
    horizon. At 1 degree a second with 30 s to settle, the slew between them
    takes 120 s, so the best plan collects one whole and the other all but
    that slew."""
    config = make_config(2, open_sky=True)
    targets = [
        make_target(
            config, 100, 0.0, 0.0, merit=90.0, minutes=60, snapshot=10, ss_min=5
        ),
        make_target(
            config, 101, 90.0, 0.0, merit=80.0, minutes=60, snapshot=10, ss_min=5
        ),
    ]
    return config, targets


def test_a_slew_forced_only_by_exposure_limits_is_not_in_the_ceiling() -> None:
    """The ceiling prices the exposure limits and does not enforce them, so
    it lies between the best plan, which pays for the slew, and both targets
    collected whole: half of the horizon at each target without a slew
    meets the limits on average, and the ceiling cannot exclude it."""
    config, targets = _two_targets_a_slew_apart()

    bound = merit_upper_bound(
        config, targets, BEGIN, BEGIN + timedelta(hours=2), step_size=60
    )

    without_slew = 90.0 * HOUR + 80.0 * HOUR
    with_slew = 90.0 * HOUR + 80.0 * (HOUR - 2 * MIN)
    assert bound.merit_weighted_seconds >= with_slew
    assert bound.merit_weighted_seconds == pytest.approx(without_slew, rel=0.001)


def test_the_networks_plan_pays_for_the_slew() -> None:
    config, targets = _two_targets_a_slew_apart()
    planner = PriorityScheduler(
        config, targets, BEGIN, BEGIN + timedelta(hours=2), step_size=60
    )
    planner._reserve_fixed()
    network = TimeNetwork.of(planner)

    visits = network.rollout(network.bound().prices)

    assert [(v.obsid, v.seconds) for v in visits] == [
        (100, HOUR),
        (101, HOUR - 2 * MIN),
    ]
    assert visits[1].release == BEGIN.timestamp() + HOUR


def test_targets_sharing_a_time_budget_are_held_to_it_together() -> None:
    """Two targets of a category with half an hour's budget: together they
    collect no more than half an hour, at the higher merit at best."""
    budget = ObservationCategory(
        name="capped", obsid_min=100, obsid_max=102, time_budget_seconds=1800.0
    )
    config = make_config(2, open_sky=True, categories=[budget])
    targets = [
        make_target(config, 100, 110.0, 10.0, merit=90.0, minutes=60),
        make_target(config, 101, 115.0, 10.0, merit=80.0, minutes=60),
    ]

    bound = merit_upper_bound(
        config, targets, BEGIN, BEGIN + timedelta(hours=2), step_size=60
    )

    assert bound.merit_weighted_seconds >= 90.0 * 1800.0
    assert bound.merit_weighted_seconds == pytest.approx(90.0 * 1800.0, rel=0.01)


def test_any_prices_give_a_ceiling() -> None:
    """The ceiling holds at whatever prices the search stops at: one price
    update gives a higher ceiling than many, and both are above the plan."""
    config = make_config(6)
    targets = _random_targets(config)
    end = BEGIN + timedelta(hours=6)
    plan = PriorityScheduler(config, targets, BEGIN, end, step_size=60).schedule()
    value = _value(plan, targets, end.timestamp())

    rough = merit_upper_bound(config, targets, BEGIN, end, step_size=60, iterations=1)
    settled = merit_upper_bound(config, targets, BEGIN, end, step_size=60)

    assert value <= settled.merit_weighted_seconds <= rough.merit_weighted_seconds
    assert settled.merit_weighted_seconds < rough.merit_weighted_seconds


def test_nothing_to_plan_has_a_ceiling_of_zero() -> None:
    config = make_config(1)

    bound = merit_upper_bound(config, [], BEGIN, BEGIN + timedelta(hours=1))

    assert bound.merit_weighted_seconds == 0.0


def test_the_gap_is_the_share_of_the_ceiling_a_plan_falls_short_by() -> None:
    bound = UpperBound(100.0, np.zeros(0), 0)

    assert bound.gap(80.0) == pytest.approx(0.2)
    assert bound.gap(100.0) == 0.0
    assert UpperBound(0.0, np.zeros(0), 0).gap(10.0) == 0.0
