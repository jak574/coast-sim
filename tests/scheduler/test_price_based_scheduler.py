"""PriceBasedScheduler prices the horizon's time and places requests by
what they pay for it."""

from datetime import timedelta

import numpy as np
import pytest

from conops import create_ditl
from conops.config import SchedulerConfig, SchedulerKind, SchedulerMode
from conops.config.scheduler import ReplanSettings
from conops.ditl import RollingHorizonDITL
from conops.schedulers import (
    ConstrainedFirstScheduler,
    PriceBasedScheduler,
    PriorityScheduler,
    scheduler_class,
)
from conops.targets import Pointing, VisitWindow

from .planning_scenario import (
    BEGIN,
    HOUR,
    MIN,
    PATCH,
    T0,
    make_config,
    make_target,
    replay,
    science_entries,
)
from .test_consecutive_groups import END as GROUP_END
from .test_consecutive_groups import (
    TIMED,
    _assert_window_kept,
    _config,
    _timed_against_group,
)

HOURS = 6
RUN_END = BEGIN + timedelta(hours=HOURS)
WINDOW = (T0 + 60 * MIN, T0 + 80 * MIN)
FREE = 100


def _targets(config, free_merit, timed_merit, minutes, snapshot):  # type: ignore[no-untyped-def]
    """A request that can be observed at any time, and a visit of half an
    hour that has to begin an hour in."""
    free = make_target(
        config, FREE, *PATCH[2], merit=free_merit, minutes=minutes, snapshot=snapshot
    )
    timed = Pointing(
        config=config,
        obsid=TIMED,
        name="Timed",
        ra=PATCH[4][0],
        dec=PATCH[4][1],
        merit=timed_merit,
        fom=timed_merit,
        ss_min=30 * MIN,
        ss_max=30 * MIN,
        visit_windows=[VisitWindow(start=WINDOW[0], deadline=WINDOW[1])],
    )
    return [free, timed]


def _plan(scheduler, config, targets, end=RUN_END):  # type: ignore[no-untyped-def]
    planner = scheduler(config, targets, BEGIN, end, step_size=60, include_passes=False)
    return planner, planner.schedule()


def _seconds(plan, obsid: int) -> float:  # type: ignore[no-untyped-def]
    return sum(float(e.exposure or 0) for e in plan if int(e.obsid) == obsid)


def _merit_seconds(plan, merits: dict[int, float]) -> float:  # type: ignore[no-untyped-def]
    return sum(merit * _seconds(plan, obsid) for obsid, merit in merits.items())


def test_a_request_with_room_elsewhere_leaves_a_window_to_the_visit() -> None:
    """Four hours that fit after the window: both are observed whole, where
    placing by value starts the four hours at once and loses the visit."""
    config = make_config(HOURS)
    _, by_value = _plan(PriorityScheduler, config, _targets(config, 900, 500, 240, 240))
    assert _seconds(by_value, TIMED) == 0

    config = make_config(HOURS)
    planner, plan = _plan(
        PriceBasedScheduler, config, _targets(config, 900, 500, 240, 240)
    )
    [visit] = [e for e in plan if int(e.obsid) == TIMED]
    assert WINDOW[0] <= float(visit.collection_begin) <= WINDOW[1]
    assert _seconds(plan, FREE) == 240 * MIN
    assert planner.merit_weighted_seconds == 500 * 30 * MIN + 900 * 240 * MIN
    replay(config, plan, end=RUN_END)


def test_time_with_no_room_elsewhere_goes_to_the_merit() -> None:
    """A request that wants ten hours of a horizon of six, and a visit
    inside it: whichever has more merit has the time, whether or not it is
    the one with a window."""
    merits = {FREE: 900.0, TIMED: 500.0}
    config = make_config(HOURS)
    _, windows_first = _plan(
        ConstrainedFirstScheduler, config, _targets(config, 900, 500, 600, 30)
    )
    assert _seconds(windows_first, TIMED) == 30 * MIN
    config = make_config(HOURS)
    _, priced = _plan(PriceBasedScheduler, config, _targets(config, 900, 500, 600, 30))
    assert _seconds(priced, TIMED) == 0
    assert _merit_seconds(priced, merits) > _merit_seconds(windows_first, merits)

    config = make_config(HOURS)
    _, priced = _plan(PriceBasedScheduler, config, _targets(config, 100, 900, 600, 30))
    assert _seconds(priced, TIMED) == 30 * MIN


@pytest.mark.parametrize(
    "merits", [(900, 500), (900, 100), (100, 900)], ids=["near", "free", "timed"]
)
def test_no_plan_collects_more_than_the_bound(merits: tuple[int, int]) -> None:
    weights = {FREE: float(merits[0]), TIMED: float(merits[1])}
    config = make_config(HOURS)
    planner, plan = _plan(
        PriceBasedScheduler, config, _targets(config, *merits, 330, 30)
    )
    assert planner.upper_bound_seconds is not None
    assert planner.upper_bound_seconds >= planner.merit_weighted_seconds
    assert planner.merit_weighted_seconds == _merit_seconds(plan, weights)
    for scheduler in (PriorityScheduler, ConstrainedFirstScheduler):
        config = make_config(HOURS)
        _, other = _plan(scheduler, config, _targets(config, *merits, 330, 30))
        assert planner.upper_bound_seconds >= _merit_seconds(other, weights)
    # Never more than every second of the horizon at the higher merit.
    assert planner.upper_bound_seconds <= max(merits) * HOURS * HOUR


def test_time_is_free_where_nothing_competes_for_it() -> None:
    config = make_config(HOURS)
    alone = [make_target(config, FREE, *PATCH[2], merit=900, minutes=60, snapshot=60)]
    planner, plan = _plan(PriceBasedScheduler, config, alone)
    assert planner.prices is not None
    assert len(planner.prices.edges) == len(planner.prices.per_second) + 1
    assert not planner.prices.per_second.any()
    assert planner.upper_bound_seconds == 900 * 60 * MIN
    assert _seconds(plan, FREE) == 60 * MIN


def test_contested_time_has_a_price_no_higher_than_the_merit_it_displaces() -> None:
    # Ten hours wanted of a horizon of six.
    config = make_config(HOURS)
    planner, _ = _plan(PriceBasedScheduler, config, _targets(config, 900, 500, 600, 30))
    assert planner.prices is not None
    prices = planner.prices.per_second
    assert prices.max() > 0
    assert prices.max() <= 900
    assert np.all(prices >= 0)


def test_a_consecutive_group_runs_unbroken_around_the_visit() -> None:
    config = _config()
    planner = PriceBasedScheduler(
        config, _timed_against_group(config), BEGIN, GROUP_END, step_size=60
    )
    plan = planner.schedule()
    _assert_window_kept(plan)
    assert planner.upper_bound_seconds >= planner.merit_weighted_seconds
    replay(config, plan, end=GROUP_END)


def test_the_plan_is_the_same_every_time() -> None:
    plans = []
    for _ in range(2):
        config = make_config(HOURS)
        _, plan = _plan(
            PriceBasedScheduler, config, _targets(config, 900, 500, 330, 30)
        )
        plans.append([(int(e.obsid), float(e.begin), float(e.end)) for e in plan])
    assert plans[0] == plans[1]


def test_its_settings_are_checked() -> None:
    config = make_config(HOURS)
    with pytest.raises(ValueError, match="price_step must be positive"):
        PriceBasedScheduler(config, [], BEGIN, RUN_END, price_step=0)
    with pytest.raises(ValueError, match="price_iterations"):
        PriceBasedScheduler(config, [], BEGIN, RUN_END, price_iterations=0)


def test_the_configuration_names_the_scheduler() -> None:
    assert SchedulerKind("price_based") is SchedulerKind.PRICE_BASED
    assert scheduler_class(SchedulerKind.PRICE_BASED) is PriceBasedScheduler
    with pytest.raises(ValueError, match="do not apply to the price_based"):
        SchedulerConfig(kind=SchedulerKind.PRICE_BASED, max_iterations=10)


def test_a_rolling_run_plans_with_it_and_flies_the_plan() -> None:
    config = make_config(HOURS)
    config.scheduler = SchedulerConfig(
        mode=SchedulerMode.ROLLING,
        kind=SchedulerKind.PRICE_BASED,
        include_passes=False,
        replanning=ReplanSettings(
            horizon_seconds=4 * HOUR,
            replan_interval_seconds=2 * HOUR,
            commit_lead_time_seconds=10 * MIN,
        ),
    )
    ditl = create_ditl(config, _targets(config, 900, 500, 240, 240), BEGIN, RUN_END)
    assert isinstance(ditl, RollingHorizonDITL)
    assert ditl.scheduler is PriceBasedScheduler
    ditl.step_size = 60
    assert ditl.calc()
    assert ditl.validate_plan_matches_execution() == []
    visit = [e for e in science_entries(ditl.plan) if int(e.obsid) == TIMED]
    assert visit and WINDOW[0] <= float(visit[0].collection_begin) <= WINDOW[1]
