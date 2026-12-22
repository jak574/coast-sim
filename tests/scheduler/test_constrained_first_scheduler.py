"""ConstrainedFirstScheduler places time-bound requests first, then
consecutive groups, then the rest, each by merit alone."""

from datetime import timedelta

import pytest

from conops import create_ditl
from conops.config import SchedulerConfig, SchedulerKind, SchedulerMode, TargetConfig
from conops.config.scheduler import ReplanSettings
from conops.ditl import RollingHorizonDITL
from conops.schedulers import (
    SCHEDULERS,
    ConstrainedFirstScheduler,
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
from .test_consecutive_groups import (
    END,
    ORDER,
    TIMED,
    _assert_consecutive,
    _assert_window_kept,
    _config,
    _order,
    _timed_against_group,
)

HOURS = 6
RUN_END = BEGIN + timedelta(hours=HOURS)
WINDOW = (T0 + 60 * MIN, T0 + 80 * MIN)


def _free_and_timed(config, free_merit: float = 900, timed_merit: float = 500):  # type: ignore[no-untyped-def]
    """A free request of four hours that is visible from the start, and a
    visit of half an hour that has to begin an hour in."""
    free = make_target(
        config, 100, *PATCH[2], merit=free_merit, minutes=240, snapshot=240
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


def _science_seconds(plan, obsid: int) -> float:  # type: ignore[no-untyped-def]
    return sum(float(e.exposure or 0) for e in plan if int(e.obsid) == obsid)


def test_a_time_bound_visit_is_placed_before_a_free_request_with_more_merit() -> None:
    config = make_config(HOURS)
    _, by_value = _plan(PriorityScheduler, config, _free_and_timed(config))
    # Placed by value, the free request starts at once and covers the window.
    assert _science_seconds(by_value, TIMED) == 0

    config = make_config(HOURS)
    planner, plan = _plan(ConstrainedFirstScheduler, config, _free_and_timed(config))
    [visit] = [e for e in plan if int(e.obsid) == TIMED]
    assert WINDOW[0] <= float(visit.collection_begin) <= WINDOW[1]
    assert _science_seconds(plan, TIMED) == 30 * MIN
    assert _science_seconds(plan, 100) == 240 * MIN
    assert planner.merit_weighted_seconds == 500 * 30 * MIN + 900 * 240 * MIN
    replay(config, plan, end=RUN_END)


def test_time_bound_requests_go_in_order_of_merit() -> None:
    """Two visits that want the same half hour: the one with more merit has it."""
    config = make_config(HOURS)
    visits = [
        Pointing(
            config=config,
            obsid=obsid,
            name=f"Timed {obsid}",
            ra=ra,
            dec=dec,
            merit=merit,
            fom=merit,
            ss_min=30 * MIN,
            ss_max=30 * MIN,
            visit_windows=[VisitWindow(start=WINDOW[0], deadline=WINDOW[0] + 5 * MIN)],
        )
        for obsid, (ra, dec), merit in ((201, PATCH[4], 300), (202, PATCH[2], 700))
    ]
    _, plan = _plan(ConstrainedFirstScheduler, config, visits)
    assert _science_seconds(plan, 202) == 30 * MIN
    assert _science_seconds(plan, 201) == 0


def test_a_consecutive_group_runs_unbroken_after_the_time_bound_visit() -> None:
    config = _config()
    planner = ConstrainedFirstScheduler(
        config, _timed_against_group(config), BEGIN, END, step_size=60
    )
    plan = planner.schedule()
    _assert_window_kept(plan)
    replay(config, plan, end=END)


def test_a_group_goes_before_a_time_bound_visit_it_ends_ahead_of() -> None:
    """The group's two hours of visits fit before a window that opens late,
    so the group does not wait for it."""
    config = _config()
    targets = _timed_against_group(config)
    late = (T0 + 5 * HOUR, T0 + 5 * HOUR + 30 * MIN)
    targets[-1] = Pointing.model_validate(
        {
            **targets[-1].model_dump(exclude={"exptime"}),
            "config": config,
            "visit_windows": [VisitWindow(start=late[0], deadline=late[1])],
        }
    )
    plan = ConstrainedFirstScheduler(
        config, targets, BEGIN, END, step_size=60
    ).schedule()
    _assert_consecutive(plan, ORDER)
    order = _order(plan)
    assert order.index(ORDER[-1]) < order.index(TIMED)
    [visit] = [e for e in science_entries(plan) if int(e.obsid) == TIMED]
    assert late[0] <= float(visit.collection_begin) <= late[1]


def test_a_request_is_valued_at_its_merit_alone() -> None:
    """Urgency and the other ranking weights take no part: the merit each
    entry carries is its request's."""
    weights = TargetConfig(urgency_weight=60.0, completion_deficit_weight=40.0)
    config = make_config(HOURS, weights=weights)
    _, plan = _plan(ConstrainedFirstScheduler, config, _free_and_timed(config))
    assert {int(e.obsid): float(e.merit) for e in science_entries(plan)} == {
        TIMED: 500.0,
        100: 900.0,
    }


def test_the_configuration_names_the_scheduler() -> None:
    assert SchedulerKind("constrained_first") is SchedulerKind.CONSTRAINED_FIRST
    assert scheduler_class(SchedulerKind.CONSTRAINED_FIRST) is ConstrainedFirstScheduler
    assert SCHEDULERS[SchedulerKind.CONSTRAINED_FIRST] is ConstrainedFirstScheduler
    with pytest.raises(ValueError, match="do not apply to the constrained_first"):
        SchedulerConfig(kind=SchedulerKind.CONSTRAINED_FIRST, max_iterations=10)


def test_a_rolling_run_plans_with_it_and_flies_the_plan() -> None:
    config = make_config(HOURS)
    config.scheduler = SchedulerConfig(
        mode=SchedulerMode.ROLLING,
        kind=SchedulerKind.CONSTRAINED_FIRST,
        include_passes=False,
        replanning=ReplanSettings(
            horizon_seconds=4 * HOUR,
            replan_interval_seconds=2 * HOUR,
            commit_lead_time_seconds=10 * MIN,
        ),
    )
    ditl = create_ditl(config, _free_and_timed(config), BEGIN, RUN_END)
    assert isinstance(ditl, RollingHorizonDITL)
    assert ditl.scheduler is ConstrainedFirstScheduler
    ditl.step_size = 60
    assert ditl.calc()
    assert ditl.validate_plan_matches_execution() == []
    visit = [e for e in science_entries(ditl.plan) if int(e.obsid) == TIMED]
    assert visit and WINDOW[0] <= float(visit[0].collection_begin) <= WINDOW[1]
    assert _science_seconds(ditl.plan, TIMED) == 30 * MIN
