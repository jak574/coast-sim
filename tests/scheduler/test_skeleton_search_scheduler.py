"""SkeletonSearchScheduler chooses when a consecutive group runs by building
and scoring the plan for each alternative."""

from datetime import timedelta

import pytest

from conops import create_ditl
from conops.config import SchedulerConfig, SchedulerKind, SchedulerMode
from conops.config.scheduler import ReplanSettings
from conops.ditl import RollingHorizonDITL
from conops.schedulers import (
    PriorityScheduler,
    SkeletonSearchScheduler,
    scheduler_class,
)
from conops.targets import Pointing, VisitWindow

from .planning_scenario import BEGIN, HOUR, MIN, PATCH, T0, replay
from .test_consecutive_groups import (
    END,
    ORDER,
    TIMED,
    _assert_consecutive,
    _assert_window_kept,
    _config,
    _targets,
    _timed_against_group,
)

VISITS = 5


def _group_against_visits(config):  # type: ignore[no-untyped-def]
    """The three members, two hours of science, and a target of little merit
    visited for 20 minutes every hour and a half, each visit in a window of
    10 minutes. The windows are closer together than the group is long, so a
    group that waits for each of them never begins."""
    members = _targets(config)[:3]
    windows = [
        VisitWindow(start=T0 + (60 + 90 * k) * MIN, deadline=T0 + (70 + 90 * k) * MIN)
        for k in range(VISITS)
    ]
    timed = Pointing(
        config=config,
        obsid=TIMED,
        name="Timed",
        ra=PATCH[4][0],
        dec=PATCH[4][1],
        merit=5,
        fom=5,
        ss_min=20 * MIN,
        ss_max=20 * MIN,
        visit_windows=windows,
    )
    return [*members, timed]


def _merit_seconds(plan, targets) -> float:  # type: ignore[no-untyped-def]
    merits = {int(t.obsid): float(t.merit) for t in targets}
    return sum(
        merits[int(e.obsid)] * float(e.exposure or 0)
        for e in plan
        if int(e.obsid) in merits and not e.calibration
    )


def _seconds(plan, obsid: int) -> float:  # type: ignore[no-untyped-def]
    return sum(float(e.exposure or 0) for e in plan if int(e.obsid) == obsid)


def test_a_group_runs_where_the_visits_it_closes_are_worth_less() -> None:
    config = _config()
    targets = _group_against_visits(config)
    by_rule = PriorityScheduler(config, targets, BEGIN, END, step_size=60).schedule()
    # By the rule the group waits for every window, and has only what is
    # left of the plan after the last of them.
    assert sum(_seconds(by_rule, member) for member in ORDER) < 60 * MIN

    config = _config()
    targets = _group_against_visits(config)
    planner = SkeletonSearchScheduler(config, targets, BEGIN, END, step_size=60)
    plan = planner.schedule()
    _assert_consecutive(plan, ORDER)
    assert all(_seconds(plan, member) == 40 * MIN for member in ORDER)
    assert _merit_seconds(plan, targets) > _merit_seconds(by_rule, targets)
    assert planner.merit_weighted_seconds == _merit_seconds(plan, targets)
    assert planner.choices["campaign"] is not None
    # Visits the group does not cover are still made.
    assert 0 < _seconds(plan, TIMED) < VISITS * 20 * MIN
    replay(config, plan, end=END)


def test_the_plan_of_the_rule_is_kept_where_nothing_built_scores_more() -> None:
    config = _config()
    by_rule = PriorityScheduler(
        config, _timed_against_group(config), BEGIN, END, step_size=60
    ).schedule()
    config = _config()
    planner = SkeletonSearchScheduler(
        config, _timed_against_group(config), BEGIN, END, step_size=60
    )
    plan = planner.schedule()
    _assert_window_kept(plan)
    assert planner.choices == {}
    assert [(int(e.obsid), float(e.begin), float(e.end)) for e in plan] == [
        (int(e.obsid), float(e.begin), float(e.end)) for e in by_rule
    ]


def test_every_plan_built_is_recorded_and_none_scores_above_the_one_kept() -> None:
    config = _config()
    targets = _group_against_visits(config)
    planner = SkeletonSearchScheduler(
        config, targets, BEGIN, END, step_size=60, max_starts=3
    )
    planner.schedule()
    assert planner.trials[0].choices == {}
    left_out = [trial for trial in planner.trials if None in trial.choices.values()]
    assert len(left_out) == 1
    # The rule's plan, the group left out, and at most three begin times.
    assert 3 <= len(planner.trials) <= 5
    assert max(t.score for t in planner.trials) == pytest.approx(
        planner.merit_weighted_seconds
    )


def test_a_group_the_horizon_ends_inside_is_credited_only_if_the_run_goes_on() -> None:
    """The same plan of four hours: with the run ending where the plan ends
    the score is the science collected; with four more hours of run after
    it, the members the horizon cut off count for the time they would take."""
    horizon_end = BEGIN + timedelta(hours=1, minutes=30)
    scores = {}
    for name, run_end in (("ends", horizon_end), ("goes on", END)):
        config = _config()
        planner = SkeletonSearchScheduler(
            config,
            _targets(config)[:3],
            BEGIN,
            horizon_end,
            step_size=60,
            simulation_end=run_end,
        )
        planner.schedule()
        collected = planner._merit_seconds(planner.timeline)
        assert 0 < collected < planner._group_value(list(planner.targets))
        planner._usual_rate = 0.0
        scores[name] = planner._score(planner.timeline) - collected
    assert scores["ends"] == 0
    assert scores["goes on"] > 0


def test_the_plan_is_the_same_every_time() -> None:
    plans = []
    for _ in range(2):
        config = _config()
        plan = SkeletonSearchScheduler(
            config, _group_against_visits(config), BEGIN, END, step_size=60
        ).schedule()
        plans.append([(int(e.obsid), float(e.begin), float(e.end)) for e in plan])
    assert plans[0] == plans[1]


def test_its_setting_is_checked_and_the_configuration_names_it() -> None:
    config = _config()
    with pytest.raises(ValueError, match="max_starts"):
        SkeletonSearchScheduler(config, [], BEGIN, END, max_starts=0)
    assert SchedulerKind("skeleton_search") is SchedulerKind.SKELETON_SEARCH
    assert scheduler_class(SchedulerKind.SKELETON_SEARCH) is SkeletonSearchScheduler
    with pytest.raises(ValueError, match="do not apply to the skeleton_search"):
        SchedulerConfig(kind=SchedulerKind.SKELETON_SEARCH, max_iterations=10)


def test_a_rolling_run_plans_with_it_and_flies_the_plan() -> None:
    config = _config()
    config.scheduler = SchedulerConfig(
        mode=SchedulerMode.ROLLING,
        kind=SchedulerKind.SKELETON_SEARCH,
        include_passes=False,
        replanning=ReplanSettings(
            horizon_seconds=4 * HOUR,
            replan_interval_seconds=2 * HOUR,
            commit_lead_time_seconds=10 * MIN,
        ),
    )
    targets = _group_against_visits(config)
    ditl = create_ditl(config, targets, BEGIN, END)
    assert isinstance(ditl, RollingHorizonDITL)
    assert ditl.scheduler is SkeletonSearchScheduler
    ditl.step_size = 60
    assert ditl.calc()
    assert ditl.validate_plan_matches_execution() == []
    _assert_consecutive(ditl.plan, ORDER)
    assert all(_seconds(ditl.plan, member) == 40 * MIN for member in ORDER)
