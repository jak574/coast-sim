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
from conops.schedulers.skeleton_search_scheduler import FILLS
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
    # The rule's own plan first, then the plan filled each other way.
    first = planner.trials[0]
    assert (first.choices, first.left_out, first.held, first.fill) == (
        {},
        frozenset(),
        (),
        "merit",
    )
    assert {t.fill for t in planner.trials if not t.choices} == set(FILLS)
    assert any(None in trial.choices.values() for trial in planner.trials)
    # No plan is built twice.
    keys = [
        (tuple(sorted(t.choices.items(), key=str)), t.left_out, t.held, t.fill)
        for t in planner.trials
    ]
    assert len(set(keys)) == len(keys)
    assert max(t.score for t in planner.trials) == pytest.approx(
        planner.merit_weighted_seconds
    )


def test_no_more_plans_are_built_than_the_most_allowed() -> None:
    config = _config()
    targets = _group_against_visits(config)
    by_rule = PriorityScheduler(config, targets, BEGIN, END, step_size=60).schedule()
    config = _config()
    targets = _group_against_visits(config)
    planner = SkeletonSearchScheduler(
        config, targets, BEGIN, END, step_size=60, max_trials=4
    )
    plan = planner.schedule()
    assert len(planner.trials) == 4
    assert _merit_seconds(plan, targets) >= _merit_seconds(by_rule, targets)
    replay(config, plan, end=END)


def _short_against_long(config):  # type: ignore[no-untyped-def]
    """A one-minute exposure of most merit, which occupies three times that
    with its slew, and an observation of a little less merit that takes the
    whole plan and is placed whole or not at all."""
    short = Pointing(
        config=config,
        obsid=SHORT,
        name="Short",
        ra=PATCH[4][0],
        dec=PATCH[4][1],
        merit=100,
        fom=100,
        ss_min=MIN,
        ss_max=MIN,
    )
    long = Pointing(
        config=config,
        obsid=LONG,
        name="Long",
        ra=PATCH[0][0],
        dec=PATCH[0][1],
        merit=90,
        fom=90,
        ss_min=WHOLE,
        ss_max=WHOLE,
    )
    return [short, long]


SHORT, LONG = 901, 902
"""Obsids outside the consecutive group of the configuration."""
WHOLE = 100 * MIN
SHORT_END = BEGIN + timedelta(minutes=103)


def test_a_target_that_collects_little_for_its_time_is_left_out() -> None:
    config = _config()
    targets = _short_against_long(config)
    by_rule = PriorityScheduler(
        config, targets, BEGIN, SHORT_END, step_size=60
    ).schedule()
    # By merit the exposure goes first, and the observation no longer fits.
    assert _seconds(by_rule, SHORT) == MIN
    assert _seconds(by_rule, LONG) == 0

    config = _config()
    targets = _short_against_long(config)
    planner = SkeletonSearchScheduler(
        config, targets, BEGIN, SHORT_END, step_size=60, max_holds=0
    )
    plan = planner.schedule()
    assert _seconds(plan, LONG) == WHOLE
    # Found by another order of filling, or by leaving the exposure out.
    assert planner.fill != "merit" or planner.left_out == frozenset({SHORT})
    by_floor = planner._settle_floor(planner.trials[0])
    assert by_floor.fill == "merit"
    assert by_floor.left_out == frozenset({SHORT})
    assert by_floor.score == 90 * WHOLE
    assert _merit_seconds(plan, targets) > _merit_seconds(by_rule, targets)
    replay(config, plan, end=SHORT_END)

    config = _config()
    targets = _short_against_long(config)
    by_merit_only = SkeletonSearchScheduler(
        config, targets, BEGIN, SHORT_END, step_size=60, floor_levels=0, max_trials=1
    )
    by_merit_only.schedule()
    assert by_merit_only.left_out == frozenset()


def test_science_that_can_wait_counts_in_full_only_where_the_run_ends() -> None:
    """The same plan of an hour and a half, holding a group with no window:
    with the run ending where the plan ends the score is the science
    collected; with more of the run after it the group could run later, and
    counts only at the least merit of any target."""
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
        assert collected > 0
        least = min(float(t.merit) for t in planner.targets)
        seconds = collected and sum(
            float(e.exposure or 0) for e in planner.plan if not e.calibration
        )
        scores[name] = (planner._score(planner.timeline), collected, least * seconds)
    assert scores["ends"][0] == scores["ends"][1]
    assert scores["goes on"][0] == pytest.approx(scores["goes on"][2])
    assert scores["goes on"][0] <= scores["goes on"][1]


def test_a_visit_in_its_window_counts_in_full_where_the_run_goes_on() -> None:
    config = _config()
    # A target of less merit than the visits is what time is worth otherwise.
    filler = Pointing(
        config=config,
        obsid=LONG,
        name="Filler",
        ra=PATCH[0][0],
        dec=PATCH[0][1],
        merit=1,
        fom=1,
        ss_min=10 * MIN,
        ss_max=10 * MIN,
        exptime=600 * MIN,
    )
    targets = [*_group_against_visits(config), filler]
    planner = SkeletonSearchScheduler(
        config,
        targets,
        BEGIN,
        END,
        step_size=60,
        simulation_end=END + timedelta(hours=8),
    )
    plan = planner.schedule()
    # The group can run after the horizon and the visits cannot: no visit
    # is given up for the group, as one is where the run ends with the plan.
    assert _seconds(plan, TIMED) == VISITS * 20 * MIN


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
    for setting, value in (
        ("floor_levels", -1),
        ("max_holds", -1),
        ("max_rounds", 0),
        ("max_trials", 0),
    ):
        with pytest.raises(ValueError, match=setting):
            SkeletonSearchScheduler(config, [], BEGIN, END, **{setting: value})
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


def test_one_fill_gives_the_plan_filled_in_that_order() -> None:
    config = _config()
    planner = SkeletonSearchScheduler(
        config,
        _group_against_visits(config),
        BEGIN,
        END,
        step_size=60,
        fills=("rate",),
        max_trials=2,
    )
    plan = planner.schedule()
    # The rule's plan is built for its overheads and not kept.
    assert [trial.fill for trial in planner.trials] == ["merit", "rate"]
    assert planner.fill == "rate"
    replay(config, plan, end=END)


@pytest.mark.parametrize("fills", [(), ("merit", "soonest")])
def test_fills_must_be_orders_the_planner_has(fills: tuple[str, ...]) -> None:
    config = _config()
    with pytest.raises(ValueError, match="fills"):
        SkeletonSearchScheduler(
            config, _timed_against_group(config), BEGIN, END, fills=fills
        )


@pytest.mark.parametrize(("merit", "first"), [(2000, True), (30, False)])
def test_a_timed_visit_that_outranks_all_untimed_science_is_placed_first(
    monkeypatch: pytest.MonkeyPatch, merit: float, first: bool
) -> None:
    config = _config()
    targets = _timed_against_group(config)
    timed = next(t for t in targets if int(t.obsid) == TIMED)
    timed.merit = merit
    keys: list[tuple[float, ...]] = []
    inner = SkeletonSearchScheduler._selection_key

    def recorded(self, request, shares):  # type: ignore[no-untyped-def]
        key = inner(self, request, shares)
        if int(request.target.obsid) == TIMED and self._fill == "rate":
            keys.append(key)
        return key

    monkeypatch.setattr(SkeletonSearchScheduler, "_selection_key", recorded)
    planner = SkeletonSearchScheduler(
        config, targets, BEGIN, END, step_size=60, fills=("rate",), max_trials=2
    )
    plan = planner.schedule()
    assert planner.fill == "rate"
    # Ahead of every rate, or chosen by its rate with the rest.
    assert keys
    assert all((key[0] == float("inf")) is first for key in keys)
    if first:
        made = [e for e in plan if int(e.obsid) == TIMED and float(e.exposure or 0)]
        assert sum(float(e.exposure or 0) for e in made) == 20 * MIN
        window = timed.visit_windows[0]
        assert window.start <= float(made[0].collection_begin) <= window.deadline
    replay(config, plan, end=END)
