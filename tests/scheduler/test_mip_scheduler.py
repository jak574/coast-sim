"""MipScheduler selects what to observe, and when each consecutive group
begins, with a time-indexed mixed-integer program, and decodes the answer
with the planner's rules."""

from datetime import timedelta

import pytest

pytest.importorskip("ortools")

from conops import create_ditl  # noqa: E402
from conops.config import SchedulerConfig, SchedulerKind, SchedulerMode  # noqa: E402
from conops.config.scheduler import ReplanSettings  # noqa: E402
from conops.ditl import RollingHorizonDITL  # noqa: E402
from conops.schedulers import (  # noqa: E402
    MipScheduler,
    PriorityScheduler,
    scheduler_class,
)
from conops.schedulers.mip_scheduler import SOLVERS  # noqa: E402

from .planning_scenario import BEGIN, MIN, make_config, patch_targets, replay  # noqa: E402
from .test_consecutive_groups import (  # noqa: E402
    END,
    HOURS,
    ORDER,
    TIMED,
    _assert_consecutive,
    _assert_window_kept,
    _config,
    _timed_against_group,
)
from .test_skeleton_search_scheduler import (  # noqa: E402
    VISITS,
    _group_against_visits,
    _merit_seconds,
    _seconds,
)

BUNDLED = [solver for solver in SOLVERS if solver not in ("gurobi", "oxmip")]


def _mip(config, targets, **options):  # type: ignore[no-untyped-def]
    options.setdefault("max_iterations", 0)
    options.setdefault("solver_time_limit", 20.0)
    return MipScheduler(config, targets, BEGIN, END, step_size=60, **options)


def test_the_program_begins_a_group_where_the_visits_it_closes_are_worth_less() -> None:
    config = _config()
    targets = _group_against_visits(config)
    by_rule = PriorityScheduler(config, targets, BEGIN, END, step_size=60).schedule()
    # By the rule the group waits for every window.
    assert sum(_seconds(by_rule, member) for member in ORDER) < 60 * MIN

    config = _config()
    targets = _group_against_visits(config)
    planner = _mip(config, targets)
    plan = planner.schedule()
    _assert_consecutive(plan, ORDER)
    assert all(_seconds(plan, member) == 40 * MIN for member in ORDER)
    assert _merit_seconds(plan, targets) > _merit_seconds(by_rule, targets)
    assert planner.merit_weighted_seconds == _merit_seconds(plan, targets)
    assert planner.group_starts["campaign"] is not None
    assert planner.group_solution is not None
    assert planner.group_solution.status == "optimal"
    assert planner.group_solution.reserved.keys() == {"campaign"}
    assert _seconds(plan, TIMED) < VISITS * 20 * MIN
    replay(config, plan, end=END)


def test_the_groups_begin_by_the_rule_where_the_program_does_not_settle_them() -> None:
    config = _config()
    targets = _group_against_visits(config)
    planner = _mip(config, targets, settle_groups=False)
    plan = planner.schedule()
    assert planner.group_starts == {}
    assert planner.group_solution is None
    assert sum(_seconds(plan, member) for member in ORDER) < 60 * MIN
    replay(config, plan, end=END)


def test_the_plan_collects_no_less_than_the_priority_plan() -> None:
    config = _config()
    targets = _timed_against_group(config)
    by_rule = PriorityScheduler(config, targets, BEGIN, END, step_size=60).schedule()
    config = _config()
    targets = _timed_against_group(config)
    planner = _mip(config, targets)
    plan = planner.schedule()
    assert _merit_seconds(plan, targets) >= _merit_seconds(by_rule, targets)
    if not planner.group_starts:
        _assert_window_kept(plan)
    replay(config, plan, end=END)


@pytest.mark.parametrize("solver", [*BUNDLED, "oxmip"])
def test_each_solver_gives_a_plan_that_flies(solver: str) -> None:
    if solver == "oxmip":
        pytest.importorskip("oxmip")
    config = make_config(HOURS)
    targets = patch_targets(config)
    by_rule = PriorityScheduler(config, targets, BEGIN, END, step_size=60).schedule()
    config = make_config(HOURS)
    targets = patch_targets(config)
    planner = _mip(config, targets, solver=solver)
    plan = planner.schedule()
    assert planner.solutions
    assert set(planner.solver_statuses) <= {"optimal", "feasible"}
    for solution in planner.solutions:
        assert solution.objective <= solution.bound * (1 + 1e-6) + 1e-6
        assert 0.0 <= solution.gap < 1.0
        assert solution.variables > 0
        assert solution.constraints > 0
    assert len(planner.decoded_scores) == len(planner.kept)
    assert len(planner.start_scores) == len(planner.kept)
    assert planner.mip_plan_kept == any(planner.kept)
    assert _merit_seconds(plan, targets) >= _merit_seconds(by_rule, targets)
    replay(config, plan, end=END)


def test_the_program_selects_no_more_than_each_target_has_left() -> None:
    config = make_config(HOURS)
    targets = patch_targets(config)
    planner = _mip(config, targets)
    planner.schedule()
    wanted = {int(t.obsid): float(t.exptime or t.ss_max) for t in targets}
    per_slot = int(planner.slot.total_seconds() // 60)
    for solution in planner.solutions:
        assert all(stay.seconds > 0 and stay.steps >= 1 for stay in solution.stays)
        # One thing at a time: no two stays begin in the same slot.
        begun = [stay.begins // per_slot for stay in solution.stays]
        assert len(begun) == len(set(begun))
    for obsid, seconds in wanted.items():
        assert _seconds(planner.plan, obsid) <= seconds + 1e-6


def test_the_plan_is_the_same_every_time() -> None:
    plans = []
    for _ in range(2):
        config = _config()
        planner = _mip(config, _group_against_visits(config), workers=1, seed=7)
        plans.append(
            [(int(e.obsid), float(e.begin), float(e.end)) for e in planner.schedule()]
        )
    assert plans[0] == plans[1]


@pytest.mark.parametrize(
    "options",
    [
        {"solver": "simplex"},
        {"slot": timedelta(0)},
        {"solver_time_limit": 0.0},
        {"mip_gap": 1.0},
        {"mip_gap": -0.1},
        {"slew_share": 1.5},
        {"workers": -1},
        {"idle_weight": -1.0},
        {"refinements": -1},
        {"reorder_iterations": -1},
    ],
)
def test_its_settings_are_checked(options: dict[str, object]) -> None:
    config = make_config(HOURS)
    with pytest.raises(ValueError):
        _mip(config, patch_targets(config), **options)


def test_oxmip_begins_a_group_as_the_bundled_solvers_do() -> None:
    pytest.importorskip("oxmip")
    plans = {}
    for solver in ("scip", "oxmip"):
        config = _config()
        targets = _group_against_visits(config)
        planner = _mip(config, targets, solver=solver, mip_gap=0.0, workers=1)
        plans[solver] = _merit_seconds(planner.schedule(), targets)
        assert planner.group_solution is not None
        assert planner.group_solution.status == "optimal"
        assert planner.group_starts["campaign"] is not None
    assert plans["oxmip"] == pytest.approx(plans["scip"], rel=0.05)


def test_the_configuration_names_it_and_its_settings() -> None:
    assert scheduler_class(SchedulerKind.MIP) is MipScheduler
    assert SchedulerKind("mip") is SchedulerKind.MIP
    settings = SchedulerConfig(
        mode=SchedulerMode.PLANNED,
        kind=SchedulerKind.MIP,
        mip_solver="oxmip",
        mip_gap=0.01,
        slot_seconds=600.0,
        solver_time_limit=5.0,
        workers=2,
        time_limit=1.0,
    )
    options = settings.scheduler_options()
    assert options["solver"] == "oxmip"
    assert options["mip_gap"] == 0.01
    assert options["slot"] == timedelta(minutes=10)
    assert options["solver_time_limit"] == 5.0
    assert options["workers"] == 2
    assert options["time_limit"] == 1.0
    assert "solver" not in SchedulerConfig(kind=SchedulerKind.MIP).scheduler_options()


@pytest.mark.parametrize(
    ("kind", "setting"),
    [
        (SchedulerKind.PRIORITY, {"mip_solver": "scip"}),
        (SchedulerKind.LOCAL_SEARCH, {"mip_gap": 0.1}),
        (SchedulerKind.CP_SAT, {"slot_seconds": 900.0}),
        (SchedulerKind.CP_SAT, {"slew_share": 0.5}),
        (SchedulerKind.MIP, {"chunk_seconds": 3600.0}),
        (SchedulerKind.MIP, {"max_candidates": 10}),
    ],
)
def test_a_setting_of_another_scheduler_is_an_error(
    kind: SchedulerKind, setting: dict[str, object]
) -> None:
    with pytest.raises(ValueError, match="do not apply"):
        SchedulerConfig(mode=SchedulerMode.PLANNED, kind=kind, **setting)  # type: ignore[arg-type]


def test_a_rolling_run_plans_with_it_and_flies_the_plan() -> None:
    config = _config()
    config.scheduler = SchedulerConfig(
        mode=SchedulerMode.ROLLING,
        kind=SchedulerKind.MIP,
        max_iterations=0,
        solver_time_limit=20.0,
        replanning=ReplanSettings(
            horizon_seconds=8 * 3600.0, replan_interval_seconds=4 * 3600.0
        ),
    )
    targets = _group_against_visits(config)
    ditl = create_ditl(config, targets, BEGIN, END)
    assert isinstance(ditl, RollingHorizonDITL)
    assert ditl.scheduler is MipScheduler
    ditl.step_size = 60
    assert ditl.calc()
    assert ditl.validate_plan_matches_execution() == []
    _assert_consecutive(ditl.plan, ORDER)
    assert all(_seconds(ditl.plan, member) == 40 * MIN for member in ORDER)
