"""MipOnlyScheduler builds its plan from the time-indexed mixed-integer
program alone: no priority-first plan, ceiling or local search."""

from datetime import timedelta

import pytest

pytest.importorskip("ortools")

from conops import create_ditl  # noqa: E402
from conops.config import SchedulerConfig, SchedulerKind, SchedulerMode  # noqa: E402
from conops.schedulers import (  # noqa: E402
    LocalSearchScheduler,
    MipOnlyScheduler,
    TimeNetworkScheduler,
    scheduler_class,
)
from conops.schedulers.mip_scheduler import SOLVERS  # noqa: E402

from .planning_scenario import BEGIN, make_config, patch_targets, replay  # noqa: E402
from .test_consecutive_groups import END, HOURS  # noqa: E402
from .test_skeleton_search_scheduler import _merit_seconds, _seconds  # noqa: E402

BUNDLED = [solver for solver in SOLVERS if solver not in ("gurobi", "oxmip")]


def _mip_only(config, targets, **options):  # type: ignore[no-untyped-def]
    options.setdefault("solver_time_limit", 20.0)
    return MipOnlyScheduler(config, targets, BEGIN, END, step_size=60, **options)


@pytest.mark.parametrize("solver", [*BUNDLED, "oxmip"])
def test_each_solver_gives_a_plan_that_flies(solver: str) -> None:
    if solver == "oxmip":
        pytest.importorskip("oxmip")
    config = make_config(HOURS)
    targets = patch_targets(config)
    planner = _mip_only(config, targets, solver=solver)
    plan = planner.schedule()
    assert len(planner.solutions) == 1
    assert set(planner.solver_statuses) <= {"optimal", "feasible"}
    solution = planner.solutions[0]
    assert solution.objective <= solution.bound * (1 + 1e-6) + 1e-6
    assert solution.variables > 0
    assert solution.constraints > 0
    assert planner.decoded_scores
    assert planner.score == pytest.approx(max(planner.decoded_scores))
    assert _merit_seconds(plan, targets) > 0
    replay(config, plan, end=END)


def test_it_runs_no_other_planner(monkeypatch: pytest.MonkeyPatch) -> None:
    def never(*args: object, **kwargs: object) -> None:
        raise AssertionError("the MIP-only scheduler ran another planner")

    monkeypatch.setattr(LocalSearchScheduler, "_start_from_priority_plan", never)
    monkeypatch.setattr(LocalSearchScheduler, "_search", never)
    monkeypatch.setattr(LocalSearchScheduler, "_priority_incumbent", never)
    config = make_config(HOURS)
    targets = patch_targets(config)
    planner = _mip_only(config, targets)
    assert not isinstance(planner, TimeNetworkScheduler)
    plan = planner.schedule()
    assert _merit_seconds(plan, targets) > 0
    assert planner.search_iterations == []


def test_the_plan_holds_no_more_than_each_target_has_left() -> None:
    config = make_config(HOURS)
    targets = patch_targets(config)
    planner = _mip_only(config, targets)
    planner.schedule()
    wanted = {int(t.obsid): float(t.exptime or t.ss_max) for t in targets}
    for obsid, seconds in wanted.items():
        assert _seconds(planner.plan, obsid) <= seconds + 1e-6


def test_refinements_solve_the_program_again_at_most_that_many_times() -> None:
    config = make_config(HOURS)
    targets = patch_targets(config)
    planner = _mip_only(config, targets, refinements=2)
    plan = planner.schedule()
    assert 1 <= len(planner.solutions) <= 3
    replay(config, plan, end=END)


def test_it_reports_the_gap_from_the_plan_to_the_solvers_bound() -> None:
    config = make_config(HOURS)
    targets = patch_targets(config)
    planner = _mip_only(config, targets, mip_gap=0.0)
    assert planner.solver_gap is None
    assert planner.optimality_gap is None
    planner.schedule()
    solution = planner.solutions[-1]
    assert planner.solver_gap == solution.gap
    assert planner.optimality_gap == pytest.approx(
        max(0.0, 1 - planner.score / solution.bound)
    )
    assert 0 <= planner.optimality_gap < 1


def test_it_reports_what_its_plan_collects() -> None:
    config = make_config(HOURS)
    targets = patch_targets(config)
    planner = _mip_only(config, targets)
    plan = planner.schedule()
    assert planner.merit_weighted_seconds == pytest.approx(
        _merit_seconds(plan, targets)
    )


def test_the_plan_is_the_same_every_time() -> None:
    plans = []
    for _ in range(2):
        config = make_config(HOURS)
        targets = patch_targets(config)
        plan = _mip_only(config, targets).schedule()
        plans.append([(int(e.obsid), float(e.begin), float(e.end)) for e in plan])
    assert plans[0] == plans[1]


@pytest.mark.parametrize(
    "options",
    [
        {"solver": "none"},
        {"slot": timedelta(0)},
        {"solver_time_limit": 0.0},
        {"mip_gap": 1.0},
        {"slew_share": 1.5},
        {"refinements": -1},
    ],
)
def test_its_settings_are_checked(options: dict[str, object]) -> None:
    config = make_config(HOURS)
    with pytest.raises(ValueError):
        _mip_only(config, patch_targets(config), **options)


def test_the_configuration_names_it_and_its_settings() -> None:
    assert scheduler_class(SchedulerKind.MIP_ONLY) is MipOnlyScheduler
    assert SchedulerKind("mip_only") is SchedulerKind.MIP_ONLY
    settings = SchedulerConfig(
        mode=SchedulerMode.PLANNED,
        kind=SchedulerKind.MIP_ONLY,
        mip_solver="scip",
        mip_gap=0.01,
        slot_seconds=600.0,
        slew_share=0.4,
        solver_time_limit=5.0,
        workers=2,
    )
    options = settings.scheduler_options()
    assert options["slew_share"] == 0.4
    assert options["solver"] == "scip"
    assert options["mip_gap"] == 0.01
    assert options["slot"] == timedelta(minutes=10)
    assert options["solver_time_limit"] == 5.0
    assert options["workers"] == 2
    with pytest.raises(ValueError, match="do not apply"):
        SchedulerConfig(kind=SchedulerKind.MIP_ONLY, chunk_seconds=3600.0)


def test_a_planned_run_flies_its_plan() -> None:
    config = make_config(HOURS)
    config.scheduler = SchedulerConfig(
        mode=SchedulerMode.PLANNED,
        kind=SchedulerKind.MIP_ONLY,
        solver_time_limit=20.0,
    )
    targets = patch_targets(config)
    ditl = create_ditl(config, targets, BEGIN, END)
    ditl.step_size = 60
    assert ditl.calc()
    assert ditl.validate_plan_matches_execution() == []
