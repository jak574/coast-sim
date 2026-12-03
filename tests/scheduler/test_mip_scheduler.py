"""MipScheduler solves each chunk as a mixed-integer program, window by
window, and decodes it exactly."""

from datetime import timedelta

import numpy as np
import pytest

pytest.importorskip("ortools")

from conops import create_ditl  # noqa: E402
from conops.config import (  # noqa: E402
    MissionConfig,
    SchedulerConfig,
    SchedulerKind,
    SchedulerMode,
)
from conops.config.scheduler import ReplanSettings  # noqa: E402
from conops.ditl import RollingHorizonDITL  # noqa: E402
from conops.schedulers import (  # noqa: E402
    MipScheduler,
    PriorityScheduler,
    scheduler_class,
)
from conops.schedulers import mip_scheduler as mip  # noqa: E402
from conops.targets import Plan, Pointing  # noqa: E402

from .planning_scenario import (  # noqa: E402
    BEGIN,
    CONSTRAINED,
    HOUR,
    MIN,
    PATCH,
    replay,
)
from .planning_scenario import make_config as _config  # noqa: E402
from .planning_scenario import make_target as _target  # noqa: E402

SOLVERS = list(mip.SOLVERS)


def _targets(config: MissionConfig) -> list[Pointing]:
    return [
        _target(config, 100 + i, ra, dec, merit=90 - 7 * i, minutes=60, snapshot=20)
        for i, (ra, dec) in enumerate(PATCH + CONSTRAINED)
    ]


def _random_targets(config: MissionConfig) -> list[Pointing]:
    """Targets whose snapshots straddle Earth occultations, so the plan in
    order of priority leaves time a better order uses."""
    rng = np.random.default_rng(5)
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
        for i in range(40)
    ]


def _value(plan: Plan, targets: list[Pointing]) -> float:
    merits = {int(t.obsid): float(t.merit) for t in targets}
    return sum(
        merits[int(e.obsid)] * float(e.exposure or 0)
        for e in plan
        if int(e.obsid) in merits
    )


def _planner(config, targets, hours, **options):  # type: ignore[no-untyped-def]
    settings = {"solver_time_limit": 4.0, "workers": 1, "seed": 1, **options}
    return MipScheduler(
        config, targets, BEGIN, BEGIN + timedelta(hours=hours), step_size=60, **settings
    )


def _by_priority(make, hours, **config_options) -> float:  # type: ignore[no-untyped-def]
    config = _config(hours, **config_options)
    targets = make(config)
    plan = PriorityScheduler(
        config, targets, BEGIN, BEGIN + timedelta(hours=hours), step_size=60
    ).schedule()
    return _value(plan, targets)


@pytest.mark.parametrize("solver", SOLVERS)
def test_a_plan_is_no_worse_than_by_priority_and_is_flown_as_planned(
    solver: str,
) -> None:
    config = _config(4)
    targets = _targets(config)
    planner = _planner(config, targets, 4, solver=solver)
    plan = planner.schedule()
    assert _value(plan, targets) >= _by_priority(_targets, 4)
    assert set(planner.solver_statuses) <= {"OPTIMAL", "FEASIBLE"}
    replay(config, plan, end=BEGIN + timedelta(hours=4))


def test_a_plan_with_ground_passes_is_flown_as_planned() -> None:
    config = _config(12, stations=True)
    targets = _targets(config)
    planner = _planner(config, targets, 12, chunk=timedelta(hours=3))
    plan = planner.schedule()
    assert len(planner.solver_chunks_used) == 4
    assert _value(plan, targets) >= _by_priority(_targets, 12, stations=True)
    replay(config, plan, end=BEGIN + timedelta(hours=12))


def test_a_better_order_than_by_priority_is_found() -> None:
    config = _config(6)
    targets = _random_targets(config)
    planner = _planner(config, targets, 6, solver_time_limit=12.0)
    plan = planner.schedule()
    assert _value(plan, targets) > _by_priority(_random_targets, 6)
    assert any(planner.solver_chunks_used)
    replay(config, plan, end=BEGIN + timedelta(hours=6))


@pytest.mark.parametrize("window", [None, timedelta(minutes=20)])
def test_a_chunk_is_solved_whole_or_window_by_window(
    window: timedelta | None,
) -> None:
    config = _config(4)
    targets = _targets(config)
    planner = _planner(config, targets, 4, window=window)
    plan = planner.schedule()
    assert _value(plan, targets) >= _by_priority(_targets, 4)
    replay(config, plan, end=BEGIN + timedelta(hours=4))


@pytest.mark.parametrize(
    ("make", "hours", "options"),
    [
        (_targets, 4, {}),
        (_targets, 12, {"stations": True}),
        (_random_targets, 6, {}),
    ],
)
def test_the_model_holds_the_plan_it_starts_from(  # type: ignore[no-untyped-def]
    make, hours, options, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With what the starting plan observes, when and in what order held as
    it is, every chunk's model has a solution. A constraint that the
    decoder's exact checks do not make, or a capacity constraint that cuts
    off a real plan, would leave a chunk with none."""
    held: list[str] = []
    run = mip._MipChunkModel._run

    def hold(self, start, time_limit):  # type: ignore[no-untyped-def]
        changed = self._fix_outside(self.hint, 0.0, 0.0)
        try:
            status, values, objective = run(self, self.hint, time_limit)
        finally:
            self._restore(changed)
        held.append(status)
        return status, values, objective

    monkeypatch.setattr(mip._MipChunkModel, "_run", hold)
    config = _config(hours, **options)
    planner = _planner(config, make(config), hours, window=None)
    planner.schedule()
    assert held
    assert set(held) <= {"OPTIMAL", "FEASIBLE"}


@pytest.mark.parametrize("solver", SOLVERS)
def test_a_snapshot_can_arrive_long_after_a_battery_run_it_could_have_been_in(
    solver: str,
) -> None:
    """A snapshot that could arrive in either of two battery runs, held to
    arrive long after the first ends. Its energy in the first run, whose
    literal is off, is evaluated all the same, and is as large as the time
    from that run's end to the arrival; the big-M that cancels it must be
    sized for that, or the model has no solution where the plan has one."""
    from conops.schedulers.cpsat_scheduler import _ChunkBattery, _Task

    origin = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    tasks = [
        _Task(None, origin, (0, 0)),
        _Task(
            (1, 0.0),
            origin,
            (0, 15_000),
            collection=(600, 600),
            window=(0, 20_000),
            rate=1.0,
            power=(300, 300),
        ),
    ]
    battery = _ChunkBattery(
        edges=[1000],
        sunlit=[False, True],
        entering=0,
        idle=[0, 0],
        slew=[0, 0],
        fixed=[0, 0],
        limit=1000 * 3600,
        floor=0,
        horizon=20_000,
    )
    chunk = mip._MipChunkModel(
        tasks,
        np.zeros((2, 2), dtype=np.int64),
        60,
        20_000,
        {1: 1e9},
        None,
        battery,
        solver=solver,
        window=None,
    )
    chunk.arrival[1].lower_bound = chunk.arrival[1].upper_bound = 12_000
    chunk.present[1].lower_bound = 1
    mathopt = mip._mathopt()
    result = mathopt.solve(
        chunk.model,
        mathopt.SolverType.GSCIP if solver == "scip" else mathopt.SolverType.HIGHS,
        params=mathopt.SolveParameters(
            time_limit=timedelta(seconds=10),
            threads=1 if solver == "scip" else None,
        ),
    )

    assert result.has_primal_feasible_solution()


def test_scip_runs_on_one_thread_whatever_the_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With more than one thread SCIP runs concurrent solvers, which can all
    stop with status unknown; MathOpt then raises instead of returning the
    solutions found, and the plan fails."""
    mathopt = mip._mathopt()
    solve = mathopt.solve
    threads: list[int | None] = []

    def record(model, solver_type, *args, params=None, **kwargs):  # type: ignore[no-untyped-def]
        threads.append(params.threads)
        return solve(model, solver_type, *args, params=params, **kwargs)

    monkeypatch.setattr(mathopt, "solve", record)
    config = _config(3)
    _planner(config, _targets(config), 3, workers=8, solver="scip").schedule()
    assert threads
    assert set(threads) == {1}


def test_the_targets_given_are_not_changed() -> None:
    config = _config(3)
    targets = _targets(config)
    _planner(config, targets, 3).schedule()
    assert all(t.exptime == 60 * MIN for t in targets)


def test_its_settings_are_checked_and_the_configuration_names_it() -> None:
    config = _config(2)
    with pytest.raises(ValueError, match="solver must be one of"):
        _planner(config, [], 2, solver="cplex")
    with pytest.raises(ValueError, match="window must be positive"):
        _planner(config, [], 2, window=timedelta(0))
    assert SchedulerKind("mip") is SchedulerKind.MIP
    assert scheduler_class(SchedulerKind.MIP) is MipScheduler
    settings = SchedulerConfig(
        kind=SchedulerKind.MIP,
        mip_solver="highs",
        window_seconds=600.0,
        chunk_seconds=2 * HOUR,
    )
    options = settings.scheduler_options()
    assert options["solver"] == "highs"
    assert options["window"] == timedelta(minutes=10)
    assert options["chunk"] == timedelta(hours=2)
    whole = SchedulerConfig(kind=SchedulerKind.MIP, window_seconds=0.0)
    assert whole.scheduler_options()["window"] is None
    with pytest.raises(ValueError, match="do not apply to the cp_sat"):
        SchedulerConfig(kind=SchedulerKind.CP_SAT, mip_solver="scip")


def test_a_rolling_run_plans_with_it_and_flies_the_plan() -> None:
    config = _config(6)
    config.scheduler = SchedulerConfig(
        mode=SchedulerMode.ROLLING,
        kind=SchedulerKind.MIP,
        include_passes=False,
        solver_time_limit=2.0,
        workers=1,
        replanning=ReplanSettings(
            horizon_seconds=3 * HOUR,
            replan_interval_seconds=2 * HOUR,
            commit_lead_time_seconds=10 * MIN,
        ),
    )
    targets = _targets(config)
    ditl = create_ditl(config, targets, BEGIN, BEGIN + timedelta(hours=6))
    assert isinstance(ditl, RollingHorizonDITL)
    assert ditl.scheduler is MipScheduler
    ditl.step_size = 60
    assert ditl.calc()
    assert ditl.validate_plan_matches_execution() == []
