"""CpSatOnlyScheduler builds its plan from one CP-SAT interval model of the
whole horizon: no chunks, priority-first plan or local search."""

from datetime import timedelta

import pytest

pytest.importorskip("ortools")

from conops import create_ditl  # noqa: E402
from conops.config import SchedulerConfig, SchedulerKind, SchedulerMode  # noqa: E402
from conops.schedulers import (  # noqa: E402
    CpSatOnlyScheduler,
    PriorityScheduler,
    scheduler_class,
)
from conops.schedulers.bound import TimeNetwork  # noqa: E402
from conops.schedulers.interval_program import IntervalProgram  # noqa: E402

from .planning_scenario import BEGIN, make_config, patch_targets, replay  # noqa: E402
from .test_consecutive_groups import (  # noqa: E402
    END,
    HOURS,
    ORDER,
    _assert_consecutive,
    _config,
)
from .test_continuous_contact import HIGH_RATE, STEP, _data_target, _recorder_config  # noqa: E402  # noqa: E402
from .test_continuous_contact import HOURS as CONTACT_HOURS  # noqa: E402
from .test_skeleton_search_scheduler import (  # noqa: E402
    _group_against_visits,
    _merit_seconds,
    _seconds,
)


def _cp_sat_only(config, targets, **options):  # type: ignore[no-untyped-def]
    options.setdefault("solver_time_limit", 20.0)
    options.setdefault("workers", 4)
    return CpSatOnlyScheduler(config, targets, BEGIN, END, step_size=60, **options)


def _program(planner: CpSatOnlyScheduler, **options: float) -> IntervalProgram:
    """The model of a planner that has not planned yet."""
    planner._reserve_fixed()
    planner._fixed = [planner._copy_block(block) for block in planner.timeline]
    planner._initialize_decoder()
    network = TimeNetwork.of(
        planner,
        requests=list(planner._by_obsid.values()),
        remaining=planner._initial_remaining,
        blocks=planner._fixed,
        planned=True,
    )
    assert network is not None
    return IntervalProgram(network, backend=planner.cp_sat_backend, **options)  # type: ignore[arg-type]


def test_its_plan_flies_and_is_within_the_solvers_bound() -> None:
    config = make_config(HOURS)
    targets = patch_targets(config)
    planner = _cp_sat_only(config, targets)
    plan = planner.schedule()
    assert set(planner.solver_statuses) <= {"optimal", "feasible"}
    solution = planner.solutions[0]
    assert solution.stays
    assert solution.objective <= solution.bound * (1 + 1e-6) + 1e-6
    assert planner.solver_gap is not None and 0.0 <= planner.solver_gap < 1.0
    assert planner.optimality_gap is not None and 0.0 <= planner.optimality_gap < 1.0
    assert len(planner.decoded_scores) == 2
    assert planner.score == pytest.approx(max(planner.decoded_scores))
    assert _merit_seconds(plan, targets) > 0
    replay(config, plan, end=END)


def test_it_collects_at_least_what_the_priority_first_plan_does_here() -> None:
    config = make_config(HOURS)
    targets = patch_targets(config)
    by_priority = PriorityScheduler(config, targets, BEGIN, END, step_size=60)
    priority_plan = by_priority.schedule()
    config = make_config(HOURS)
    targets = patch_targets(config)
    plan = _cp_sat_only(config, targets).schedule()
    assert _merit_seconds(plan, targets) >= 0.95 * _merit_seconds(
        priority_plan, targets
    )


def test_the_stays_kept_are_in_order_with_the_slew_between_each_pair() -> None:
    config = make_config(HOURS)
    planner = _cp_sat_only(config, patch_targets(config))
    program = _program(planner)
    solution = program.solve(time_limit=20.0, gap=0.05, workers=4)
    assert solution.stays and len(program.placed) == len(solution.stays)
    network, step = program.network, program.step
    collected: dict[int, float] = {}
    for (before, _, _), (stay, slew_step, begins) in zip(
        program.placed, program.placed[1:]
    ):
        # The slew starts on a step, after the stay before has ended, and
        # the science begins no sooner than the slew between the two tasks.
        assert slew_step >= before.begins + before.seconds // step
        slew = int(program.slews[before.task, stay.task])
        assert (begins + 1) * step > slew_step * step + slew
    for stay in solution.stays:
        collected[stay.task] = collected.get(stay.task, 0.0) + stay.seconds
        assert stay.seconds >= float(network.shortest[stay.task]) - 1e-6
    for task, seconds in collected.items():
        assert seconds <= float(network.limits[task]) + 1e-6


def test_the_search_starts_from_the_best_greedy_order_and_never_ends_below_it() -> None:
    config = make_config(HOURS)
    planner = _cp_sat_only(config, patch_targets(config))
    program = _program(planner, window=3, max_candidates=8)
    firsts = [program._value(program._first_order(power)) for power in (1.0, 0.5, 0.0)]
    solution = program.solve(time_limit=10.0, gap=0.0, workers=2, seed=1)
    assert program.first_value == pytest.approx(max(firsts))
    assert solution.objective >= program.first_value - 1e-6
    assert solution.objective <= solution.bound + 1e-6
    assert program.improvements <= program.rounds
    assert program.rounds > 0


def test_one_seed_and_one_worker_give_the_same_order_twice() -> None:
    orders = []
    for _ in range(2):
        config = make_config(HOURS)
        planner = _cp_sat_only(config, patch_targets(config))
        program = _program(planner, window=3, max_candidates=6)
        # Long enough that no neighborhood's model stops on its time limit.
        program.solve(time_limit=60.0, gap=0.0, workers=1, seed=3)
        orders.append([(s.task, s.begins, s.seconds) for s, _, _ in program.placed])
    assert orders[0] == orders[1]


def test_the_recorder_is_in_the_model() -> None:
    # One target that fills the recorder: the stays kept hold what the
    # recorder has room for between contacts, so the decoder places them all.
    config = _recorder_config()
    targets = [
        _data_target(
            config, 1, 105.0, 10.0, HIGH_RATE, merit=50, minutes=600, snapshot=20
        )
    ]
    end = BEGIN + timedelta(hours=CONTACT_HOURS)
    ditl = create_ditl(config, targets, BEGIN, end)
    planner = CpSatOnlyScheduler(
        config,
        targets,
        BEGIN,
        end,
        step_size=STEP,
        coverage=ditl.coverage,
        solver_time_limit=20.0,
        workers=4,
    )
    plan = planner.schedule()
    solution = planner.solutions[0]
    assert any(store.hard for store in _stores(planner))
    selected = sum(stay.seconds for stay in solution.stays)
    placed = sum(
        float(e.collection_end) - float(e.collection_begin)
        for e in plan
        if e.obsid == 1
        and e.collection_begin is not None
        and e.collection_end is not None
    )
    assert selected > 0
    assert placed >= 0.9 * selected


def _stores(planner: CpSatOnlyScheduler):  # type: ignore[no-untyped-def]
    network = TimeNetwork.of(
        planner,
        requests=list(planner._by_obsid.values()),
        remaining=planner._initial_remaining,
        blocks=planner._fixed,
        planned=True,
    )
    assert network is not None
    return network.stores


@pytest.mark.parametrize(
    "options",
    [
        {"solver_time_limit": 0.0},
        {"mip_gap": 1.0},
        {"workers": -1},
        {"idle_weight": -1.0},
        {"window": 0},
        {"max_candidates": 0},
    ],
)
def test_its_settings_are_checked(options: dict[str, object]) -> None:
    config = make_config(HOURS)
    with pytest.raises(ValueError):
        _cp_sat_only(config, patch_targets(config), **options)


def test_the_configuration_names_it_and_its_settings() -> None:
    assert scheduler_class(SchedulerKind.CP_SAT_ONLY) is CpSatOnlyScheduler
    assert SchedulerKind("cp_sat_only") is SchedulerKind.CP_SAT_ONLY
    settings = SchedulerConfig(
        mode=SchedulerMode.PLANNED,
        kind=SchedulerKind.CP_SAT_ONLY,
        mip_gap=0.01,
        solver_time_limit=5.0,
        workers=2,
        max_candidates=80,
        window=6,
        cp_sat_backend="ortools",
        ceiling=True,
        seed=4,
    )
    options = settings.scheduler_options()
    assert options["mip_gap"] == 0.01
    assert options["solver_time_limit"] == 5.0
    assert options["workers"] == 2
    assert options["max_candidates"] == 80
    assert options["window"] == 6
    assert options["cp_sat_backend"] == "ortools"
    assert options["ceiling"] is True
    assert options["seed"] == 4
    with pytest.raises(ValueError, match="do not apply"):
        SchedulerConfig(kind=SchedulerKind.CP_SAT, window=6)
    for setting in ({"chunk_seconds": 3600.0}, {"slot_seconds": 600.0}):
        with pytest.raises(ValueError, match="do not apply"):
            SchedulerConfig(kind=SchedulerKind.CP_SAT_ONLY, **setting)
    with pytest.raises(ValueError, match="do not apply"):
        SchedulerConfig(kind=SchedulerKind.CP_SAT_ONLY, mip_solver="scip")


def test_a_planned_run_flies_its_plan() -> None:
    config = make_config(HOURS)
    config.scheduler = SchedulerConfig(
        mode=SchedulerMode.PLANNED,
        kind=SchedulerKind.CP_SAT_ONLY,
        solver_time_limit=20.0,
        workers=4,
    )
    targets = patch_targets(config)
    ditl = create_ditl(config, targets, BEGIN, END)
    ditl.step_size = 60
    assert ditl.calc()
    assert ditl.validate_plan_matches_execution() == []


def test_the_search_begins_a_consecutive_group() -> None:
    config = _config()
    targets = _group_against_visits(config)
    by_rule = PriorityScheduler(config, targets, BEGIN, END, step_size=60).schedule()
    # By the rule the group waits for every window.
    assert sum(_seconds(by_rule, member) for member in ORDER) < 60 * 60

    config = _config()
    targets = _group_against_visits(config)
    planner = _cp_sat_only(config, targets)
    plan = planner.schedule()
    _assert_consecutive(plan, ORDER)
    assert all(_seconds(plan, member) == 40 * 60 for member in ORDER)
    assert planner.group_starts["campaign"] is not None
    assert planner.group_solution is not None
    assert planner.group_solution.reserved.keys() == {"campaign"}
    assert _merit_seconds(plan, targets) > _merit_seconds(by_rule, targets)
    replay(config, plan, end=END)


def test_the_groups_begin_by_the_rule_where_the_search_does_not_settle_them() -> None:
    config = _config()
    targets = _group_against_visits(config)
    planner = _cp_sat_only(config, targets, settle_groups=False)
    plan = planner.schedule()
    assert planner.group_starts == {}
    assert planner.group_solution is None
    assert sum(_seconds(plan, member) for member in ORDER) < 60 * 60
    replay(config, plan, end=END)


def test_it_reports_the_gap_to_the_ceiling_where_asked() -> None:
    config = make_config(HOURS)
    planner = _cp_sat_only(config, patch_targets(config), ceiling=True)
    planner.schedule()
    assert planner.upper_bound_seconds is not None and planner.gap is not None
    assert planner.merit_weighted_seconds <= planner.upper_bound_seconds + 1e-6
    assert 0.0 <= planner.gap < 1.0
    assert planner.gap == pytest.approx(
        1.0 - planner.merit_weighted_seconds / planner.upper_bound_seconds
    )

    config = make_config(HOURS)
    planner = _cp_sat_only(config, patch_targets(config))
    planner.schedule()
    assert planner.upper_bound_seconds is None and planner.gap is None


def test_gpu_neighborhood_dispatch_returns_a_schedule_and_the_plan_replays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    packing = pytest.importorskip("oxmip.sat.packing")
    if not packing.gpu_available():
        pytest.skip("GPU-enabled oxmip and an adapter are required")
    dispatched = []
    native_pack = packing.pack

    def pack(*args):
        result = native_pack(*args)
        dispatched.append((args[6], result))
        return result

    monkeypatch.setattr(packing, "pack", pack)
    config = make_config(HOURS)
    targets = patch_targets(config)
    planner = _cp_sat_only(
        config, targets, cp_sat_backend="gpu", workers=1, mip_gap=0.0, window=3
    )
    plan = planner.schedule()
    assert planner.cp_sat_backend == "gpu"
    assert any(gpu and result for gpu, result in dispatched)
    assert _merit_seconds(plan, targets) > 0
    replay(config, plan, end=END)
