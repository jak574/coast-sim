"""Advisory seed dumps must not exclude better independent search results."""

from datetime import timedelta

import numpy as np
import pytest

from conops import DITL
from conops.config import (
    ObservationGroup,
    ObservationGroups,
    StoredMomentumConfig,
    ThrusterDumpConfig,
)
from conops.schedulers import CpSatScheduler, LocalSearchScheduler, PriorityScheduler
from conops.schedulers.priority_scheduler import ActivitySchedulingError, StartState
from conops.targets import ScheduledActivity

from .planning_scenario import BEGIN, MIN, T0, make_config, make_target


def support_scenario():
    config = make_config(1)
    config.constraint.sun_constraint = None
    config.constraint.earth_constraint = None
    config.spacecraft_bus.inertia_tensor_body_kg_m2 = np.diag([1000, 1200, 800])
    config.spacecraft_bus.attitude_control.stored_momentum = StoredMomentumConfig(
        gravity_gradient_enabled=True,
        capacity_n_m_s=1000,
        planning_level=0.6,
        thruster_dump=ThrusterDumpConfig(duration_seconds=120),
    )
    ordinary = make_target(
        config, 100, 105, 10, merit=20, minutes=20, snapshot=10, ss_min=5
    )
    old_dump = ScheduledActivity(
        name="Earlier plan's dump",
        begin=T0 + 30 * MIN,
        duration_seconds=120,
        desaturation=True,
        obsid=997000,
    )
    seed = PriorityScheduler(
        config,
        [ordinary],
        BEGIN,
        BEGIN + timedelta(hours=1),
        activities=[old_dump],
        include_passes=False,
    ).schedule()
    urgent = make_target(
        config,
        101,
        110,
        10,
        merit=200,
        minutes=40,
        snapshot=40,
        ss_min=40,
        deadline=T0 + 15 * MIN,
    )
    return config, ordinary, urgent, seed


@pytest.mark.parametrize("planner", [LocalSearchScheduler, CpSatScheduler])
def test_seed_dump_cannot_hide_a_feasible_higher_value_visit(planner):
    config, ordinary, urgent, seed = support_scenario()
    original_seed = seed.model_dump_json()
    scheduler = planner(
        config,
        [ordinary, urgent],
        BEGIN,
        BEGIN + timedelta(hours=1),
        start_plan=seed,
        include_passes=False,
        time_limit=0,
    )
    plan = scheduler.schedule()
    science = sum(
        entry.collection_seconds_between(float(entry.begin), float(entry.end))
        for entry in plan
        if entry.obsid == urgent.obsid
    )
    assert science == 40 * MIN
    assert scheduler._complete_feasible()
    assert seed.model_dump_json() == original_seed
    run = DITL(config, plan=plan, begin=BEGIN, end=BEGIN + timedelta(hours=1))
    assert run.calc()
    assert run.validate_plan_matches_execution() == []


@pytest.mark.parametrize("planner", [LocalSearchScheduler, CpSatScheduler])
def test_the_seeded_search_is_given_the_dumps_of_the_better_complete_plan(
    planner, monkeypatch
):
    config, ordinary, urgent, seed = support_scenario()
    scheduler = planner(
        config,
        [ordinary, urgent],
        BEGIN,
        BEGIN + timedelta(hours=1),
        start_plan=seed,
        include_passes=False,
        time_limit=0,
    )
    checked_seed = scheduler._complete_seed(seed)
    assert checked_seed is not None and checked_seed.dumps
    searched = []
    unseeded = scheduler._independent_incumbent

    def kept():
        searched.append(unseeded())
        return searched[-1]

    given = []
    build = planner._plan_within_momentum

    def seeded(self, plan_once):
        # The unseeded search builds on a copy of the scheduler.
        if self is scheduler:
            given.append([(dump.obsid, dump.begin) for dump in self.dumps])
        return build(self, plan_once)

    monkeypatch.setattr(scheduler, "_independent_incumbent", kept)
    monkeypatch.setattr(planner, "_plan_within_momentum", seeded)
    scheduler.schedule()
    [independent] = searched
    assert independent is not None
    # The unseeded plan takes the urgent visit the seed's dump is in the way
    # of, so it is the better one and holds no dump where the seed's is.
    assert independent.score > checked_seed.score
    theirs = [(dump.obsid, dump.begin) for dump in independent.dumps]
    assert theirs != [(dump.obsid, dump.begin) for dump in checked_seed.dumps]
    assert given[-1] == theirs


@pytest.mark.parametrize("planner", [LocalSearchScheduler, CpSatScheduler])
def test_no_priority_baseline_is_built_where_the_unseeded_search_succeeds(
    planner, monkeypatch
):
    config, ordinary, urgent, seed = support_scenario()
    scheduler = planner(
        config,
        [ordinary, urgent],
        BEGIN,
        BEGIN + timedelta(hours=1),
        start_plan=seed,
        include_passes=False,
        time_limit=0,
    )
    searched = []
    unseeded = scheduler._independent_incumbent

    def counted():
        searched.append(unseeded())
        return searched[-1]

    def unwanted():
        raise AssertionError("the unseeded search already holds the priority plan")

    monkeypatch.setattr(scheduler, "_independent_incumbent", counted)
    monkeypatch.setattr(scheduler, "_priority_incumbent", unwanted)
    plan = scheduler.schedule()
    assert len(searched) == 1 and searched[0] is not None
    assert (
        sum(
            entry.collection_seconds_between(float(entry.begin), float(entry.end))
            for entry in plan
            if entry.obsid == urgent.obsid
        )
        == 40 * MIN
    )


@pytest.mark.parametrize("planner", [LocalSearchScheduler, CpSatScheduler])
def test_failed_native_search_retains_a_stronger_feasible_priority_plan(
    planner, monkeypatch
):
    config, ordinary, urgent, seed = support_scenario()
    original_seed = seed.model_dump_json()
    end = BEGIN + timedelta(hours=1)
    priority = PriorityScheduler(
        config, [ordinary, urgent], BEGIN, end, include_passes=False
    ).schedule()
    scheduler = planner(
        config,
        [ordinary, urgent],
        BEGIN,
        end,
        start_plan=seed,
        include_passes=False,
        time_limit=0,
    )
    checked_priority = scheduler._complete_seed(priority)
    checked_seed = scheduler._complete_seed(seed)
    assert checked_priority is not None and checked_seed is not None
    assert checked_priority.score > checked_seed.score

    def failed_native(self, build):
        raise ActivitySchedulingError(
            ScheduledActivity(
                name="Unreachable proposed firing", begin=T0, duration_seconds=120
            ),
            "optimized proposal has no safe ingress",
        )

    # A failed optimized proposal must not invalidate the independently built
    # and checked priority baseline. The base priority planner stays real.
    monkeypatch.setattr(LocalSearchScheduler, "_plan_within_momentum", failed_native)
    plan = scheduler.schedule()
    assert (
        sum(
            entry.collection_seconds_between(float(entry.begin), float(entry.end))
            for entry in plan
            if entry.obsid == urgent.obsid
        )
        == 40 * MIN
    )
    assert scheduler.score >= checked_priority.score
    assert scheduler._complete_feasible()
    assert seed.model_dump_json() == original_seed
    run = DITL(config, plan=plan, begin=BEGIN, end=end)
    assert run.calc()
    assert run.validate_plan_matches_execution() == []


@pytest.mark.parametrize("planner", [LocalSearchScheduler, CpSatScheduler])
def test_weaker_priority_layout_is_optimized_before_being_rejected(planner):
    config = make_config(2)
    config.constraint.sun_constraint = None
    config.constraint.earth_constraint = None
    config.spacecraft_bus.inertia_tensor_body_kg_m2 = np.diag([1000, 1200, 800])
    config.spacecraft_bus.attitude_control.stored_momentum = StoredMomentumConfig(
        gravity_gradient_enabled=True,
        capacity_n_m_s=1000,
        planning_level=0.6,
        thruster_dump=ThrusterDumpConfig(duration_seconds=120),
    )

    def target(obsid, merit, minutes, **options):
        return make_target(
            config,
            obsid,
            105,
            10,
            merit=merit,
            minutes=minutes,
            snapshot=minutes,
            ss_min=minutes,
            **options,
        )

    ordinary = target(100, 100, 10)
    second = target(101, 90, 10)
    early = target(102, 80, 10, deadline=T0 + 15 * MIN)
    later = target(103, 20, 20, earliest_start=T0 + 30 * MIN, deadline=T0 + 35 * MIN)
    long_visit = target(104, 60, 40, deadline=T0 + 15 * MIN)
    dump = ScheduledActivity(
        name="Advisory firing",
        begin=T0 + 30 * MIN,
        duration_seconds=120,
        desaturation=True,
        obsid=997000,
    )
    end = BEGIN + timedelta(hours=1, minutes=30)
    seed = PriorityScheduler(
        config,
        [ordinary, second, early.model_copy(update={"merit": 200, "fom": 200}), later],
        BEGIN,
        end,
        activities=[dump],
        include_passes=False,
    ).schedule()
    original_seed = seed.model_dump_json()
    requests = [ordinary, second, early, later, long_visit]
    options = {"include_passes": False, "seed": 7}
    if planner is LocalSearchScheduler:
        options.update(time_limit=30, max_iterations=500)
    else:
        options.update(
            time_limit=0,
            solver_time_limit=15,
            solver_deterministic_time=2,
            workers=1,
        )
    warm = planner(config, requests, BEGIN, end, start_plan=seed, **options)
    cold = planner(config, requests, BEGIN, end, **options)
    seed_trial = warm._complete_seed(seed)
    priority_plan = PriorityScheduler(
        config, requests, BEGIN, end, include_passes=False
    ).schedule()
    priority_trial = warm._complete_seed(priority_plan)
    assert seed_trial is not None and priority_trial is not None
    # Comparing only these initial scores rejects the layout that can fit
    # the long visit, before either native optimizer gets to improve it.
    assert seed_trial.score > priority_trial.score

    plan, independent_plan = warm.schedule(), cold.schedule()
    selected = warm._complete_seed(plan)
    independent = warm._complete_seed(independent_plan)
    assert selected is not None and independent is not None
    assert selected.score >= independent.score > seed_trial.score
    assert (
        sum(
            entry.collection_seconds_between(float(entry.begin), float(entry.end))
            for entry in plan
            if entry.obsid == long_visit.obsid
        )
        == 40 * MIN
    )
    assert warm._complete_feasible()
    assert seed.model_dump_json() == original_seed
    if planner is LocalSearchScheduler:
        assert warm.search_iterations == [500, 500]
        assert warm.search_limits == ["iteration budget", "iteration budget"]
    else:
        assert len(warm.solver_search_limits) >= len(cold.solver_search_limits)
        assert "wall clock" not in warm.solver_search_limits
    run = DITL(config, plan=plan, begin=BEGIN, end=end)
    assert run.calc()
    assert run.validate_plan_matches_execution() == []


def group_scenario():
    """Wheels that fill to the planning level in 90 minutes, a request that
    opens 80 minutes into the run, and a consecutive group that opens at 125
    minutes and takes no thruster dump inside. A plan observes the request,
    dumps after it, and dumps again directly before the slew to the group."""
    config = make_config(5, open_sky=True)
    control = config.spacecraft_bus.attitude_control
    control.max_slew_rate = 0.25
    control.settle_time = 60.0
    config.spacecraft_bus.inertia_tensor_body_kg_m2 = np.diag([1000, 1200, 800])
    control.stored_momentum = StoredMomentumConfig(
        linear_buildup_rate_n_m=0.5 / (90 * MIN),
        capacity_n_m_s=1.0,
        planning_level=0.5,
        thruster_dump=ThrusterDumpConfig(duration_seconds=120),
    )
    config.observation_groups = ObservationGroups(
        groups=[
            ObservationGroup(
                name="campaign",
                members=[10, 11],
                consecutive=True,
                momentum_dumps_inside=False,
                window_start=T0 + 125 * MIN,
            )
        ]
    )
    targets = [
        make_target(
            config, 20, 110, 20, merit=90, minutes=20, earliest_start=T0 + 80 * MIN
        ),
        make_target(config, 10, 110, 10, merit=85, minutes=35),
        make_target(config, 11, 115, 10, merit=85, minutes=35),
    ]
    return config, targets


def test_a_seeds_science_keeps_its_place_before_the_dump_that_leads_a_group():
    config, targets = group_scenario()
    end = BEGIN + timedelta(hours=5)
    start = StartState(time=T0 + 50 * MIN, attitude=(105.0, 10.0, 348.0))
    options = dict(start_state=start, include_passes=False)
    seed = PriorityScheduler(config, targets, BEGIN, end, **options).schedule()
    began = {int(e.obsid): e.collection_begin for e in seed if e.collection_begin}
    assert began[20] == T0 + 80 * MIN
    lead = max(
        (e for e in seed if e.desaturation and e.begin < began[10]),
        key=lambda e: e.begin,
    )
    first = next(e for e in seed if e.obsid == 10)
    assert lead.end == first.begin

    scheduler = LocalSearchScheduler(
        config, targets, BEGIN, end, start_plan=seed, time_limit=0, **options
    )
    checked = scheduler._complete_seed(seed)
    assert checked is not None
    again = {
        int(e.obsid): e.collection_begin for e in checked.plan if e.collection_begin
    }
    assert again == began
    plan = scheduler.schedule()
    assert {
        int(e.obsid): e.collection_begin for e in plan if e.collection_begin
    } == began
