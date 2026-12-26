"""Shared real-orbit scenario for scheduler and replanning tests."""

from datetime import datetime, timedelta, timezone

import pytest
from rust_ephem import EarthLimbConstraint, SunConstraint, TLEEphemeris

from conops import DITL
from conops.common import ObsType
from conops.config import (
    AttitudeControlSystem,
    Battery,
    Constraint,
    GroundStationRegistry,
    MissionConfig,
    RadiatorConfiguration,
    SchedulerConfig,
    SchedulerKind,
    SchedulerMode,
    SolarPanelSet,
    SpacecraftBus,
    StarTrackerConfiguration,
    TargetConfig,
)
from conops.config.observation_categories import (
    ObservationCategories,
    ObservationCategory,
)
from conops.config.scheduler import AllocationSettings, ReplanSettings
from conops.ditl import RollingHorizonDITL, create_ditl
from conops.schedulers import CpSatScheduler, LocalSearchScheduler, PriorityScheduler
from conops.targets import Plan, Pointing, ScheduledActivity

BEGIN = datetime(2025, 11, 1, tzinfo=timezone.utc)
T0 = BEGIN.timestamp()
MIN = 60
HOUR = 3600


def make_config(
    hours: int,
    *,
    stations: bool = False,
    weights: TargetConfig | None = None,
    categories: list[ObservationCategory] | None = None,
    open_sky: bool = False,
) -> MissionConfig:
    ephem = TLEEphemeris(
        tle="examples/example.tle",
        begin=BEGIN,
        end=BEGIN + timedelta(hours=hours),
        step_size=60,
    )
    config = MissionConfig(
        constraint=Constraint(
            sun_constraint=SunConstraint(min_angle=45),
            earth_constraint=EarthLimbConstraint(min_angle=10),
        ),
        ground_stations=GroundStationRegistry.default()
        if stations
        else GroundStationRegistry(stations=[]),
        solar_panel=SolarPanelSet(panels=[]),
        battery=Battery(watthour=100_000.0),
        spacecraft_bus=SpacecraftBus(
            attitude_control=AttitudeControlSystem(
                max_slew_rate=1.0, slew_acceleration=0.5, settle_time=30.0
            ),
            star_trackers=StarTrackerConfiguration(
                star_trackers=[], min_functional_trackers=0, modes_require_lock=[]
            ),
            radiators=RadiatorConfiguration(radiators=[]),
        ),
        targets=weights or TargetConfig(),
        observation_categories=ObservationCategories(categories=categories or []),
    )
    config.random_seed = 1234
    config.constraint.ephem = ephem
    if open_sky:  # no sun or earth limits, so every target stays visible
        config.constraint.sun_constraint = config.constraint.earth_constraint = None
    return config


def planner(kind: str) -> tuple[type, dict]:
    """The planner class for ``kind`` and fast, deterministic search options."""
    if kind == "priority":
        return PriorityScheduler, {}
    if kind == "local_search":
        return LocalSearchScheduler, {"time_limit": 0.0}
    pytest.importorskip("ortools")
    return CpSatScheduler, {
        "time_limit": 0.0,
        "solver_time_limit": 2.0,
        "solver_deterministic_time": 0.05,
        "workers": 1,
        "seed": 1,
    }


def make_target(
    config: MissionConfig,
    obsid: int,
    ra: float,
    dec: float,
    *,
    merit: float = 50.0,
    minutes: float = 20,
    snapshot: float | None = None,
    ss_min: float | None = None,
    deadline: float | None = None,
    earliest_start: float | None = None,
) -> Pointing:
    snapshot = minutes if snapshot is None else snapshot
    target = Pointing(
        config=config,
        obsid=obsid,
        name=f"T{obsid}",
        ra=ra,
        dec=dec,
        merit=merit,
        fom=merit,
        ss_min=(snapshot if ss_min is None else ss_min) * MIN,
        ss_max=snapshot * MIN,
        deadline=deadline,
        earliest_start=earliest_start,
    )
    target.exptime = minutes * MIN
    return target


# A patch of sky this orbit keeps visible throughout, and some targets that are
# constrained for part of every orbit.
PATCH = [(105.0, 10.0), (110.0, 10.0), (115.0, 10.0), (105.0, 0.0), (110.0, 20.0)]
CONSTRAINED = [(30.0, 40.0), (300.0, -50.0), (170.0, 60.0), (250.0, 10.0)]


def patch_targets(
    config: MissionConfig,
    n: int = len(PATCH),
    *,
    obsid: int = 100,
    merit: float = 90,
    **kw,
) -> list[Pointing]:
    """``n`` targets on the visible patch, merit descending by one."""
    return [
        make_target(config, obsid + i, ra, dec, merit=merit - i, **kw)
        for i, (ra, dec) in enumerate(PATCH[:n])
    ]


def science_entries(plan: Plan | list) -> list:
    return [e for e in plan if e.obstype not in (ObsType.GSP, ObsType.ACTIVITY)]


def activity_entries(plan: Plan | list) -> list:
    return [e for e in plan if e.obstype == ObsType.ACTIVITY]


def collected_seconds(run, obsid: int | None = None, *, science: bool = False) -> float:
    """Seconds collected in a run, optionally for one obsid or excluding calibration."""
    return sum(
        h.collection_seconds or 0
        for h in run.telemetry.housekeeping
        if (obsid is None or h.obsid == obsid) and not (science and h.calibration)
    )


def replay(config, plan, begin=BEGIN, end=None, *, step=60, pose=None) -> DITL:
    """Execute ``plan`` and check it flew exactly as planned."""
    run = DITL(config, plan=plan, begin=begin, end=end or config.constraint.ephem.end)
    run.step_size = step
    if pose is not None:
        run.acs.ra, run.acs.dec, run.acs.roll = pose
    assert run.calc()
    assert run.validate_plan_matches_execution() == []
    return run


# Every registered planner kind, with scheduler settings that keep a small
# scenario fast and repeatable. Each kind lists only settings it reads: the
# scheduler configuration rejects the others.
_SEARCH = {"time_limit": 5.0, "max_iterations": 30}
_ONE_MODEL = {"solver_time_limit": 5.0, "workers": 1}
KIND_OPTIONS: dict[SchedulerKind, dict[str, object]] = {
    SchedulerKind.PRIORITY: {},
    SchedulerKind.LOCAL_SEARCH: _SEARCH,
    SchedulerKind.CP_SAT: {
        "time_limit": 0.0,
        "solver_time_limit": 2.0,
        "solver_deterministic_time": 0.05,
        "workers": 1,
    },
    SchedulerKind.CONSTRAINED_FIRST: {},
    SchedulerKind.PRICE_BASED: {},
    SchedulerKind.TIME_NETWORK: _SEARCH,
    SchedulerKind.SKELETON_SEARCH: {},
    SchedulerKind.MIP: {**_SEARCH, **_ONE_MODEL},
    SchedulerKind.MIP_ONLY: _ONE_MODEL,
    SchedulerKind.CP_SAT_ONLY: {**_ONE_MODEL, "cp_sat_backend": "ortools"},
}
# The kinds whose solver comes with OR-Tools, an optional dependency.
SOLVER_KINDS = frozenset(
    {
        SchedulerKind.CP_SAT,
        SchedulerKind.MIP,
        SchedulerKind.MIP_ONLY,
        SchedulerKind.CP_SAT_ONLY,
    }
)
PLAN_MODES = (SchedulerMode.PLANNED, SchedulerMode.ROLLING)

# Parameter lists for tests of every planner kind, and of both planning modes:
#     @pytest.mark.parametrize("mode", MODE_PARAMS)
#     @pytest.mark.parametrize("kind", KIND_PARAMS)
KIND_PARAMS = [pytest.param(kind, id=kind.value) for kind in KIND_OPTIONS]
MODE_PARAMS = [pytest.param(mode, id=mode.value) for mode in PLAN_MODES]


def use_kind(
    config: MissionConfig,
    kind: SchedulerKind,
    mode: SchedulerMode,
    *,
    replan_seconds: float | None = None,
    horizon_seconds: float | None = None,
    allocation: AllocationSettings | None = None,
) -> None:
    """Set ``config.scheduler`` to ``kind`` in ``mode`` with its fast options.

    Skips the test when the kind's solver is not installed. In rolling mode
    one plan reaches ``horizon_seconds`` ahead (the whole run if None), and a
    scheduled replan runs every ``replan_seconds`` after the start (never if
    None), so ``replan_seconds=1800`` replans half an hour into the run.
    ``allocation`` gives a rolling run a long-range allocator.
    """
    if kind in SOLVER_KINDS:
        pytest.importorskip("ortools")
    ephem = config.constraint.ephem
    span = float(ephem.timestamp[-1].timestamp() - ephem.timestamp[0].timestamp())
    config.scheduler = SchedulerConfig(
        mode=mode,
        kind=kind,
        replanning=ReplanSettings(
            horizon_seconds=horizon_seconds or span,
            replan_interval_seconds=replan_seconds or 2 * span,
        ),
        allocation=allocation,
        **KIND_OPTIONS[kind],
    )


def assert_flew_as_planned(run: DITL) -> None:
    """Check the finished run executed its plan with no discrepancy."""
    assert run.validate_plan_matches_execution() == []


def run_kind(
    config: MissionConfig,
    kind: SchedulerKind,
    mode: SchedulerMode,
    targets: list[Pointing],
    activities: list[ScheduledActivity] | tuple[()] = (),
    *,
    begin: datetime = BEGIN,
    end: datetime | None = None,
    replan_seconds: float | None = None,
    horizon_seconds: float | None = None,
    allocation: AllocationSettings | None = None,
    check: bool = True,
) -> DITL:
    """Plan ``targets`` with ``kind`` in ``mode`` and return the finished run.

    Planned mode builds one plan and replays it; rolling mode plans and
    executes with :class:`~conops.ditl.RollingHorizonDITL`, replanning as
    :func:`use_kind` describes. With ``check`` the run must match its plan.
    """
    use_kind(
        config,
        kind,
        mode,
        replan_seconds=replan_seconds,
        horizon_seconds=horizon_seconds,
        allocation=allocation,
    )
    run = create_ditl(config, targets, begin, end, activities=activities)
    assert isinstance(run, DITL)
    assert run.calc()
    if check:
        assert_flew_as_planned(run)
    return run


def planned_run(
    config: MissionConfig,
    kind: SchedulerKind,
    targets: list[Pointing],
    activities: list[ScheduledActivity] | tuple[()] = (),
    *,
    begin: datetime = BEGIN,
    end: datetime | None = None,
    check: bool = True,
) -> DITL:
    """Build one plan of ``targets`` with ``kind`` and replay it."""
    return run_kind(
        config,
        kind,
        SchedulerMode.PLANNED,
        targets,
        activities,
        begin=begin,
        end=end,
        check=check,
    )


def rolling_run(
    config: MissionConfig,
    kind: SchedulerKind,
    targets: list[Pointing],
    activities: list[ScheduledActivity] | tuple[()] = (),
    *,
    begin: datetime = BEGIN,
    end: datetime | None = None,
    replan_seconds: float | None = None,
    horizon_seconds: float | None = None,
    allocation: AllocationSettings | None = None,
    check: bool = True,
) -> RollingHorizonDITL:
    """Plan and execute ``targets`` with ``kind``, replanning while running."""
    run = run_kind(
        config,
        kind,
        SchedulerMode.ROLLING,
        targets,
        activities,
        begin=begin,
        end=end,
        replan_seconds=replan_seconds,
        horizon_seconds=horizon_seconds,
        allocation=allocation,
        check=check,
    )
    assert isinstance(run, RollingHorizonDITL)
    return run


def collection_spans(run: DITL, obsid: int) -> list[tuple[float, float]]:
    """Each stretch of collection on ``obsid`` the run executed, as seconds
    after the run's start."""
    start = run.ustart
    return [
        (float(e.collection_begin) - start, float(e.collection_end) - start)
        for e in run.plan
        if e.obsid == obsid and e.collection_begin is not None
    ]
