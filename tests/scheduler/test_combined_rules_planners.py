"""One scenario that combines several planning rules, in every planner kind,
planned and rolling: an observation that pauses for an antenna repoint, a
request that collects at its opening with an activity taken in the slew to
it, a consecutive group that takes no thruster dump inside, and, in a second
variant, a thruster dump before every slew to another request."""

from datetime import timedelta

import numpy as np
import pytest

from conops.common import ACSMode, AntennaType, ObsType
from conops.config import (
    AntennaPointing,
    BandCapability,
    CommunicationsSystem,
    GroundStationRegistry,
    MissionConfig,
    ObservationGroup,
    ObservationGroups,
    OnboardRecorder,
    SchedulerKind,
    SchedulerMode,
    StoredMomentumConfig,
    ThrusterDumpConfig,
)
from conops.config.observation_categories import (
    ObservationCategories,
    ObservationCategory,
)
from conops.ditl import DITL, RollingHorizonDITL
from conops.ditl.plan_validator import entry_obstype
from conops.simulation import StationCoverage
from conops.simulation.coverage import Repoint
from conops.targets import ActivitySlew, PlanEntry, Pointing, ScheduledActivity

from .planning_scenario import (
    BEGIN,
    KIND_PARAMS,
    MIN,
    MODE_PARAMS,
    PATCH,
    T0,
    collected_seconds,
    collection_spans,
    make_target,
    run_kind,
)
from .test_parallel_activities import IMAGER, SPECTROGRAPH
from .test_parallel_activities import _config as _two_instruments

HOURS = 6
END = BEGIN + timedelta(hours=HOURS)
STEP = 60.0
CAPACITY = 1.0
LEVEL = 0.5
FILLS_IN = 90 * MIN
"""Seconds from empty wheels to the planning level; the capacity is reached
in twice that."""
FIRING = 120.0
WAIT = 60.0
"""Seconds after the antenna stops before a paused observation collects."""
REPOINT = (30 * MIN, 32 * MIN)
"""When the antenna moves, in seconds after the run's start."""
PAUSED, TIMED, FIRST, SECOND, LAST = 1, 20, 10, 11, 30
OPENING = 80 * MIN
GROUP_OPENS = 125 * MIN
REPLAN = 50 * MIN
"""A rolling run replans at 50, 100, 150 and 200 minutes: before the timed
request's opening, after it, and inside the group."""
DARKS = "Dark frames"


@pytest.fixture(autouse=True)
def repoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every coverage built in the test one antenna repoint."""
    build = StationCoverage.for_config.__func__  # type: ignore[attr-defined]

    def for_config(
        cls: type[StationCoverage], config: MissionConfig, **kw: object
    ) -> StationCoverage | None:
        coverage: StationCoverage | None = build(cls, config, **kw)
        assert coverage is not None
        begin, end = REPOINT
        coverage.repoints = [Repoint(T0 + begin, T0 + end, "AAA", "tracking")]
        coverage._repoint_times = [r.time for r in coverage.repoints]
        coverage._repoint_ends = [r.end for r in coverage.repoints]
        return coverage

    monkeypatch.setattr(StationCoverage, "for_config", classmethod(for_config))


def _config(every_slew: bool) -> MissionConfig:
    """An open sky, two instruments, slews of a few minutes, stations with
    an antenna that needs no spacecraft tracking, wheels that fill at a
    fixed rate, a category that pauses for antenna repoints and a
    consecutive group that takes no thruster dump inside."""
    config = _two_instruments()
    control = config.spacecraft_bus.attitude_control
    control.max_slew_rate = 0.25
    control.settle_time = 60.0
    config.ground_stations = GroundStationRegistry.default()
    config.spacecraft_bus.communications = CommunicationsSystem(
        name="S-band",
        band_capabilities=[BandCapability(band="S", downlink_rate_mbps=10.0)],
        antenna_pointing=AntennaPointing(antenna_type=AntennaType.OMNI),
    )
    config.recorder = OnboardRecorder(capacity_gb=1000.0)
    config.observation_categories = ObservationCategories(
        categories=[
            ObservationCategory(
                name="Paused",
                obsid_min=PAUSED,
                obsid_max=PAUSED + 1,
                antenna_repoints="pauses",
                repoint_reacquisition_seconds=WAIT,
            )
        ]
    )
    config.observation_groups = ObservationGroups(
        groups=[
            ObservationGroup(
                name="campaign",
                members=[FIRST, SECOND],
                consecutive=True,
                momentum_dumps_inside=False,
                window_start=T0 + GROUP_OPENS,
            )
        ]
    )
    config.spacecraft_bus.inertia_tensor_body_kg_m2 = np.diag([1000.0, 1200.0, 800.0])
    control.stored_momentum = StoredMomentumConfig(
        linear_buildup_rate_n_m=LEVEL * CAPACITY / FILLS_IN,
        capacity_n_m_s=CAPACITY,
        planning_level=LEVEL,
        thruster_dump=ThrusterDumpConfig(
            duration_seconds=FIRING, before_every_slew=every_slew
        ),
    )
    return config


def _targets(config: MissionConfig) -> list[Pointing]:
    """In the order they are observed: 30 minutes that begin in the first
    20 minutes of the run and are paused for the repoint, 20 minutes
    collected from the opening at 80 minutes, the group's two members of 35
    minutes each from 125 minutes, and 20 minutes after the group."""
    paused = make_target(
        config,
        PAUSED,
        *PATCH[0],
        merit=95,
        minutes=30,
        ss_min=1,
        deadline=T0 + 20 * MIN,
    )
    timed = make_target(
        config, TIMED, *PATCH[4], merit=90, minutes=20, earliest_start=T0 + OPENING
    )
    timed.collect_at_opening = True
    first = make_target(config, FIRST, *PATCH[1], merit=85, minutes=35)
    second = make_target(config, SECOND, *PATCH[2], merit=85, minutes=35)
    last = make_target(
        config, LAST, *PATCH[3], merit=60, minutes=20, earliest_start=T0 + 215 * MIN
    )
    targets = [paused, timed, first, second, last]
    for target in targets:
        target.instrument_modes = {IMAGER: "SCIENCE"}
    return targets


def _darks() -> ScheduledActivity:
    """Dark frames of the spectrograph, taken in each slew to the timed
    request."""
    return ScheduledActivity(
        name=DARKS,
        duration_seconds=10 * MIN,
        instrument_modes={SPECTROGRAPH: "lamp"},
        data_gb=2.0,
        for_instrument=SPECTROGRAPH,
        during_slew=ActivitySlew(request=f"T{TIMED}", side="into"),
    )


def _run(kind: SchedulerKind, mode: SchedulerMode, every_slew: bool) -> DITL:
    config = _config(every_slew)
    return run_kind(
        config,
        kind,
        mode,
        _targets(config),
        [_darks()],
        end=END,
        replan_seconds=REPLAN if mode is SchedulerMode.ROLLING else None,
    )


def _science(run: DITL) -> list[PlanEntry]:
    return sorted(
        (e for e in run.plan if e.collection_begin is not None),
        key=lambda e: float(e.begin),
    )


def _dump_steps(run: DITL) -> list[float]:
    """Seconds after the run's start of each step the thrusters fired in."""
    firing = np.array(run.mode) == ACSMode.DESAT
    return [float(i * run.step_size) for i in np.flatnonzero(firing)]


def _stored(run: DITL) -> np.ndarray:
    return np.array(run.telemetry.housekeeping.stored_momentum_norm_n_m_s, dtype=float)


def _assert_rules(run: DITL, every_slew: bool) -> None:
    order = [int(e.obsid) for e in _science(run)]
    assert order == [PAUSED, TIMED, FIRST, SECOND, LAST]

    # The paused observation is lengthened by its pause and collects all
    # its exposure, none of it while the pause lasts.
    (paused,) = [e for e in run.plan if e.obsid == PAUSED]
    pause = (T0 + REPOINT[0], T0 + REPOINT[1] + WAIT)
    assert paused.collection_pauses == [pause]
    assert collected_seconds(run, PAUSED) == pytest.approx(30 * MIN)
    assert not any(
        float(hk.collection_seconds or 0.0) > 0.0
        for hk in run.telemetry.housekeeping
        if pause[0] <= hk.timestamp.timestamp()
        and hk.timestamp.timestamp() + run.step_size <= pause[1]
    )

    # The timed request collects from its opening.
    ((began, ended),) = collection_spans(run, TIMED)
    assert (began, ended) == pytest.approx((OPENING, OPENING + 20 * MIN))

    # The dark frames are taken in the slew to it, and counted once.
    (timed,) = [e for e in run.plan if e.obsid == TIMED]
    stretches = [
        (float(s.begin), float(s.end))
        for e in run.plan
        for s in e.parallel_activities
        if s.name == DARKS
    ]
    assert len(stretches) == 1
    assert [s.name for s in timed.parallel_activities] == [DARKS]
    begin, end = stretches[0]
    assert float(timed.begin) <= begin < end <= float(timed.begin) + timed.slewtime
    assert sum(
        float(r["end"]) - float(r["begin"])  # type: ignore[arg-type]
        for r in run.parallel_activities
        if r["name"] == DARKS
    ) == pytest.approx(end - begin)

    # The group's members follow one another with no dump from the slew to
    # the first until the second has ended.
    (first,) = collection_spans(run, FIRST)
    (second,) = collection_spans(run, SECOND)
    assert first[1] - first[0] == pytest.approx(35 * MIN, abs=STEP)
    assert second[1] - second[0] == pytest.approx(35 * MIN, abs=STEP)
    group_begin = float(next(e for e in run.plan if e.obsid == FIRST).begin) - T0
    assert not [t for t in _dump_steps(run) if group_begin <= t < second[1]]
    if isinstance(run, RollingHorizonDITL):
        replans = [record.utime - run.ustart for record in run.replans]
        assert any(group_begin < at < second[1] for at in replans)

    assert collected_seconds(run, LAST) == pytest.approx(20 * MIN)
    assert _stored(run).max() < CAPACITY

    if every_slew:
        # A dump ends before each slew to another request, except the slew
        # between the group's members.
        dumped = False
        last: int | None = None
        for entry in sorted(run.plan, key=lambda e: float(e.begin)):
            if entry_obstype(entry) == ObsType.ACTIVITY:
                dumped = dumped or bool(entry.desaturation)
                continue
            if entry.collection_begin is None:
                continue
            obsid = int(entry.obsid)
            if obsid != last and obsid != SECOND:
                assert dumped, f"no dump before the slew to {obsid}"
            if obsid == SECOND:
                assert not dumped
            last, dumped = obsid, False


# The local-search kinds give a replan the plan before it as a start, with
# that plan's dumps reserved. The replan made 50 minutes into the run then
# keeps a plan that observes the timed request after the group, 120 minutes
# after its opening, with the time from the replan to the group left idle.
SEEDED = {
    SchedulerKind.LOCAL_SEARCH,
    SchedulerKind.CP_SAT,
    SchedulerKind.TIME_NETWORK,
    SchedulerKind.MIP,
}
_SEEDED_DUMPS = (
    "a replan that starts from the plan before it and that plan's dumps "
    "plans the request that collects at its opening after the group"
)


@pytest.mark.parametrize("every_slew", [False, True], ids=["at-level", "every-slew"])
@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_the_rules_hold_together(
    kind: SchedulerKind,
    mode: SchedulerMode,
    every_slew: bool,
    request: pytest.FixtureRequest,
) -> None:
    if kind in SEEDED and mode is SchedulerMode.ROLLING and not every_slew:
        request.applymarker(pytest.mark.xfail(strict=True, reason=_SEEDED_DUMPS))
    run = _run(kind, mode, every_slew)
    _assert_rules(run, every_slew)
