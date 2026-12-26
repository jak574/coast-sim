"""``antenna_repoints: pauses`` in every planner kind: a plan places the
pauses for antenna repoints in an observation, and the run collects nothing
while one lasts."""

from collections.abc import Callable
from datetime import timedelta

import pytest

from conops.common import AntennaType
from conops.config import (
    AntennaPointing,
    BandCapability,
    CommunicationsSystem,
    MissionConfig,
    OnboardRecorder,
    SchedulerKind,
    SchedulerMode,
    ScienceData,
)
from conops.config.observation_categories import ObservationCategory
from conops.ditl import DITL, RollingHorizonDITL
from conops.simulation import StationCoverage
from conops.simulation.coverage import Repoint
from conops.targets import ObservationSequence, PlanEntry, Pointing, SequenceStep

from .planning_scenario import (
    BEGIN,
    KIND_OPTIONS,
    KIND_PARAMS,
    MIN,
    MODE_PARAMS,
    T0,
    collected_seconds,
    make_config,
    make_target,
    run_kind,
)

HOURS = 4
END = BEGIN + timedelta(hours=HOURS)
WAIT = 60.0
"""Seconds after the antenna stops before an observation collects again."""
RATE = 0.001
"""Gbps the paused target's instrument writes while it collects."""
PAUSED, FILLER, PINNED = 1, 20, 21

Repoints = Callable[..., None]


@pytest.fixture
def repoints(monkeypatch: pytest.MonkeyPatch) -> Repoints:
    """Give every coverage built in the test the antenna repoints passed,
    each as (begin, end) in seconds after the run's start."""

    def install(*spans: tuple[float, float]) -> None:
        build = StationCoverage.for_config.__func__  # type: ignore[attr-defined]

        def for_config(
            cls: type[StationCoverage], config: MissionConfig, **kw: object
        ) -> StationCoverage | None:
            coverage: StationCoverage | None = build(cls, config, **kw)
            assert coverage is not None
            coverage.repoints = [
                Repoint(T0 + begin, T0 + end, "AAA", "tracking") for begin, end in spans
            ]
            coverage._repoint_times = [r.time for r in coverage.repoints]
            coverage._repoint_ends = [r.end for r in coverage.repoints]
            return coverage

        monkeypatch.setattr(StationCoverage, "for_config", classmethod(for_config))

    return install


def _config() -> MissionConfig:
    """An open sky, stations and an antenna that needs no spacecraft
    tracking, and a category for obsids 1 to 9 that pauses for repoints."""
    config = make_config(
        HOURS,
        stations=True,
        open_sky=True,
        categories=[
            ObservationCategory(
                name="Paused",
                obsid_min=1,
                obsid_max=10,
                antenna_repoints="pauses",
                repoint_reacquisition_seconds=WAIT,
            )
        ],
    )
    config.spacecraft_bus.communications = CommunicationsSystem(
        name="S-band",
        band_capabilities=[BandCapability(band="S", downlink_rate_mbps=10.0)],
        antenna_pointing=AntennaPointing(antenna_type=AntennaType.OMNI),
    )
    config.recorder = OnboardRecorder(capacity_gb=1000.0)
    return config


def _exposure(config: MissionConfig, **kw: float) -> Pointing:
    """Thirty minutes in one snapshot that begins collecting 30 to 32
    minutes into the run. Its remainder may be as short as a minute."""
    target = make_target(
        config,
        PAUSED,
        105.0,
        10.0,
        merit=90,
        minutes=30,
        ss_min=1,
        earliest_start=T0 + 30 * MIN,
        deadline=T0 + 32 * MIN,
        **kw,
    )
    target.science_data = {"Default Instrument": ScienceData(rate_gbps=RATE)}
    return target


def _filler(config: MissionConfig) -> Pointing:
    return make_target(config, FILLER, 110.0, 10.0, merit=40, minutes=20)


def _entries(run: DITL, obsid: int) -> list[PlanEntry]:
    return [e for e in run.plan if e.obsid == obsid]


def _unpaused(entry: PlanEntry) -> float:
    assert entry.collection_begin is not None and entry.collection_end is not None
    return entry.collection_seconds_between(
        float(entry.collection_begin), float(entry.collection_end)
    )


def _collected_between(run: DITL, begin: float, end: float) -> float:
    """Seconds the run collected in the steps that lie in ``[begin, end)``."""
    return sum(
        float(hk.collection_seconds or 0.0)
        for hk in run.telemetry.housekeeping
        if begin <= hk.timestamp.timestamp()
        and hk.timestamp.timestamp() + run.step_size <= end
    )


def _replan(mode: SchedulerMode) -> float | None:
    """A rolling run replans 41 minutes in, and every 41 minutes after."""
    return 41 * MIN if mode == SchedulerMode.ROLLING else None


def _assert_replanned_at(run: DITL, minutes: float) -> None:
    """A rolling run made a plan ``minutes`` after its start."""
    if isinstance(run, RollingHorizonDITL):
        assert T0 + minutes * MIN in [record.utime for record in run.replans]


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_an_exposure_is_lengthened_by_its_pause(
    kind: SchedulerKind, mode: SchedulerMode, repoints: Repoints
) -> None:
    # The antenna moves from 40 to 42 minutes: the pause lasts to 43. A
    # rolling run replans at 41 minutes, while the pause is under way.
    repoints((40 * MIN, 42 * MIN))
    config = _config()
    run = run_kind(
        config,
        kind,
        mode,
        [_exposure(config), _filler(config)],
        end=END,
        replan_seconds=_replan(mode),
    )
    _assert_replanned_at(run, 41)
    # One entry: a pause charged a second time at the replan would leave
    # three minutes of exposure, which is long enough to be planned again.
    (entry,) = _entries(run, PAUSED)
    assert entry.collection_begin is not None and entry.collection_end is not None
    begin, end = float(entry.collection_begin), float(entry.collection_end)
    assert T0 + 30 * MIN <= begin <= T0 + 32 * MIN
    pause = (T0 + 40 * MIN, T0 + 42 * MIN + WAIT)
    assert entry.collection_pauses == [pause]
    assert end - begin == pytest.approx(30 * MIN + pause[1] - pause[0])
    assert entry.exposure == 30 * MIN
    # The run collected the exposure, and none of it during the pause.
    assert collected_seconds(run, PAUSED) == pytest.approx(30 * MIN)
    assert _collected_between(run, *pause) == 0.0
    # The filler writes no science data: the recorder holds what the paused
    # target collected, and nothing for the pause.
    assert max(v or 0.0 for v in run.recorder_volume_gb) == pytest.approx(
        RATE * 30 * MIN
    )
    assert collected_seconds(run, FILLER) == pytest.approx(20 * MIN)


# The selection program of ``mip_only`` offers a stay of a request at set
# lengths only: all the request has left, one longest snapshot, or what is
# left over after whole longest snapshots. It cannot select an exposure
# shortened to end before the target that follows, so it selects one of the
# two targets, and the kind has no search that would add the other.
_SHORTENING_KINDS = [
    pytest.param(
        kind,
        id=kind.value,
        marks=pytest.mark.xfail(
            strict=True,
            reason="the selection program has no stay of a shortened length",
        ),
    )
    if kind == SchedulerKind.MIP_ONLY
    else pytest.param(kind, id=kind.value)
    for kind in KIND_OPTIONS
]


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", _SHORTENING_KINDS)
def test_a_paused_exposure_ends_for_what_follows_it(
    kind: SchedulerKind, mode: SchedulerMode, repoints: Repoints
) -> None:
    repoints((40 * MIN, 42 * MIN))
    config = _config()
    # A higher-ranked target begins collecting 60 to 63 minutes in. The
    # exposure alone would end in time for the slew to it, and with its
    # three minutes of pause it would not.
    pinned = make_target(
        config,
        PINNED,
        110.0,
        20.0,
        merit=99,
        minutes=20,
        earliest_start=T0 + 60 * MIN,
        deadline=T0 + 63 * MIN - 1,
    )
    run = run_kind(
        config,
        kind,
        mode,
        [_exposure(config), pinned],
        end=END,
        replan_seconds=_replan(mode),
    )
    (after,) = _entries(run, PINNED)
    assert after.collection_begin is not None
    assert T0 + 60 * MIN <= float(after.collection_begin) < T0 + 63 * MIN
    first, *rest = _entries(run, PAUSED)
    assert first.collection_begin is not None and first.collection_end is not None
    assert T0 + 30 * MIN <= float(first.collection_begin) <= T0 + 32 * MIN
    assert float(first.end) <= float(after.begin)
    assert first.collection_pauses == [(T0 + 40 * MIN, T0 + 42 * MIN + WAIT)]
    # The pause used three of the minutes before the next slew, so the
    # snapshot collects that much less than the time it holds.
    span = float(first.collection_end) - float(first.collection_begin)
    assert _unpaused(first) == pytest.approx(span - 3 * MIN)
    assert _unpaused(first) < 30 * MIN
    # What it did not collect is left for a later snapshot.
    planned = sum(_unpaused(entry) for entry in [first, *rest])
    assert planned <= 30 * MIN + 1e-6
    assert collected_seconds(run, PAUSED) == pytest.approx(planned)


def _campaign(config: MissionConfig) -> Pointing:
    """One visit of a calibration step of ten minutes and a science step of
    twenty at the same pointing, beginning 20 to 30 minutes into the run."""
    return Pointing(
        config=config,
        obsid=PAUSED,
        name="Campaign",
        ra=105.0,
        dec=10.0,
        merit=95.0,
        earliest_start=T0 + 20 * MIN,
        deadline=T0 + 30 * MIN,
        sequence=ObservationSequence(
            steps=[
                SequenceStep(name="prepare", duration_seconds=10 * MIN, science=False),
                SequenceStep(name="collect", duration_seconds=20 * MIN),
            ]
        ),
        visits=1,
    )


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_sequence_step_keeps_its_duration_through_a_pause(
    kind: SchedulerKind, mode: SchedulerMode, repoints: Repoints
) -> None:
    # The science step begins 30 to 41 minutes in and lasts 20, so the
    # antenna's move from 45 to 47 minutes is inside it and after the
    # calibration step. A rolling run replans at 46 minutes, in the pause.
    repoints((45 * MIN, 47 * MIN))
    config = _config()
    run = run_kind(
        config,
        kind,
        mode,
        [_campaign(config), _filler(config)],
        end=END,
        replan_seconds=46 * MIN if mode == SchedulerMode.ROLLING else None,
    )
    _assert_replanned_at(run, 46)
    prepare, collect = _entries(run, PAUSED)
    assert (prepare.step, collect.step) == ("prepare", "collect")
    assert prepare.collection_pauses == []
    pause = (T0 + 45 * MIN, T0 + 47 * MIN + WAIT)
    assert collect.collection_pauses == [pause]
    assert collect.collection_begin is not None and collect.collection_end is not None
    assert float(collect.collection_end) - float(
        collect.collection_begin
    ) == pytest.approx(20 * MIN)
    # The step collects its duration less the pause; the calibration step
    # collects all of its own.
    assert collected_seconds(run, PAUSED, science=True) == pytest.approx(17 * MIN)
    assert collected_seconds(run, PAUSED) == pytest.approx(27 * MIN)
    assert _collected_between(run, *pause) == 0.0
    assert collected_seconds(run, FILLER) == pytest.approx(20 * MIN)
