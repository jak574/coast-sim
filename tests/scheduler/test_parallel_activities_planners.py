"""Every planner kind takes parallel activities, in planned and rolling runs:
the plan carries each stretch on the entry that hosts it, and the run that
flies the plan puts the instrument in the activity's mode, stores the
stretch's data and counts its time once."""

from math import ceil

import pytest

from conops.config import (
    BudgetStep,
    MissionConfig,
    ObservationTiming,
    SchedulerKind,
    SchedulerMode,
)
from conops.ditl import DITL
from conops.targets import Pointing, ScheduledActivity

from .planning_scenario import (
    HOUR,
    KIND_PARAMS,
    MIN,
    MODE_PARAMS,
    T0,
    run_kind,
)
from .test_parallel_activities import (
    ACQUIRE,
    CALIBRATION,
    FOCUS,
    IDLE_W,
    IMAGER,
    LAMP_W,
    SETTLE,
    SPECTROGRAPH,
    _calibration,
    _config,
    _targets,
)

REPLAN = 10 * MIN


def run(
    kind: SchedulerKind,
    mode: SchedulerMode,
    activities: list[ScheduledActivity],
    *,
    instrument: str = IMAGER,
    config: MissionConfig | None = None,
    targets: list[Pointing] | None = None,
    replan_seconds: float | None = REPLAN,
) -> DITL:
    """Three one-hour observations with ``instrument`` and ``activities``.
    A rolling run replans every ten minutes."""
    config = config or _config()
    return run_kind(
        config,
        kind,
        mode,
        targets or _targets(config, instrument),
        activities,
        replan_seconds=replan_seconds if mode is SchedulerMode.ROLLING else None,
    )


def science(ditl: DITL) -> list[tuple[int, float, float]]:
    return [
        (int(e.obsid), float(e.collection_begin), float(e.collection_end))
        for e in ditl.plan
        if e.collection_begin is not None and e.collection_end is not None
    ]


def blocks(ditl: DITL, name: str = CALIBRATION) -> list[float]:
    return [float(e.end) - float(e.begin) for e in ditl.plan if e.name == name]


def planned(ditl: DITL, name: str = CALIBRATION) -> list[tuple[float, float]]:
    """The stretches of the activity on the plan's entries."""
    return sorted(
        (float(s.begin), float(s.end))
        for e in ditl.plan
        for s in e.parallel_activities
        if s.name == name
    )


def flown(ditl: DITL, name: str = CALIBRATION) -> float:
    """Seconds of the activity the run counted."""
    return sum(
        float(r["end"]) - float(r["begin"])  # type: ignore[arg-type]
        for r in ditl.parallel_activities
        if r["name"] == name
    )


def lamp_steps(ditl: DITL) -> list[float]:
    """The time of each step with the spectrograph in the activity's mode."""
    hk = ditl.telemetry.housekeeping
    return [
        stamp.timestamp()
        for stamp, modes in zip(hk.timestamp, hk.instrument_modes, strict=True)
        if modes and modes.get(SPECTROGRAPH) == "lamp"
    ]


def payload_power(ditl: DITL) -> dict[float, float]:
    hk = ditl.telemetry.housekeeping
    return dict(
        zip((s.timestamp() for s in hk.timestamp), hk.power_payload, strict=True)
    )


def stored_gb(ditl: DITL) -> float:
    """What is on the recorder when the run ends; nothing is downlinked."""
    return float(ditl.recorder_volume_gb[-1])


def assert_lamp_power(ditl: DITL, plain: DITL) -> None:
    """The payload draws the lamp's power in place of the idle power on
    exactly the steps the instrument is in the activity's mode."""
    lamp = set(lamp_steps(ditl))
    with_lamp, without = payload_power(ditl), payload_power(plain)
    for t in with_lamp:
        extra = LAMP_W - IDLE_W if t in lamp else 0.0
        assert with_lamp[t] == pytest.approx(without[t] + extra)


def part_fits() -> ScheduledActivity:
    """Twenty minutes that may be taken in the first twenty of the run."""
    return _calibration(begin=T0, parallel_lead_seconds=1.0, parallel_only=True)


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
class TestParallelOnly:
    def test_the_part_that_fits_is_taken_and_no_block_is_held(
        self, kind: SchedulerKind, mode: SchedulerMode
    ) -> None:
        """The first observation begins collecting after the slew to it, so
        less than twenty minutes are left before the cutoff. A rolling run
        replans inside the stretch."""
        activity = part_fits()
        plain = run(kind, mode, [])
        ditl = run(kind, mode, [activity])
        assert blocks(ditl) == []
        assert science(ditl) == science(plain)
        stretches = planned(ditl)
        assert stretches
        # A stretch begins on a simulation step, as it does in dispatch.
        first = T0 + 60 * ceil((min(b for _, b, _ in science(ditl)) - T0) / 60)
        assert stretches[0][0] == first
        assert stretches[-1][1] == activity.parallel_until
        taken = sum(end - begin for begin, end in stretches)
        assert 0.0 < taken < 20 * MIN
        assert taken == pytest.approx(activity.parallel_until - first)
        assert flown(ditl) == pytest.approx(taken)
        assert not any(r["completed"] for r in ditl.parallel_activities)
        if mode is SchedulerMode.ROLLING:
            assert any(first < r.utime < activity.parallel_until for r in ditl.replans)
        # Mode, power and data over the stretches, once.
        assert lamp_steps(ditl) == [
            t for begin, end in stretches for t in range(int(begin), int(end), 60)
        ]
        assert_lamp_power(ditl, plain)
        data = 2.0 * taken / (20 * MIN)
        assert stored_gb(ditl) == pytest.approx(stored_gb(plain) + data)

    def test_with_no_host_nothing_is_taken_and_no_block_is_held(
        self, kind: SchedulerKind, mode: SchedulerMode
    ) -> None:
        """Every observation uses the activity's own instrument."""
        plain = run(kind, mode, [], instrument=SPECTROGRAPH)
        ditl = run(kind, mode, [part_fits()], instrument=SPECTROGRAPH)
        assert blocks(ditl) == []
        assert science(ditl) == science(plain)
        assert planned(ditl) == []
        assert ditl.parallel_activities == []
        assert lamp_steps(ditl) == []
        assert stored_gb(ditl) == pytest.approx(stored_gb(plain))


def step_at(time: float) -> float:
    """The first simulation step at or after ``time``."""
    return T0 + 60 * ceil((time - T0) / 60)


def during_config(setup_steps: tuple[BudgetStep, ...] = ()) -> MissionConfig:
    """A five-minute settling wait ends each slew."""
    config = _config()
    config.spacecraft_bus.attitude_control.settle_time = float(SETTLE)
    if setup_steps:
        config.payload.observation_timing = ObservationTiming(
            setup_steps=list(setup_steps)
        )
    return config


def during(
    kind: SchedulerKind,
    mode: SchedulerMode,
    *phases: str,
    setup_steps: tuple[BudgetStep, ...] = (),
    others: tuple[ScheduledActivity, ...] = (),
    replan_seconds: float | None = None,
) -> DITL:
    """Three observations with the spectrograph, so that a calibration of
    the spectrograph cannot be taken while they collect, and a three-hour
    calibration that is never a block and may be taken in ``phases``. With
    no phase the calibration is left out."""
    calibration = _calibration(
        duration_seconds=3 * HOUR,
        data_gb=3.0,
        parallel_only=True,
        parallel_during=phases,
    )
    return run(
        kind,
        mode,
        [*([calibration] if phases else []), *others],
        instrument=SPECTROGRAPH,
        config=during_config(setup_steps),
        replan_seconds=replan_seconds,
    )


def phase_spans(ditl: DITL, phase: str) -> list[tuple[float, float]]:
    """The stretch each entry of the run's plan has room for in ``phase``:
    from the first simulation step inside it to its end."""
    spans = []
    for e in sorted(ditl.plan, key=lambda e: float(e.begin)):
        if phase == "dump":
            if e.desaturation:
                spans.append((float(e.activity_hold_begin), float(e.end)))  # type: ignore[arg-type]
            continue
        if e.collection_begin is None:
            continue
        arrived = float(e.begin) + float(e.slewtime)
        stopped = arrived - e.settle_seconds
        spans.append(
            {
                "slew": (float(e.begin), stopped),
                "settle": (stopped, arrived),
                "setup": (arrived, arrived + 6 * MIN),
            }[phase]
        )
    return [(step_at(b), e) for b, e in spans if step_at(b) < e]


def assert_taken_once(ditl: DITL, plain: DITL, phase: str) -> None:
    """The plan carries exactly the stretches its entries have room for in
    ``phase``, and the run counted their time, mode, power and data once."""
    stretches = planned(ditl)
    assert stretches and stretches == phase_spans(ditl, phase)
    assert science(ditl) == science(plain)
    assert blocks(ditl) == []
    taken = sum(end - begin for begin, end in stretches)
    assert flown(ditl) == pytest.approx(taken)
    assert lamp_steps(ditl) == [
        t for begin, end in stretches for t in range(int(begin), int(end), 60)
    ]
    assert_lamp_power(ditl, plain)
    data = 3.0 * taken / (3 * HOUR)
    assert stored_gb(ditl) == pytest.approx(stored_gb(plain) + data)


def replan_inside(ditl: DITL) -> float:
    """Seconds after the start of a simulation step strictly inside the
    last stretch of the plan that holds one."""
    inside = [step_at(b) + 60 for b, e in planned(ditl) if step_at(b) + 60 < e]
    assert inside
    return inside[-1] - T0


def assert_replanned_inside(ditl: DITL) -> None:
    assert any(b < r.utime < e for r in ditl.replans for b, e in planned(ditl))  # type: ignore[attr-defined]


DUMP = ScheduledActivity(
    name="Dump", begin=T0 + 2 * HOUR, duration_seconds=10 * MIN, desaturation=True
)


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
class TestParallelDuring:
    @pytest.mark.parametrize("phase", ["slew", "settle", "setup", "dump"])
    def test_each_phase_alone_with_a_replan_inside_a_stretch(
        self, kind: SchedulerKind, mode: SchedulerMode, phase: str
    ) -> None:
        """In the setup case the spectrograph idles through a six-minute
        acquisition and observes for the four-minute step after it, so only
        the six minutes count."""
        setup_steps = (ACQUIRE, FOCUS) if phase == "setup" else ()
        others = (DUMP,) if phase == "dump" else ()
        replan = None
        if mode is SchedulerMode.ROLLING:
            replan = replan_inside(
                during(kind, mode, phase, setup_steps=setup_steps, others=others)
            )
        plain = during(
            kind, mode, setup_steps=setup_steps, others=others, replan_seconds=replan
        )
        ditl = during(
            kind,
            mode,
            phase,
            setup_steps=setup_steps,
            others=others,
            replan_seconds=replan,
        )
        assert_taken_once(ditl, plain, phase)
        if mode is SchedulerMode.ROLLING:
            assert_replanned_inside(ditl)

    def test_a_phase_not_named_is_not_used(
        self, kind: SchedulerKind, mode: SchedulerMode
    ) -> None:
        ditl = during(kind, mode, "settle", setup_steps=(ACQUIRE,), others=(DUMP,))
        assert planned(ditl) == phase_spans(ditl, "settle")
