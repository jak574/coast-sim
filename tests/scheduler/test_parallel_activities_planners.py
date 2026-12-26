"""Every planner kind takes parallel activities, in planned and rolling runs:
the plan carries each stretch on the entry that hosts it, and the run that
flies the plan puts the instrument in the activity's mode, stores the
stretch's data and counts its time once."""

from math import ceil

import pytest

from conops.config import MissionConfig, SchedulerKind, SchedulerMode
from conops.ditl import DITL
from conops.targets import Pointing, ScheduledActivity

from .planning_scenario import (
    KIND_PARAMS,
    MIN,
    MODE_PARAMS,
    T0,
    run_kind,
)
from .test_parallel_activities import (
    CALIBRATION,
    IDLE_W,
    IMAGER,
    LAMP_W,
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
