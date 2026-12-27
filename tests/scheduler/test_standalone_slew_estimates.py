"""Slew times in the standalone schedulers (``QueueScheduler`` over a
``TargetQueue`` and ``SequentialScheduler``): each planned slew takes the
time of the slew the simulation flies, settle included."""

import math

import pytest

from conops import DITL, QueueScheduler, SequentialScheduler
from conops.common.enums import ACSMode
from conops.config import MissionConfig, ThermalSettlingStep
from conops.targets import Plan, PlanEntry, Pointing, TargetQueue

from .planning_scenario import BEGIN, T0, make_config, make_target
from .test_sun_line_slew_planning import END, HOURS, STEP, _passing

Attitude = tuple[float, float, float]


def _pair(config: MissionConfig) -> list[Pointing]:
    """Two targets at different Sun angles and far apart about the Sun, so
    that a Sun-line slew between them is longer than the direct rotation."""
    assert config.constraint.ephem is not None
    sun_ra = float(config.constraint.ephem.sun_ra_deg[0])
    return [
        make_target(config, 1, (sun_ra + 90.0) % 360.0, 0.0, merit=90),
        make_target(config, 2, (sun_ra + 150.0) % 360.0, 20.0, merit=80),
    ]


def _queue(config: MissionConfig, targets: list[Pointing]) -> TargetQueue:
    queue = TargetQueue(config=config, ephem=config.constraint.ephem)
    for target in targets:
        queue.add_request(target)
    return queue


def _plan(kind: str, config: MissionConfig, targets: list[Pointing]) -> Plan:
    if kind == "queue":
        return QueueScheduler(_queue(config, targets), BEGIN, END).schedule()
    return SequentialScheduler(config, targets, BEGIN, END).schedule()


def _attitude(entry: PlanEntry) -> Attitude:
    return entry.spacecraft_attitude or (entry.ra, entry.dec, entry.roll)


def _direct_seconds(config: MissionConfig, start: Attitude, entry: PlanEntry) -> int:
    """The time of the direct rotation into ``entry``, settle included."""
    probe = Pointing(config=config, ra=entry.ra, dec=entry.dec, obsid=9, exptime=1)
    return probe.calc_slewtime(start[0], start[1])


@pytest.mark.parametrize("kind", ["queue", "sequential"])
@pytest.mark.parametrize("stop", [True, False])
def test_second_slew_is_planned_as_the_two_leg_slew_flown(
    kind: str, stop: bool
) -> None:
    config = _passing(stop=stop, open_sky=True)
    plan = _plan(kind, config, _pair(config))
    assert [e.obsid for e in plan] == [1, 2]
    first, second = plan

    run = DITL(config, plan=plan, begin=BEGIN, end=END)
    run.step_size = STEP
    run.acs.ra, run.acs.dec, run.acs.roll = 0.0, 0.0, 0.0
    assert run.calc()

    # The last slew the run flew is the one into the second target, begun
    # on the first step at or after the planned start.
    flown = run.acs.last_slew
    assert flown is not None and flown.obsid == 2
    assert len(flown._slew_segments) == 2
    assert 0 <= flown.slewstart - second.begin < STEP
    blend = flown.waypoint_blend(config.spacecraft_bus.attitude_control)
    assert (blend is None) == stop

    # The planned slew takes the time of the flown one, which is longer
    # than the direct rotation the schedulers timed before.
    assert second.slewtime == flown.slewtime
    assert _direct_seconds(config, _attitude(first), second) < flown.slewtime

    # Collection begins on the first step after the planned arrival,
    # counted from the step the slew began on.
    arrival = flown.slewstart + second.slewtime
    collecting = [
        h.timestamp.timestamp()
        for h in run.telemetry.housekeeping
        if h.obsid == 2 and h.acs_mode == ACSMode.SCIENCE
    ]
    assert collecting[0] == T0 + math.ceil((arrival - T0) / STEP) * STEP


def test_blending_shortens_the_planned_slew() -> None:
    seconds = {}
    for stop in (True, False):
        for kind in ("queue", "sequential"):
            config = _passing(stop=stop, open_sky=True)
            seconds[kind, stop] = _plan(kind, config, _pair(config))[1].slewtime
    assert seconds["queue", False] < seconds["queue", True]
    assert seconds["sequential", False] < seconds["sequential", True]


def _angle_table_config() -> MissionConfig:
    """Scalar limits of 1 deg/s and 0.5 deg/s^2, with a settle of 500 s for
    a slew of any angle."""
    config = make_config(HOURS, open_sky=True)
    acs = config.spacecraft_bus.attitude_control
    acs.thermal_settling = [
        ThermalSettlingStep(max_slew_angle_deg=180.0, settle_seconds=500.0)
    ]
    return config


class TestRollOnlySlewUnderAngleSettlingTable:
    """A 90 degree rotation about the boresight takes 92 s of motion and
    the 500 s settle, although the boresight does not move."""

    def test_queue_scheduler(self) -> None:
        config = _angle_table_config()
        targets = [
            make_target(config, 1, 110.0, 10.0, merit=90),
            make_target(config, 2, 110.0, 10.0, merit=80),
        ]
        targets[0].roll_deg, targets[1].roll_deg = 20.0, 110.0
        first, second = QueueScheduler(_queue(config, targets), BEGIN, END).schedule()
        assert (first.roll, second.roll) == (20.0, 110.0)
        assert second.slewtime == 592
        assert second.slewdist == pytest.approx(90.0)

    def test_sequential_scheduler(self) -> None:
        config = _angle_table_config()
        targets = [
            make_target(config, 1, 110.0, 10.0),
            make_target(config, 2, 110.0, 10.0),
        ]
        scheduler = SequentialScheduler(config, targets, BEGIN, END)
        first, _ = scheduler.schedule()
        # The scheduler gives every target its power-optimal roll, so the
        # roll-only slew is timed from the first entry to the same pointing
        # rolled by 90 degrees.
        rolled = (first.ra, first.dec, (first.roll + 90.0) % 360.0)
        del scheduler.plan.entries[1:]
        assert scheduler._slewtime(targets[1], first.end, rolled) == 592
        assert targets[1].slewdist == pytest.approx(90.0)
