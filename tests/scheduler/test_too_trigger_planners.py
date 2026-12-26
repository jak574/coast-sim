"""A rolling run of every planner kind submits a Target of Opportunity when
its trigger first holds, and never submits one whose trigger has not held by
its latest time."""

from datetime import timedelta

import pytest

from conops.config import MissionConfig, SchedulerKind, SchedulerMode
from conops.ditl import RollingHorizonDITL, create_ditl
from conops.targets import TOORequest

from .planning_scenario import (
    BEGIN,
    HOUR,
    KIND_PARAMS,
    MIN,
    T0,
    assert_flew_as_planned,
    make_config,
    use_kind,
)
from .test_too_trigger import HOURS, RANGE, STEP, TOO, _targets, _too

END = BEGIN + timedelta(hours=HOURS)


def run(
    kind: SchedulerKind, config: MissionConfig, too: TOORequest
) -> RollingHorizonDITL:
    """Eight hours of three two-hour targets, replanned every hour and
    whenever a Target of Opportunity is submitted."""
    use_kind(config, kind, SchedulerMode.ROLLING, replan_seconds=HOUR)
    ditl = create_ditl(config, _targets(config), BEGIN, END)
    assert isinstance(ditl, RollingHorizonDITL)
    ditl.step_size = STEP
    ditl.submit_too(too)
    assert ditl.calc()
    assert_flew_as_planned(ditl)
    return ditl


def too_entries(ditl: RollingHorizonDITL) -> list[tuple[float, float]]:
    """When each observation of the Target of Opportunity collects."""
    return [
        (float(e.collection_begin), float(e.collection_end))
        for e in ditl.plan
        if int(e.obsid) == TOO
        and e.collection_begin is not None
        and e.collection_end is not None
    ]


@pytest.mark.parametrize("kind", KIND_PARAMS)
class TestRollingRuns:
    def test_the_too_is_submitted_at_the_first_step_the_angle_is_in_range(
        self, kind: SchedulerKind
    ) -> None:
        """The boresight is within the range of Sun angles only on one of
        the three targets. The trigger may hold from one hour into the run
        until seven, and the angle first enters the range between them."""
        config = make_config(HOURS)
        too = _too(
            config,
            trigger={
                "min_sun_angle_deg": RANGE[0],
                "max_sun_angle_deg": RANGE[1],
                "not_before": T0 + HOUR,
                "not_after": T0 + 7 * HOUR,
            },
            deadline_after_trigger_seconds=30 * MIN,
        )
        ditl = run(kind, config, too)
        released = too.submit_time
        assert T0 + HOUR <= released <= T0 + 7 * HOUR
        assert not too.trigger_expired
        assert too.deadline == released + 30 * MIN
        angles = dict(
            zip(ditl.utime, ditl.telemetry.housekeeping.sun_angle_deg, strict=True)
        )
        assert RANGE[0] <= angles[released] <= RANGE[1]
        # At no earlier step from the trigger's earliest time was the angle
        # in the range.
        assert not any(
            RANGE[0] <= angle <= RANGE[1]
            for utime, angle in angles.items()
            if T0 + HOUR <= utime < released
        )
        triggered = [e for e in ditl.log.events if "triggered" in e.description]
        assert [e.time for e in triggered] == [released]
        assert not any("not submitted" in e.description for e in ditl.log.events)
        # No plan held it before it was submitted, and it was observed for
        # its ten minutes, beginning by its deadline.
        assert all(float(e.begin) >= released for e in ditl.plan if int(e.obsid) == TOO)
        observed = too_entries(ditl)
        assert observed and too.executed
        assert released < observed[0][0] <= too.deadline
        assert sum(end - begin for begin, end in observed) == 10 * MIN

    def test_a_trigger_that_has_not_held_by_its_latest_time_never_does(
        self, kind: SchedulerKind
    ) -> None:
        """The angle enters the range only after the trigger's latest time
        of one hour, so the Target of Opportunity is never submitted or
        planned. Replans fall at the latest time and after it."""
        config = make_config(HOURS)
        latest = T0 + HOUR
        too = _too(
            config,
            trigger={
                "min_sun_angle_deg": RANGE[0],
                "max_sun_angle_deg": RANGE[1],
                "not_after": latest,
            },
        )
        ditl = run(kind, config, too)
        angles = dict(
            zip(ditl.utime, ditl.telemetry.housekeeping.sun_angle_deg, strict=True)
        )
        in_range = [t for t, angle in angles.items() if RANGE[0] <= angle <= RANGE[1]]
        assert in_range and min(in_range) > latest
        assert too.pending_trigger and too.trigger_expired and not too.executed
        assert too.submit_time == 0.0
        assert all(int(e.obsid) != TOO for e in ditl.plan)
        assert not any("triggered" in e.description for e in ditl.log.events)
        expired = [e for e in ditl.log.events if "not submitted" in e.description]
        # Logged once, at the first step after the latest time.
        assert [e.time for e in expired] == [latest + STEP]
        assert expired[0].obsid == TOO
