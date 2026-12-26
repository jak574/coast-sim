"""A Target of Opportunity submitted by a condition on the run: its trigger
holds when the spacecraft boresight is within a range of angles from the
Sun, and the ToO is then one submitted at that time."""

from datetime import timedelta

import pytest
from pydantic import ValidationError

from conops import QueueDITL, create_ditl
from conops.config import MissionConfig
from conops.ditl import RollingHorizonDITL
from conops.targets import (
    Pointing,
    Program,
    SunAngleTrigger,
    TOORequest,
    VisitWindow,
)

from .planning_scenario import BEGIN, HOUR, MIN, PATCH, T0, make_config, make_target

HOURS = 8
STEP = 60
END = BEGIN + timedelta(hours=HOURS)
TOO = 1_000_001
RANGE = (102.0, 104.5)
"""Sun angles, in degrees, that hold the boresight of the second target
observed (about 103.2) and of neither other target (about 107.9 and 110.6)."""


def _targets(config: MissionConfig) -> list[Pointing]:
    """Three targets observed one after another, two hours each."""
    return [
        make_target(
            config, 1 + k, *PATCH[1 + k], merit=50.0 - k, minutes=120, snapshot=40
        )
        for k in range(3)
    ]


def _too(config: MissionConfig, **fields: object) -> TOORequest:
    return TOORequest.model_validate(
        {
            "config": config,
            "obsid": TOO,
            "ra": PATCH[4][0],
            "dec": PATCH[4][1],
            "merit": 1000.0,
            "exptime": 10 * MIN,
            "name": "Triggered",
            **fields,
        }
    )


def _run(config: MissionConfig, too: TOORequest) -> QueueDITL:
    ditl = create_ditl(config, _targets(config), BEGIN, END)
    assert isinstance(ditl, QueueDITL)
    ditl.step_size = STEP
    ditl.submit_too(too)
    assert ditl.calc()
    return ditl


def _entries(ditl: QueueDITL) -> list[tuple[int, float, float, float]]:
    return [
        (int(e.obsid), float(e.begin), float(e.end), float(e.exposure))
        for e in ditl.plan
    ]


class TestModel:
    def test_a_trigger_loads_from_plain_data_and_round_trips(self) -> None:
        too = TOORequest.model_validate(
            {
                "obsid": TOO,
                "ra": 10.0,
                "dec": 20.0,
                "merit": 100.0,
                "exptime": 600,
                "trigger": {
                    "min_sun_angle_deg": 80,
                    "max_sun_angle_deg": 95,
                    "not_before": "2025-11-01T02:00:00Z",
                },
                "deadline_after_trigger_seconds": 1800,
            }
        )
        assert too.trigger == SunAngleTrigger(
            min_sun_angle_deg=80.0, max_sun_angle_deg=95.0, not_before=T0 + 2 * HOUR
        )
        assert too.pending_trigger and too.deadline is None
        loaded = TOORequest.model_validate_json(too.model_dump_json())
        assert loaded.trigger == too.trigger
        assert loaded.deadline_after_trigger_seconds == 1800
        plain = TOORequest(obsid=1, ra=0.0, dec=0.0, merit=1.0, exptime=600)
        assert not plain.pending_trigger
        assert "trigger" not in plain.model_dump(mode="json")

    def test_the_condition_is_a_range_and_an_earliest_time(self) -> None:
        trigger = SunAngleTrigger(
            min_sun_angle_deg=80.0, max_sun_angle_deg=95.0, not_before=T0 + HOUR
        )
        assert trigger.holds(T0 + HOUR, 80.0) and trigger.holds(T0 + 2 * HOUR, 95.0)
        assert not trigger.holds(T0 + HOUR - 1, 90.0)
        assert not trigger.holds(T0 + HOUR, 79.9)
        assert not trigger.holds(T0 + HOUR, 95.1)

    def test_the_condition_has_a_latest_time(self) -> None:
        trigger = SunAngleTrigger(
            min_sun_angle_deg=80.0,
            max_sun_angle_deg=95.0,
            not_before=T0 + HOUR,
            not_after="2025-11-01T02:00:00Z",
        )
        assert trigger.not_after == T0 + 2 * HOUR
        assert trigger.holds(T0 + 2 * HOUR, 90.0)
        assert not trigger.holds(T0 + 2 * HOUR + 1, 90.0)
        assert not trigger.expired(T0 + 2 * HOUR) and trigger.expired(T0 + 2 * HOUR + 1)
        loaded = SunAngleTrigger.model_validate_json(trigger.model_dump_json())
        assert loaded == trigger
        plain = SunAngleTrigger(min_sun_angle_deg=80.0, max_sun_angle_deg=95.0)
        assert "not_after" not in plain.model_dump(mode="json")
        assert not plain.expired(T0 + 100 * HOUR)
        for latest in (T0 + HOUR, T0 + HOUR - 1):
            with pytest.raises(ValidationError, match="not_after"):
                SunAngleTrigger(
                    min_sun_angle_deg=80.0,
                    max_sun_angle_deg=95.0,
                    not_before=T0 + HOUR,
                    not_after=latest,
                )

    def test_invalid_settings_are_refused(self) -> None:
        with pytest.raises(ValidationError, match="max_sun_angle_deg"):
            SunAngleTrigger(min_sun_angle_deg=90.0, max_sun_angle_deg=80.0)
        with pytest.raises(ValidationError):
            SunAngleTrigger(min_sun_angle_deg=0.0, max_sun_angle_deg=181.0)
        with pytest.raises(ValidationError):
            SunAngleTrigger.model_validate(
                {"min_sun_angle_deg": 0, "max_sun_angle_deg": 90, "roll": 1}
            )
        trigger = {"min_sun_angle_deg": 80, "max_sun_angle_deg": 95}
        flat = {"obsid": 1, "ra": 0.0, "dec": 0.0, "merit": 1.0, "exptime": 600}
        with pytest.raises(ValidationError, match="not_before"):
            TOORequest.model_validate({**flat, "trigger": trigger, "submit_time": T0})
        with pytest.raises(ValidationError, match="not both"):
            TOORequest.model_validate(
                {
                    **flat,
                    "trigger": trigger,
                    "deadline": T0,
                    "deadline_after_trigger_seconds": 60,
                }
            )
        with pytest.raises(ValidationError, match="needs a trigger"):
            TOORequest.model_validate({**flat, "deadline_after_trigger_seconds": 60})

    def test_release_sets_the_submit_time_and_the_deadline(self) -> None:
        too = TOORequest(
            obsid=1,
            ra=0.0,
            dec=0.0,
            merit=1.0,
            exptime=600,
            trigger=SunAngleTrigger(min_sun_angle_deg=0.0, max_sun_angle_deg=180.0),
            deadline_after_trigger_seconds=900.0,
        )
        too.release(T0 + HOUR)
        assert not too.pending_trigger
        assert too.submit_time == T0 + HOUR and too.deadline == T0 + HOUR + 900
        # Saved after the run, it loads as a ToO submitted at that time.
        loaded = TOORequest.model_validate_json(too.model_dump_json())
        assert not loaded.pending_trigger
        assert loaded.submit_time == T0 + HOUR and loaded.deadline == T0 + HOUR + 900

    def test_release_sets_an_earliest_start_given_after_the_trigger(self) -> None:
        too = TOORequest(
            obsid=1,
            ra=0.0,
            dec=0.0,
            merit=1.0,
            exptime=600,
            trigger=SunAngleTrigger(min_sun_angle_deg=0.0, max_sun_angle_deg=180.0),
            earliest_start_after_trigger_seconds=2 * HOUR,
            deadline_after_trigger_seconds=3 * HOUR,
        )
        assert too.request.earliest_start is None
        too.release(T0 + HOUR)
        assert too.request.earliest_start == T0 + 3 * HOUR
        assert too.deadline == T0 + 4 * HOUR
        with pytest.raises(ValueError, match="needs a trigger"):
            TOORequest(
                obsid=2,
                ra=0.0,
                dec=0.0,
                merit=1.0,
                exptime=600,
                submit_time=T0,
                earliest_start_after_trigger_seconds=HOUR,
            )

    def test_an_earliest_start_after_the_trigger_is_refused_with_visit_windows(
        self,
    ) -> None:
        """Visit windows bound each visit's start, and a request cannot
        have an earliest start with them."""
        windowed = Pointing(
            obsid=3,
            ra=0.0,
            dec=0.0,
            merit=1.0,
            ss_max=600,
            visit_windows=[VisitWindow(start=T0 + HOUR, deadline=T0 + 2 * HOUR)],
        )
        trigger = SunAngleTrigger(min_sun_angle_deg=0.0, max_sun_angle_deg=180.0)
        with pytest.raises(ValueError, match="visit_windows"):
            TOORequest(
                request=windowed,
                trigger=trigger,
                earliest_start_after_trigger_seconds=100,
            )
        # Without the relative start the same request is released and built.
        too = TOORequest(request=windowed, trigger=trigger)
        too.release(T0)
        assert too.request.earliest_start is None


class TestDispatch:
    def test_the_too_is_submitted_when_the_boresight_enters_the_range(self) -> None:
        config = make_config(HOURS)
        too = _too(
            config,
            trigger={"min_sun_angle_deg": RANGE[0], "max_sun_angle_deg": RANGE[1]},
            deadline_after_trigger_seconds=30 * MIN,
        )
        ditl = _run(config, too)
        released = too.submit_time
        # The second target is observed from about two hours into the run.
        assert T0 + 2 * HOUR <= released <= T0 + 2 * HOUR + 15 * MIN
        assert too.deadline == released + 30 * MIN
        housekeeping = ditl.telemetry.housekeeping
        angles = dict(zip(ditl.utime, housekeeping.sun_angle_deg, strict=True))
        # Not in the range at any step before the one it was released at.
        assert not any(
            RANGE[0] <= angle <= RANGE[1]
            for utime, angle in angles.items()
            if utime < released - STEP
        )
        assert RANGE[0] <= angles[released] <= RANGE[1]
        triggered = [e for e in ditl.log.events if "triggered" in e.description]
        assert [e.time for e in triggered] == [released]
        queued = [e for e in ditl.log.events if "Queued TOO" in e.description]
        assert [e.time for e in queued] == [released]
        science = [e for e in ditl.plan if int(e.obsid) == TOO and e.collection_begin]
        assert science and too.executed
        assert released < float(science[0].collection_begin) <= too.deadline
        assert sum(e.exposure for e in science) == 10 * MIN

    def test_it_runs_as_a_too_submitted_at_that_time(self) -> None:
        """Everything after the release is what a fixed ``submit_time`` at
        the release time, with the same deadline, gives."""
        config = make_config(HOURS)
        too = _too(
            config,
            trigger={"min_sun_angle_deg": RANGE[0], "max_sun_angle_deg": RANGE[1]},
            deadline_after_trigger_seconds=30 * MIN,
        )
        triggered = _run(config, too)
        config = make_config(HOURS)
        fixed = _run(
            config,
            _too(config, submit_time=too.submit_time, deadline=too.deadline),
        )
        assert _entries(triggered) == _entries(fixed)

    def test_not_before_holds_the_trigger_back(self) -> None:
        config = make_config(HOURS)
        too = _too(
            config,
            trigger={
                "min_sun_angle_deg": 0,
                "max_sun_angle_deg": 180,
                "not_before": T0 + 3 * HOUR,
            },
        )
        ditl = _run(config, too)
        assert too.submit_time == T0 + 3 * HOUR and too.deadline is None
        begins = [float(e.begin) for e in ditl.plan if int(e.obsid) == TOO]
        assert begins and min(begins) >= T0 + 3 * HOUR

    def test_a_trigger_that_holds_by_not_after_submits_the_too(self) -> None:
        config = make_config(HOURS)
        too = _too(
            config,
            trigger={
                "min_sun_angle_deg": RANGE[0],
                "max_sun_angle_deg": RANGE[1],
                "not_after": T0 + 3 * HOUR,
            },
        )
        ditl = _run(config, too)
        assert T0 + 2 * HOUR <= too.submit_time <= T0 + 2 * HOUR + 15 * MIN
        assert too.executed and not too.trigger_expired
        assert not any("not submitted" in e.description for e in ditl.log.events)

    def test_a_trigger_that_has_not_held_by_not_after_never_does(self) -> None:
        """The boresight enters the range about two hours into the run, after
        the trigger's latest time of one hour."""
        config = make_config(HOURS)
        too = _too(
            config,
            trigger={
                "min_sun_angle_deg": RANGE[0],
                "max_sun_angle_deg": RANGE[1],
                "not_after": T0 + HOUR,
            },
        )
        ditl = _run(config, too)
        assert too.pending_trigger and too.trigger_expired and not too.executed
        assert too.submit_time == 0.0
        assert all(int(e.obsid) != TOO for e in ditl.plan)
        assert all(int(t.obsid) != TOO for t in ditl.queue.targets)
        assert not any("triggered" in e.description for e in ditl.log.events)
        expired = [e for e in ditl.log.events if "not submitted" in e.description]
        # Logged once, at the first step after the latest time.
        assert [e.time for e in expired] == [T0 + HOUR + STEP]
        assert expired[0].obsid == TOO
        # The angle was in the range later in the run.
        angles = ditl.telemetry.housekeeping.sun_angle_deg
        assert any(RANGE[0] <= angle <= RANGE[1] for angle in angles)

    def test_a_condition_never_met_never_submits_the_too(self) -> None:
        config = make_config(HOURS)
        too = _too(config, trigger={"min_sun_angle_deg": 170, "max_sun_angle_deg": 180})
        ditl = _run(config, too)
        assert too.pending_trigger and not too.executed and too.submit_time == 0.0
        assert all(int(e.obsid) != TOO for e in ditl.plan)
        assert all(int(t.obsid) != TOO for t in ditl.queue.targets)


class TestRolling:
    def test_a_rolling_run_submits_the_too_when_the_trigger_holds(self) -> None:
        config = make_config(HOURS)
        too = _too(
            config,
            trigger={
                "min_sun_angle_deg": 0,
                "max_sun_angle_deg": 180,
                "not_before": T0 + 2 * HOUR,
            },
            deadline_after_trigger_seconds=30 * MIN,
        )
        ditl = RollingHorizonDITL(
            config,
            _targets(config),
            begin=BEGIN,
            end=BEGIN + timedelta(hours=4),
            replan_interval=timedelta(hours=4),
        )
        ditl.step_size = STEP
        ditl.submit_too(too)
        assert ditl.calc()
        assert too.submit_time == T0 + 2 * HOUR
        assert too.deadline == T0 + 2 * HOUR + 30 * MIN
        assert not any(
            int(e.obsid) == TOO and float(e.begin) < T0 + 2 * HOUR for e in ditl.plan
        )
        response = ditl.too_response_times()[TOO]
        assert response is not None and response <= 30 * MIN
        assert ditl.validate_plan_matches_execution() == []

    def test_a_rolling_run_does_not_submit_the_too_after_not_after(self) -> None:
        """The condition holds at every step, and the latest time is before
        the run begins."""
        config = make_config(HOURS)
        too = _too(
            config,
            trigger={
                "min_sun_angle_deg": 0,
                "max_sun_angle_deg": 180,
                "not_after": T0 - HOUR,
            },
        )
        ditl = RollingHorizonDITL(
            config,
            _targets(config),
            begin=BEGIN,
            end=BEGIN + timedelta(hours=4),
            replan_interval=timedelta(hours=4),
        )
        ditl.step_size = STEP
        ditl.submit_too(too)
        assert ditl.calc()
        assert too.pending_trigger and too.trigger_expired
        assert all(int(e.obsid) != TOO for e in ditl.plan)
        expired = [e for e in ditl.log.events if "not submitted" in e.description]
        assert [e.time for e in expired] == [T0]
        assert ditl.validate_plan_matches_execution() == []


class TestProgram:
    def test_a_program_file_carries_the_trigger_into_a_dispatch_run(self) -> None:
        config = make_config(HOURS)
        program = Program.model_validate(
            {
                "name": "triggered",
                "begin": T0,
                "end": END.timestamp(),
                "requests": [t.model_dump(mode="json") for t in _targets(config)],
                "toos": [
                    {
                        "request": {
                            "kind": "pointing",
                            "name": "triggered",
                            "ra": PATCH[4][0],
                            "dec": PATCH[4][1],
                            "obsid": TOO,
                            "merit": 1000.0,
                            "ss_min": 300.0,
                            "ss_max": 600.0,
                            "exptime": 600.0,
                        },
                        "trigger": {
                            "min_sun_angle_deg": 0.0,
                            "max_sun_angle_deg": 180.0,
                            "not_before": "2025-11-01T03:00:00+00:00",
                        },
                        "deadline_after_trigger_seconds": 7200.0,
                    }
                ],
            }
        )
        loaded = Program.model_validate_json(program.model_dump_json())
        ditl = create_ditl(config, program=loaded, begin=BEGIN, end=END)
        assert isinstance(ditl, QueueDITL)
        ditl.step_size = STEP
        assert ditl.calc()
        (too,) = ditl.too_register
        assert too.submit_time == T0 + 3 * HOUR
        assert too.deadline == T0 + 5 * HOUR
        assert too.executed
        # The run works on a copy: the program's ToO is still to be triggered.
        assert loaded.toos[0].pending_trigger
