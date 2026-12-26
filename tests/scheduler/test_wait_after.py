"""A request with ``wait_after`` is not selected until a stated time after the
last end of a scheduled activity, of another request's observation or of an
observation of a category."""

from datetime import timedelta

import pytest
from pydantic import ValidationError

from conops import QueueDITL, create_ditl
from conops.config import Instrument, InstrumentMode, MissionConfig, Payload
from conops.config.observation_categories import ObservationCategory
from conops.ditl import RollingHorizonDITL
from conops.schedulers import PriorityScheduler
from conops.targets import Pointing, ScheduledActivity, TargetQueue, WaitAfter

from .planning_scenario import BEGIN, HOUR, MIN, PATCH, T0, make_config, make_target

HOURS = 8
END = BEGIN + timedelta(hours=HOURS)
BRIGHT, FAINT, FILLER = 1, 2, 100
LAMP = "Lamp calibration"
IMAGER, SPECTROGRAPH = "Imager", "Spectrograph"
WAIT = 2 * HOUR


def _config() -> MissionConfig:
    return make_config(
        HOURS,
        open_sky=True,
        categories=[ObservationCategory(name="Standard", obsid_min=1, obsid_max=2)],
    )


def _targets(config: MissionConfig, wait: WaitAfter | None) -> list[Pointing]:
    """A short bright request that ranks first, a faint request that ranks
    second, and a long filler that ranks last."""
    bright = make_target(config, BRIGHT, *PATCH[1], merit=90.0, minutes=10)
    faint = make_target(config, FAINT, *PATCH[2], merit=80.0, minutes=30)
    if wait is not None:
        faint.wait_after = [wait]
    filler = make_target(
        config, FILLER, *PATCH[4], merit=50.0, minutes=300, snapshot=20
    )
    return [bright, faint, filler]


def _run(
    config: MissionConfig,
    targets: list[Pointing],
    activities: list[ScheduledActivity] | None = None,
) -> QueueDITL:
    ditl = create_ditl(config, targets, BEGIN, END, activities=activities or [])
    assert isinstance(ditl, QueueDITL)
    ditl.step_size = 60
    assert ditl.calc()
    return ditl


def _collection(ditl: QueueDITL, obsid: int) -> tuple[float, float]:
    """When ``obsid`` first began and last ended collecting."""
    entries = [
        e for e in ditl.plan if int(e.obsid) == obsid and e.collection_begin is not None
    ]
    assert entries, f"{obsid} was not observed"
    return (
        min(float(e.collection_begin) for e in entries),
        max(float(e.collection_end) for e in entries),
    )


class TestModel:
    def test_the_field_round_trips_and_is_left_out_when_empty(self) -> None:
        config = _config()
        _, faint, filler = _targets(config, WaitAfter(request=BRIGHT, seconds=WAIT))
        dumped = faint.model_dump(mode="json")
        assert dumped["wait_after"] == [
            {"activity": None, "request": BRIGHT, "category": None, "seconds": WAIT}
        ]
        assert Pointing.model_validate(dumped).wait_after == faint.wait_after
        assert "wait_after" not in filler.model_dump(mode="json")

    def test_a_wait_names_exactly_one_thing(self) -> None:
        with pytest.raises(ValidationError, match="exactly one"):
            WaitAfter(seconds=60)
        with pytest.raises(ValidationError, match="exactly one"):
            WaitAfter(request=1, category="Standard", seconds=60)
        with pytest.raises(ValidationError):
            WaitAfter(request=1, seconds=0)

    def test_a_request_cannot_wait_after_itself(self) -> None:
        with pytest.raises(ValidationError, match="own obsid"):
            Pointing(
                obsid=7, ra=0.0, dec=0.0, wait_after=[WaitAfter(request=7, seconds=60)]
            )


class TestQueue:
    def _queue(self, *waits: WaitAfter) -> tuple[TargetQueue, Pointing]:
        config = _config()
        queue = TargetQueue(config=config, ephem=config.constraint.ephem)
        targets = _targets(config, None)
        targets[1].wait_after = list(waits)
        bright, faint, _ = (queue.add_request(t) for t in targets)
        # The bright request has been observed.
        bright.done = True
        return queue, faint

    @pytest.mark.parametrize(
        ("wait", "ended"),
        [
            (WaitAfter(activity=LAMP, seconds=WAIT), ("activity", LAMP)),
            (WaitAfter(request=BRIGHT, seconds=WAIT), ("request", BRIGHT)),
            (WaitAfter(category="Standard", seconds=WAIT), ("category", "Standard")),
        ],
    )
    def test_held_for_the_wait_after_the_last_end(
        self, wait: WaitAfter, ended: tuple[str, str | int]
    ) -> None:
        queue, faint = self._queue(wait)
        # Nothing named has ended: nothing is held.
        assert queue.wait_holds(T0) == {}
        queue.note_ended(*ended, T0 + HOUR)
        # An earlier end reported later does not move the last end back.
        queue.note_ended(*ended, T0 + 30 * MIN)
        assert FAINT in queue.wait_holds(T0 + HOUR)
        assert FAINT in queue.wait_holds(T0 + HOUR + WAIT - 1)
        assert queue.get(ra=0, dec=0, utime=T0 + 2 * HOUR).obsid == FILLER
        assert queue.wait_holds(T0 + HOUR + WAIT) == {}
        assert queue.get(ra=0, dec=0, utime=T0 + HOUR + WAIT).obsid == FAINT

    def test_the_longest_wait_decides_and_is_the_reason_given(self) -> None:
        queue, _ = self._queue(
            WaitAfter(request=BRIGHT, seconds=HOUR),
            WaitAfter(activity=LAMP, seconds=WAIT),
        )
        queue.note_ended("request", BRIGHT, T0)
        queue.note_ended("activity", LAMP, T0)
        assert FAINT in queue.wait_holds(T0 + HOUR)
        reason = queue.wait_holds(T0 + HOUR)[FAINT]
        assert f"{WAIT:.0f} s after activity {LAMP!r} ended" in reason

    def test_another_activity_or_request_holds_nothing(self) -> None:
        queue, _ = self._queue(WaitAfter(request=BRIGHT, seconds=WAIT))
        queue.note_ended("request", FILLER, T0)
        queue.note_ended("activity", LAMP, T0)
        queue.note_ended("category", "Standard", T0)
        assert queue.wait_holds(T0) == {}

    def test_a_request_that_collects_at_its_opening_is_selected_ahead(self) -> None:
        """The wait is measured to the opening, where collection begins."""
        queue, faint = self._queue(WaitAfter(request=BRIGHT, seconds=WAIT))
        faint.collect_at_opening = True
        faint.earliest_start = T0 + 3 * HOUR
        queue.note_ended("request", BRIGHT, T0 + HOUR)
        # The wait ends at the opening: not held, although it is selected
        # before then.
        assert queue.wait_holds(T0 + 2.9 * HOUR) == {}
        queue.note_ended("request", BRIGHT, T0 + HOUR + 60)
        assert FAINT in queue.wait_holds(T0 + 2.9 * HOUR)

    def test_time_is_still_kept_for_a_timed_request_that_waits(self) -> None:
        queue, faint = self._queue(WaitAfter(request=BRIGHT, seconds=WAIT))
        faint.protect_opening = True
        faint.earliest_start = T0 + 2 * HOUR
        queue.note_ended("request", BRIGHT, T0 + HOUR)
        assert FAINT in queue.wait_holds(T0 + HOUR)
        assert [obsid for _, _, obsid in queue.request_openings(T0 + HOUR)] == [FAINT]


class TestDispatch:
    def test_without_the_field_the_faint_request_follows_at_once(self) -> None:
        config = _config()
        ditl = _run(config, _targets(config, None))
        assert _collection(ditl, FAINT)[0] < _collection(ditl, BRIGHT)[1] + 10 * MIN

    @pytest.mark.parametrize(
        "wait",
        [
            WaitAfter(request=BRIGHT, seconds=WAIT),
            WaitAfter(category="Standard", seconds=WAIT),
        ],
    )
    def test_waits_after_an_observation_and_other_science_falls_between(
        self, wait: WaitAfter
    ) -> None:
        config = _config()
        ditl = _run(config, _targets(config, wait))
        bright_end = _collection(ditl, BRIGHT)[1]
        faint_begin = _collection(ditl, FAINT)[0]
        selected = min(float(e.begin) for e in ditl.plan if int(e.obsid) == FAINT)
        assert selected >= bright_end + WAIT
        # Selected on the first step after the wait at which the spacecraft
        # was free: the filler's snapshots are 20 minutes long.
        assert faint_begin < bright_end + WAIT + 30 * MIN
        between = [
            e
            for e in ditl.plan
            if int(e.obsid) == FILLER
            and e.collection_begin is not None
            and bright_end <= float(e.collection_begin) < faint_begin
        ]
        assert between
        assert any(
            f"{FAINT} waits until" in e.description and wait.what in e.description
            for e in ditl.log.events
        )

    def test_waits_after_a_collection_that_lies_inside_one_step(self) -> None:
        """The bright request collects for 30 s between two steps of the
        60 s run, and the faint request still waits after its end."""
        config = _config()
        targets = _targets(config, WaitAfter(request=BRIGHT, seconds=WAIT))
        targets[0] = make_target(config, BRIGHT, *PATCH[1], merit=90.0, minutes=0.5)
        ditl = _run(config, targets)
        bright_begin, bright_end = _collection(ditl, BRIGHT)
        assert bright_end - bright_begin == 30
        assert (bright_begin - T0) // 60 == (bright_end - 1 - T0) // 60
        assert (bright_begin - T0) % 60 > 0
        selected = min(float(e.begin) for e in ditl.plan if int(e.obsid) == FAINT)
        assert selected >= bright_end + WAIT

    def test_waits_after_a_block_of_an_activity(self) -> None:
        config = _config()
        targets = _targets(config, WaitAfter(activity=LAMP, seconds=WAIT))
        targets[1].earliest_start = T0 + 2 * HOUR
        block = ScheduledActivity(name=LAMP, begin=T0 + HOUR, duration_seconds=20 * MIN)
        ditl = _run(config, targets, [block])
        block_end = max(float(e.end) for e in ditl.plan if e.name == LAMP)
        selected = min(float(e.begin) for e in ditl.plan if int(e.obsid) == FAINT)
        assert block_end + WAIT <= selected < block_end + WAIT + 30 * MIN

    def test_an_activity_with_another_name_holds_nothing(self) -> None:
        config = _config()
        targets = _targets(config, WaitAfter(activity=LAMP, seconds=WAIT))
        targets[1].earliest_start = T0 + 2 * HOUR
        block = ScheduledActivity(
            name="Other", begin=T0 + HOUR, duration_seconds=20 * MIN
        )
        ditl = _run(config, targets, [block])
        assert _collection(ditl, FAINT)[0] < T0 + 2.5 * HOUR

    def test_a_too_that_waits_does_not_interrupt_before_the_wait(self) -> None:
        config = _config()
        targets = [t for t in _targets(config, None) if int(t.obsid) != FAINT]
        ditl = create_ditl(config, targets, BEGIN, END)
        assert isinstance(ditl, QueueDITL)
        ditl.step_size = 60
        too = ditl.submit_too(
            obsid=FAINT,
            ra=PATCH[2][0],
            dec=PATCH[2][1],
            merit=1000.0,
            exptime=10 * MIN,
            name="Faint transient",
            submit_time=T0 + 30 * MIN,
        )
        too.request.wait_after = [WaitAfter(request=BRIGHT, seconds=WAIT)]
        assert ditl.calc()
        bright_end = _collection(ditl, BRIGHT)[1]
        selected = min(float(e.begin) for e in ditl.plan if int(e.obsid) == FAINT)
        assert bright_end + WAIT <= selected < bright_end + WAIT + 5 * MIN
        assert not any(
            "TOO interrupt" in e.description and e.time < bright_end + WAIT
            for e in ditl.log.events
        )


class TestParallelActivity:
    """A lamp calibration taken beside observations from 2.5 h, and a faint
    request whose window opens at 4 h and that waits 2 h after the lamp."""

    OPENING = T0 + 4 * HOUR

    def _config(self) -> MissionConfig:
        config = _config()
        config.payload = Payload(
            instruments=[
                Instrument(
                    name=IMAGER,
                    modes=[
                        InstrumentMode(name="IDLE", power_w=10.0),
                        InstrumentMode(name="SCIENCE", power_w=20.0),
                    ],
                ),
                Instrument(
                    name=SPECTROGRAPH,
                    modes=[
                        InstrumentMode(name="IDLE", power_w=40.0),
                        InstrumentMode(name="SCIENCE", power_w=50.0),
                        InstrumentMode(name="lamp", power_w=70.0, internal=True),
                    ],
                ),
            ]
        )
        return config

    def _run(self, **timed: bool) -> QueueDITL:
        config = self._config()
        targets = _targets(config, WaitAfter(activity=LAMP, seconds=WAIT))
        for target in targets:
            target.instrument_modes = {IMAGER: "SCIENCE"}
        faint = targets[1]
        faint.earliest_start = self.OPENING
        for name, value in timed.items():
            setattr(faint, name, value)
        lamp = ScheduledActivity(
            name=LAMP,
            begin=T0 + 3 * HOUR,
            duration_seconds=20 * MIN,
            slide_seconds=4 * HOUR,
            instrument_modes={SPECTROGRAPH: "lamp"},
            for_instrument=SPECTROGRAPH,
            parallel_lead_seconds=30 * MIN,
            parallel_only=True,
        )
        return _run(config, targets, [lamp])

    def test_the_lamp_delays_a_request_that_is_not_timed(self) -> None:
        ditl = self._run()
        stretches = ditl.parallel_activities
        assert stretches and float(stretches[0]["begin"]) < self.OPENING  # type: ignore[arg-type]
        last = max(
            float(r["end"])  # type: ignore[arg-type]
            for r in stretches
            if float(r["begin"]) < self.OPENING  # type: ignore[arg-type]
        )
        selected = min(float(e.begin) for e in ditl.plan if int(e.obsid) == FAINT)
        assert selected >= last + WAIT > self.OPENING

    @pytest.mark.parametrize("setting", ["collect_at_opening", "protect_opening"])
    def test_the_lamp_is_not_taken_where_a_timed_request_would_be_late(
        self, setting: str
    ) -> None:
        ditl = self._run(**{setting: True})
        begin, end = _collection(ditl, FAINT)
        if setting == "collect_at_opening":
            assert begin == self.OPENING
        else:
            assert self.OPENING <= begin < self.OPENING + 10 * MIN
        # No part of the lamp from two hours before the opening until the
        # faint request has been observed; the lamp is taken after it.
        stretches = [
            (float(r["begin"]), float(r["end"]))  # type: ignore[arg-type]
            for r in ditl.parallel_activities
        ]
        assert stretches
        assert all(
            stop <= self.OPENING - WAIT or start >= end for start, stop in stretches
        )
        assert sum(stop - start for start, stop in stretches) == 20 * MIN
        events = [
            e
            for e in ditl.log.events
            if f"request {FAINT} waits after it" in e.description
        ]
        assert len(events) == 1


class TestPlanners:
    def test_a_planner_refuses_the_setting(self) -> None:
        config = _config()
        targets = _targets(config, WaitAfter(request=BRIGHT, seconds=WAIT))
        with pytest.raises(ValueError, match="wait_after"):
            PriorityScheduler(config, targets, BEGIN, END)

    def test_rolling_replanning_refuses_the_setting(self) -> None:
        config = _config()
        ditl = RollingHorizonDITL(
            config,
            _targets(config, WaitAfter(request=BRIGHT, seconds=WAIT)),
            begin=BEGIN,
            end=END,
            horizon=timedelta(hours=5),
            replan_interval=timedelta(hours=2),
        )
        ditl.step_size = 60
        with pytest.raises(ValueError, match="wait_after"):
            ditl.calc()
