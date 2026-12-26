"""An activity in an instrument's internal mode, such as a calibration behind
a closed shutter, is taken beside another instrument's observation instead of
as a block of its own."""

from datetime import timedelta

import pytest
from pydantic import ValidationError

from conops import QueueDITL, create_ditl
from conops.common import ACSMode
from conops.config import (
    BudgetStep,
    Instrument,
    InstrumentMode,
    MissionConfig,
    ObservationTiming,
    Payload,
)
from conops.targets import Plan, Pointing, ScheduledActivity

from .planning_scenario import BEGIN, HOUR, MIN, PATCH, T0, make_config, make_target

HOURS = 8
END = BEGIN + timedelta(hours=HOURS)
CALIBRATION = "Lamp calibration"
IMAGER, SPECTROGRAPH = "Imager", "Spectrograph"
LAMP_W, IDLE_W = 70.0, 40.0


def _config() -> MissionConfig:
    config = make_config(HOURS, open_sky=True)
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
                    InstrumentMode(name="IDLE", power_w=IDLE_W),
                    InstrumentMode(name="SCIENCE", power_w=50.0),
                    InstrumentMode(name="lamp", power_w=LAMP_W, internal=True),
                    InstrumentMode(name="sky_flat", power_w=LAMP_W),
                ],
            ),
        ]
    )
    return config


def _targets(config: MissionConfig, instrument: str = IMAGER) -> list[Pointing]:
    targets = [
        make_target(config, k, *PATCH[k], merit=m, minutes=60)
        for k, m in zip((1, 2, 3), (60, 50, 40), strict=True)
    ]
    for target in targets:
        target.instrument_modes = {instrument: "SCIENCE"}
    return targets


def _calibration(**changes: object) -> ScheduledActivity:
    """Twenty minutes, due two hours in, taken in parallel from the start."""
    values: dict[str, object] = {
        "name": CALIBRATION,
        "begin": T0 + 2 * HOUR,
        "duration_seconds": 20 * MIN,
        "instrument_modes": {SPECTROGRAPH: "lamp"},
        "data_gb": 2.0,
        "for_instrument": SPECTROGRAPH,
        "parallel_lead_seconds": 2 * HOUR,
    }
    values.update(changes)
    return ScheduledActivity(**values)  # type: ignore[arg-type]


def _dispatch(activity: ScheduledActivity, instrument: str = IMAGER) -> QueueDITL:
    config = _config()
    ditl = create_ditl(
        config, _targets(config, instrument), BEGIN, END, activities=[activity]
    )
    assert isinstance(ditl, QueueDITL)
    ditl.step_size = 60
    assert ditl.calc()
    return ditl


def _blocks(plan: Plan) -> list[float]:
    return [float(e.end) - float(e.begin) for e in plan if e.name == CALIBRATION]


def _taken(ditl: QueueDITL) -> float:
    return sum(
        float(r["end"]) - float(r["begin"])  # type: ignore[arg-type]
        for r in ditl.parallel_activities
    )


class TestTheRule:
    def test_a_parallel_activity_names_its_instrument_and_its_mode(self) -> None:
        with pytest.raises(ValidationError):
            _calibration(for_instrument=None)
        with pytest.raises(ValidationError):
            _calibration(instrument_modes={IMAGER: "SCIENCE"})

    def test_a_dump_or_a_safe_hold_is_not_taken_in_parallel(self) -> None:
        for kind in ("desaturation", "safe_hold"):
            with pytest.raises(ValidationError):
                _calibration(**{kind: True})

    def test_the_settled_condition_belongs_to_a_parallel_activity(self) -> None:
        with pytest.raises(ValidationError):
            ScheduledActivity(
                name="x", begin=T0, duration_seconds=600, settled_seconds=60
            )

    def test_the_mode_must_be_internal(self) -> None:
        with pytest.raises(ValueError, match="internal"):
            _dispatch(_calibration(instrument_modes={SPECTROGRAPH: "sky_flat"}))


class TestDispatch:
    def test_taken_beside_another_instruments_observation(self) -> None:
        ditl = _dispatch(_calibration())
        assert _blocks(ditl.plan) == []
        assert _taken(ditl) == pytest.approx(20 * MIN)
        assert ditl.parallel_activities[-1]["completed"] is True
        hosts = [e for e in ditl.plan if e.parallel_activities]
        assert hosts and all(e.obstype.name == "AT" for e in hosts)
        for host in hosts:
            for stretch in host.parallel_activities:
                assert stretch.instrument_modes == {SPECTROGRAPH: "lamp"}
                assert float(host.collection_begin) <= stretch.begin  # type: ignore[arg-type]
                assert stretch.end <= float(host.collection_end)  # type: ignore[arg-type]
        assert sum(
            s.data_gb for e in hosts for s in e.parallel_activities
        ) == pytest.approx(2.0)

    def test_the_host_keeps_its_science_and_the_mode_is_recorded(self) -> None:
        plain = _dispatch(
            ScheduledActivity(name="none", begin=T0 + 7.9 * HOUR, duration_seconds=60)
        )
        ditl = _dispatch(_calibration())
        science = lambda d: sum(  # noqa: E731
            float(e.end) - float(e.begin) for e in d.plan if e.obstype.name == "AT"
        )
        assert science(ditl) >= science(plain)
        modes = ditl.telemetry.housekeeping.instrument_modes
        lamp = [m for m in modes if m and m.get(SPECTROGRAPH) == "lamp"]
        assert len(lamp) == 20
        assert all(m[IMAGER] == "SCIENCE" for m in lamp)

    def test_not_taken_while_its_own_instrument_observes(self) -> None:
        ditl = _dispatch(_calibration(), instrument=SPECTROGRAPH)
        assert _taken(ditl) == 0.0
        assert _blocks(ditl.plan) == [20 * MIN]

    def test_not_taken_before_its_lead(self) -> None:
        ditl = _dispatch(
            _calibration(parallel_lead_seconds=30 * MIN, slide_seconds=90 * MIN)
        )
        assert ditl.parallel_activities
        assert min(float(r["begin"]) for r in ditl.parallel_activities) >= (  # type: ignore[arg-type]
            T0 + 90 * MIN
        )

    def test_what_is_left_at_its_start_is_held_as_the_block(self) -> None:
        """The observation under way ends before the activity is done; the
        block holds the rest."""
        ditl = _dispatch(
            _calibration(parallel_lead_seconds=10 * MIN, slide_seconds=5 * MIN)
        )
        taken = _taken(ditl)
        assert 0.0 < taken < 20 * MIN
        assert sum(_blocks(ditl.plan)) == pytest.approx(20 * MIN - taken)

    def test_waits_for_the_spacecraft_to_settle(self) -> None:
        settled = _dispatch(_calibration(settled_seconds=30 * MIN))
        assert settled.parallel_activities
        first = settled.parallel_activities[0]
        host = next(e for e in settled.plan if int(e.obsid) == first["host_obsid"])
        stopped = float(host.begin) + float(host.slewtime) - host.settle_seconds
        assert float(first["begin"]) >= stopped + 30 * MIN  # type: ignore[arg-type]


def _rolling(activity: ScheduledActivity, instrument: str = IMAGER):  # type: ignore[no-untyped-def]
    from conops.config import ReplanSettings, SchedulerConfig, SchedulerKind
    from conops.config import SchedulerMode as Mode

    config = _config()
    config.scheduler = SchedulerConfig(
        mode=Mode.ROLLING,
        kind=SchedulerKind.PRIORITY,
        replanning=ReplanSettings(
            horizon_seconds=HOURS * HOUR,
            replan_interval_seconds=HOURS * HOUR,
            commit_lead_time_seconds=10 * MIN,
        ),
    )
    ditl = create_ditl(
        config, _targets(config, instrument), BEGIN, END, activities=[activity]
    )
    ditl.step_size = 60
    assert ditl.calc()
    return ditl


class TestAPlannedRun:
    def test_taken_beside_the_observation_and_its_block_left_out(self) -> None:
        ditl = _rolling(_calibration())
        assert _blocks(ditl.plan) == []
        assert _taken(ditl) == pytest.approx(20 * MIN)
        assert ditl.parallel_activities[-1]["completed"] is True
        hosts = [e for e in ditl.plan if e.parallel_activities]
        assert hosts
        assert sum(
            s.data_gb for e in hosts for s in e.parallel_activities
        ) == pytest.approx(2.0)

    def test_held_as_a_block_while_its_own_instrument_observes(self) -> None:
        ditl = _rolling(_calibration(), instrument=SPECTROGRAPH)
        assert ditl.parallel_activities == []
        # One block: the hold, and the slew to it.
        (block,) = _blocks(ditl.plan)
        assert block >= 20 * MIN

    def test_the_mode_must_be_internal(self) -> None:
        with pytest.raises(ValueError, match="internal"):
            _rolling(_calibration(instrument_modes={SPECTROGRAPH: "sky_flat"}))


def _whole_observation(
    activity: ScheduledActivity, *, hours: int = HOURS
) -> tuple[QueueDITL, list[str]]:
    """A three-hour observation that is taken whole or not at all, ranked
    above a half-hour one, with ``activity``. Returns the run and the names
    of the observations in the order they were made."""
    config = _config()
    long = make_target(config, 1, *PATCH[1], merit=90, minutes=180)
    short = make_target(config, 2, *PATCH[2], merit=40, minutes=30)
    for target in (long, short):
        target.instrument_modes = {IMAGER: "SCIENCE"}
    ditl = create_ditl(
        config,
        [long, short],
        BEGIN,
        BEGIN + timedelta(hours=hours),
        activities=[activity],
    )
    assert isinstance(ditl, QueueDITL)
    ditl.step_size = 60
    assert ditl.calc()
    return ditl, [e.name for e in ditl.plan if e.obstype.name == "AT"]


class TestParallelOnly:
    """An activity that is taken only beside observations holds no block,
    so an observation that cannot be cut is not passed over for it."""

    def test_needs_the_parallel_rule(self) -> None:
        with pytest.raises(ValidationError, match="parallel_only"):
            ScheduledActivity(
                name="x", begin=T0, duration_seconds=600, parallel_only=True
            )

    @pytest.mark.parametrize("block_hours", [2.0, 3.0])
    def test_a_block_time_inside_a_whole_observation_passes_it_over(
        self, block_hours: float
    ) -> None:
        """Without parallel_only the block time still limits what starts
        before it: the observation ranked first is not the first made."""
        _, order = _whole_observation(_calibration(begin=T0 + block_hours * HOUR))
        assert order[0] == "T2"

    @pytest.mark.parametrize("block_hours", [2.0, 3.0])
    def test_parallel_only_does_not_pass_the_observation_over(
        self, block_hours: float
    ) -> None:
        ditl, order = _whole_observation(
            _calibration(begin=T0 + block_hours * HOUR, parallel_only=True)
        )
        assert order == ["T1", "T2"]
        assert _blocks(ditl.plan) == []
        assert _taken(ditl) == pytest.approx(20 * MIN)
        assert ditl.parallel_activities[0]["host_name"] == "T1"
        assert ditl.parallel_activities[-1]["completed"] is True
        assert ditl.untaken_activities == []

    def test_never_held_as_a_block_and_what_is_left_is_recorded(self) -> None:
        """Its own instrument observes throughout, so none of it is taken."""
        ditl = _dispatch(_calibration(parallel_only=True), instrument=SPECTROGRAPH)
        assert _blocks(ditl.plan) == []
        assert _taken(ditl) == 0.0
        (left,) = ditl.untaken_activities
        assert left.duration_seconds == 20 * MIN
        assert not [e for e in ditl.plan if e.obstype.name == "ACTIVITY"]

    def test_not_taken_after_its_block_would_have_ended(self) -> None:
        """Due at the run's start with no lead to speak of: the observation
        is still settling when the twenty minutes begin, and the part not
        taken by their end is left undone."""
        ditl = _dispatch(
            _calibration(
                begin=T0, parallel_lead_seconds=MIN, parallel_only=True, data_gb=2.0
            )
        )
        taken = _taken(ditl)
        assert 0.0 < taken < 20 * MIN
        assert max(float(r["end"]) for r in ditl.parallel_activities) <= (  # type: ignore[arg-type]
            T0 + 20 * MIN
        )
        (left,) = ditl.untaken_activities
        assert left.duration_seconds == pytest.approx(20 * MIN - taken)
        assert left.data_gb == pytest.approx(2.0 * (1 - taken / (20 * MIN)))

    @pytest.mark.parametrize("rolling", [False, True])
    def test_the_last_stretch_ends_when_its_time_ends(self, rolling: bool) -> None:
        """A 90 s activity finds its first observation 60 s after its start
        time: the 30 s that remain are taken, with their share of the data,
        and the other 60 s are left undone."""
        run = _rolling if rolling else _dispatch
        probe = run(_calibration(parallel_only=True))
        first = float(probe.parallel_activities[0]["begin"])
        ditl = run(
            _calibration(
                begin=first - 60.0,
                duration_seconds=90.0,
                parallel_lead_seconds=1.0,
                parallel_only=True,
                data_gb=3.0,
            )
        )
        (record,) = ditl.parallel_activities
        assert (record["begin"], record["end"]) == (first, first + 30.0)
        assert record["completed"] is False
        stretches = [s for e in ditl.plan for s in e.parallel_activities]
        assert sum(s.data_gb for s in stretches) == pytest.approx(1.0)
        if not rolling:
            (left,) = ditl.untaken_activities
            assert left.duration_seconds == pytest.approx(60.0)
            assert left.data_gb == pytest.approx(2.0)

    def test_a_rolling_run_takes_it_and_plans_no_block(self) -> None:
        ditl = _rolling(_calibration(parallel_only=True))
        assert _blocks(ditl.plan) == []
        assert _taken(ditl) == pytest.approx(20 * MIN)
        assert ditl.parallel_activities[-1]["completed"] is True

    def test_a_plan_built_ahead_takes_it_and_plans_no_block(self) -> None:
        from conops.config import SchedulerConfig, SchedulerKind
        from conops.config import SchedulerMode as Mode

        config = _config()
        config.scheduler = SchedulerConfig(
            mode=Mode.PLANNED, kind=SchedulerKind.PRIORITY
        )
        ditl = create_ditl(
            config,
            _targets(config),
            BEGIN,
            END,
            activities=[_calibration(parallel_only=True)],
        )
        assert ditl.calc()
        assert _blocks(ditl.plan) == []
        assert _taken(ditl) == pytest.approx(20 * MIN)  # type: ignore[arg-type]
        assert ditl.parallel_activities[-1]["completed"] is True  # type: ignore[attr-defined]
        assert ditl.validate_plan_matches_execution() == []  # type: ignore[attr-defined]


SETTLE = 5 * MIN


def _during(
    *during: str,
    activities: tuple[ScheduledActivity, ...] = (),
    setup_steps: tuple[BudgetStep, ...] = (),
    **changes: object,
) -> QueueDITL:
    """Three observations with the spectrograph, each reached by a slew that
    ends in a five-minute settling wait, and a calibration of the
    spectrograph that is never held as a block. The calibration cannot be
    taken beside these observations, since its own instrument observes."""
    config = _config()
    config.spacecraft_bus.attitude_control.settle_time = float(SETTLE)
    if setup_steps:
        config.payload.observation_timing = ObservationTiming(
            setup_steps=list(setup_steps)
        )
    calibration = _calibration(
        duration_seconds=3 * HOUR,
        data_gb=3.0,
        parallel_only=True,
        parallel_during=during,
        **changes,
    )
    ditl = create_ditl(
        config,
        _targets(config, SPECTROGRAPH),
        BEGIN,
        END,
        activities=[calibration, *activities],
    )
    assert isinstance(ditl, QueueDITL)
    ditl.step_size = 60
    assert ditl.calc()
    return ditl


def _slews(ditl: QueueDITL) -> list[tuple[float, float, float]]:
    """When each slew into an observation begins, stops moving and ends."""
    return [
        (
            float(e.begin),
            float(e.begin) + float(e.slewtime) - e.settle_seconds,
            float(e.begin) + float(e.slewtime),
        )
        for e in ditl.plan
        if e.obstype.name == "AT" and e.slewtime
    ]


def _stretches(ditl: QueueDITL) -> list[tuple[float, float]]:
    return [(float(r["begin"]), float(r["end"])) for r in ditl.parallel_activities]  # type: ignore[arg-type]


def _lamp_steps(ditl: QueueDITL) -> list[tuple[float, str]]:
    """The time and ACS mode of each step with the spectrograph's lamp on."""
    hk = ditl.telemetry.housekeeping
    return [
        (stamp.timestamp(), ACSMode(int(mode)).name)
        for stamp, mode, modes in zip(
            hk.timestamp, hk.acs_mode, hk.instrument_modes, strict=True
        )
        if modes and modes.get(SPECTROGRAPH) == "lamp"
    ]


class TestDuringSlewsSettlingWaitsAndDumps:
    def test_the_rule(self) -> None:
        with pytest.raises(ValidationError, match="parallel_during"):
            ScheduledActivity(
                name="x", begin=T0, duration_seconds=600, parallel_during=("slew",)
            )
        with pytest.raises(ValidationError):
            _calibration(parallel_during=("cleanup",))
        for during in ("slew", "settle"):
            with pytest.raises(ValidationError, match="settled_seconds"):
                _calibration(parallel_during=(during,), settled_seconds=60)
        _calibration(parallel_during=("dump",), settled_seconds=60)

    def test_not_taken_in_a_slew_unless_it_says_so(self) -> None:
        ditl = _during()
        assert len(_slews(ditl)) >= 2
        assert ditl.parallel_activities == []
        assert _lamp_steps(ditl) == []

    def test_taken_while_the_spacecraft_slews(self) -> None:
        ditl = _during("slew")
        slews, stretches = _slews(ditl), _stretches(ditl)
        assert stretches
        for begin, end in stretches:
            assert any(start <= begin and end <= stopped for start, stopped, _ in slews)
        # The stretch is on the plan entry of the observation slewed to.
        hosts = [e for e in ditl.plan if e.parallel_activities]
        assert hosts and all(e.obstype.name == "AT" for e in hosts)
        for host in hosts:
            for stretch in host.parallel_activities:
                assert stretch.instrument_modes == {SPECTROGRAPH: "lamp"}
                assert stretch.end <= float(host.begin) + float(host.slewtime)
        # The instrument is in the activity's mode over each stretch, and
        # its share of the data is stored.
        lamp = _lamp_steps(ditl)
        assert lamp and {mode for _, mode in lamp} == {"SLEWING"}
        assert [t for t, _ in lamp] == [
            t for begin, end in stretches for t in range(int(begin), int(end), 60)
        ]
        taken = _taken(ditl)
        assert sum(
            s.data_gb for e in hosts for s in e.parallel_activities
        ) == pytest.approx(3.0 * taken / (3 * HOUR))
        assert _blocks(ditl.plan) == []

    def test_taken_from_the_step_a_slew_is_commanded_in(self) -> None:
        """Each slew hosts a stretch from its own start to when it stops
        moving, including the slews that are shorter than a step."""
        ditl = _during("slew")
        slews, stretches = _slews(ditl), _stretches(ditl)
        assert min(stopped - begin for begin, stopped, _ in slews) < ditl.step_size
        assert stretches[0][0] == slews[0][0]
        assert stretches == [(begin, stopped) for begin, stopped, _ in slews]
        assert _taken(ditl) == pytest.approx(
            sum(stopped - begin for begin, stopped, _ in slews)
        )

    def test_the_payload_draws_the_activitys_power_in_the_slew(self) -> None:
        plain, ditl = _during(), _during("slew")
        lamp = {t for t, _ in _lamp_steps(ditl)}
        assert lamp
        power = lambda d: dict(  # noqa: E731
            zip(
                (s.timestamp() for s in d.telemetry.housekeeping.timestamp),
                d.telemetry.housekeeping.power_payload,
                strict=True,
            )
        )
        with_lamp, without = power(ditl), power(plain)
        for t in with_lamp:
            extra = LAMP_W - IDLE_W if t in lamp else 0.0
            assert with_lamp[t] == pytest.approx(without[t] + extra)

    def test_taken_in_the_settling_wait(self) -> None:
        ditl = _during("settle")
        slews, stretches = _slews(ditl), _stretches(ditl)
        assert stretches
        for begin, end in stretches:
            assert any(stopped <= begin and end <= done for _, stopped, done in slews)
        assert {mode for _, mode in _lamp_steps(ditl)} == {"SLEWING"}

    def test_a_stretch_runs_from_the_slew_through_the_settling_wait(self) -> None:
        ditl = _during("slew", "settle")
        slews = _slews(ditl)
        assert any(
            begin < stopped < end
            for begin, end in _stretches(ditl)
            for _, stopped, _ in slews
        )
        for begin, end in _stretches(ditl):
            assert any(start <= begin and end <= done for start, _, done in slews)

    def test_a_dump_step_of_a_sequence_hosts_a_parallel_activity_already(
        self,
    ) -> None:
        """A thruster dump that is a step of a sequence is a step of the
        observation, and a parallel activity is taken beside it with no
        ``parallel_during``."""
        from conops.targets.sequence import ObservationSequence, SequenceStep

        config = _config()
        target = make_target(config, 1, *PATCH[1], merit=90, minutes=30)
        target.sequence = ObservationSequence(
            steps=[
                SequenceStep(
                    name="before",
                    duration_seconds=10 * MIN,
                    instrument_modes={SPECTROGRAPH: "SCIENCE"},
                ),
                SequenceStep(
                    name="dump",
                    duration_seconds=20 * MIN,
                    science=False,
                    momentum_dump=True,
                    instrument_modes={IMAGER: "IDLE"},
                ),
                SequenceStep(
                    name="after",
                    duration_seconds=10 * MIN,
                    instrument_modes={SPECTROGRAPH: "SCIENCE"},
                ),
            ]
        )
        ditl = create_ditl(
            config,
            [target],
            BEGIN,
            BEGIN + timedelta(hours=2),
            activities=[_calibration(begin=T0 + HOUR, parallel_only=True)],
        )
        ditl.step_size = 60
        assert ditl.calc()
        dump = next(e for e in ditl.plan if e.step == "dump")
        assert dump.desaturation
        assert ditl.parallel_activities
        for begin, end in _stretches(ditl):
            assert float(dump.begin) <= begin and end <= float(dump.end)
        assert [e for e in ditl.plan if e.parallel_activities] == [dump]

    def test_taken_while_a_thruster_dump_activity_fires(self) -> None:
        dump = ScheduledActivity(
            name="Dump",
            begin=T0 + 3 * HOUR,
            duration_seconds=10 * MIN,
            desaturation=True,
        )
        assert _during(activities=(dump,)).parallel_activities == []
        ditl = _during("dump", activities=(dump,))
        (entry,) = [e for e in ditl.plan if e.name == "Dump"]
        (stretch,) = entry.parallel_activities
        assert float(entry.activity_hold_begin) <= stretch.begin  # type: ignore[arg-type]
        assert stretch.end <= float(entry.end)
        assert stretch.end - stretch.begin >= 8 * MIN
        assert stretch.instrument_modes == {SPECTROGRAPH: "lamp"}
        assert [
            (r["host_name"], r["begin"], r["end"]) for r in ditl.parallel_activities
        ] == [("Dump", stretch.begin, stretch.end)]
        lamp = _lamp_steps(ditl)
        assert {mode for _, mode in lamp} == {"DESAT"}
        assert len(lamp) * 60 == stretch.end - stretch.begin


ACQUIRE = BudgetStep(
    name="acquire", duration_seconds=6 * MIN, instrument_modes={IMAGER: "SCIENCE"}
)
"""A setup step that uses the imager and leaves the spectrograph idle."""
FOCUS = BudgetStep(
    name="focus", duration_seconds=4 * MIN, instrument_modes={SPECTROGRAPH: "SCIENCE"}
)
"""A setup step that observes with the calibration's own instrument."""


def _setups(ditl: QueueDITL) -> list[tuple[float, float]]:
    """When the setup of each observation begins and when it collects."""
    return [
        (float(e.begin) + float(e.slewtime), float(e.collection_begin))  # type: ignore[arg-type]
        for e in ditl.plan
        if e.obstype.name == "AT"
    ]


def _step(time: float) -> float:
    """The first simulation step at or after ``time``."""
    return T0 + 60 * -((T0 - time) // 60)


class TestDuringSetup:
    def test_not_taken_in_a_setup_step_unless_it_says_so(self) -> None:
        ditl = _during("slew", "settle", setup_steps=(ACQUIRE,))
        setups = _setups(ditl)
        assert all(collects - begin == 6 * MIN for begin, collects in setups)
        for begin, end in _stretches(ditl):
            assert not any(b < end and begin < c for b, c in setups)

    def test_taken_in_a_setup_step_that_leaves_its_instrument_idle(self) -> None:
        ditl = _during("setup", setup_steps=(ACQUIRE,))
        setups, stretches = _setups(ditl), _stretches(ditl)
        assert len(stretches) == len(setups) >= 2
        assert sorted(stretches) == sorted((_step(b), c) for b, c in setups)
        hosts = [e for e in ditl.plan if e.parallel_activities]
        for host in hosts:
            (stretch,) = host.parallel_activities
            assert stretch.instrument_modes == {SPECTROGRAPH: "lamp"}
            assert stretch.end == float(host.collection_begin)  # type: ignore[arg-type]
        # The spectrograph's lamp is on beside the step's own mode, and the
        # activity's share of its data is stored.
        hk = ditl.telemetry.housekeeping
        lamp = [m for m in hk.instrument_modes if m and m[SPECTROGRAPH] == "lamp"]
        assert len(lamp) == sum(-((b - e) // 60) for b, e in stretches)
        assert all(m[IMAGER] == "SCIENCE" for m in lamp)
        assert {mode for _, mode in _lamp_steps(ditl)} == {"SCIENCE"}
        assert sum(
            s.data_gb for e in hosts for s in e.parallel_activities
        ) == pytest.approx(3.0 * _taken(ditl) / (3 * HOUR))
        (left,) = ditl.untaken_activities
        assert left.duration_seconds == pytest.approx(3 * HOUR - _taken(ditl))

    def test_the_payload_draws_the_activitys_power_in_the_setup(self) -> None:
        plain = _during(setup_steps=(ACQUIRE,))
        ditl = _during("setup", setup_steps=(ACQUIRE,))
        lamp = {t for t, _ in _lamp_steps(ditl)}
        assert lamp
        power = lambda d: dict(  # noqa: E731
            zip(
                (s.timestamp() for s in d.telemetry.housekeeping.timestamp),
                d.telemetry.housekeeping.power_payload,
                strict=True,
            )
        )
        with_lamp, without = power(ditl), power(plain)
        for t in with_lamp:
            extra = LAMP_W - IDLE_W if t in lamp else 0.0
            assert with_lamp[t] == pytest.approx(without[t] + extra)

    def test_not_taken_in_a_setup_step_that_observes_with_its_instrument(
        self,
    ) -> None:
        assert _during("setup", setup_steps=(FOCUS,)).parallel_activities == []
        # Of two steps, only the one that leaves the instrument idle is used.
        ditl = _during("setup", setup_steps=(FOCUS, ACQUIRE))
        setups = _setups(ditl)
        assert sorted(_stretches(ditl)) == sorted(
            (_step(c - 6 * MIN), c) for _, c in setups
        )
        # A stretch ends where a step that observes with it begins.
        ditl = _during("setup", setup_steps=(ACQUIRE, FOCUS))
        assert sorted(_stretches(ditl)) == sorted(
            (_step(b), b + 6 * MIN) for b, _ in _setups(ditl)
        )

    def test_a_setup_without_modes_has_the_observations_own(self) -> None:
        """A setup step that names no modes keeps the observation's, in
        which the spectrograph observes."""
        step = BudgetStep(name="wait", duration_seconds=6 * MIN)
        assert _during("setup", setup_steps=(step,)).parallel_activities == []

    def test_taken_in_the_settling_wait_and_then_in_the_setup(self) -> None:
        """A step of the run that is under way when the settling wait ends
        is cut there, and the activity goes on at the next step."""
        ditl = _during("settle", "setup", setup_steps=(ACQUIRE,))
        expected = []
        for _, stopped, done in _slews(ditl):
            expected += [(_step(stopped), done), (_step(done), done + 6 * MIN)]
        assert sorted(_stretches(ditl)) == sorted(expected)

    def test_the_settled_condition_applies_in_a_setup(self) -> None:
        ditl = _during(
            "setup", setup_steps=(ACQUIRE,), settled_seconds=SETTLE + 2 * MIN
        )
        assert sorted(_stretches(ditl)) == sorted(
            (_step(done + 2 * MIN), done + 6 * MIN) for _, _, done in _slews(ditl)
        )
