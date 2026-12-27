"""An activity tied to slews: taken in each slew into an observation of a
named request or of a category, or in each slew that leaves one."""

from datetime import timedelta

import numpy as np
import pytest
from pydantic import ValidationError

from conops import QueueDITL, create_ditl
from conops.common import ACSMode
from conops.common.enums import SlewAlgorithm
from conops.config import (
    MissionConfig,
    SchedulerConfig,
    SchedulerKind,
    SchedulerMode,
    StoredMomentumConfig,
    ThrusterDumpConfig,
)
from conops.config.observation_categories import (
    ObservationCategories,
    ObservationCategory,
)
from conops.targets import ActivitySlew, Pointing, ScheduledActivity
from conops.targets.sequence import ObservationSequence, SequenceStep

from .planning_scenario import BEGIN, HOUR, MIN, PATCH, T0, make_target
from .test_parallel_activities import IMAGER, SPECTROGRAPH
from .test_parallel_activities import _config as _two_instruments

NAME = "Dark frames"
SETTLE = 2 * MIN
INTO_FAINT = ActivitySlew(category="Faint", side="into")
LEAVING_FAINT = ActivitySlew(category="Faint", side="leaving")


def _config(**faint: object) -> MissionConfig:
    """Open sky, an imager and a spectrograph, slews of several minutes
    that each end in a two-minute settling wait, and a category Faint."""
    config = _two_instruments()
    control = config.spacecraft_bus.attitude_control
    control.max_slew_rate = 0.05
    control.settle_time = float(SETTLE)
    config.observation_categories = ObservationCategories(
        categories=[
            ObservationCategory(name="Faint", obsid_min=500, obsid_max=600, **faint)  # type: ignore[arg-type]
        ]
    )
    return config


def _darks(
    during_slew: ActivitySlew | None = INTO_FAINT, **changes: object
) -> ScheduledActivity:
    """Dark frames of the spectrograph, ten minutes long, tied to a slew."""
    values: dict[str, object] = {
        "name": NAME,
        "duration_seconds": 10 * MIN,
        "instrument_modes": {SPECTROGRAPH: "lamp"},
        "data_gb": 2.0,
        "for_instrument": SPECTROGRAPH,
        "during_slew": during_slew,
    }
    values.update(changes)
    return ScheduledActivity(**values)  # type: ignore[arg-type]


def _targets(config: MissionConfig) -> list[Pointing]:
    """Half-hour observations with the imager, observed in the order T1,
    T2, Deep field, T3, Faint two, T4. Deep field and Faint two are in the
    category Faint."""
    merits = {1: 90, 2: 80, 500: 75, 3: 70, 501: 65, 4: 60}
    places = [PATCH[0], PATCH[1], PATCH[4], PATCH[2], PATCH[0], PATCH[3]]
    targets = [
        make_target(config, obsid, *place, merit=merit, minutes=30)
        for (obsid, merit), place in zip(merits.items(), places, strict=True)
    ]
    for target in targets:
        target.instrument_modes = {IMAGER: "SCIENCE"}
    targets[2].name, targets[4].name = "Deep field", "Faint two"
    return targets


def _run(
    *activities: ScheduledActivity,
    config: MissionConfig | None = None,
    targets: list[Pointing] | None = None,
) -> QueueDITL:
    config = config or _config()
    ditl = create_ditl(
        config,
        targets or _targets(config),
        BEGIN,
        BEGIN + timedelta(hours=5),
        activities=list(activities),
    )
    assert isinstance(ditl, QueueDITL)
    ditl.step_size = 60
    assert ditl.calc()
    if targets is None:
        made = [e.name for e in ditl.plan if e.obstype.name == "AT"]
        assert made[:6] == ["T1", "T2", "Deep field", "T3", "Faint two", "T4"]
    return ditl


def _slew(ditl: QueueDITL, name: str) -> tuple[float, float, float]:
    """When the slew into the observation ``name`` begins, stops moving and
    ends."""
    entry = next(e for e in ditl.plan if e.name == name)
    end = float(entry.begin) + float(entry.slewtime)
    return float(entry.begin), end - entry.settle_seconds, end


def _stretches(ditl: QueueDITL) -> list[tuple[str, float, float, bool]]:
    return [
        (str(r["host_name"]), float(r["begin"]), float(r["end"]), bool(r["completed"]))  # type: ignore[arg-type]
        for r in ditl.parallel_activities
    ]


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


class TestTheRules:
    def test_a_slew_names_one_owner_and_a_side(self) -> None:
        with pytest.raises(ValidationError):
            ActivitySlew(side="into")
        with pytest.raises(ValidationError):
            ActivitySlew(request="Deep field", category="Faint", side="into")
        with pytest.raises(ValidationError):
            ActivitySlew(request="Deep field")  # type: ignore[call-arg]
        with pytest.raises(ValidationError):
            ActivitySlew(request="Deep field", side="beside")  # type: ignore[arg-type]
        by_name = ActivitySlew(request="Deep field", side="leaving")
        assert by_name.applies_to("Deep field", "Faint")
        assert not by_name.applies_to("Other", "Faint")
        assert INTO_FAINT.applies_to("Other", "Faint")
        assert not INTO_FAINT.applies_to("Faint", "Other")

    def test_an_activity_has_a_start_or_a_slew(self) -> None:
        with pytest.raises(ValidationError, match="begin"):
            ScheduledActivity(name="x", duration_seconds=600)  # type: ignore[call-arg]
        with pytest.raises(ValidationError, match="begin"):
            _darks(during_slew=None)
        assert _darks().begin == 0.0
        assert _darks(begin=T0 + HOUR).begin == T0 + HOUR

    def test_it_names_its_instrument_and_an_internal_mode(self) -> None:
        with pytest.raises(ValidationError, match="for_instrument"):
            _darks(for_instrument=None)
        with pytest.raises(ValueError, match="internal"):
            _run(_darks(instrument_modes={SPECTROGRAPH: "sky_flat"}))

    @pytest.mark.parametrize(
        "setting",
        [
            {"parallel_lead_seconds": HOUR},
            {"fixed": True},
            {"slide_seconds": HOUR},
            {"repeat_interval_seconds": (HOUR, 2 * HOUR)},
            {"skip_if_unused_seconds": HOUR},
            {"settled_seconds": MIN},
        ],
        ids=lambda setting: next(iter(setting)),
    )
    def test_it_takes_no_setting_of_a_timed_activity(
        self, setting: dict[str, object]
    ) -> None:
        (name,) = setting
        with pytest.raises(ValidationError, match=name):
            _darks(**setting)

    def test_it_is_taken_in_the_slew_and_its_settling_wait_only(self) -> None:
        with pytest.raises(ValidationError, match="settling wait"):
            _darks(parallel_during=("dump",))
        _darks(parallel_during=("settle",))
        _darks(parallel_during=("slew", "settle"))

    def test_it_is_written_and_read_back(self) -> None:
        for activity in (_darks(), _darks(LEAVING_FAINT, begin=T0 + HOUR)):
            assert ScheduledActivity.model_validate_json(
                activity.model_dump_json()
            ) == (activity)


class TestDispatch:
    def test_taken_in_each_slew_into_an_observation_of_the_category(self) -> None:
        """Each slew is shorter than the ten minutes, so each is used from
        its start until the spacecraft stops moving, and the rest of each
        instance is left undone."""
        ditl = _run(_darks())
        spans = {name: _slew(ditl, name) for name in ("Deep field", "Faint two")}
        assert all(stopped - begin < 10 * MIN for begin, stopped, _ in spans.values())
        assert _stretches(ditl) == [
            (name, begin, stopped, False) for name, (begin, stopped, _) in spans.items()
        ]
        # Each stretch is on the plan entry of the observation slewed to.
        hosts = [e for e in ditl.plan if e.parallel_activities]
        assert [e.name for e in hosts] == list(spans)
        for host in hosts:
            (stretch,) = host.parallel_activities
            assert stretch.name == NAME
            assert stretch.instrument_modes == {SPECTROGRAPH: "lamp"}
            assert stretch.data_gb == pytest.approx(
                2.0 * (stretch.end - stretch.begin) / (10 * MIN)
            )
        # The instrument is in the activity's mode from the first step of
        # each slew, and in no step outside the stretches.
        lamp = _lamp_steps(ditl)
        assert {mode for _, mode in lamp} == {"SLEWING"}
        assert [t for t, _ in lamp] == [
            t
            for begin, stopped, _ in spans.values()
            for t in range(int(begin), int(stopped), 60)
        ]
        # What was left of each instance is recorded, and no block is held.
        assert [a.duration_seconds for a in ditl.untaken_activities] == [
            pytest.approx(10 * MIN - (stopped - begin))
            for begin, stopped, _ in spans.values()
        ]
        assert sum(a.data_gb for a in ditl.untaken_activities) + sum(
            s.data_gb for e in hosts for s in e.parallel_activities
        ) == pytest.approx(2 * 2.0)
        assert not [e for e in ditl.plan if e.obstype.name == "ACTIVITY"]
        undone = [
            e.description for e in ditl.log.events if "left undone" in e.description
        ]
        assert len(undone) == 2 and all(NAME in text for text in undone)

    def test_taken_in_the_slew_into_a_named_request(self) -> None:
        ditl = _run(_darks(ActivitySlew(request="Faint two", side="into")))
        assert [host for host, *_ in _stretches(ditl)] == ["Faint two"]

    def test_taken_in_each_slew_that_leaves_an_observation_of_the_category(
        self,
    ) -> None:
        """The slew that leaves an observation is the slew into the next
        one. Two minutes fit in each, and each instance is completed."""
        ditl = _run(_darks(LEAVING_FAINT, duration_seconds=2 * MIN))
        assert _stretches(ditl) == [
            (name, _slew(ditl, name)[0], _slew(ditl, name)[0] + 2 * MIN, True)
            for name in ("T3", "T4")
        ]
        assert ditl.untaken_activities == []
        assert sum(
            s.data_gb for e in ditl.plan for s in e.parallel_activities
        ) == pytest.approx(2 * 2.0)

    def test_runs_on_through_the_settling_wait_where_it_says_so(self) -> None:
        ditl = _run(_darks(parallel_during=("settle",)))
        assert _stretches(ditl) == [
            (name, _slew(ditl, name)[0], _slew(ditl, name)[2], False)
            for name in ("Deep field", "Faint two")
        ]
        assert [a.duration_seconds for a in ditl.untaken_activities] == [
            pytest.approx(10 * MIN - (end - begin))
            for begin, _, end in (_slew(ditl, n) for n in ("Deep field", "Faint two"))
        ]

    def test_not_taken_in_a_slew_that_observes_with_its_instrument(self) -> None:
        """The category puts the spectrograph in an observing mode for the
        slews into its observations."""
        config = _config(slew_instrument_modes={SPECTROGRAPH: "SCIENCE"})
        ditl = _run(_darks(), config=config)
        assert ditl.parallel_activities == []
        assert [a.duration_seconds for a in ditl.untaken_activities] == [10 * MIN] * 2

    def test_slews_before_its_start_are_not_used(self) -> None:
        plain = _run(_darks())
        between = (_slew(plain, "Deep field")[2] + _slew(plain, "Faint two")[0]) / 2
        ditl = _run(_darks(begin=between))
        assert [host for host, *_ in _stretches(ditl)] == ["Faint two"]
        assert len(ditl.untaken_activities) == 1

    def test_two_activities_share_a_slew_one_after_the_other(self) -> None:
        ditl = _run(
            _darks(LEAVING_FAINT, name="First", duration_seconds=2 * MIN),
            _darks(ActivitySlew(request="T3", side="into"), name="Second"),
        )
        begin, stopped, _ = _slew(ditl, "T3")
        (host,) = [e for e in ditl.plan if e.name == "T3"]
        assert [(s.name, s.begin, s.end) for s in host.parallel_activities] == [
            ("First", begin, begin + 2 * MIN),
            ("Second", begin + 2 * MIN, stopped),
        ]

    def test_a_slew_between_the_steps_of_one_visit_is_not_used(self) -> None:
        """The second step is at another roll, so a slew separates the two
        steps; the activity is tied to the slew into the request and to the
        slew that leaves it, and neither is the slew between its steps."""
        config = _config()
        targets = _targets(config)[:3]
        targets[1].sequence = ObservationSequence(
            steps=[
                SequenceStep(name="first", duration_seconds=15 * MIN),
                SequenceStep(
                    name="second", duration_seconds=15 * MIN, roll_offset_deg=20.0
                ),
            ]
        )
        ditl = _run(
            _darks(ActivitySlew(request="T2", side="into"), name="Into"),
            _darks(ActivitySlew(request="T2", side="leaving"), name="Leaving"),
            config=config,
            targets=targets,
        )
        second = next(e for e in ditl.plan if e.step == "second")
        assert float(second.slewtime) > 0.0
        taken = [
            (s.name, e.step or e.name) for e in ditl.plan for s in e.parallel_activities
        ]
        assert taken == [("Into", "first"), ("Leaving", "Deep field")]


class TestThePlanners:
    @pytest.mark.parametrize("mode", [SchedulerMode.PLANNED, SchedulerMode.ROLLING])
    def test_a_planned_run_takes_it_in_the_slews_of_its_plan(
        self, mode: SchedulerMode
    ) -> None:
        config = _config()
        config.scheduler = SchedulerConfig(mode=mode, kind=SchedulerKind.PRIORITY)
        ditl = create_ditl(
            config,
            _targets(config),
            BEGIN,
            BEGIN + timedelta(hours=4),
            activities=[_darks()],
        )
        assert ditl.calc()
        hosts = [e.name for e in ditl.plan if e.parallel_activities]
        assert hosts and set(hosts) <= {"Deep field", "Faint two"}
        assert [r["host_name"] for r in ditl.parallel_activities] == hosts  # type: ignore[attr-defined]
        assert ditl.validate_plan_matches_execution() == []  # type: ignore[attr-defined]


def test_an_activity_leaving_a_pointing_is_taken_in_the_dump_that_flies_the_slew() -> (
    None
):
    """The category takes no thruster dump at its pointing, and the next
    observation needs one first. The dump slews to the next observation's
    attitude and fires there, so nothing but the settling wait is left of the
    slew into that observation, and the activity tied to the slew leaving the
    category is taken while the dump fires."""
    config = _config(thruster_dumps_at_pointing=False)
    config.spacecraft_bus.inertia_tensor_body_kg_m2 = np.diag([1000.0, 1200.0, 800.0])
    config.spacecraft_bus.attitude_control.stored_momentum = StoredMomentumConfig(
        linear_buildup_rate_n_m=100.0 / (80 * MIN),
        capacity_n_m_s=100.0,
        planning_level=0.9,
        thruster_dump=ThrusterDumpConfig(duration_seconds=5 * MIN),
    )
    targets = [t for t in _targets(config) if t.name in ("Deep field", "T3")]
    ditl = _run(
        _darks(LEAVING_FAINT, duration_seconds=2 * MIN), config=config, targets=targets
    )
    dump = next(e for e in ditl.plan if e.desaturation)
    deep = next(e for e in ditl.plan if e.name == "Deep field")
    after = next(e for e in ditl.plan if e.name == "T3")
    assert float(deep.end) <= float(dump.begin) < float(dump.end) <= float(after.begin)
    # Only the settling wait is left of the slew into the next observation.
    assert float(after.slewtime) <= SETTLE + 60
    stretches = _stretches(ditl)
    assert [(host, done) for host, _, _, done in stretches] == [("Desaturation", True)]
    _, begin, end, _ = stretches[0]
    assert float(dump.begin) <= begin and end <= float(dump.end)
    assert end - begin == 2 * MIN
    assert [mode for _, mode in _lamp_steps(ditl)] == ["DESAT", "DESAT"]
    assert ditl.untaken_activities == []


def test_an_activity_longer_than_the_dump_that_flies_its_slew_ends_with_the_dump() -> (
    None
):
    """The activity is longer than the firing, and the run is too short for
    the next observation to begin after the dump. What the dump leaves of the
    activity is recorded as not taken when the dump ends, and is no longer
    offered."""
    config = _config(thruster_dumps_at_pointing=False)
    config.spacecraft_bus.inertia_tensor_body_kg_m2 = np.diag([1000.0, 1200.0, 800.0])
    config.spacecraft_bus.attitude_control.stored_momentum = StoredMomentumConfig(
        linear_buildup_rate_n_m=100.0 / (80 * MIN),
        capacity_n_m_s=100.0,
        planning_level=0.9,
        thruster_dump=ThrusterDumpConfig(duration_seconds=5 * MIN),
    )
    targets = [t for t in _targets(config) if t.name in ("Deep field", "T3")]
    ditl = create_ditl(
        config,
        targets,
        BEGIN,
        BEGIN + timedelta(minutes=105),
        activities=[_darks(LEAVING_FAINT)],
    )
    assert isinstance(ditl, QueueDITL)
    ditl.step_size = 60
    assert ditl.calc()

    # The dump is the last thing the run does.
    assert [e.name for e in ditl.plan] == ["Deep field", "Desaturation"]
    dump = ditl.plan[-1]
    assert float(dump.end) < ditl.uend
    stretches = _stretches(ditl)
    assert [(host, done) for host, _, _, done in stretches] == [("Desaturation", False)]
    _, begin, end, _ = stretches[0]
    assert float(dump.begin) <= begin and end <= float(dump.end)
    taken = end - begin
    assert 0 < taken < 10 * MIN
    assert [(a.name, a.duration_seconds) for a in ditl.untaken_activities] == [
        (NAME, 10 * MIN - taken)
    ]
    assert ditl._slew_activities_left == []
    undone = [
        event
        for event in ditl.log.events
        if event.description.startswith(f"Scheduled activity {NAME} not completed")
    ]
    assert len(undone) == 1


def test_a_slew_that_passes_its_waypoint_hosts_the_activity() -> None:
    """A two-leg slew flown without a stop at its waypoint
    (``stop_at_slew_waypoint``) is one slew: an activity tied to it is taken
    from its first step, and the run's plan matches what was executed."""
    config = _config()
    control = config.spacecraft_bus.attitude_control
    control.slew_algorithm = SlewAlgorithm.SUN_LINE_TWO_LEG
    control.stop_at_slew_waypoint = False
    ditl = _run(_darks(duration_seconds=2 * MIN), config=config)
    stretches = _stretches(ditl)
    assert [host for host, _, _, _ in stretches] == ["Deep field", "Faint two"]
    for host, begin, end, done in stretches:
        slew_begin, stopped, _ = _slew(ditl, host)
        assert done and begin == slew_begin and end == begin + 2 * MIN <= stopped
    assert ditl.validate_plan_matches_execution() == []
