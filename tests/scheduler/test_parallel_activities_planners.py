"""Every planner kind takes parallel activities, in planned and rolling runs:
the plan carries each stretch on the entry that hosts it, and the run that
flies the plan puts the instrument in the activity's mode, stores the
stretch's data and counts its time once."""

from collections.abc import Callable
from datetime import timedelta
from math import ceil

import pytest

from conops.common import ACSMode
from conops.config import (
    Battery,
    BudgetStep,
    MissionConfig,
    ObservationTiming,
    OnboardRecorder,
    SchedulerKind,
    SchedulerMode,
)
from conops.ditl import DITL, RollingHorizonDITL
from conops.schedulers import PriorityScheduler
from conops.targets import ActivitySlew, Plan, Pointing, ScheduledActivity
from conops.targets.sequence import ObservationSequence, SequenceStep

from .planning_scenario import (
    BEGIN,
    HOUR,
    KIND_PARAMS,
    MIN,
    MODE_PARAMS,
    PATCH,
    T0,
    make_target,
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
from .test_slew_activities import INTO_FAINT, LEAVING_FAINT, _darks
from .test_slew_activities import _config as slew_config
from .test_slew_activities import _targets as slew_targets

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


def planned(ditl: DITL, name: str | None = CALIBRATION) -> list[tuple[float, float]]:
    """The stretches of the activity on the plan's entries; of every
    activity with no name."""
    return sorted(
        (float(s.begin), float(s.end))
        for e in ditl.plan
        for s in e.parallel_activities
        if name is None or s.name == name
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
    inside = [step_at(b) + 60 for b, e in planned(ditl, None) if step_at(b) + 60 < e]
    assert inside
    return inside[-1] - T0


def assert_replanned_inside(ditl: DITL) -> None:
    assert any(b < r.utime < e for r in ditl.replans for b, e in planned(ditl, None))  # type: ignore[attr-defined]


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


DARKS = "Dark frames"
T2_INTO = ActivitySlew(request="T2", side="into")
T2_LEAVING = ActivitySlew(request="T2", side="leaving")
REQUESTS = {int(t.obsid): t.name for t in slew_targets(slew_config())}


def slew_spans(ditl: DITL, activity: ScheduledActivity) -> list[tuple[float, float]]:
    """The stretch of ``activity`` each slew of the run's plan has room for:
    the slews between observations of two requests, into or leaving the
    request or category the activity names."""
    anchor = activity.during_slew
    assert anchor is not None
    categories = ditl.config.observation_categories
    spans = []
    left = None
    entries = [e for e in ditl.plan if e.collection_begin is not None]
    for e in sorted(entries, key=lambda e: float(e.begin)):
        request = REQUESTS[int(e.obsid)]
        into = (int(e.obsid), request, categories.get_category(int(e.obsid)).name)
        side = into if anchor.side == "into" else left
        distinct = left is None or left[0] != into[0]
        left = into
        if side is None or not distinct or not anchor.applies_to(side[1], side[2]):
            continue
        begin = step_at(float(e.begin))
        stopped = float(e.begin) + float(e.slewtime) - e.settle_seconds
        end = min(stopped, begin + activity.duration_seconds)
        if begin < end:
            spans.append((begin, end))
    return spans


def slews(
    kind: SchedulerKind,
    mode: SchedulerMode,
    *activities: ScheduledActivity,
    targets: int = 6,
    sequence: bool = False,
    replan_seconds: float | None = None,
) -> DITL:
    """Half-hour observations with the imager, two of them in the category
    Faint, reached by slews of several minutes."""
    config = slew_config()
    pointings = slew_targets(config)[:targets]
    if sequence:
        pointings[1].sequence = ObservationSequence(
            steps=[
                SequenceStep(name="first", duration_seconds=15 * MIN),
                SequenceStep(
                    name="second", duration_seconds=15 * MIN, roll_offset_deg=20.0
                ),
            ]
        )
    return run(
        kind,
        mode,
        list(activities),
        config=config,
        targets=pointings,
        replan_seconds=replan_seconds,
    )


def assert_slews_taken_once(
    ditl: DITL, plain: DITL, *activities: ScheduledActivity
) -> None:
    assert science(ditl) == science(plain)
    taken = 0.0
    for activity in activities:
        stretches = planned(ditl, activity.name)
        assert stretches == slew_spans(ditl, activity)
        assert blocks(ditl, activity.name) == []
        seconds = sum(end - begin for begin, end in stretches)
        assert flown(ditl, activity.name) == pytest.approx(seconds)
        taken += seconds
    # A planner may put the request first or last, where one of two
    # activities tied to its two sides has no slew, so one is enough.
    assert taken > 0.0
    assert len(lamp_steps(ditl)) == sum(
        len(range(int(b), int(e), 60))
        for a in activities
        for b, e in planned(ditl, a.name)
    )
    assert_lamp_power(ditl, plain)
    assert stored_gb(ditl) == pytest.approx(stored_gb(plain) + 2.0 * taken / 600)


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
class TestDuringSlew:
    @pytest.mark.parametrize(
        "anchor",
        [
            pytest.param(T2_INTO, id="into-request"),
            pytest.param(T2_LEAVING, id="leaving-request"),
            pytest.param(INTO_FAINT, id="into-category"),
            pytest.param(LEAVING_FAINT, id="leaving-category"),
        ],
    )
    def test_taken_in_the_slews_the_final_order_gives(
        self, kind: SchedulerKind, mode: SchedulerMode, anchor: ActivitySlew
    ) -> None:
        """A rolling run replans inside a stretch, whose slew is then
        committed and keeps the activity."""
        activity = _darks(anchor)
        replan = None
        if mode is SchedulerMode.ROLLING:
            replan = replan_inside(slews(kind, mode, activity))
        plain = slews(kind, mode, replan_seconds=replan)
        ditl = slews(kind, mode, activity, replan_seconds=replan)
        assert_slews_taken_once(ditl, plain, activity)
        if mode is SchedulerMode.ROLLING:
            assert_replanned_inside(ditl)

    def test_a_slew_between_the_steps_of_one_visit_is_not_used(
        self, kind: SchedulerKind, mode: SchedulerMode
    ) -> None:
        into, leaving = _darks(T2_INTO, name="Into"), _darks(T2_LEAVING, name="Leaving")
        plain = slews(kind, mode, targets=3, sequence=True)
        ditl = slews(kind, mode, into, leaving, targets=3, sequence=True)
        second = next(e for e in ditl.plan if e.step == "second")
        assert float(second.slewtime) > 0.0
        assert second.parallel_activities == []
        assert_slews_taken_once(ditl, plain, into, leaving)


LEAD_BEGIN = T0 + 30 * MIN


def lead(data_gb: float = 2.0) -> ScheduledActivity:
    """Twenty minutes, due half an hour into the run, that may be taken in
    parallel from twelve minutes before."""
    return _calibration(
        begin=LEAD_BEGIN, parallel_lead_seconds=12 * MIN, data_gb=data_gb
    )


def lead_run(
    kind: SchedulerKind,
    mode: SchedulerMode,
    activity: ScheduledActivity,
    instrument: str = IMAGER,
    config: MissionConfig | None = None,
) -> DITL:
    """A 25-minute observation that has to begin collecting five minutes
    into the run, so that it collects up to the block, and three one-hour
    observations. A rolling run replans 24 minutes into the run."""
    config = config or _config()
    first = make_target(
        config,
        4,
        *PATCH[3],
        merit=90,
        minutes=25,
        earliest_start=T0 + 5 * MIN,
        deadline=T0 + 5 * MIN,
    )
    targets = [first, *_targets(config)]
    for target in targets:
        target.instrument_modes = {instrument: "SCIENCE"}
    return run(
        kind, mode, [activity], config=config, targets=targets, replan_seconds=24 * MIN
    )


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
class TestParallelLead:
    def test_the_block_is_shortened_by_what_is_taken_beside_science(
        self, kind: SchedulerKind, mode: SchedulerMode
    ) -> None:
        """The first observation collects through the twelve minutes before
        the block, so the block holds the other eight. A rolling run replans
        six minutes into the stretch."""
        ditl = lead_run(kind, mode, lead())
        stretches = planned(ditl)
        assert stretches == [(LEAD_BEGIN - 12 * MIN, LEAD_BEGIN)]
        (block,) = [e for e in ditl.plan if e.name == CALIBRATION]
        assert float(block.activity_hold_begin) == LEAD_BEGIN  # type: ignore[arg-type]
        assert float(block.end) - LEAD_BEGIN == 8 * MIN
        assert flown(ditl) == pytest.approx(12 * MIN)
        # Twenty minutes in the activity's mode, and its data stored once.
        assert len(lamp_steps(ditl)) * 60 == 20 * MIN
        beside = sum(s.data_gb for e in ditl.plan for s in e.parallel_activities)
        assert beside == pytest.approx(2.0 * 12 / 20)
        assert block.fixed_data_gb == pytest.approx(2.0 * 8 / 20)
        without = lead_run(kind, mode, lead(data_gb=0.0))
        assert science(without) == science(ditl)
        assert stored_gb(ditl) == pytest.approx(stored_gb(without) + 2.0)
        # The plan is the one built for a block of eight minutes, so the
        # twelve minutes the block no longer holds are planned as any others.
        short = ScheduledActivity(
            name="Short block",
            begin=LEAD_BEGIN,
            duration_seconds=8 * MIN,
            instrument_modes={SPECTROGRAPH: "lamp"},
        )
        assert science(lead_run(kind, mode, short)) == science(ditl)

    def test_a_block_with_no_science_beside_it_keeps_its_length(
        self, kind: SchedulerKind, mode: SchedulerMode
    ) -> None:
        ditl = lead_run(kind, mode, lead(), SPECTROGRAPH)
        assert planned(ditl) == []
        assert sum(blocks(ditl)) == 20 * MIN
        assert len(lamp_steps(ditl)) * 60 == 20 * MIN


LIMIT_GB = 0.8


def small_recorder() -> MissionConfig:
    """A recorder of 1 Gb that plans keep below 0.8 Gb. No ground station
    is configured, so nothing is downlinked."""
    config = _config()
    config.recorder = OnboardRecorder(capacity_gb=1.0, planning_limit=LIMIT_GB)
    return config


def beside_gb(ditl: DITL) -> float:
    """The data of the stretches on the run's plan."""
    return sum(s.data_gb for e in ditl.plan for s in e.parallel_activities)


def assert_within_recorder(ditl: DITL) -> None:
    """The run never entered safe mode, and the recorder stayed below the
    planning limit."""
    assert ACSMode.SAFE not in ditl.mode
    assert max(ditl.recorder_volume_gb) < LIMIT_GB


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
class TestRecorderLimit:
    """The stretches of a plan count against the recorder's planning limit
    at the times they are taken."""

    def test_a_stretch_is_shortened_to_the_steps_the_recorder_has_room_for(
        self, kind: SchedulerKind, mode: SchedulerMode
    ) -> None:
        """The activity generates 0.1 Gb a minute and seventeen minutes of
        it fit before its cutoff, which is 1.7 Gb. A rolling run replans
        inside the stretch."""
        ditl = run(
            kind, mode, [part_fits()], config=small_recorder(), replan_seconds=5 * MIN
        )
        assert_within_recorder(ditl)
        ((begin, end),) = planned(ditl)
        assert begin == step_at(min(b for _, b, _ in science(ditl)))
        # Seven minutes store 0.7 Gb, and an eighth would reach the limit.
        assert end - begin == 7 * MIN
        assert beside_gb(ditl) == pytest.approx(0.7)
        assert flown(ditl) == pytest.approx(7 * MIN)
        assert stored_gb(ditl) < LIMIT_GB
        if mode is SchedulerMode.ROLLING:
            assert any(begin < r.utime < end for r in ditl.replans)

    def test_a_replan_counts_the_stretches_already_committed(
        self, kind: SchedulerKind, mode: SchedulerMode
    ) -> None:
        """Three hours of an activity may be taken beside every observation.
        A rolling run replans while the first observation, which is
        committed with its stretch, has taken part of it: the plan made then
        starts from a recorder that holds the whole stretch, and adds
        nothing beside the later observations."""
        ditl = run(
            kind,
            mode,
            [long_calibration()],
            config=small_recorder(),
            replan_seconds=5 * MIN,
        )
        assert_within_recorder(ditl)
        stretches = planned(ditl)
        begin, end = stretches[0]
        assert end - begin == 7 * MIN
        # Later stretches are the part of a step that ends an observation.
        taken = sum(e - b for b, e in stretches)
        assert taken < 8 * MIN
        assert beside_gb(ditl) == pytest.approx(0.1 * taken / MIN)
        assert flown(ditl) == pytest.approx(taken)
        if mode is SchedulerMode.ROLLING:
            assert any(begin < r.utime < end for r in ditl.replans)

    def test_data_moved_from_a_block_to_a_stretch_is_counted_once(
        self, kind: SchedulerKind, mode: SchedulerMode
    ) -> None:
        """The activity's 0.75 Gb fit the recorder once. Twelve of its
        twenty minutes are taken beside science, as they are with a large
        recorder, and the block stores the rest."""
        ditl = lead_run(kind, mode, lead(data_gb=0.75), config=small_recorder())
        assert_within_recorder(ditl)
        assert planned(ditl) == [(LEAD_BEGIN - 12 * MIN, LEAD_BEGIN)]
        (block,) = [e for e in ditl.plan if e.name == CALIBRATION]
        assert float(block.end) - LEAD_BEGIN == 8 * MIN
        assert beside_gb(ditl) == pytest.approx(0.75 * 12 / 20)
        assert block.fixed_data_gb == pytest.approx(0.75 * 8 / 20)


def long_calibration() -> ScheduledActivity:
    """Three hours that are never a block, at 0.1 Gb a minute, which may
    be taken beside every observation."""
    return _calibration(
        begin=T0,
        duration_seconds=3 * HOUR,
        data_gb=18.0,
        parallel_lead_seconds=1.0,
        parallel_only=True,
    )


def tight_battery() -> MissionConfig:
    """No panel is configured, and the run without an activity draws 830 Wh.
    The plan may draw 834.2 Wh, and a minute with the lamp on draws 0.5 Wh
    more than a minute without."""
    config = _config()
    config.battery = Battery(watthour=10_000.0, planning_level=1 - 0.08342)
    return config


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
class TestBatteryLevel:
    """The stretches of a plan count against the battery's planning level
    over the steps they are taken on."""

    @pytest.mark.parametrize("activity", [part_fits, long_calibration])
    def test_a_stretch_is_shortened_to_the_steps_the_battery_has_charge_for(
        self,
        kind: SchedulerKind,
        mode: SchedulerMode,
        activity: Callable[[], ScheduledActivity],
    ) -> None:
        """Eight minutes of the activity fit. A rolling run replans inside
        the stretch, which is committed with the first observation: the plan
        made then starts from the charge left once the whole stretch is
        flown, and takes nothing beside the later observations."""
        plain = run(kind, mode, [], config=tight_battery(), replan_seconds=5 * MIN)
        ditl = run(
            kind, mode, [activity()], config=tight_battery(), replan_seconds=5 * MIN
        )
        assert science(ditl) == science(plain)
        ((begin, end),) = planned(ditl)
        assert begin == step_at(min(b for _, b, _ in science(ditl)))
        assert end - begin == 8 * MIN
        assert flown(ditl) == pytest.approx(8 * MIN)
        assert min(plain.batterylevel) == pytest.approx(1 - 0.0830)
        assert min(ditl.batterylevel) == pytest.approx(1 - 0.0834)
        assert ACSMode.SAFE not in ditl.mode
        if mode is SchedulerMode.ROLLING:
            assert any(begin < r.utime < end for r in ditl.replans)


def test_no_stretch_that_draws_more_is_taken_without_a_battery_forecast() -> None:
    """The battery forecast is made from the blocks the scheduler wrote its
    plan from. Eight minutes of the activity fit beside those entries. For
    copies of the entries there is no forecast, and no part of the activity,
    which draws more power than the idle instrument, is taken."""
    config = tight_battery()
    scheduler = PriorityScheduler(
        config,
        _targets(config),
        BEGIN,
        BEGIN + timedelta(hours=8),
        activities=[part_fits()],
    )
    plan = scheduler.schedule()
    assert [s.end - s.begin for e in plan for s in e.parallel_activities] == [8 * MIN]
    copies = Plan(
        entries=[e.model_copy(update={"parallel_activities": []}) for e in plan]
    )
    again = scheduler._attach_parallel_activities(copies)
    assert not any(e.parallel_activities for e in again)


def test_a_new_plan_starts_from_what_the_committed_stretches_leave() -> None:
    """Seven minutes of a stretch on a committed observation are still to be
    flown at a replan five minutes into the run: 0.7 Gb, and 3.5 Wh more
    than the observation draws without the lamp. The recorder volume and the
    battery deficit a new plan would start from at the observation's end
    include them."""
    planned_run = run(SchedulerKind.PRIORITY, SchedulerMode.PLANNED, [part_fits()])
    host = next(e for e in planned_run.plan if e.parallel_activities)
    (stretch,) = host.parallel_activities
    assert (stretch.begin, stretch.end) == (T0 + 3 * MIN, T0 + 20 * MIN)
    host.parallel_activities = [
        stretch.model_copy(update={"end": T0 + 12 * MIN, "data_gb": 0.9})
    ]
    bare = host.model_copy(update={"parallel_activities": []})
    rolling = run(SchedulerKind.PRIORITY, SchedulerMode.ROLLING, [part_fits()])
    assert isinstance(rolling, RollingHorizonDITL)
    now, start = T0 + 5 * MIN, float(host.end)
    volume = rolling._recorder_volume_at(now, start, [host])
    assert isinstance(volume, float)
    without = rolling._recorder_volume_at(now, start, [bare])
    assert isinstance(without, float)
    assert volume == pytest.approx(without + 0.7)
    deficit = rolling._battery_start(now, start, [host])[0]
    assert deficit == pytest.approx(rolling._battery_start(now, start, [bare])[0] + 3.5)
