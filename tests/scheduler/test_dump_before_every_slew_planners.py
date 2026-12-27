"""A thruster dump before each slew to another request
(``thruster_dump.before_every_slew``), in every planner kind, planned and
rolling."""

import numpy as np
import pytest

from conops import DITL, QueueDITL, RollingHorizonDITL, create_ditl
from conops.common import ACSMode, ObsType
from conops.common.vector import angular_separation
from conops.config import (
    ActivityAttitude,
    Battery,
    MissionConfig,
    ObservationGroup,
    ObservationGroups,
    SchedulerKind,
    SchedulerMode,
)
from conops.config.observation_categories import ObservationCategory
from conops.ditl.plan_validator import entry_obstype
from conops.targets import (
    ObservationSequence,
    Pointing,
    ScheduledActivity,
    SequenceStep,
)

from .planning_scenario import (
    BEGIN,
    KIND_PARAMS,
    MIN,
    MODE_PARAMS,
    PATCH,
    T0,
    collection_spans,
    make_target,
    run_kind,
)
from .test_dump_placement_planners import CAPACITY, LEVEL, STEP, dump_config, stored
from .test_parallel_activities import IMAGER
from .test_parallel_activities import _config as two_instruments
from .test_parallel_activities_planners import flown, part_fits, planned

FIRING = 120.0
FIRST, SECOND, THIRD, FOURTH, AWAY = PATCH
QUIET = 50
"""The first obsid of the category that takes no dump at its pointing."""


def _config(
    hours: int = 4, *, fills_in_hours: float = 8.0, **dump: object
) -> MissionConfig:
    """An open sky, a dump before every slew to another request, and wheels
    that reach the planning level ``fills_in_hours`` after a dump: with the
    default, never in these runs. Obsids from ``QUIET`` up are of a category
    that takes no dump at its pointing where ``quiet`` is given."""
    quiet = bool(dump.pop("quiet", False))
    config = dump_config(
        hours,
        categories=[
            ObservationCategory(name="Other", obsid_min=1, obsid_max=QUIET),
            ObservationCategory(
                name="Quiet",
                obsid_min=QUIET,
                obsid_max=100,
                thruster_dumps_at_pointing=not quiet,
            ),
        ],
        before_every_slew=True,
        **dump,  # type: ignore[arg-type]
    )
    momentum = config.spacecraft_bus.attitude_control.stored_momentum
    momentum.linear_buildup_rate_n_m = LEVEL * CAPACITY / (fills_in_hours * 3600.0)
    return config


def _target(
    config: MissionConfig,
    obsid: int,
    sky: tuple[float, float],
    minutes: float,
    opens: float | None = None,
    **options: float,
) -> Pointing:
    """An observation not begun before ``opens`` minutes into the run. Each
    test lists its targets in the order they are observed, and
    :func:`_ranked` gives them merits that fall in that order."""
    return make_target(
        config,
        obsid,
        *sky,
        minutes=minutes,
        earliest_start=None if opens is None else T0 + opens * MIN,
        **options,
    )


def _visit(
    config: MissionConfig, obsid: int, sky: tuple[float, float], *, dump: bool
) -> Pointing:
    """A visit of two steps of 10 minutes at pointings 3 degrees apart, with
    a slew between them, and with ``dump`` a closing momentum dump step."""
    steps = [
        SequenceStep(name="near", duration_seconds=600),
        SequenceStep(name="far", duration_seconds=600, ra=sky[0] + 3.0, dec=sky[1]),
    ]
    if dump:
        steps.append(
            SequenceStep(
                name="unload",
                duration_seconds=FIRING,
                science=False,
                momentum_dump=True,
            )
        )
    return Pointing(
        config=config,
        obsid=obsid,
        name=f"V{obsid}",
        ra=sky[0],
        dec=sky[1],
        merit=50.0,
        sequence=ObservationSequence(steps=steps),
        visits=1,
    )


def _ranked(targets: list[Pointing]) -> list[Pointing]:
    for rank, target in enumerate(targets):
        target.merit = target.fom = 95.0 - rank
    return targets


def _run(
    config: MissionConfig,
    kind: SchedulerKind,
    mode: SchedulerMode,
    targets: list[Pointing],
    replan: float,
    activities: list[ScheduledActivity] | tuple[()] = (),
) -> DITL:
    rolling = mode is SchedulerMode.ROLLING
    return run_kind(
        config,
        kind,
        mode,
        _ranked(targets),
        activities,
        replan_seconds=replan if rolling else None,
    )


def _flown(run: DITL) -> list[str]:
    """The run's entries in time order: ``dump`` for a thruster dump the
    planner took, the name of any other activity, and for an observation
    its obsid, with the step's name for a step of a visit."""
    labels = []
    for entry in sorted(run.plan, key=lambda e: float(e.begin)):
        if entry_obstype(entry) == ObsType.ACTIVITY:
            dump = entry.desaturation and entry.name == "Desaturation"
            labels.append("dump" if dump else str(entry.name))
        elif entry.step is not None:
            labels.append(f"{entry.obsid}:{entry.step}")
        else:
            labels.append(str(entry.obsid))
    return labels


def _dumps(run: DITL) -> list[tuple[float, float]]:
    """The begin and end of each dump activity among the run's entries, in
    seconds after its start."""
    return [
        (
            float(e.activity_hold_begin or e.begin) - run.ustart,
            float(e.end) - run.ustart,
        )
        for e in sorted(run.plan, key=lambda e: float(e.begin))
        if e.desaturation and entry_obstype(e) == ObsType.ACTIVITY
    ]


def _fired_at(run: DITL) -> list[tuple[float, tuple[float, float]]]:
    """Each dump the run fired: the seconds after the run's start at which
    it began, and the right ascension and declination held then."""
    firing = np.array(run.mode) == ACSMode.DESAT
    begins = np.flatnonzero(firing & ~np.concatenate([[False], firing[:-1]]))
    return [
        (float(i * run.step_size), (float(run.ra[i]), float(run.dec[i])))
        for i in begins
    ]


def _assert_dumps_fired(run: DITL) -> None:
    """Every dump among the entries fired when its entry says, emptied the
    wheels, and ended before the entry after it began."""
    dumps = _dumps(run)
    assert [begin for begin, _ in _fired_at(run)] == pytest.approx(
        [begin for begin, _ in dumps], abs=STEP
    )
    norm = stored(run)
    begins = sorted(float(e.begin) - run.ustart for e in run.plan)
    for begin, end in dumps:
        after = int(end / run.step_size) + 1
        if after < len(norm):
            # One or two steps of build-up from empty wheels.
            assert norm[after] < 0.01 * CAPACITY
        later = [b for b in begins if b > begin]
        assert not later or end <= later[0] + 1e-6
    assert norm.max() < CAPACITY


def _three_requests(config: MissionConfig) -> list[Pointing]:
    """A request of two snapshots of 15 minutes that has to begin its second
    by 24 minutes into the run, and two requests that open later."""
    return [
        make_target(config, 1, *FIRST, minutes=30, snapshot=15, deadline=T0 + 24 * MIN),
        _target(config, 2, SECOND, 20, opens=50),
        _target(config, 3, THIRD, 20, opens=85),
    ]


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_dump_precedes_each_slew_to_another_request(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """The first slew and each slew to another request follow a dump, and
    the slew to the second snapshot of a request does not. A rolling run
    replans during the first snapshot, so the plan that holds the second
    one has to know which request the spacecraft was last slewed to."""
    config = _config()
    run = _run(config, kind, mode, _three_requests(config), replan=18 * MIN)
    assert _flown(run) == ["dump", "1", "1", "dump", "2", "dump", "3"]
    _assert_dumps_fired(run)
    first, second = collection_spans(run, 1)
    # No hold of the dump's length separates the two snapshots.
    assert second[0] - first[1] < FIRING
    for obsid, minutes in ((2, 20), (3, 20)):
        ((begin, end),) = collection_spans(run, obsid)
        assert end - begin == pytest.approx(minutes * MIN, abs=STEP)


def test_dispatch_takes_the_same_dumps() -> None:
    config = _config()
    config.scheduler.mode = SchedulerMode.DISPATCH
    run = create_ditl(config, _ranked(_three_requests(config)), BEGIN)
    assert isinstance(run, QueueDITL)
    assert run.calc()
    assert _flown(run)[:7] == ["dump", "1", "1", "dump", "2", "dump", "3"]


@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_dump_flown_before_a_replan_is_not_taken_again(kind: SchedulerKind) -> None:
    """The dump before the slew to the second request ends where that slew
    begins. A rolling run replans a minute after the dump has begun, so the
    new plan begins with the slew to the second request, and takes no dump
    before it."""

    def run(mode: SchedulerMode, replan: float) -> DITL:
        config = _config()
        targets = [
            _target(config, 1, FIRST, 20),
            _target(config, 2, SECOND, 20, opens=60),
        ]
        return _run(config, kind, mode, targets, replan=replan)

    planned = run(SchedulerMode.PLANNED, 0.0)
    assert _flown(planned) == ["dump", "1", "dump", "2"]
    begin, end = _dumps(planned)[1]
    slew = min(float(e.begin) for e in planned.plan if e.obsid == 2) - planned.ustart
    assert end == slew
    rolling = run(SchedulerMode.ROLLING, begin + STEP)
    assert isinstance(rolling, RollingHorizonDITL)
    assert begin + STEP in [record.utime - rolling.ustart for record in rolling.replans]
    assert _flown(rolling) == ["dump", "1", "dump", "2"]
    assert _dumps(rolling) == _dumps(planned)
    _assert_dumps_fired(rolling)
    ((began, _),) = collection_spans(rolling, 2)
    assert began == pytest.approx(60 * MIN, abs=STEP)


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_visit_takes_no_dump_inside_and_none_after_a_closing_dump_step(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """The slew between the steps of a visit follows no dump. A visit whose
    last step is a momentum dump is followed by the slew to the next
    request directly, and one without such a step is followed by a dump."""
    config = _config()
    targets = [
        _visit(config, 1, FIRST, dump=True),
        _target(config, 2, SECOND, 20, opens=40),
        _visit(config, 3, THIRD, dump=False),
        _target(config, 4, FOURTH, 20, opens=130),
    ]
    targets[2].earliest_start = T0 + 80 * MIN
    run = _run(config, kind, mode, targets, replan=30 * MIN)
    assert _flown(run) == [
        "dump",
        "1:near",
        "1:far",
        "1:unload",
        "2",
        "dump",
        "3:near",
        "3:far",
        "dump",
        "4",
    ]
    _assert_dumps_fired(run)


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_scheduled_dump_between_two_requests_is_the_dump_before_the_slew(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """A desaturation activity of the mission's falls between two requests:
    the slew to the second follows it, and the planner adds no dump."""
    config = _config()
    unload = ScheduledActivity(
        name="Unload",
        begin=T0 + 30 * MIN,
        duration_seconds=FIRING,
        desaturation=True,
        obsid=900,
    )
    targets = [_target(config, 1, FIRST, 20), _target(config, 2, SECOND, 20, opens=34)]
    run = _run(config, kind, mode, targets, 25 * MIN, [unload])
    assert _flown(run) == ["dump", "1", "Unload", "2"]
    ((begin, _),) = collection_spans(run, 2)
    # Not delayed by a second hold of a dump's length.
    assert begin < 36 * MIN + STEP


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_dump_at_the_planning_level_is_the_dump_before_the_slew(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """The wheels reach the planning level during the first observation, so
    a dump follows it. The slew to the second request follows that dump,
    and no other is taken between the two."""
    config = _config(fills_in_hours=1.0)
    targets = [
        make_target(config, 1, *FIRST, minutes=70, deadline=T0 + 10 * MIN),
        _target(config, 2, SECOND, 20),
    ]
    run = _run(config, kind, mode, targets, replan=50 * MIN)
    assert _flown(run)[:4] == ["dump", "1", "dump", "2"]
    first, second = _dumps(run)[:2]
    ((_, ended),) = collection_spans(run, 1)
    ((began, _),) = collection_spans(run, 2)
    assert ended <= second[0] and second[1] <= began
    # One dump's length and the slew, not two dumps' lengths.
    assert began - ended < 2 * FIRING + 2 * STEP
    assert stored(run).max() < CAPACITY


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_no_dump_follows_an_activity_between_two_snapshots_of_a_request(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """An activity that is no dump separates two snapshots of one request.
    The spacecraft was last slewed to that request, so the slew back to it
    after the activity follows no dump."""
    config = _config()
    hold = ScheduledActivity(
        name="Hold",
        begin=T0 + 26 * MIN,
        duration_seconds=5 * MIN,
        obsid=900,
        attitude=ActivityAttitude(
            kind="fixed", ra_deg=AWAY[0], dec_deg=AWAY[1], roll_deg=0.0
        ),
    )
    targets = [
        make_target(config, 1, *FIRST, minutes=40, snapshot=20, deadline=T0 + 45 * MIN),
        _target(config, 2, SECOND, 20, opens=70),
    ]
    run = _run(config, kind, mode, targets, 20 * MIN, [hold])
    assert _flown(run) == ["dump", "1", "Hold", "1", "dump", "2"]
    _assert_dumps_fired(run)


def _away(sky: tuple[float, float] = AWAY) -> ActivityAttitude:
    return ActivityAttitude(kind="fixed", ra_deg=sky[0], dec_deg=sky[1], roll_deg=0.0)


def _return_after_a_hold(
    kind: SchedulerKind,
    mode: SchedulerMode,
    held_at: tuple[float, float],
    lamp: list[ScheduledActivity] | None = None,
) -> DITL:
    """A run whose dumps fire at the fixed attitude ``AWAY``, with a hold at
    ``held_at`` between two snapshots of request 1 and a second request
    after them. With ``lamp``, a list of parallel activities that may be
    empty, the payload has an imager that observes and a spectrograph the
    activities use, and the plan may draw 412.2 Wh from the battery."""
    config = _config(attitude=_away())
    if lamp is not None:
        config.payload = two_instruments().payload
        config.battery = Battery(watthour=10_000.0, planning_level=0.95878)
    hold = ScheduledActivity(
        name="Hold",
        begin=T0 + 35 * MIN,
        duration_seconds=5 * MIN,
        obsid=900,
        attitude=_away(held_at),
    )
    targets = [
        make_target(config, 1, *FIRST, minutes=40, snapshot=20, deadline=T0 + 55 * MIN),
        _target(config, 2, SECOND, 20, opens=70),
    ]
    for target in targets if lamp is not None else ():
        target.instrument_modes = {IMAGER: "SCIENCE"}
    return _run(config, kind, mode, targets, 20 * MIN, [hold, *(lamp or [])])


@pytest.mark.parametrize("held_at", [AWAY, FOURTH], ids=["firing", "elsewhere"])
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_no_dump_at_a_fixed_attitude_follows_an_activity_inside_a_request(
    kind: SchedulerKind, held_at: tuple[float, float]
) -> None:
    """The dumps fire at a fixed attitude, and an activity that is no dump
    separates two snapshots of one request. The slew back to the request
    follows no dump, whether the activity holds the firing attitude or
    another, and the planned and the rolling run take the same entries."""
    planned = _return_after_a_hold(kind, SchedulerMode.PLANNED, held_at)
    rolling = _return_after_a_hold(kind, SchedulerMode.ROLLING, held_at)
    for run in (planned, rolling):
        assert _flown(run) == ["dump", "1", "Hold", "1", "dump", "2"]
        _assert_dumps_fired(run)
        fired = _fired_at(run)
        assert len(fired) == 2
        assert all(angular_separation(*at, *AWAY) <= 1e-3 for _, at in fired)
        assert sum(end - begin for begin, end in collection_spans(run, 1)) == (
            pytest.approx(40 * MIN, abs=2 * STEP)
        )


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_stretch_beside_a_directly_slewed_snapshot_counts_against_the_battery(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """The second snapshot of request 1 is written with a slew from the
    hold, where its slew was found from a dump that is not taken. A parallel
    activity that draws 0.5 Wh more a minute may be taken beside the first
    snapshot, and the plan without it leaves 2.2 Wh above the planning
    level. Four minutes of it are taken, the battery stays at or above the
    level, and both requests are observed as they are without it."""
    plain = _return_after_a_hold(kind, mode, AWAY, lamp=[])
    run = _return_after_a_hold(kind, mode, AWAY, lamp=[part_fits()])
    assert _flown(run) == _flown(plain) == ["dump", "1", "Hold", "1", "dump", "2"]
    for obsid in (1, 2):
        assert collection_spans(run, obsid) == collection_spans(plain, obsid)
    assert sum(end - begin for begin, end in collection_spans(run, 1)) == (
        pytest.approx(40 * MIN, abs=2 * STEP)
    )
    assert sum(end - begin for begin, end in collection_spans(run, 2)) == (
        pytest.approx(20 * MIN, abs=STEP)
    )
    assert min(plain.batterylevel) == pytest.approx(0.9590, abs=1e-6)
    assert min(run.batterylevel) >= 0.95878
    assert ACSMode.SAFE not in run.mode
    ((begin, end),) = planned(run)
    assert end - begin == 4 * MIN
    assert flown(run) == pytest.approx(4 * MIN)


def test_dispatch_takes_no_dump_after_an_activity_inside_a_request() -> None:
    config = _config(attitude=_away())
    config.scheduler.mode = SchedulerMode.DISPATCH
    hold = ScheduledActivity(
        name="Hold",
        begin=T0 + 35 * MIN,
        duration_seconds=5 * MIN,
        obsid=900,
        attitude=_away(),
    )
    targets = [
        make_target(config, 1, *FIRST, minutes=40, snapshot=20, deadline=T0 + 55 * MIN),
        _target(config, 2, SECOND, 20, opens=70),
    ]
    run = create_ditl(config, _ranked(targets), BEGIN, activities=[hold])
    assert isinstance(run, QueueDITL)
    assert run.calc()
    assert _flown(run)[:6] == ["dump", "1", "Hold", "1", "dump", "2"]


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_group_that_takes_no_dump_inside_gets_one_before_its_first_member(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """The slew to the group's first member follows a dump and the slew to
    its second does not. A rolling run replans during the first member, so
    the plan that holds the second has to know the group has begun."""
    config = _config()
    config.observation_groups = ObservationGroups(
        groups=[
            ObservationGroup(
                name="campaign",
                members=[2, 3],
                consecutive=True,
                momentum_dumps_inside=False,
                window_start=T0 + 40 * MIN,
            )
        ]
    )
    targets = [
        _target(config, 1, FIRST, 20),
        _target(config, 2, SECOND, 20),
        _target(config, 3, THIRD, 20),
        _target(config, 4, FOURTH, 20, opens=120),
    ]
    run = _run(config, kind, mode, targets, replan=50 * MIN)
    assert _flown(run) == ["dump", "1", "dump", "2", "3", "dump", "4"]
    _assert_dumps_fired(run)


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_no_dump_is_taken_at_a_pointing_that_takes_none(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """The first request's category takes no dump at its pointing, so the
    slew from it to the second request follows no dump, and the slew to the
    third request does."""
    config = _config(quiet=True)
    targets = [
        _target(config, QUIET, FIRST, 20),
        _target(config, 2, SECOND, 20, opens=40),
        _target(config, 3, THIRD, 20, opens=80),
    ]
    run = _run(config, kind, mode, targets, replan=30 * MIN)
    assert _flown(run) == ["dump", str(QUIET), "2", "dump", "3"]
    _assert_dumps_fired(run)
    assert not any(
        angular_separation(*pointing, *FIRST) <= 1e-3 for _, pointing in _fired_at(run)
    )


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_dump_at_a_fixed_attitude_is_flown_to_before_each_slew(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """With a fixed firing attitude the spacecraft slews there after each
    observation, fires, and slews to the next request from there."""
    config = _config(
        attitude=ActivityAttitude(
            kind="fixed", ra_deg=AWAY[0], dec_deg=AWAY[1], roll_deg=0.0
        )
    )
    targets = [
        make_target(config, 1, *FIRST, minutes=30, snapshot=15, deadline=T0 + 30 * MIN),
        _target(config, 2, SECOND, 20, opens=60),
    ]
    run = _run(config, kind, mode, targets, replan=45 * MIN)
    assert _flown(run) == ["dump", "1", "1", "dump", "2"]
    _assert_dumps_fired(run)
    fired = _fired_at(run)
    assert len(fired) == 2
    assert all(angular_separation(*pointing, *AWAY) <= 1e-3 for _, pointing in fired)
