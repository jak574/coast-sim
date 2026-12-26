"""Where dispatch places a thruster dump relative to an observation:
before it, inside it, or after it."""

import numpy as np
import pytest
from rust_ephem import EarthLimbConstraint

from conops.common import ACSMode
from conops.config import (
    ActivityAttitude,
    MissionConfig,
    ObservationCategories,
    ObservationCategory,
    ObservationGroup,
    ObservationGroups,
    ObservationTiming,
    SchedulerMode,
    StoredMomentumConfig,
    ThrusterDumpConfig,
)
from conops.ditl import QueueDITL, create_ditl
from conops.targets import Pointing
from conops.targets.sequence import ObservationSequence, SequenceStep

from .test_momentum_dumps import BEGIN, END, STEP, _config

CAPACITY = 1.0
LEVEL = 0.5
INTERVAL = 3600.0
"""Seconds of build-up from empty wheels to the planning level."""


def _run(
    targets: list[tuple[int, float]],
    *,
    interruptible: bool = True,
    group: ObservationGroup | None = None,
    snapshot: float | None = None,
    at: tuple[float, float] = (80.0, -20.0),
    firing: ActivityAttitude | None = None,
    **dump: bool,
) -> tuple[QueueDITL, MissionConfig]:
    """Dispatch over ``targets``, each an obsid and an exposure in seconds,
    in order of obsid, with momentum that builds up at a fixed rate. The
    targets are at ``at``, a right ascension and declination in degrees.
    ``firing`` fixes the attitude of the dumps, which the Earth's limb then
    blocks for part of each orbit."""
    config = _config()
    # Without the Earth limb the target is visible throughout the run.
    config.constraint.earth_constraint = None
    config.spacecraft_bus.attitude_control.stored_momentum = StoredMomentumConfig(
        linear_buildup_rate_n_m=LEVEL * CAPACITY / INTERVAL,
        capacity_n_m_s=CAPACITY,
        planning_level=LEVEL,
        thruster_dump=ThrusterDumpConfig(duration_seconds=120.0, **dump),
    )
    if firing is not None:
        dumps = config.spacecraft_bus.attitude_control.stored_momentum.thruster_dump
        assert dumps is not None
        dumps.attitude = firing
        config.constraint.safety_constraint = EarthLimbConstraint(min_angle=10)
    config.observation_categories = ObservationCategories(
        categories=[
            ObservationCategory(
                name="Science", obsid_min=1, obsid_max=100, interruptible=interruptible
            )
        ]
    )
    if group is not None:
        config.observation_groups = ObservationGroups(groups=[group])
    pointings = []
    for obsid, seconds in targets:
        target = Pointing(
            config=config,
            obsid=obsid,
            name=f"Target {obsid}",
            ra=at[0],
            dec=at[1],
            merit=1000.0 - obsid,
            ss_min=snapshot or seconds,
            ss_max=snapshot or seconds,
        )
        target.exptime = seconds
        pointings.append(target)
    ditl = create_ditl(config, pointings, BEGIN, END)
    assert isinstance(ditl, QueueDITL)
    ditl.step_size = STEP
    assert ditl.calc()
    return ditl, config


def _timeline(ditl: QueueDITL) -> list[tuple[str, float, float]]:
    """What ran, in order: ``dump`` or the obsid, with its begin and end in
    seconds from the run's start."""
    start = BEGIN.timestamp()
    return [
        (
            "dump" if entry.desaturation else str(entry.obsid),
            float(entry.begin) - start,
            float(entry.end) - start,
        )
        for entry in ditl.plan
    ]


def _norm(ditl: QueueDITL) -> np.ndarray:
    return np.array(ditl.telemetry.housekeeping.stored_momentum_norm_n_m_s, dtype=float)


def test_by_default_the_dump_follows_the_observation_that_reaches_the_level() -> None:
    ditl, _ = _run([(1, 2400.0), (2, 2400.0)])
    names = [name for name, _, _ in _timeline(ditl)]
    assert names[:3] == ["1", "2", "dump"]
    assert _norm(ditl).max() > LEVEL * CAPACITY


def test_the_dump_goes_before_an_observation_that_would_reach_the_level() -> None:
    ditl, _ = _run([(1, 2400.0), (2, 2400.0)], before_observation=True)
    timeline = _timeline(ditl)
    assert [name for name, _, _ in timeline[:3]] == ["1", "dump", "2"]
    # The level is not reached while either observation runs.
    norm = _norm(ditl)
    second = timeline[2]
    assert norm[: int(second[2] / STEP)].max() < LEVEL * CAPACITY


def test_no_dump_goes_before_an_observation_longer_than_the_wheels_allow() -> None:
    """A dump first does not keep the observation under the level, so it
    runs as it does without the setting and the dump follows it."""
    ditl, _ = _run([(1, 4800.0)], interruptible=False, before_observation=True)
    timeline = _timeline(ditl)
    assert [name for name, _, _ in timeline[:2]] == ["1", "dump"]
    assert timeline[0][2] - timeline[0][1] >= 4800.0


def test_a_dump_is_taken_inside_an_interruptible_observation() -> None:
    ditl, _ = _run([(1, 6000.0), (2, 600.0)], inside_interruptible=True)
    timeline = _timeline(ditl)
    # The observation is taken up again after the dump, ahead of the other
    # target, and no science is lost.
    assert [name for name, _, _ in timeline[:4]] == ["1", "dump", "1", "2"]
    assert timeline[1][1] == pytest.approx(INTERVAL, abs=6 * STEP)
    collected = sum(float(e.exposure) for e in ditl.plan if e.obsid == 1)
    assert collected == pytest.approx(6000.0, abs=2 * STEP)
    modes = np.array(ditl.mode)
    assert (modes == ACSMode.DESAT).sum() >= 1
    assert _norm(ditl).max() < CAPACITY
    assert any(
        "taken up again after the thruster dump" in event.description
        for event in ditl.log.events
    )


def test_a_dump_waits_for_an_observation_that_is_not_interruptible() -> None:
    ditl, _ = _run(
        [(1, 6000.0), (2, 600.0)], interruptible=False, inside_interruptible=True
    )
    timeline = _timeline(ditl)
    assert [name for name, _, _ in timeline[:2]] == ["1", "dump"]
    assert timeline[0][2] - timeline[0][1] >= 6000.0


def test_both_settings_place_a_dump_before_a_fitting_observation_only() -> None:
    ditl, _ = _run(
        [(1, 2400.0), (2, 2400.0), (3, 4800.0)],
        before_observation=True,
        inside_interruptible=True,
    )
    names = [name for name, _, _ in _timeline(ditl)]
    assert names[:3] == ["1", "dump", "2"]
    # Target 3 is longer than the wheels allow: a dump goes before it only
    # where the wheels hold something, and another inside it.
    rest = names[3:]
    assert rest.count("3") >= 2
    assert rest[rest.index("3") + 1] == "dump"


def _run_with_cleanup(snapshot_min: float) -> QueueDITL:
    """Dispatch over one interruptible target of 7200 s that takes a dump
    inside it, with a planning level of 0.9 of the capacity reached an hour
    from empty wheels and 600 s of cleanup after collection. From the level,
    the momentum built up through the cleanup and the 120 s firing of a dump
    would pass the capacity."""
    config = _config()
    config.constraint.earth_constraint = None
    config.spacecraft_bus.attitude_control.stored_momentum = StoredMomentumConfig(
        linear_buildup_rate_n_m=0.9 * CAPACITY / INTERVAL,
        capacity_n_m_s=CAPACITY,
        planning_level=0.9,
        thruster_dump=ThrusterDumpConfig(
            duration_seconds=120.0, inside_interruptible=True
        ),
    )
    config.observation_categories = ObservationCategories(
        categories=[
            ObservationCategory(
                name="Science",
                obsid_min=1,
                obsid_max=100,
                observation_timing=ObservationTiming(cleanup_seconds=600.0),
            )
        ]
    )
    target = Pointing(
        config=config,
        obsid=1,
        name="Target 1",
        ra=80.0,
        dec=-20.0,
        merit=999.0,
        ss_min=snapshot_min,
        ss_max=7200.0,
    )
    target.exptime = 7200.0
    ditl = create_ditl(config, [target], BEGIN, END)
    assert isinstance(ditl, QueueDITL)
    ditl.step_size = STEP
    assert ditl.calc()
    return ditl


def test_an_observation_ends_early_where_a_dump_inside_it_would_fire_too_late() -> None:
    """The observation ends where the level is reached, with its cleanup
    paid by then, so the dump fires at the level and the capacity holds."""
    ditl = _run_with_cleanup(snapshot_min=600.0)
    timeline = _timeline(ditl)
    assert [name for name, _, _ in timeline[:3]] == ["1", "dump", "1"]
    assert timeline[1][1] == pytest.approx(INTERVAL, abs=3 * STEP)
    assert _norm(ditl).max() < CAPACITY


def test_a_snapshot_is_held_out_where_a_dump_inside_it_would_fire_too_late() -> None:
    """The minimum snapshot ends past the level, too late for the dump that
    follows it to fire within the capacity, so the target is not observed."""
    ditl = _run_with_cleanup(snapshot_min=3600.0)
    assert all(entry.desaturation for entry in ditl.plan)
    assert _norm(ditl).max() < CAPACITY


@pytest.mark.parametrize("mode", [SchedulerMode.PLANNED, SchedulerMode.ROLLING])
@pytest.mark.parametrize(
    "setting", ["before_observation", "inside_interruptible", "before_every_slew"]
)
def test_a_planned_run_refuses_the_dispatch_settings(
    mode: SchedulerMode, setting: str
) -> None:
    config = _config()
    config.spacecraft_bus.attitude_control.stored_momentum = StoredMomentumConfig(
        linear_buildup_rate_n_m=1e-4,
        capacity_n_m_s=CAPACITY,
        thruster_dump=ThrusterDumpConfig(**{setting: True}),
    )
    config.scheduler.mode = mode
    with pytest.raises(ValueError, match="dispatch settings"):
        create_ditl(config, [], BEGIN, END)


def _group(members: list[int], **settings: bool) -> ObservationGroup:
    return ObservationGroup(
        name="campaign", members=members, consecutive=True, **settings
    )


def test_by_default_a_dump_falls_between_two_members_of_a_group() -> None:
    ditl, _ = _run(
        [(1, 1200.0), (2, 1500.0), (3, 1500.0), (4, 1500.0)], group=_group([2, 3, 4])
    )
    names = [name for name, _, _ in _timeline(ditl)]
    assert names[:5] == ["1", "2", "3", "dump", "4"]


def test_a_dump_waits_for_the_last_observation_of_a_group_that_takes_none() -> None:
    """The group reaches the level even from empty wheels, so no dump goes
    before it, and the dump called for inside it follows its last member."""
    ditl, _ = _run(
        [(1, 1200.0), (2, 1500.0), (3, 1500.0), (4, 1500.0)],
        group=_group([2, 3, 4], momentum_dumps_inside=False),
    )
    names = [name for name, _, _ in _timeline(ditl)]
    assert names[:5] == ["1", "2", "3", "4", "dump"]
    assert _norm(ditl).max() < CAPACITY
    assert any(
        "thruster dump after group 'campaign'" in event.description
        for event in ditl.log.events
    )


def test_a_dump_goes_before_a_group_that_takes_none_inside() -> None:
    members = [(1, 1200.0), (2, 1500.0), (3, 1500.0)]
    ditl, _ = _run(members, group=_group([2, 3]))
    assert [name for name, _, _ in _timeline(ditl)][:4] == ["1", "2", "3", "dump"]
    ditl, _ = _run(members, group=_group([2, 3], momentum_dumps_inside=False))
    timeline = _timeline(ditl)
    assert [name for name, _, _ in timeline[:4]] == ["1", "dump", "2", "3"]
    # The level is not reached before the group's last observation ends.
    assert _norm(ditl)[: int(timeline[3][2] / STEP)].max() < LEVEL * CAPACITY


def test_only_a_consecutive_group_can_refuse_dumps() -> None:
    with pytest.raises(ValueError, match="needs consecutive"):
        ObservationGroup(name="field", members=[1, 2], momentum_dumps_inside=False)


@pytest.mark.parametrize("mode", [SchedulerMode.PLANNED, SchedulerMode.ROLLING])
def test_a_planned_run_refuses_a_group_that_takes_no_dump(mode: SchedulerMode) -> None:
    config = _config()
    config.observation_groups = ObservationGroups(
        groups=[_group([1, 2], momentum_dumps_inside=False)]
    )
    config.scheduler.mode = mode
    with pytest.raises(ValueError, match="dispatch setting"):
        create_ditl(config, [], BEGIN, END)


def test_a_dump_goes_before_every_slew_to_a_new_target() -> None:
    targets = [(1, 600.0), (2, 600.0), (3, 600.0)]
    ditl, _ = _run(targets)
    assert [name for name, _, _ in _timeline(ditl)][:3] == ["1", "2", "3"]
    ditl, _ = _run(targets, before_every_slew=True)
    timeline = _timeline(ditl)
    assert [name for name, _, _ in timeline[:6]] == [
        "dump",
        "1",
        "dump",
        "2",
        "dump",
        "3",
    ]
    # Each dump is over before the slew that follows it begins.
    for dump, observation in zip(timeline[0:6:2], timeline[1:6:2], strict=True):
        assert dump[2] <= observation[1]


def test_no_dump_goes_between_two_snapshots_of_one_target() -> None:
    ditl, _ = _run([(1, 1200.0), (2, 600.0)], snapshot=600.0, before_every_slew=True)
    names = [name for name, _, _ in _timeline(ditl)]
    assert names[:5] == ["dump", "1", "1", "dump", "2"]


def test_a_visit_that_ends_in_a_dump_step_gets_no_dump_after_it() -> None:
    """The last step of the visit is a momentum dump, which unloads the
    wheels as a dump activity does, so the slew to the next target follows
    it without another dump."""
    config = _config()
    config.constraint.earth_constraint = None
    config.spacecraft_bus.attitude_control.stored_momentum = StoredMomentumConfig(
        linear_buildup_rate_n_m=LEVEL * CAPACITY / INTERVAL,
        capacity_n_m_s=CAPACITY,
        planning_level=LEVEL,
        thruster_dump=ThrusterDumpConfig(
            duration_seconds=120.0, before_every_slew=True
        ),
    )
    visit = Pointing(
        config=config,
        obsid=1,
        name="Visit",
        ra=80.0,
        dec=-20.0,
        merit=999.0,
        sequence=ObservationSequence(
            steps=[
                SequenceStep(name="observe", duration_seconds=600),
                SequenceStep(
                    name="dump", duration_seconds=120, science=False, momentum_dump=True
                ),
            ]
        ),
        visits=1,
    )
    other = Pointing(
        config=config,
        obsid=2,
        name="Target 2",
        ra=80.0,
        dec=-20.0,
        merit=998.0,
        ss_min=600.0,
        ss_max=600.0,
    )
    other.exptime = 600.0
    ditl = create_ditl(config, [visit, other], BEGIN, END)
    assert isinstance(ditl, QueueDITL)
    ditl.step_size = STEP
    assert ditl.calc()
    entries = [
        "dump" if entry.desaturation else entry.step or str(entry.obsid)
        for entry in ditl.plan
    ]
    assert entries[:4] == ["dump", "observe", "dump", "2"]


def test_a_group_that_takes_no_dump_gets_none_before_its_slews() -> None:
    ditl, _ = _run(
        [(1, 600.0), (2, 600.0), (3, 600.0)],
        group=_group([2, 3], momentum_dumps_inside=False),
        before_every_slew=True,
    )
    names = [name for name, _, _ in _timeline(ditl)]
    assert names[:5] == ["dump", "1", "dump", "2", "3"]


@pytest.mark.parametrize("setting", ["before_observation", "before_every_slew"])
@pytest.mark.parametrize(
    "attitude",
    [
        ActivityAttitude(),
        ActivityAttitude(kind="fixed", ra_deg=200.0, dec_deg=0.0, roll_deg=0.0),
    ],
    ids=["inherited", "fixed"],
)
def test_a_dump_before_a_request_that_collects_at_its_opening_keeps_the_opening(
    setting: str, attitude: ActivityAttitude
) -> None:
    """A dump at a fixed firing attitude adds the slew to that attitude and
    the slew from it to the request: dispatch selects the request early
    enough for both, and collection begins at the opening as it does after a
    dump at the attitude the spacecraft already holds."""
    step = 60
    opening = BEGIN.timestamp() + 3600.0
    config = _config(step)
    config.constraint.earth_constraint = None
    config.spacecraft_bus.attitude_control.stored_momentum = StoredMomentumConfig(
        linear_buildup_rate_n_m=LEVEL * CAPACITY / 4000.0,
        capacity_n_m_s=CAPACITY,
        planning_level=LEVEL,
        thruster_dump=ThrusterDumpConfig(
            duration_seconds=120.0, attitude=attitude, **{setting: True}
        ),
    )
    long = Pointing(
        config=config,
        obsid=1,
        name="Long",
        ra=20.0,
        dec=0.0,
        merit=60.0,
        ss_min=600,
        ss_max=3 * 3600,
    )
    long.exptime = 3 * 3600
    timed = Pointing(
        config=config,
        obsid=2,
        name="Timed",
        ra=40.0,
        dec=0.0,
        merit=90.0,
        ss_min=1800,
        ss_max=1800,
        earliest_start=opening,
        collect_at_opening=True,
    )
    timed.exptime = 1800
    ditl = create_ditl(config, [long, timed], BEGIN, END)
    assert isinstance(ditl, QueueDITL)
    ditl.step_size = step
    assert ditl.calc()

    index = next(i for i, entry in enumerate(ditl.plan) if entry.obsid == 2)
    before, entry = ditl.plan[index - 1], ditl.plan[index]
    assert before.desaturation
    assert before.end <= entry.begin
    assert entry.collection_begin == opening


def test_a_dump_goes_before_a_member_the_wheels_cannot_take() -> None:
    """The group's last member would pass the capacity from where the first
    two leave the wheels, so the dump it needs fires inside the group, and
    the target outside the group waits for the group to end."""
    ditl, _ = _run(
        [(2, 1500.0), (3, 1500.0), (4, 5000.0), (5, 600.0)],
        group=_group([2, 3, 4], momentum_dumps_inside=False),
    )
    names = [name for name, _, _ in _timeline(ditl)]
    assert names[:5] == ["2", "3", "dump", "4", "dump"]
    assert _norm(ditl).max() < CAPACITY


def test_a_dump_already_waiting_goes_before_a_member_the_wheels_cannot_take() -> None:
    """The dump is called for during the target before the group, while the
    Earth's limb blocks its fixed firing attitude, so the group begins with
    the dump waiting. The group's second member would pass the capacity. The
    dump fires when its attitude is allowed, about 5900 s into the run, and
    does not wait for the group to end. The targets are near the orbit
    normal, which the limb never blocks."""
    ditl, _ = _run(
        [(1, 3300.0), (2, 1500.0), (3, 1500.0), (4, 1500.0)],
        group=_group([2, 3, 4], momentum_dumps_inside=False),
        at=(288.0, -8.0),
        firing=ActivityAttitude(kind="fixed", ra_deg=80.0, dec_deg=-20.0, roll_deg=0.0),
    )
    timeline = _timeline(ditl)
    assert [name for name, _, _ in timeline[:5]] == ["1", "2", "dump", "3", "4"]
    assert timeline[2][1] < 6000.0
    assert _norm(ditl).max() < CAPACITY
