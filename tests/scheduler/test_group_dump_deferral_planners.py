"""A consecutive group that takes no thruster dump between its first
observation and its last (``ObservationGroup.momentum_dumps_inside``), in
every planner kind, planned and rolling."""

import pytest

from conops import DITL
from conops.config import (
    MissionConfig,
    ObservationGroup,
    ObservationGroups,
    SchedulerKind,
    SchedulerMode,
)
from conops.targets import Pointing

from .planning_scenario import (
    KIND_PARAMS,
    MIN,
    MODE_PARAMS,
    T0,
    collection_spans,
    make_target,
    run_kind,
)
from .test_dump_placement_planners import (
    CAPACITY,
    LEVEL,
    SKY,
    STEP,
    dump_config,
    dump_spans,
    stored,
)

OTHER = 50
"""The obsid of science outside the group."""


def _config(
    members: list[int], opens: float = 0.0, hours: int = 5, inside: bool = False
) -> MissionConfig:
    """The wheels reach the planning level an hour after a dump and the
    capacity an hour after that. ``members`` are a consecutive group that
    may begin ``opens`` minutes into the run and takes no dump inside
    unless ``inside``."""
    config = dump_config(hours)
    config.observation_groups = ObservationGroups(
        groups=[
            ObservationGroup(
                name="campaign",
                members=members,
                consecutive=True,
                momentum_dumps_inside=inside,
                window_start=T0 + opens * MIN,
            )
        ]
    )
    return config


def _targets(
    config: MissionConfig, members: dict[int, float], other: float
) -> list[Pointing]:
    """The group's members, each observed whole for its minutes, and
    ``other`` minutes of science outside the group that outranks them."""
    return [
        make_target(config, OTHER, *SKY, merit=95, minutes=other, snapshot=20),
        *(
            make_target(config, obsid, *SKY, merit=90 - obsid, minutes=minutes)
            for obsid, minutes in members.items()
        ),
    ]


def _run(
    config: MissionConfig,
    kind: SchedulerKind,
    mode: SchedulerMode,
    targets: list[Pointing],
    replan: float,
) -> DITL:
    rolling = mode is SchedulerMode.ROLLING
    return run_kind(
        config, kind, mode, targets, replan_seconds=replan if rolling else None
    )


def _group_run(run: DITL, members: dict[int, float]) -> tuple[float, float]:
    """When the group's first collection begins and its last ends, having
    checked each member collected all its exposure and that no other
    science was collected in between."""
    spans = []
    for obsid, minutes in members.items():
        own = collection_spans(run, obsid)
        assert sum(end - begin for begin, end in own) == pytest.approx(
            minutes * MIN, abs=STEP
        )
        spans += own
    begin, end = min(s[0] for s in spans), max(s[1] for s in spans)
    assert not [s for s in collection_spans(run, OTHER) if begin < s[1] and s[0] < end]
    return begin, end


def _inside(run: DITL, span: tuple[float, float]) -> list[tuple[float, float]]:
    """The run's dumps that overlap ``span``."""
    return [d for d in dump_spans(run) if span[0] < d[1] and d[0] < span[1]]


def test_by_default_the_dump_falls_inside_the_group() -> None:
    members = {2: 20.0, 3: 20.0}
    config = _config(list(members), opens=45, inside=True)
    targets = _targets(config, members, 40)
    run = _run(config, SchedulerKind.PRIORITY, SchedulerMode.PLANNED, targets, 0.0)
    assert len(_inside(run, _group_run(run, members))) == 1


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_the_dump_goes_before_a_group_that_then_stays_under_the_level(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """The group's 40 minutes stay under the level from unloaded wheels,
    and reach it in the first member after the 40 minutes of science
    before the group. A rolling run replans while that member collects."""
    members = {2: 20.0, 3: 20.0}
    config = _config(list(members), opens=45)
    run = _run(config, kind, mode, _targets(config, members, 40), replan=55 * MIN)
    begin, end = _group_run(run, members)
    assert not _inside(run, (begin, end))
    assert [d for d in dump_spans(run) if begin - 5 * MIN <= d[0] and d[1] <= begin]
    assert stored(run, end=end).max() < LEVEL * CAPACITY


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_dump_waits_for_the_last_observation_of_a_group(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """The group's 75 minutes reach the level from unloaded wheels too, so
    no dump goes before the group and the dump called for in its second
    member follows its last. A rolling run replans while the second member
    collects."""
    members = {2: 25.0, 3: 25.0, 4: 25.0}
    config = _config(list(members), opens=25)
    run = _run(config, kind, mode, _targets(config, members, 20), replan=60 * MIN)
    begin, end = _group_run(run, members)
    assert not [d for d in dump_spans(run) if d[0] < end]
    assert [d for d in dump_spans(run) if end <= d[0] <= end + 3 * STEP]
    assert LEVEL * CAPACITY < stored(run, begin, end).max() < CAPACITY
    assert stored(run).max() < CAPACITY


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_dump_goes_before_a_group_that_would_reach_the_capacity(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """After 30 minutes of other science the group's 110 minutes would
    reach the capacity in its last member. From unloaded wheels the group
    reaches the level and stays within the capacity, so one dump goes
    before it and none inside. A rolling run replans in the second member."""
    members = {2: 20.0, 3: 30.0, 4: 60.0}
    config = _config(list(members), opens=35)
    run = _run(config, kind, mode, _targets(config, members, 30), replan=70 * MIN)
    begin, end = _group_run(run, members)
    assert not _inside(run, (begin, end))
    assert [d for d in dump_spans(run) if begin - 5 * MIN <= d[0] and d[1] <= begin]
    assert LEVEL * CAPACITY < stored(run, begin, end).max() < CAPACITY


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_member_that_needs_the_wheels_unloaded_gets_a_dump_inside_the_group(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """The first member collects for 70 minutes and the second for 60, so
    the second would reach the capacity without a dump before it, whatever
    is done before the group. The dump goes between the two, the other
    science available does not, and the capacity is not reached. A rolling
    run replans where the first member ends."""
    members = {2: 70.0, 3: 60.0}
    config = _config(list(members))
    run = _run(config, kind, mode, _targets(config, members, 60), replan=72 * MIN)
    begin, end = _group_run(run, members)
    ((_, first_end),) = collection_spans(run, 2)
    ((second_begin, _),) = collection_spans(run, 3)
    inside = _inside(run, (begin, end))
    assert len(inside) == 1
    assert first_end <= inside[0][0] and inside[0][1] <= second_begin
    assert stored(run).max() < CAPACITY
