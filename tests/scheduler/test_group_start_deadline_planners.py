"""A consecutive group's ``start_deadline`` in every planner kind, in the
long-range allocator, in the time network the solver kinds plan on and in
SequentialScheduler."""

from datetime import timedelta

import pytest

from conops import SequentialScheduler
from conops.config import MissionConfig, SchedulerKind, SchedulerMode
from conops.config.scheduler import AllocationSettings
from conops.ditl import DITL
from conops.schedulers import (
    ConstrainedFirstScheduler,
    LongRangeAllocator,
    TimeNetwork,
)
from conops.targets import Pointing

from .planning_scenario import (
    BEGIN,
    CONSTRAINED,
    KIND_PARAMS,
    MIN,
    MODE_PARAMS,
    PATCH,
    T0,
    collected_seconds,
    make_target,
    rolling_run,
    run_kind,
)
from .test_consecutive_groups import (
    END,
    FILLER,
    ORDER,
    _assert_consecutive,
    _config,
    _order,
    _targets,
)

DEADLINE = T0 + 10 * MIN
# Not visible until 28 minutes into the run, then for 55 minutes an orbit.
LATE_SKY = CONSTRAINED[0]
ALLOCATION = AllocationSettings(bin_seconds=7200.0, solver="greedy")
# A filler merit below every member's, so that the allocator's bins have
# room for the whole group.
LOW = 10


def _begins_on_time(config: MissionConfig, filler: float = 55) -> list[Pointing]:
    """The group 3, 1, 2 of targets that are always visible, 40 minutes each
    in snapshots of 20, with a start deadline ten minutes into the run, and
    a filler of merit ``filler``."""
    config.observation_groups.groups[0].start_deadline = DEADLINE
    return _targets(config, filler=filler)


def _opens_too_late(config: MissionConfig, filler: float = 55) -> list[Pointing]:
    """The same group with its first member where it is not visible until
    after the start deadline."""
    targets = _begins_on_time(config, filler)
    first = next(t for t in targets if int(t.obsid) == ORDER[0])
    first.ra, first.dec = LATE_SKY
    return targets


def _first_begin(run: DITL, obsid: int) -> float:
    return min(
        float(e.collection_begin)
        for e in run.plan
        if e.obsid == obsid and e.collection_begin is not None
    )


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_group_that_began_on_time_is_finished(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """In rolling mode the run replans every 15 minutes: the first replan
    comes after the start deadline, with the first member's first snapshot
    under way, and the first member's second snapshot and the other members
    are planned after it."""
    config = _config()
    run = run_kind(
        config,
        kind,
        mode,
        _begins_on_time(config),
        end=END,
        replan_seconds=15 * MIN,
    )
    assert _first_begin(run, ORDER[0]) <= DEADLINE
    _assert_consecutive(run.plan, ORDER)
    for obsid in ORDER:
        assert collected_seconds(run, obsid) == 40 * MIN
    begins = sorted(float(e.collection_begin) for e in run.plan if e.obsid == ORDER[0])
    assert [begin > DEADLINE for begin in begins] == [False, True]


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_group_visible_only_after_the_deadline_is_not_planned(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    config = _config()
    run = run_kind(
        config,
        kind,
        mode,
        _opens_too_late(config),
        end=END,
        replan_seconds=15 * MIN,
    )
    assert _order(run.plan) == [FILLER]


@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_rolling_run_with_an_allocator_finishes_a_group_begun_on_time(
    kind: SchedulerKind,
) -> None:
    config = _config()
    run = rolling_run(
        config,
        kind,
        _begins_on_time(config),
        end=END,
        replan_seconds=15 * MIN,
        allocation=ALLOCATION,
    )
    assert _first_begin(run, ORDER[0]) <= DEADLINE
    for obsid in ORDER:
        assert collected_seconds(run, obsid) == 40 * MIN


@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_rolling_run_with_an_allocator_leaves_a_late_group_out(
    kind: SchedulerKind,
) -> None:
    config = _config()
    run = rolling_run(
        config,
        kind,
        _opens_too_late(config),
        end=END,
        replan_seconds=15 * MIN,
        allocation=ALLOCATION,
    )
    assert _order(run.plan) == [FILLER]


class TestAllocator:
    @staticmethod
    def _seconds(  # type: ignore[no-untyped-def]
        config: MissionConfig, targets: list[Pointing], start: float, reserved=None
    ) -> list[float]:
        """Seconds allocated to each member from ``start``, and the same
        with the group's start deadline taken away."""
        allocator = LongRangeAllocator(
            config, BEGIN, END, bin_length=timedelta(hours=2), solver="greedy"
        )
        allocation = allocator.allocate(targets, start, reserved)
        assert sum(allocation.seconds[FILLER].values()) > 0
        return [sum(allocation.seconds[obsid].values()) for obsid in ORDER]

    def _unbound(  # type: ignore[no-untyped-def]
        self,
        config: MissionConfig,
        targets: list[Pointing],
        start: float,
        reserved=None,
    ) -> list[float]:
        group = config.observation_groups.groups[0]
        deadline, group.start_deadline = group.start_deadline, None
        seconds = self._seconds(config, targets, start, reserved)
        group.start_deadline = deadline
        assert sum(seconds) > 0
        return seconds

    def test_nothing_is_allocated_to_a_group_visible_only_after_the_deadline(
        self,
    ) -> None:
        config = _config()
        targets = _opens_too_late(config, LOW)
        assert self._seconds(config, targets, T0) == [0.0, 0.0, 0.0]
        assert all(self._unbound(config, targets, T0))

    def test_nothing_is_allocated_once_the_deadline_has_passed_unmet(self) -> None:
        config = _config()
        targets = _begins_on_time(config, LOW)
        assert self._seconds(config, targets, T0) == self._unbound(config, targets, T0)
        late = DEADLINE + 5 * MIN
        assert self._seconds(config, targets, late) == [0.0, 0.0, 0.0]

    @pytest.mark.parametrize("how", ["collected", "scheduled"])
    def test_a_group_that_began_keeps_its_allocation_after_the_deadline(
        self, how: str
    ) -> None:
        """The first member's remaining exposure and the later members are
        allocated as they are without the start deadline, whether the first
        member's first science was collected or is scheduled."""
        config = _config()
        targets = _begins_on_time(config, LOW)
        first = next(t for t in targets if int(t.obsid) == ORDER[0])
        reserved = {}
        if how == "collected":
            first.record_collection(DEADLINE, 20 * MIN)
        else:
            reserved = {ORDER[0]: 20 * MIN}
        late = DEADLINE + 15 * MIN
        seconds = self._seconds(config, targets, late, reserved)
        assert seconds == self._unbound(config, targets, late, reserved)
        assert seconds[0] > 0


def _network_obsids(config: MissionConfig, targets: list[Pointing]) -> set[int]:
    """The obsids with a task in the time network a solver's model is built
    from, for a planner that places its groups with the other requests."""
    planner = ConstrainedFirstScheduler(config, targets, BEGIN, END)
    planner._reserve_fixed()
    network = TimeNetwork.of(planner)
    assert network is not None
    return {int(obsid) for obsid in network.obsids}


def test_the_network_has_no_task_for_a_group_visible_only_after_the_deadline() -> None:
    config = _config()
    targets = _opens_too_late(config)
    assert _network_obsids(config, targets) == {FILLER}
    # Without the start deadline the members are tasks.
    config.observation_groups.groups[0].start_deadline = None
    assert _network_obsids(config, targets) == {FILLER, *ORDER}


def test_the_network_keeps_the_tasks_of_a_group_that_began() -> None:
    """The first member collected before the plan: its remaining exposure
    and the other members are tasks, though it is not visible again until
    after the deadline."""
    config = _config()
    targets = _opens_too_late(config)
    first = next(t for t in targets if int(t.obsid) == ORDER[0])
    first.record_collection(T0, 20 * MIN)
    assert _network_obsids(config, targets) == {FILLER, *ORDER}


class TestSequentialScheduler:
    """Targets are taken in the order listed: the group's members, then two
    fillers that are always visible."""

    @staticmethod
    def _plan(config: MissionConfig, targets: list[Pointing]) -> list[int]:
        fillers = [make_target(config, 200 + k, *PATCH[k], minutes=120) for k in (0, 3)]
        by_obsid = {int(t.obsid): t for t in targets}
        members = [by_obsid[obsid] for obsid in ORDER]
        plan = SequentialScheduler(
            config, [*members, *fillers], BEGIN, BEGIN + timedelta(hours=4)
        ).schedule()
        return [int(e.obsid) for e in plan]

    def test_a_group_visible_only_after_the_deadline_is_not_planned(self) -> None:
        config = _config()
        observed = self._plan(config, _opens_too_late(config))
        assert observed
        assert not set(observed) & set(ORDER)

    def test_without_the_deadline_the_same_group_is_planned(self) -> None:
        config = _config()
        targets = _opens_too_late(config)
        config.observation_groups.groups[0].start_deadline = None
        assert set(self._plan(config, targets)) >= set(ORDER)

    def test_the_first_member_begins_the_group_by_the_deadline(self) -> None:
        config = _config()
        observed = self._plan(config, _begins_on_time(config))
        assert observed[:3] == ORDER

    def test_a_group_that_began_before_the_plan_stays_eligible(self) -> None:
        """The first member collected before this plan and is not visible
        until after the deadline: its remaining exposure and the other
        members are planned."""
        config = _config()
        targets = _opens_too_late(config)
        first = next(t for t in targets if int(t.obsid) == ORDER[0])
        first.record_collection(T0, 20 * MIN)
        assert set(self._plan(config, targets)) >= set(ORDER)
