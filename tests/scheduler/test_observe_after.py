"""An order between two requests that are not consecutive: a request with
``observe_after`` is observed only once the requests it names have been
observed, and other science may fall between them."""

from datetime import timedelta

import pytest
from pydantic import ValidationError

from conops import QueueDITL, create_ditl
from conops.config import MissionConfig, ObservationGroup, ObservationGroups
from conops.ditl import RollingHorizonDITL
from conops.schedulers import PriorityScheduler
from conops.targets import Plan, Pointing, TargetQueue

from .planning_scenario import BEGIN, HOUR, MIN, PATCH, T0, make_config, make_target

HOURS = 8
END = BEGIN + timedelta(hours=HOURS)
FIRST, SECOND, FILLER = 1, 2, 100


def _targets(
    config: MissionConfig, *, first_merit: float = 40.0, deadline: float | None = None
) -> list[Pointing]:
    """A long request, a short high-merit request that follows it, and a
    filler that ranks between them."""
    first = make_target(
        config,
        FIRST,
        *PATCH[1],
        merit=first_merit,
        minutes=40,
        snapshot=20,
        deadline=deadline,
    )
    second = make_target(config, SECOND, *PATCH[2], merit=90.0, minutes=10)
    second.observe_after = [FIRST]
    filler = make_target(config, FILLER, *PATCH[4], merit=55.0, minutes=60, snapshot=20)
    return [first, second, filler]


def _run(config: MissionConfig, targets: list[Pointing]) -> QueueDITL:
    ditl = create_ditl(config, targets, BEGIN, END)
    assert isinstance(ditl, QueueDITL)
    ditl.step_size = 60
    assert ditl.calc()
    return ditl


def _order(plan: Plan) -> list[int]:
    """The targets in the order observed, each named once per run of entries."""
    order: list[int] = []
    for entry in sorted(plan, key=lambda e: float(e.begin)):
        if entry.collection_begin is None:
            continue
        if not order or order[-1] != int(entry.obsid):
            order.append(int(entry.obsid))
    return order


class TestModel:
    def test_the_field_round_trips_and_is_left_out_when_empty(self) -> None:
        config = make_config(HOURS)
        second = _targets(config)[1]
        dumped = second.model_dump(mode="json")
        assert dumped["observe_after"] == [FIRST]
        assert Pointing.model_validate(dumped).observe_after == [FIRST]
        assert "observe_after" not in _targets(config)[0].model_dump(mode="json")

    def test_a_request_cannot_follow_itself(self) -> None:
        with pytest.raises(ValidationError, match="own obsid"):
            Pointing(obsid=7, ra=0.0, dec=0.0, observe_after=[7])


class TestQueue:
    def _queue(self) -> tuple[TargetQueue, Pointing, Pointing]:
        config = make_config(HOURS)
        queue = TargetQueue(config=config, ephem=config.constraint.ephem)
        first, second, _ = (queue.add_request(t) for t in _targets(config))
        return queue, first, second

    def test_held_until_the_request_it_follows_has_used_its_exposure(self) -> None:
        queue, first, second = self._queue()
        assert queue.order_holds() == {
            SECOND: f"{SECOND} follows {FIRST}, which has not been observed"
        }
        assert queue.get(ra=0, dec=0, utime=T0).obsid == FILLER
        first.record_collection(T0 + 20 * MIN, 20 * MIN)
        assert SECOND in queue.order_holds()
        # Marked done without its exposure used, as dispatch marks a target
        # it holds out of one selection: still not observed.
        first.done = True
        assert SECOND in queue.order_holds()
        first.done = False
        first.record_collection(T0 + 40 * MIN, 20 * MIN)
        assert queue.order_holds() == {}
        assert queue.get(ra=0, dec=0, utime=T0 + HOUR).obsid == SECOND

    def test_a_request_not_in_the_queue_has_not_been_observed(self) -> None:
        queue, _, second = self._queue()
        second.observe_after = [FIRST, 999]
        assert queue.order_holds() == {}.fromkeys(
            [SECOND], f"{SECOND} follows {FIRST}, which has not been observed"
        )
        second.observe_after = [999]
        assert queue.order_holds() == {
            SECOND: f"{SECOND} follows 999, which is not in the queue"
        }

    def test_no_time_is_kept_for_a_request_that_is_held(self) -> None:
        queue, first, second = self._queue()
        second.deadline = T0 + 3 * HOUR
        assert queue.request_openings(T0) == []
        first.record_collection(T0 + 40 * MIN, 40 * MIN)
        assert [obsid for _, _, obsid in queue.request_openings(T0 + HOUR)] == [SECOND]

    def test_a_group_does_not_wait_for_a_held_request_with_a_deadline(self) -> None:
        """A consecutive group with no window waits for a request outside
        it whose deadline falls while the group would run. A request that
        follows the group's first member cannot be observed before the
        group, so the group begins."""
        config = make_config(HOURS)
        config.observation_groups = ObservationGroups(
            groups=[ObservationGroup(name="c", members=[3, 1], consecutive=True)]
        )
        queue = TargetQueue(config=config, ephem=config.constraint.ephem)
        for obsid in (3, 1):
            queue.add_request(
                make_target(
                    config, obsid, *PATCH[obsid], merit=60, minutes=40, snapshot=20
                )
            )
        outside = make_target(
            config, FILLER, *PATCH[4], merit=50, minutes=10, deadline=T0 + 20 * MIN
        )
        queue.add_request(outside)
        # Not held, the outside request can go first, and the group waits.
        assert "waits for 100" in queue.consecutive_holds(T0)[3]
        assert queue.get(ra=0, dec=0, utime=T0).obsid == FILLER
        outside.observe_after = [3]
        assert queue.order_holds() == {
            FILLER: f"{FILLER} follows 3, which has not been observed"
        }
        assert queue.consecutive_holds(T0) == {1: "group 'c' observes 3 first"}
        assert queue.get(ra=0, dec=0, utime=T0).obsid == 3


class TestDispatch:
    def test_the_follower_waits_and_other_science_falls_between(self) -> None:
        config = make_config(HOURS)
        ditl = _run(config, _targets(config))
        order = _order(ditl.plan)
        # The filler outranks the first request, so it is observed before
        # it; the follower outranks both and still comes after the first.
        assert order.index(FILLER) < order.index(FIRST) < order.index(SECOND)
        first_end = max(
            float(e.end) for e in ditl.plan if int(e.obsid) == FIRST and e.exposure
        )
        second_begin = min(float(e.begin) for e in ditl.plan if int(e.obsid) == SECOND)
        assert second_begin >= first_end
        assert any(
            "follows 1, which has not been observed" in e.description
            for e in ditl.log.events
        )

    def test_without_the_field_merit_alone_orders_them(self) -> None:
        config = make_config(HOURS)
        targets = _targets(config)
        targets[1].observe_after = []
        assert _order(_run(config, targets).plan)[0] == SECOND

    def test_the_follower_is_not_observed_if_the_first_never_is(self) -> None:
        """The first request's deadline passed before the run began."""
        config = make_config(HOURS)
        ditl = _run(config, _targets(config, deadline=T0 - HOUR))
        order = _order(ditl.plan)
        assert FIRST not in order and SECOND not in order
        assert FILLER in order

    def test_a_too_that_follows_an_unobserved_request_waits_for_it(self) -> None:
        """Admission holds the other targets out by marking them done, which
        does not make the request the ToO follows count as observed: the
        ToO interrupts nothing until that request has used its exposure."""
        config = make_config(HOURS)
        targets = [t for t in _targets(config) if int(t.obsid) != SECOND]
        ditl = create_ditl(config, targets, BEGIN, END)
        assert isinstance(ditl, QueueDITL)
        ditl.step_size = 60
        too = ditl.submit_too(
            obsid=SECOND,
            ra=PATCH[2][0],
            dec=PATCH[2][1],
            merit=1000.0,
            exptime=10 * MIN,
            name="Follower",
            submit_time=T0 + 10 * MIN,
        )
        too.request.observe_after = [FIRST]
        assert ditl.calc()
        first_done = max(
            float(e.collection_end)
            for e in ditl.plan
            if int(e.obsid) == FIRST and e.collection_begin is not None
        )
        assert first_done > T0 + 10 * MIN
        assert min(float(e.begin) for e in ditl.plan if int(e.obsid) == SECOND) >= (
            first_done
        )
        assert not any(
            "TOO interrupt" in e.description and e.time < first_done
            for e in ditl.log.events
        )


class TestPlanners:
    def test_a_planner_refuses_the_setting(self) -> None:
        config = make_config(HOURS)
        with pytest.raises(ValueError, match="observe_after"):
            PriorityScheduler(config, _targets(config), BEGIN, END)

    def test_rolling_replanning_refuses_the_setting(self) -> None:
        config = make_config(HOURS)
        ditl = RollingHorizonDITL(
            config,
            _targets(config),
            begin=BEGIN,
            end=END,
            horizon=timedelta(hours=5),
            replan_interval=timedelta(hours=2),
        )
        ditl.step_size = 60
        with pytest.raises(ValueError, match="observe_after"):
            ditl.calc()
