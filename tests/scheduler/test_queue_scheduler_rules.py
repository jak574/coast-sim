"""``QueueScheduler`` over a ``TargetQueue``: the queue's ordering and timing
rules hold in the plan it builds offline."""

from datetime import timedelta

from conops import QueueScheduler
from conops.config import MissionConfig
from conops.config.observation_categories import ObservationCategory
from conops.targets import Plan, Pointing, TargetQueue
from conops.targets.pointing import WaitAfter

from .planning_scenario import BEGIN, make_config, make_target

HOURS = 4
END = BEGIN + timedelta(hours=HOURS)


def _schedule(config: MissionConfig, targets: list[Pointing]) -> Plan:
    queue = TargetQueue(config=config, ephem=config.constraint.ephem)
    for target in targets:
        queue.add_request(target)
    return QueueScheduler(queue, BEGIN, END).schedule()


class TestObserveAfter:
    def test_follower_is_planned_once_its_prerequisite_has_used_its_exposure(
        self,
    ) -> None:
        config = make_config(HOURS, open_sky=True)
        # The prerequisite needs two 20 minute snapshots.
        first = make_target(config, 1, 105.0, 10.0, merit=50, minutes=40, snapshot=20)
        follower = make_target(config, 2, 110.0, 10.0, merit=90)
        follower.observe_after = [1]
        other = make_target(config, 3, 115.0, 10.0, merit=40)

        plan = _schedule(config, [first, follower, other])

        assert [e.obsid for e in plan] == [1, 1, 2, 3]
        assert [e.collection_end - e.collection_begin for e in plan[:2]] == [1200, 1200]
        assert plan[1].begin == plan[0].end
        assert plan[2].begin == plan[1].end
        assert first.exptime == 0 and first.done
        assert follower.exptime == 0 and follower.done

    def test_follower_of_a_request_not_in_the_queue_is_not_planned(self) -> None:
        config = make_config(HOURS, open_sky=True)
        follower = make_target(config, 2, 110.0, 10.0, merit=90)
        follower.observe_after = [99]
        other = make_target(config, 3, 115.0, 10.0, merit=40)

        plan = _schedule(config, [follower, other])

        assert [e.obsid for e in plan] == [3]
        assert follower.exptime == 1200 and not follower.done


class TestWaitAfter:
    def _targets(self, config: MissionConfig, source: int) -> list[Pointing]:
        """A request, one that waits 30 minutes after request ``source``,
        and a 40 minute observation of lower merit."""
        waiting = make_target(config, 2, 110.0, 10.0, merit=80)
        waiting.wait_after = [WaitAfter(request=source, seconds=1800)]
        return [
            make_target(config, 1, 105.0, 10.0, merit=90),
            waiting,
            make_target(config, 3, 115.0, 10.0, merit=40, minutes=40),
        ]

    def test_request_is_planned_after_its_wait(self) -> None:
        config = make_config(HOURS, open_sky=True)

        plan = _schedule(config, self._targets(config, source=1))

        assert [e.obsid for e in plan] == [1, 3, 2]
        assert plan[2].begin >= plan[0].collection_end + 1800

    def test_wait_after_a_category(self) -> None:
        config = make_config(
            HOURS,
            open_sky=True,
            categories=[ObservationCategory(name="bright", obsid_min=1, obsid_max=2)],
        )
        targets = self._targets(config, source=1)
        targets[1].wait_after = [WaitAfter(category="bright", seconds=1800)]

        plan = _schedule(config, targets)

        assert [e.obsid for e in plan] == [1, 3, 2]
        assert plan[2].begin >= plan[0].collection_end + 1800

    def test_source_that_is_never_observed_imposes_no_wait(self) -> None:
        config = make_config(HOURS, open_sky=True)

        plan = _schedule(config, self._targets(config, source=99))

        assert [e.obsid for e in plan] == [1, 2, 3]
        assert plan[1].begin == plan[0].end
