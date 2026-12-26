"""``QueueScheduler`` over a ``TargetQueue``: the queue's ordering and timing
rules hold in the plan it builds offline."""

from datetime import timedelta

from conops import QueueScheduler
from conops.config import MissionConfig
from conops.targets import Plan, Pointing, TargetQueue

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
