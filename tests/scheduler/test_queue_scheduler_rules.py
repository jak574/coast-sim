"""``QueueScheduler`` over a ``TargetQueue``: the queue's ordering and timing
rules hold in the plan it builds offline."""

from datetime import timedelta

import pytest

from conops import DITL, QueueScheduler, SequentialScheduler
from conops.config import MissionConfig
from conops.config.observation_categories import ObservationCategory
from conops.config.observation_timing import ObservationTiming
from conops.targets import Plan, Pointing, TargetQueue
from conops.targets.pointing import WaitAfter

from .planning_scenario import (
    BEGIN,
    HOUR,
    MIN,
    T0,
    collected_seconds,
    make_config,
    make_target,
    replay,
)

HOURS = 4
END = BEGIN + timedelta(hours=HOURS)
OPENING = T0 + HOUR
STEP = 60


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

    def test_request_is_planned_when_its_wait_passes_with_nothing_else_to_observe(
        self,
    ) -> None:
        config = make_config(HOURS, open_sky=True)

        plan = _schedule(config, self._targets(config, source=1)[:2])

        assert [e.obsid for e in plan] == [1, 2]
        release = plan[0].collection_end + 1800
        # The first dispatch step at or after the end of the wait.
        assert release <= plan[1].begin < release + STEP
        assert (plan[1].begin - T0) % STEP == 0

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


class TestCollectAtOpening:
    """A 30 minute request that has to be collecting when its window opens,
    an hour into the plan."""

    def _request(self, config: MissionConfig, ra: float = 40.0) -> Pointing:
        request = make_target(
            config, 2, ra, 0.0, merit=60, minutes=30, earliest_start=OPENING
        )
        request.collect_at_opening = True
        return request

    def _filler(self, config: MissionConfig) -> Pointing:
        """A 180 minute observation of higher merit that can be cut into
        snapshots of 10 minutes or more."""
        return make_target(
            config, 1, 20.0, 0.0, merit=90, minutes=180, snapshot=180, ss_min=10
        )

    def _collecting(self, run: DITL, obsid: int) -> list[float]:
        return [
            h.timestamp.timestamp()
            for h in run.telemetry.housekeeping
            if h.obsid == obsid and (h.collection_seconds or 0) > 0
        ]

    def test_request_with_nothing_eligible_before_it_is_planned_at_its_opening(
        self,
    ) -> None:
        config = make_config(HOURS, open_sky=True)

        plan = _schedule(config, [self._request(config)])

        (entry,) = plan
        # The slew begins on the last step from which it and the setup end
        # by the opening.
        assert (entry.begin - T0) % STEP == 0
        assert OPENING - STEP < entry.begin + entry.slewtime <= OPENING
        assert (entry.collection_begin, entry.collection_end) == (
            OPENING,
            OPENING + 30 * MIN,
        )
        run = replay(config, plan, end=END, pose=(0.0, 0.0, 0.0))
        assert self._collecting(run, 2)[0] == OPENING
        assert collected_seconds(run, 2) == 30 * MIN

    def test_request_without_the_setting_is_planned_when_its_window_opens(self) -> None:
        config = make_config(HOURS, open_sky=True)
        request = self._request(config)
        request.collect_at_opening = False

        (entry,) = _schedule(config, [request])

        assert entry.begin == OPENING
        assert entry.collection_begin == OPENING + entry.slewtime

    @pytest.mark.parametrize("ra", [40.0, 200.0])
    def test_observation_before_gives_way_and_resumes(self, ra: float) -> None:
        config = make_config(HOURS, open_sky=True)

        plan = _schedule(config, [self._filler(config), self._request(config, ra)])

        assert [e.obsid for e in plan] == [1, 2, 1]
        before, request, after = plan
        assert before.end <= request.begin < before.end + 2 * STEP
        assert request.begin + request.slewtime <= OPENING
        assert (request.collection_begin, request.collection_end) == (
            OPENING,
            OPENING + 30 * MIN,
        )
        assert after.begin == request.end
        run = replay(config, plan, end=END, pose=(0.0, 0.0, 0.0))
        assert self._collecting(run, 2)[0] == OPENING
        assert collected_seconds(run, 2) == 30 * MIN
        assert collected_seconds(run, 1) == 180 * MIN

    def test_shorter_incoming_slew_leaves_more_science_before_the_opening(
        self,
    ) -> None:
        before = {}
        slew = {}
        for case, ra in (("short", 40.0), ("long", 200.0)):
            config = make_config(HOURS, open_sky=True)
            plan = _schedule(config, [self._filler(config), self._request(config, ra)])
            slew[case] = plan[1].slewtime
            assert plan[1].collection_begin == OPENING
            run = replay(config, plan, end=END, pose=(0.0, 0.0, 0.0))
            assert self._collecting(run, 2)[0] == OPENING
            before[case] = sum(
                h.collection_seconds or 0
                for h in run.telemetry.housekeeping
                if h.obsid == 1 and h.timestamp.timestamp() < OPENING
            )
            assert before[case] == plan[0].collection_end - plan[0].collection_begin
        assert slew["short"] < slew["long"]
        assert before["short"] > before["long"]


class TestPlanEnd:
    """A one hour plan over a four hour ephemeris, for a 120 minute request
    cut into snapshots of 10 to 40 minutes."""

    END = BEGIN + timedelta(hours=1)

    def _plan(self, config: MissionConfig, targets: list[Pointing], cls: type) -> Plan:
        if cls is SequentialScheduler:
            return cls(config, targets, BEGIN, self.END).schedule()
        queue = TargetQueue(config=config, ephem=config.constraint.ephem)
        for target in targets:
            queue.add_request(target)
        return cls(queue, BEGIN, self.END).schedule()

    @pytest.mark.parametrize("cls", [QueueScheduler, SequentialScheduler])
    def test_last_snapshot_ends_at_the_plan_end_and_is_charged_as_collected(
        self, cls: type
    ) -> None:
        config = make_config(HOURS, open_sky=True)
        long = make_target(config, 1, 20.0, 0.0, minutes=120, snapshot=40, ss_min=10)

        plan = self._plan(config, [long], cls)

        assert plan[-1].end == T0 + HOUR
        planned = sum(e.collection_seconds_between(e.begin, e.end) for e in plan)
        assert 0 < planned < HOUR
        assert long.exptime == 120 * MIN - planned
        assert not getattr(long, "done", False)

    def test_cleanup_ends_at_the_plan_end(self) -> None:
        config = make_config(HOURS, open_sky=True)
        config.payload.observation_timing = ObservationTiming(
            setup_seconds=60, cleanup_seconds=30, handoff_seconds=0
        )
        long = make_target(config, 1, 20.0, 0.0, minutes=120, snapshot=40, ss_min=10)

        plan = self._plan(config, [long], QueueScheduler)

        assert plan[-1].end == T0 + HOUR
        assert plan[-1].collection_end == T0 + HOUR - 30
        planned = sum(e.collection_end - e.collection_begin for e in plan)
        assert long.exptime == 120 * MIN - planned

    def test_snapshot_whose_minimum_does_not_fit_is_not_planned(self) -> None:
        config = make_config(HOURS, open_sky=True)
        # Two 25 minute snapshots end with less than 10 minutes left; the
        # shorter request of lower merit still fits.
        long = make_target(
            config, 1, 20.0, 0.0, merit=90, minutes=120, snapshot=25, ss_min=10
        )
        short = make_target(config, 2, 21.0, 0.0, merit=40, minutes=3)

        plan = self._plan(config, [long, short], QueueScheduler)

        assert [e.obsid for e in plan] == [1, 1, 2]
        assert plan[-1].end <= T0 + HOUR
        assert long.exptime == 70 * MIN and not long.done
        assert short.exptime == 0 and short.done

    @pytest.mark.parametrize(
        "seconds, ss_min, collected",
        [(5400, 30, 0), (5430, 30, 1800), (5400, 10, 1770)],
    )
    def test_minimum_is_counted_from_the_opening_a_selection_waits_for(
        self, seconds: int, ss_min: int, collected: int
    ) -> None:
        config = make_config(HOURS, open_sky=True)
        # A 30 minute request collected from an opening 30 seconds after a
        # dispatch step, so its slew and setup end before the opening.
        opening = T0 + 3630
        request = make_target(
            config, 1, 40.0, 0.0, minutes=30, ss_min=ss_min, earliest_start=opening
        )
        request.collect_at_opening = True
        queue = TargetQueue(config=config, ephem=config.constraint.ephem)
        queue.add_request(request)
        end = BEGIN + timedelta(seconds=seconds)

        plan = QueueScheduler(queue, BEGIN, end).schedule()

        assert [(e.collection_begin, e.collection_end) for e in plan] == (
            [(opening, opening + collected)] if collected else []
        )
        assert request.exptime == 30 * MIN - collected
        if collected:
            assert plan[0].begin + plan[0].slewtime < opening
            run = replay(config, plan, end=END, pose=(0.0, 0.0, 0.0))
            assert collected_seconds(run, 1) == collected
