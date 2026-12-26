"""One visit in any one of several windows: a target with
``any_visit_window`` is visited once, inside one of its visit windows, and
its other windows are then dropped."""

from datetime import timedelta

import pytest
from pydantic import ValidationError

from conops import QueueDITL, create_ditl
from conops.config import MissionConfig
from conops.ditl import RollingHorizonDITL
from conops.schedulers import PriorityScheduler
from conops.targets import Pointing, TargetQueue, VisitSeries, visit_windows

from .planning_scenario import BEGIN, HOUR, MIN, PATCH, T0
from .planning_scenario import make_config as _config
from .planning_scenario import make_target as _target

HOURS = 12
STEP = 60
END = BEGIN + timedelta(hours=HOURS)
VISIT = 10
"""Minutes per visit."""
SLACK = 30 * MIN
STARTS = [T0 + 1 * HOUR, T0 + 4 * HOUR, T0 + 7 * HOUR]
WINDOWS = visit_windows(STARTS, SLACK)


def _either(
    config: MissionConfig, windows: list = WINDOWS, *, either: bool = True
) -> Pointing:
    return Pointing(
        config=config,
        obsid=900,
        name="V900",
        ra=PATCH[0][0],
        dec=PATCH[0][1],
        merit=90.0,
        ss_min=VISIT * MIN,
        ss_max=VISIT * MIN,
        visit_windows=list(windows),
        any_visit_window=either,
    )


def _fillers(config: MissionConfig) -> list[Pointing]:
    """Long, lower-merit targets that would otherwise fill the horizon."""
    return [
        _target(config, 1 + k, *PATCH[1 + k], merit=50.0, minutes=180, snapshot=60)
        for k in range(3)
    ]


def _run(config: MissionConfig, targets: list[Pointing]) -> QueueDITL:
    ditl = create_ditl(config, targets, BEGIN, END)
    assert isinstance(ditl, QueueDITL)
    ditl.step_size = STEP
    assert ditl.calc()
    return ditl


def _visits(ditl: QueueDITL) -> list:
    return sorted(
        (e for e in ditl.plan if int(e.obsid) == 900 and e.collection_begin),
        key=lambda e: float(e.begin),
    )


class TestModel:
    def test_the_target_wants_one_visit(self) -> None:
        target = _either(_config(HOURS))
        assert target.visits == 1 and target.visits_wanted == 1
        assert target.exptime == VISIT * MIN
        assert len(target.visit_windows) == 3

    def test_the_flag_round_trips_and_is_left_out_when_unset(self) -> None:
        config = _config(HOURS)
        dumped = _either(config).model_dump(mode="json")
        assert dumped["any_visit_window"] is True
        loaded = Pointing.model_validate(dumped)
        assert loaded.any_visit_window and loaded.visits == 1
        every = Pointing(
            config=config, obsid=1, ra=0.0, dec=0.0, ss_max=600, visit_windows=WINDOWS
        )
        assert every.visits == 3
        assert "any_visit_window" not in every.model_dump(mode="json")

    def test_it_needs_windows_and_no_series(self) -> None:
        config = _config(HOURS)
        with pytest.raises(ValidationError, match="any_visit_window"):
            Pointing(config=config, obsid=1, ra=0.0, dec=0.0, any_visit_window=True)
        with pytest.raises(ValidationError, match="any_visit_window"):
            Pointing(
                config=config,
                obsid=1,
                ra=0.0,
                dec=0.0,
                ss_max=600,
                any_visit_window=True,
                visit_series=VisitSeries(interval_seconds=HOUR, count=2),
            )

    def test_a_visit_in_one_window_drops_the_others(self) -> None:
        target = _either(_config(HOURS))
        assert target.next_visit(T0) == 0
        # The first window closed unvisited: the second is the next.
        missed_first = WINDOWS[0].deadline + 1
        assert target.next_visit(missed_first) == 1
        assert target.window_bounds(missed_first) == (
            WINDOWS[1].start,
            WINDOWS[1].deadline,
        )
        target.record_collection(STARTS[1] + VISIT * MIN, VISIT * MIN, visit=1)
        assert target.visits_done == {1}
        assert target.done and target.exptime == 0
        assert target.next_visit(T0) is None
        assert target.window_bounds(STARTS[2]) == (None, None)

    def test_a_visit_cut_short_leaves_every_open_window(self) -> None:
        target = _either(_config(HOURS))
        cut_at = STARTS[0] + 4 * MIN
        target.record_collection(cut_at, 4 * MIN, visit=0)
        target.record_interruption(cut_at, began=float(STARTS[0]), visit=0)
        assert not target.done and target.visits_done == frozenset()
        assert target.exptime == VISIT * MIN
        assert target.next_visit(cut_at) == 0
        assert target.next_visit(WINDOWS[0].deadline + 1) == 1


class TestQueue:
    def _queue(self) -> tuple[TargetQueue, Pointing]:
        config = _config(HOURS)
        queue = TargetQueue(config=config, ephem=config.constraint.ephem)
        target = queue.add_request(_either(config))
        queue.add(ra=PATCH[1][0], dec=PATCH[1][1], obsid=1, merit=50.0, exptime=HOUR)
        return queue, target

    def test_selected_only_inside_a_window_and_only_once(self) -> None:
        queue, target = self._queue()
        assert target.exptime == VISIT * MIN
        assert queue.get(ra=0, dec=0, utime=T0).obsid == 1
        assert queue.get(ra=0, dec=0, utime=WINDOWS[0].deadline + 60).obsid == 1
        chosen = queue.get(ra=0, dec=0, utime=STARTS[1])
        assert chosen is target and chosen.visit == 1
        target.record_collection(STARTS[1] + VISIT * MIN, VISIT * MIN, visit=1)
        assert queue.get(ra=0, dec=0, utime=STARTS[1] + 15 * MIN).obsid == 1
        assert queue.get(ra=0, dec=0, utime=STARTS[2]).obsid == 1

    def test_time_is_kept_for_the_next_open_window_only(self) -> None:
        queue, target = self._queue()
        allowance = queue._slew_allowance()
        assert allowance is not None
        setup = queue.observation_timing.setup_seconds
        latest = [w.deadline - allowance - setup for w in WINDOWS]
        assert queue.request_openings(T0) == [(latest[0], 90.0, 900)]
        assert queue.request_openings(WINDOWS[0].deadline + 1) == [
            (latest[1], 90.0, 900)
        ]
        target.record_collection(STARTS[1] + VISIT * MIN, VISIT * MIN, visit=1)
        assert queue.request_openings(STARTS[1] + 15 * MIN) == []


class TestDispatch:
    def test_dispatch_visits_once_in_the_first_window(self) -> None:
        config = _config(HOURS)
        target = _either(config)
        ditl = _run(config, [target, *_fillers(config)])
        visits = _visits(ditl)
        assert len(visits) == 1 and visits[0].visit == 0
        begin = float(visits[0].collection_begin)
        assert WINDOWS[0].start <= begin <= WINDOWS[0].deadline
        assert visits[0].exposure == VISIT * MIN
        queued = next(t for t in ditl.queue.targets if int(t.obsid) == 900)
        assert queued.done and queued.visits_done == {0}
        rows = [r for r in ditl.visit_table() if r.obsid == 900]
        assert [r.status for r in rows] == ["complete"]

    def test_every_window_is_visited_without_the_flag(self) -> None:
        config = _config(HOURS)
        target = _either(config, either=False)
        assert target.visits == 3
        assert len(_visits(_run(config, [target, *_fillers(config)]))) == 3

    def test_a_window_passed_unvisited_leaves_the_later_ones(self) -> None:
        """The first window opens before the run does and closes before the
        target can be reached, so the visit is taken in the second."""
        config = _config(HOURS)
        windows = [
            *visit_windows([T0 - 2 * HOUR], HOUR),
            *WINDOWS[1:],
        ]
        ditl = _run(config, [_either(config, windows), *_fillers(config)])
        visits = _visits(ditl)
        assert len(visits) == 1 and visits[0].visit == 1
        begin = float(visits[0].collection_begin)
        assert WINDOWS[1].start <= begin <= WINDOWS[1].deadline
        rows = [r for r in ditl.visit_table() if r.obsid == 900]
        assert [r.status for r in rows] == ["complete"]

    def test_a_visit_cut_short_is_taken_again_in_any_open_window(self) -> None:
        """A target of opportunity cuts the visit in the first window; the
        visit is taken again whole, once, and the target then ends."""
        config = _config(HOURS)
        ditl = create_ditl(config, [_either(config), *_fillers(config)], BEGIN, END)
        assert isinstance(ditl, QueueDITL)
        ditl.step_size = STEP
        cut_at = STARTS[0] + 6 * MIN
        ditl.submit_too(
            obsid=30001,
            ra=PATCH[0][0] + 2.0,
            dec=PATCH[0][1],
            merit=1000.0,
            exptime=5 * MIN,
            deadline=cut_at + 30 * MIN,
            name="Urgent",
            submit_time=cut_at,
        )
        assert ditl.calc()
        visits = _visits(ditl)
        assert len(visits) == 2
        assert 0 < visits[0].exposure < VISIT * MIN
        assert visits[1].exposure == VISIT * MIN
        queued = next(t for t in ditl.queue.targets if int(t.obsid) == 900)
        assert queued.done and len(queued.visits_done) == 1

    def test_a_visit_cut_within_a_step_of_its_end_keeps_the_other_windows(
        self,
    ) -> None:
        """A target of opportunity cuts the visit less than a step before
        its end, and the run ends before the visit is taken again. The
        report counts the visit as complete within its tolerance of one
        step, while dispatch has no whole visit, so the windows left are
        reported as missed."""
        config = _config(HOURS)
        end = BEGIN + timedelta(minutes=95)
        ditl = create_ditl(config, [_either(config), *_fillers(config)], BEGIN, end)
        assert isinstance(ditl, QueueDITL)
        ditl.step_size = STEP
        ditl.submit_too(
            obsid=30001,
            ra=PATCH[0][0] + 2.0,
            dec=PATCH[0][1],
            merit=1000.0,
            exptime=25 * MIN,
            name="Urgent",
            submit_time=STARTS[0] + 12 * MIN,
        )
        assert ditl.calc()
        visits = _visits(ditl)
        assert len(visits) == 1
        assert VISIT * MIN - STEP < visits[0].exposure < VISIT * MIN
        queued = next(t for t in ditl.queue.targets if int(t.obsid) == 900)
        assert not queued.done and queued.visits_done == frozenset()
        rows = [r for r in ditl.visit_table() if r.obsid == 900]
        assert [(r.visit, r.status) for r in rows] == [
            (0, "complete"),
            (1, "missed"),
            (2, "missed"),
        ]

    def test_no_window_met_reports_each_as_missed(self) -> None:
        config = _config(HOURS)
        windows = visit_windows([T0 - 3 * HOUR, T0 - 2 * HOUR], 10 * MIN)
        ditl = _run(config, [_either(config, windows), *_fillers(config)])
        assert _visits(ditl) == []
        rows = [r for r in ditl.visit_table() if r.obsid == 900]
        assert [r.status for r in rows] == ["missed", "missed"]


class TestPlanners:
    def test_a_planner_refuses_the_setting(self) -> None:
        config = _config(HOURS)
        with pytest.raises(ValueError, match="any_visit_window"):
            PriorityScheduler(config, [_either(config)], BEGIN, END)

    def test_rolling_replanning_refuses_the_setting(self) -> None:
        config = _config(HOURS)
        ditl = RollingHorizonDITL(
            config,
            [_either(config), *_fillers(config)],
            begin=BEGIN,
            end=END,
            horizon=timedelta(hours=5),
            replan_interval=timedelta(hours=2),
        )
        ditl.step_size = STEP
        with pytest.raises(ValueError, match="any_visit_window"):
            ditl.calc()
