"""``any_visit_window`` in every planner kind: the windows of the target are
alternative placements for its one visit."""

from datetime import timedelta

import pytest

from conops.config import MissionConfig, SchedulerKind, SchedulerMode
from conops.ditl import DITL, RollingHorizonDITL, create_ditl
from conops.targets import PlanEntry, Pointing, TOORequest, visit_windows

from .planning_scenario import (
    BEGIN,
    CONSTRAINED,
    HOUR,
    KIND_PARAMS,
    MIN,
    MODE_PARAMS,
    PATCH,
    T0,
    assert_flew_as_planned,
    collected_seconds,
    make_config,
    make_target,
    run_kind,
    use_kind,
)

HOURS = 6
END = BEGIN + timedelta(hours=HOURS)
VISIT = 10 * MIN
EITHER = 900


def _either(
    config: MissionConfig,
    starts: list[float],
    slack: float,
    *,
    sky: tuple[float, float] = PATCH[0],
    seconds: float = VISIT,
) -> Pointing:
    """One visit of ``seconds``, in any one of the windows that open at
    ``starts`` (seconds after the run's start) for ``slack`` seconds."""
    return Pointing(
        config=config,
        obsid=EITHER,
        name="Either",
        ra=sky[0],
        dec=sky[1],
        merit=90.0,
        ss_min=seconds,
        ss_max=seconds,
        visit_windows=visit_windows([T0 + start for start in starts], slack),
        any_visit_window=True,
    )


def _fillers(config: MissionConfig) -> list[Pointing]:
    """Targets with more exposure than the run has time for, and a merit low
    enough that no half-hour snapshot of one is worth more than the visit."""
    return [
        make_target(
            config, 1 + k, *PATCH[1 + k], merit=10.0 - k, minutes=180, snapshot=30
        )
        for k in range(3)
    ]


def _visits(run: DITL) -> list[PlanEntry]:
    return sorted(
        (e for e in run.plan if e.obsid == EITHER and e.collection_begin is not None),
        key=lambda e: float(e.begin),
    )


def _in_window(entry: PlanEntry, target: Pointing, index: int) -> bool:
    window = target.visit_windows[index]
    assert entry.collection_begin is not None
    return (
        entry.visit == index
        and window.start <= float(entry.collection_begin) <= window.deadline
    )


def _assert_visited(run: DITL, index: int) -> None:
    """A rolling run records collection on its targets: the target is
    finished, with its one visit in window ``index``."""
    if isinstance(run, RollingHorizonDITL):
        flown = next(t for t in run.targets if t.obsid == EITHER)
        assert flown.done and flown.visits_done == {index}


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_the_visit_goes_in_the_second_window_when_the_first_cannot_be_met(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    # This sky is not visible until 28 minutes into the run, so the first
    # window, 5 to 15 minutes in, cannot be met; the second, at 35 to 45
    # minutes, can.
    config = make_config(HOURS)
    target = _either(config, [5 * MIN, 35 * MIN], 10 * MIN, sky=CONSTRAINED[0])
    run = run_kind(
        config,
        kind,
        mode,
        [target, *_fillers(config)],
        end=END,
        replan_seconds=HOUR if mode == SchedulerMode.ROLLING else None,
    )
    (visit,) = _visits(run)
    assert _in_window(visit, target, 1)
    assert collected_seconds(run, EITHER) == pytest.approx(VISIT)
    _assert_visited(run, 1)


# A rolling run whose first plan covers the run and is never replaced flies
# what that plan holds. One that replans 65 minutes in, and every 65 minutes
# after, replans with a visit placed at the first window's opening under way.
_ONE_PLAN = [
    pytest.param(SchedulerMode.PLANNED, None, id="planned"),
    pytest.param(SchedulerMode.ROLLING, None, id="rolling-one-plan"),
    pytest.param(SchedulerMode.ROLLING, 65 * MIN, id="rolling-replanned"),
]


@pytest.mark.parametrize(("mode", "replan_seconds"), _ONE_PLAN)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_one_window_is_used_when_two_can_be_met(
    kind: SchedulerKind, mode: SchedulerMode, replan_seconds: float | None
) -> None:
    config = make_config(HOURS, open_sky=True)
    target = _either(config, [1 * HOUR, 3 * HOUR], 20 * MIN)
    run = run_kind(
        config,
        kind,
        mode,
        [target, *_fillers(config)],
        end=END,
        replan_seconds=replan_seconds,
    )
    (visit,) = _visits(run)
    assert visit.visit in (0, 1) and _in_window(visit, target, visit.visit)
    assert collected_seconds(run, EITHER) == pytest.approx(VISIT)
    _assert_visited(run, visit.visit)
    # The time of the window that was not used went to other science.
    assert collected_seconds(run) > 4 * HOUR


@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_an_interrupted_first_attempt_leaves_the_second_window(
    kind: SchedulerKind,
) -> None:
    config = make_config(HOURS, open_sky=True)
    # A visit of 40 minutes in a window 60 to 65 minutes in, or in one 180
    # to 185 minutes in.
    target = _either(config, [1 * HOUR, 3 * HOUR], 5 * MIN, seconds=40 * MIN)
    # A Target of Opportunity arrives 75 minutes in, while the first attempt
    # is collecting, and must begin by 85 minutes, after that window closed.
    too = TOORequest(
        request=make_target(config, 5000, *PATCH[4], merit=500.0, minutes=20),
        submit_time=T0 + 75 * MIN,
        deadline=T0 + 85 * MIN,
        interrupt=True,
    )
    use_kind(config, kind, SchedulerMode.ROLLING)
    run = create_ditl(config, [target, *_fillers(config)], BEGIN, END)
    assert isinstance(run, RollingHorizonDITL)
    run.submit_too(too)
    assert run.calc()
    assert_flew_as_planned(run)
    first, second = _visits(run)
    assert _in_window(first, target, 0)
    assert first.collection_end is not None
    assert float(first.collection_end) < T0 + 85 * MIN
    assert collected_seconds(run, 5000) == pytest.approx(20 * MIN)
    # The attempt that was cut short did not use up the target's one visit:
    # the second window takes a whole one.
    assert _in_window(second, target, 1)
    assert second.collection_end is not None and second.collection_begin is not None
    assert float(second.collection_end) - float(
        second.collection_begin
    ) == pytest.approx(40 * MIN)
    _assert_visited(run, 1)
