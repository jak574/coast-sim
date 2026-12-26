"""``observe_after`` in every planner kind, in a planned run and in a rolling
run: a request is observed only after the requests it lists have used their
exposure."""

import pytest

from conops.config import MissionConfig, SchedulerKind, SchedulerMode
from conops.ditl import RollingHorizonDITL
from conops.targets import Pointing

from .planning_scenario import (
    KIND_PARAMS,
    MIN,
    MODE_PARAMS,
    T0,
    collection_spans,
    make_config,
    make_target,
    run_kind,
)

HOURS = 4
FIRST, SECOND, FILLER = 1, 2, 3
REPLAN = 20 * MIN


def _targets(config: MissionConfig, follows: int = FIRST) -> list[Pointing]:
    """A request of 40 minutes in snapshots of 20, a request of higher merit
    that follows ``follows``, and a filler ranked between them."""
    first = make_target(config, FIRST, 20.0, 0.0, merit=40, minutes=40, snapshot=20)
    second = make_target(config, SECOND, 40.0, 0.0, merit=95, minutes=20)
    second.observe_after = [follows]
    filler = make_target(config, FILLER, 60.0, 10.0, merit=60, minutes=30)
    return [first, second, filler]


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_follower_begins_after_both_snapshots_of_the_request_it_follows(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    config = make_config(HOURS, open_sky=True)
    run = run_kind(config, kind, mode, _targets(config), replan_seconds=REPLAN)
    first = collection_spans(run, FIRST)
    second = collection_spans(run, SECOND)
    assert len(first) == 2
    assert sum(end - begin for begin, end in first) == pytest.approx(40 * MIN)
    assert len(second) == 1
    assert second[0][1] - second[0][0] == pytest.approx(20 * MIN)
    assert second[0][0] >= max(end for _, end in first)
    if isinstance(run, RollingHorizonDITL):
        # A plan was built with the first request partly observed, and one
        # with it observed and the follower still to come.
        replans = [record.utime - run.ustart for record in run.replans]
        assert any(first[0][0] < at < first[1][1] for at in replans)
        assert any(first[1][1] <= at < second[0][0] for at in replans) or (
            second[0][0] - first[1][1] < REPLAN
        )


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_follower_of_a_request_that_is_not_in_the_run_is_left_out(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    config = make_config(HOURS, open_sky=True)
    targets = _targets(config, follows=99)
    run = run_kind(config, kind, mode, targets, replan_seconds=REPLAN)
    assert collection_spans(run, SECOND) == []
    assert sum(end - begin for begin, end in collection_spans(run, FIRST)) == (
        pytest.approx(40 * MIN)
    )
    assert len(collection_spans(run, FILLER)) == 1


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_follower_of_a_request_that_cannot_finish_is_left_out(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """The request followed must begin by a deadline that has passed when
    the run starts, so none of its exposure is used."""
    config = make_config(HOURS, open_sky=True)
    targets = _targets(config)
    targets[0].deadline = T0 - MIN
    run = run_kind(config, kind, mode, targets, replan_seconds=REPLAN)
    assert collection_spans(run, FIRST) == []
    assert collection_spans(run, SECOND) == []
    assert len(collection_spans(run, FILLER)) == 1
