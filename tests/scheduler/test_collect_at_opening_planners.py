"""``collect_at_opening`` in every planner kind, in a planned run and in a
rolling run: the request is collecting when its window opens, and the science
before it runs up to the slew to it."""

import pytest

from conops.config import MissionConfig, SchedulerKind, SchedulerMode
from conops.ditl import DITL, RollingHorizonDITL
from conops.targets import Pointing

from .planning_scenario import (
    KIND_OPTIONS,
    KIND_PARAMS,
    MIN,
    MODE_PARAMS,
    T0,
    collection_spans,
    make_config,
    make_target,
    planned_run,
    run_kind,
)

HOURS = 4
FILLER, TIMED = 1, 2
OPENING = 60 * MIN
REPLAN = 30 * MIN
NEAR, FAR = 40.0, 140.0


def _targets(
    config: MissionConfig,
    ra: float = NEAR,
    *,
    at_opening: bool = True,
    filler_minutes: float = 180,
) -> list[Pointing]:
    """A filler of ``filler_minutes`` that ranks first and may be observed
    in snapshots of 10 minutes or more, and a request of 30 minutes at right
    ascension ``ra`` whose window opens an hour into the run."""
    filler = make_target(
        config,
        FILLER,
        20.0,
        0.0,
        merit=90,
        minutes=filler_minutes,
        snapshot=filler_minutes,
        ss_min=10,
    )
    timed = make_target(
        config, TIMED, ra, 0.0, merit=60, minutes=30, earliest_start=T0 + OPENING
    )
    timed.collect_at_opening = at_opening
    return [filler, timed]


def _filler_before_opening(run: DITL) -> float:
    return sum(
        min(end, OPENING) - begin
        for begin, end in collection_spans(run, FILLER)
        if begin < OPENING
    )


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_the_request_collects_at_its_opening_behind_a_filler_of_higher_merit(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    config = make_config(HOURS, open_sky=True)
    run = run_kind(config, kind, mode, _targets(config), replan_seconds=REPLAN)
    spans = collection_spans(run, TIMED)
    assert len(spans) == 1
    assert spans[0] == pytest.approx((OPENING, OPENING + 30 * MIN))
    # The filler is observed before the request and again after it.
    filler = collection_spans(run, FILLER)
    assert _filler_before_opening(run) >= 10 * MIN
    assert all(end <= OPENING or begin >= spans[0][1] for begin, end in filler)
    assert sum(end - begin for begin, end in filler) == pytest.approx(180 * MIN)
    if isinstance(run, RollingHorizonDITL):
        # A plan was built while the filler was observed before the opening.
        replans = [record.utime - run.ustart for record in run.replans]
        assert any(0 < at < OPENING for at in replans)


# The MIP-only program gives the filler a stay of whole slots of 15 minutes
# before the opening, the same number with either slew.
_SLOTTED = "the program sizes the stay before the opening in slots of 15 minutes"
SLEW_KINDS = [
    pytest.param(
        kind,
        id=kind.value,
        marks=pytest.mark.xfail(strict=True, reason=_SLOTTED)
        if kind == SchedulerKind.MIP_ONLY
        else (),
    )
    for kind in KIND_OPTIONS
]


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", SLEW_KINDS)
def test_a_shorter_slew_to_the_request_leaves_more_science_before_it(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """The filler has more exposure than the run can hold, so it is observed
    from the start of the run until the slew to the request."""
    before = {}
    for ra in (NEAR, FAR):
        config = make_config(HOURS, open_sky=True)
        targets = _targets(config, ra, filler_minutes=600)
        run = run_kind(config, kind, mode, targets, replan_seconds=REPLAN)
        spans = collection_spans(run, TIMED)
        assert len(spans) == 1
        assert spans[0][0] == pytest.approx(OPENING)
        before[ra] = _filler_before_opening(run)
    assert before[NEAR] > before[FAR] >= 10 * MIN


def test_without_the_setting_the_priority_planner_places_the_filler_first() -> None:
    config = make_config(HOURS, open_sky=True)
    run = planned_run(
        config, SchedulerKind.PRIORITY, _targets(config, at_opening=False)
    )
    filler_end = max(end for _, end in collection_spans(run, FILLER))
    assert collection_spans(run, TIMED)[0][0] >= filler_end > OPENING
