"""``collect_at_opening`` in every planner kind, in a planned run and in a
rolling run: the request is collecting when its window opens, and the science
before it runs up to the slew to it."""

import pytest

from conops.config import MissionConfig, SchedulerKind, SchedulerMode
from conops.config.observation_groups import ObservationGroup, ObservationGroups
from conops.ditl import DITL, RollingHorizonDITL
from conops.targets import Pointing, visit_windows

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
SLACK = 150 * MIN


def _targets(
    config: MissionConfig,
    ra: float = NEAR,
    *,
    at_opening: bool = True,
    filler_minutes: float = 180,
    openings: tuple[float, ...] = (),
    slack: float = SLACK,
) -> list[Pointing]:
    """A filler of ``filler_minutes`` that ranks first and may be observed
    in snapshots of 10 minutes or more, and a request of 30 minutes at right
    ascension ``ra`` whose window opens an hour into the run. With
    ``openings`` the request has a visit window (a span of time in which one
    visit's collection may begin) of ``slack`` seconds from each of those
    times after the start of the run, in place of an earliest start."""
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
    if openings:
        timed = Pointing(
            config=config,
            obsid=TIMED,
            name=timed.name,
            ra=ra,
            dec=0.0,
            merit=60,
            fom=60,
            ss_max=30 * MIN,
            visit_windows=visit_windows([T0 + at for at in openings], slack),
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


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_visit_collects_at_the_opening_of_its_visit_window(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    config = make_config(HOURS, open_sky=True)
    targets = _targets(config, openings=(OPENING,))
    run = run_kind(config, kind, mode, targets, replan_seconds=REPLAN)
    spans = collection_spans(run, TIMED)
    assert len(spans) == 1
    assert spans[0] == pytest.approx((OPENING, OPENING + 30 * MIN))
    filler = collection_spans(run, FILLER)
    assert _filler_before_opening(run) >= 10 * MIN
    assert all(end <= OPENING or begin >= spans[0][1] for begin, end in filler)
    assert sum(end - begin for begin, end in filler) == pytest.approx(180 * MIN)


@pytest.mark.parametrize("own", ["no_start", "window_open_before_the_run"])
@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_the_request_collects_at_the_opening_of_its_group_window(
    kind: SchedulerKind, mode: SchedulerMode, own: str
) -> None:
    """The request's observation group, which is not consecutive, has a
    window that opens an hour into the run. The request has no earliest
    start of its own, or a visit window that opened before the run began."""
    config = make_config(HOURS, open_sky=True)
    if own == "no_start":
        targets = _targets(config)
        targets[1].earliest_start = None
    else:
        targets = _targets(config, openings=(-10 * MIN,), slack=SLACK + 70 * MIN)
    config.observation_groups = ObservationGroups(
        groups=[
            ObservationGroup(name="bin", members=[TIMED], window_start=T0 + OPENING)
        ]
    )
    run = run_kind(config, kind, mode, targets, replan_seconds=REPLAN)
    spans = collection_spans(run, TIMED)
    assert len(spans) == 1
    assert spans[0] == pytest.approx((OPENING, OPENING + 30 * MIN))
    filler = collection_spans(run, FILLER)
    assert _filler_before_opening(run) >= 10 * MIN
    assert all(end <= OPENING or begin >= spans[0][1] for begin, end in filler)
    assert sum(end - begin for begin, end in filler) == pytest.approx(180 * MIN)
    if isinstance(run, RollingHorizonDITL):
        replans = [record.utime - run.ustart for record in run.replans]
        assert any(0 < at < OPENING for at in replans)


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_each_visit_collects_at_the_opening_of_its_own_visit_window(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """The second window opens after the first visit has been executed, so a
    rolling run plans it again with the first visit already collected."""
    later = 150 * MIN
    config = make_config(HOURS, open_sky=True)
    targets = _targets(
        config, openings=(OPENING, later), slack=60 * MIN, filler_minutes=120
    )
    run = run_kind(config, kind, mode, targets, replan_seconds=REPLAN)
    spans = collection_spans(run, TIMED)
    assert [begin for begin, _ in spans] == pytest.approx([OPENING, later])
    assert [end - begin for begin, end in spans] == pytest.approx([30 * MIN] * 2)
    filler = collection_spans(run, FILLER)
    assert sum(end - begin for begin, end in filler) == pytest.approx(120 * MIN)
    if isinstance(run, RollingHorizonDITL):
        replans = [record.utime - run.ustart for record in run.replans]
        assert any(spans[0][1] <= at < later for at in replans)


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_later_window_is_met_at_its_opening_when_the_first_is_already_open(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """The first window opened before the run began, so its visit is placed
    with the other science; the visit in the second window is not."""
    later = 150 * MIN
    config = make_config(HOURS, open_sky=True)
    targets = _targets(
        config, openings=(-10 * MIN, later), slack=60 * MIN, filler_minutes=120
    )
    run = run_kind(config, kind, mode, targets, replan_seconds=REPLAN)
    spans = collection_spans(run, TIMED)
    assert spans[-1] == pytest.approx((later, later + 30 * MIN))
    assert all(begin <= 50 * MIN for begin, _ in spans[:-1])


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
