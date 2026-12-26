"""A category that takes no thruster dump at the pointing of its
observations (``ObservationCategory.thruster_dumps_at_pointing``), in every
planner kind, planned and rolling."""

import numpy as np
import pytest

from conops import DITL
from conops.common import ACSMode
from conops.common.vector import angular_separation
from conops.config import (
    MissionConfig,
    ObservationGroup,
    ObservationGroups,
    SchedulerKind,
    SchedulerMode,
)
from conops.config.observation_categories import ObservationCategory
from conops.targets import Pointing, VisitWindow

from .planning_scenario import (
    KIND_PARAMS,
    MIN,
    MODE_PARAMS,
    PATCH,
    T0,
    collection_spans,
    make_target,
    run_kind,
)
from .test_dump_placement_planners import (
    CAPACITY,
    LEVEL,
    STEP,
    dump_config,
    dump_spans,
    stored,
)

FIELD, ELSEWHERE, THIRD = PATCH[0], PATCH[1], PATCH[2]
QUIET = 50
"""The first obsid of the category that takes no dump at its pointing."""


def _config(hours: int = 4, quiet: bool = True, **dump: bool) -> MissionConfig:
    """The wheels reach the planning level an hour after a dump and the
    capacity an hour after that. Obsids from ``QUIET`` up are of a category
    that, with ``quiet``, takes no dump at its pointing."""
    return dump_config(
        hours,
        categories=[
            ObservationCategory(name="Other", obsid_min=1, obsid_max=QUIET),
            ObservationCategory(
                name="Quiet",
                obsid_min=QUIET,
                obsid_max=100,
                thruster_dumps_at_pointing=not quiet,
            ),
        ],
        **dump,
    )


def _target(
    config: MissionConfig,
    obsid: int,
    sky: tuple[float, float],
    minutes: float,
    opens: float | None = None,
) -> Pointing:
    """An observation taken whole, not begun before ``opens`` minutes into
    the run. Each test lists its targets in the order they are observed,
    and :func:`_ranked` gives them merits that fall in that order."""
    return make_target(
        config,
        obsid,
        *sky,
        minutes=minutes,
        earliest_start=None if opens is None else T0 + opens * MIN,
    )


def _ranked(targets: list[Pointing]) -> list[Pointing]:
    for rank, target in enumerate(targets):
        target.merit = target.fom = 95.0 - rank
    return targets


def _run(
    config: MissionConfig,
    kind: SchedulerKind,
    mode: SchedulerMode,
    targets: list[Pointing],
    replan: float,
) -> DITL:
    rolling = mode is SchedulerMode.ROLLING
    return run_kind(
        config, kind, mode, _ranked(targets), replan_seconds=replan if rolling else None
    )


def _fired_at(run: DITL) -> list[tuple[float, tuple[float, float]]]:
    """Each dump the run fired: the seconds after the run's start at which
    it began, and the right ascension and declination held then."""
    firing = np.array(run.mode) == ACSMode.DESAT
    begins = np.flatnonzero(firing & ~np.concatenate([[False], firing[:-1]]))
    return [
        (float(i * run.step_size), (float(run.ra[i]), float(run.dec[i])))
        for i in begins
    ]


def _at(pointing: tuple[float, float], sky: tuple[float, float]) -> bool:
    return angular_separation(*pointing, *sky) <= 1e-3


def _whole(run: DITL, obsid: int, minutes: float) -> tuple[float, float]:
    """The one stretch in which the run collected all of ``obsid``."""
    ((begin, end),) = collection_spans(run, obsid)
    assert end - begin == pytest.approx(minutes * MIN, abs=STEP)
    return begin, end


def test_by_default_the_dump_fires_at_the_pointing() -> None:
    config = _config(quiet=False)
    targets = [
        _target(config, QUIET, FIELD, 70),
        _target(config, 2, ELSEWHERE, 10, opens=72),
    ]
    run = _run(config, SchedulerKind.PRIORITY, SchedulerMode.PLANNED, targets, 0.0)
    assert _at(_fired_at(run)[0][1], FIELD)


@pytest.mark.parametrize(
    "dump", [{}, {"inside_interruptible": True}], ids=["after", "inside"]
)
@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_the_dump_waits_for_the_observation_after_the_pointing(
    kind: SchedulerKind, mode: SchedulerMode, dump: dict[str, bool]
) -> None:
    """The level is reached in the observation at the pointing. The dump
    follows the next observation, elsewhere, and is not begun inside the
    first where dumps may interrupt an observation. A rolling run replans
    after the level is reached."""
    config = _config(**dump)
    targets = [
        _target(config, QUIET, FIELD, 70),
        _target(config, 2, ELSEWHERE, 10, opens=72),
    ]
    run = _run(config, kind, mode, targets, replan=65 * MIN)
    _whole(run, QUIET, 70)
    _, end = _whole(run, 2, 10)
    fired = _fired_at(run)
    assert not [f for f in fired if _at(f[1], FIELD)]
    assert end <= fired[0][0] <= end + 3 * STEP
    assert LEVEL * CAPACITY < stored(run).max() < CAPACITY


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_dump_inside_the_next_observation_is_away_from_the_pointing(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """Ten minutes at the pointing and 80 minutes elsewhere, in which the
    level is reached, with dumps taken inside interruptible observations.
    A planner that plans the first part of the long observation before the
    dump fires the dump at that observation's attitude. One that plans the
    whole observation after the dump would leave the dump at the pointing,
    and moves it. A rolling run replans before the level is reached."""
    config = _config(inside_interruptible=True)
    long = make_target(config, 2, *ELSEWHERE, minutes=80, ss_min=10)
    long.earliest_start = T0 + 12 * MIN
    run = _run(config, kind, mode, [_target(config, QUIET, FIELD, 10), long], 50 * MIN)
    _whole(run, QUIET, 10)
    assert collection_spans(run, 2)
    fired = _fired_at(run)
    assert fired and not [f for f in fired if _at(f[1], FIELD)]
    assert stored(run).max() < CAPACITY


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_visit_pointed_elsewhere_than_its_request_is_at_the_pointing(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """The request's one visit points at another place than the request's
    coordinates. No dump fires there after the visit."""
    config = _config()
    visit = _target(config, QUIET, FIELD, 70)
    visit.visit_windows = [
        VisitWindow(start=T0, deadline=T0 + 240 * MIN, ra=THIRD[0], dec=THIRD[1])
    ]
    targets = [visit, _target(config, 2, ELSEWHERE, 10, opens=72)]
    run = _run(config, kind, mode, targets, replan=65 * MIN)
    _whole(run, QUIET, 70)
    _, end = _whole(run, 2, 10)
    fired = _fired_at(run)
    assert not [f for f in fired if _at(f[1], THIRD) or _at(f[1], FIELD)]
    assert end <= fired[0][0] <= end + 3 * STEP


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_dump_needed_at_the_pointing_fires_at_the_next_attitude(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """The observation that follows the one at the pointing would pass the
    capacity, so the dump cannot wait for it to end. The spacecraft slews
    to the next observation's attitude and the dump fires there. A rolling
    run replans as the first observation ends."""
    config = _config(5)
    targets = [
        _target(config, QUIET, FIELD, 80),
        _target(config, 2, ELSEWHERE, 80, opens=82),
    ]
    run = _run(config, kind, mode, targets, replan=81 * MIN)
    _, first_end = _whole(run, QUIET, 80)
    second_begin, _ = _whole(run, 2, 80)
    fired = _fired_at(run)
    assert not [f for f in fired if _at(f[1], FIELD)]
    assert first_end <= fired[0][0] <= second_begin
    assert _at(fired[0][1], ELSEWHERE)
    assert stored(run).max() < CAPACITY


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_an_earlier_dump_is_taken_before_the_slew_to_the_pointing(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """After 30 minutes elsewhere, 95 minutes at the pointing would pass
    the capacity. The wheels are unloaded before the slew to the pointing,
    and the dump called for at the pointing follows the next observation.
    A rolling run replans at the pointing."""
    config = _config()
    targets = [
        _target(config, 1, ELSEWHERE, 30),
        _target(config, QUIET, FIELD, 95, opens=32),
        _target(config, 2, ELSEWHERE, 10, opens=132),
    ]
    run = _run(config, kind, mode, targets, replan=70 * MIN)
    _, first_end = _whole(run, 1, 30)
    begin, _ = _whole(run, QUIET, 95)
    _, end = _whole(run, 2, 10)
    fired = _fired_at(run)
    assert not [f for f in fired if _at(f[1], FIELD)]
    assert [f[0] for f in fired if f[0] <= end + 3 * STEP] == [
        pytest.approx(first_end, abs=3 * STEP),
        pytest.approx(end, abs=3 * STEP),
    ]
    assert first_end <= fired[0][0] <= begin
    assert stored(run).max() < CAPACITY


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_the_wheels_are_unloaded_before_a_group_whose_second_member_needs_it(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """A consecutive group observes one pointing for 30 minutes and then for
    80 minutes in a category that takes no dump there, after 20 minutes of
    other science and before 10 more. The second member would pass the
    capacity, and no dump
    can go between the members, so the dump goes before the slew to the
    first. A rolling run replans while the first member collects."""
    config = _config()
    config.observation_groups = ObservationGroups(
        groups=[
            ObservationGroup(
                name="campaign",
                members=[3, QUIET],
                consecutive=True,
                window_start=T0 + 25 * MIN,
            )
        ]
    )
    targets = [
        _target(config, 1, ELSEWHERE, 20),
        _target(config, 3, FIELD, 30),
        _target(config, QUIET, FIELD, 80),
        _target(config, 4, ELSEWHERE, 10, opens=140),
    ]
    run = _run(config, kind, mode, targets, replan=40 * MIN)
    _whole(run, 1, 20)
    begin, _ = _whole(run, 3, 30)
    _, end = _whole(run, QUIET, 80)
    _whole(run, 4, 10)
    fired = _fired_at(run)
    assert not [f for f in fired if _at(f[1], FIELD)]
    assert not [d for d in dump_spans(run) if begin < d[1] and d[0] < end]
    assert [f for f in fired if f[0] <= begin]
    assert stored(run, end=end).max() < CAPACITY


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_no_dump_fires_while_the_spacecraft_waits_at_the_pointing(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """Two observations at the pointing end 80 minutes into the run, past
    the level, and the next observation cannot begin for 20 minutes more.
    A rolling run replans as the second ends, so its new plan starts at the
    pointing with the level reached. The dump follows the next observation."""
    config = _config()
    targets = [
        _target(config, QUIET, FIELD, 50),
        _target(config, QUIET + 1, FIELD, 30, opens=50),
        _target(config, 2, ELSEWHERE, 10, opens=100),
    ]
    run = _run(config, kind, mode, targets, replan=82 * MIN)
    _whole(run, QUIET, 50)
    _whole(run, QUIET + 1, 30)
    _, end = _whole(run, 2, 10)
    fired = _fired_at(run)
    assert not [f for f in fired if _at(f[1], FIELD)]
    assert end <= fired[0][0] <= end + 3 * STEP
    assert stored(run).max() < CAPACITY
