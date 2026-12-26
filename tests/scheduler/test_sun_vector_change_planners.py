"""The planners price the change of the Sun's direction in the body frame
that the slew into a snapshot makes (``sun_vector_change_weight``)."""

import pytest

from conops.common.ephemeris import sun_vector_change_deg
from conops.config import MissionConfig, SchedulerKind, SchedulerMode, TargetConfig
from conops.ditl import DITL, RollingHorizonDITL
from conops.targets import Pointing

from .planning_scenario import (
    KIND_PARAMS,
    MIN,
    MODE_PARAMS,
    T0,
    collected_seconds,
    make_config,
    make_target,
    run_kind,
    science_entries,
)

HOURS = 3
WEIGHT = 0.5
FIRST = 1
# From the first target's attitude the slews to the other two take the same
# time, and the slew to FAR moves the Sun much further in the body frame.
FIRST_SKY, NEAR_SKY, FAR_SKY = (190.0, -10.0), (210.0, 10.0), (120.0, -10.0)
# The two equal targets take obsids 2 and 3 either way round, so that no
# order of the obsids gives the expected plan by itself.
NEAR_OBSIDS = [pytest.param(2, id="near=2"), pytest.param(3, id="near=3")]


def _config(weight: float) -> MissionConfig:
    return make_config(
        HOURS, open_sky=True, weights=TargetConfig(sun_vector_change_weight=weight)
    )


def _targets(config: MissionConfig, near: int) -> list[Pointing]:
    """One target that has to start within ten minutes, so that it is
    observed first, and two of equal merit and length that follow it; the
    one whose slew moves the Sun less has the obsid ``near``."""
    return [
        make_target(config, FIRST, *FIRST_SKY, merit=90, deadline=T0 + 10 * MIN),
        make_target(config, 2, *(NEAR_SKY if near == 2 else FAR_SKY), merit=50),
        make_target(config, 3, *(NEAR_SKY if near == 3 else FAR_SKY), merit=50),
    ]


def _order(run: DITL) -> list[int]:
    return [int(e.obsid) for e in science_entries(run.plan)]


def _slew_into(run: DITL, obsid: int) -> tuple[int, float]:
    """Seconds and degrees of Sun-vector change of the slew into ``obsid``,
    the change worked out from the attitudes the run flew."""
    entries = science_entries(run.plan)
    k = next(i for i, e in enumerate(entries) if e.obsid == obsid)
    before, entry = entries[k - 1], entries[k]
    change = sun_vector_change_deg(
        run.ephem,
        float(entry.begin),
        (before.ra, before.dec, before.roll),
        (entry.ra, entry.dec, entry.roll),
    )
    return int(entry.slewtime), change


@pytest.mark.parametrize("near", NEAR_OBSIDS)
@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_equal_candidates_are_ordered_by_the_smaller_change(
    kind: SchedulerKind, mode: SchedulerMode, near: int
) -> None:
    """In rolling mode a replan every ten minutes plans the two equal
    targets again from the first target's attitude."""
    config = _config(WEIGHT)
    run = run_kind(config, kind, mode, _targets(config, near), replan_seconds=10 * MIN)
    assert _order(run) == [FIRST, near, 5 - near]
    for obsid in (1, 2, 3):
        assert collected_seconds(run, obsid) == 20 * MIN
    # The value frozen onto an entry does not include the price.
    assert [e.merit for e in science_entries(run.plan)] == [90, 50, 50]
    if mode is SchedulerMode.ROLLING:
        assert isinstance(run, RollingHorizonDITL)
        assert len(run.replans) > 2


@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_the_two_slews_take_the_same_time(kind: SchedulerKind) -> None:
    """What the order above rests on: flown after the first target, the two
    slews are as long, and the one to the far target moves the Sun further."""
    slews = {}
    for near in (2, 3):
        config = _config(0.0)
        targets = [t for t in _targets(config, near) if t.obsid != 3]
        run = run_kind(config, kind, SchedulerMode.PLANNED, targets)
        slews[near] = _slew_into(run, 2)
    (near_seconds, near_change), (far_seconds, far_change) = slews[2], slews[3]
    assert far_seconds == near_seconds
    assert far_change - near_change > 30.0


@pytest.mark.parametrize("mode", MODE_PARAMS)
def test_without_the_weight_the_order_is_the_tie_break(mode: SchedulerMode) -> None:
    """With the weight at zero the priority scheduler's own tie-break
    decides between the equal targets: obsid 2 goes first wherever it is."""
    for near in (2, 3):
        config = _config(0.0)
        run = run_kind(
            config,
            SchedulerKind.PRIORITY,
            mode,
            _targets(config, near),
            replan_seconds=10 * MIN,
        )
        assert _order(run) == [FIRST, 2, 3]
