"""The dispatch merit weight on the change of the Sun's direction in the body
frame that the slew to a candidate makes (``sun_vector_change_weight``)."""

from datetime import timedelta

import pytest

from conops import create_ditl
from conops.common.ephemeris import sun_vector_change_deg
from conops.config import MissionConfig, TargetConfig
from conops.ditl.queue_ditl import QueueDITL
from conops.targets import Pointing

from .planning_scenario import BEGIN, T0
from .planning_scenario import make_config as _config

HOURS = 4
END = BEGIN + timedelta(hours=HOURS)
STEP = 60
WEIGHT = 1.0


def _targets(config: MissionConfig) -> list[Pointing]:
    """Two targets a similar slew away from the first attitude. The slew to
    the second, which has the higher merit, moves the Sun further in the
    body frame."""
    assert config.constraint.ephem is not None
    sun_ra = float(config.constraint.ephem.sun_ra_deg[0])
    pointings = []
    for obsid, (ra, dec, merit) in enumerate(
        (((sun_ra + 90.0) % 360.0, 0.0, 50), ((sun_ra + 150.0) % 360.0, 20.0, 51)),
        start=1,
    ):
        target = Pointing(
            ra=ra, dec=dec, obsid=obsid, exptime=1200, name=f"T{obsid}", merit=merit
        )
        target.config = config
        target.constraint = config.constraint
        target.ephem = config.constraint.ephem
        target.acs_config = config.spacecraft_bus.attitude_control
        pointings.append(target)
    return pointings


def _ditl(weight: float) -> QueueDITL:
    config = _config(
        HOURS, open_sky=True, weights=TargetConfig(sun_vector_change_weight=weight)
    )
    ditl = create_ditl(config, _targets(config), BEGIN, END)
    assert isinstance(ditl, QueueDITL)
    ditl.step_size = STEP
    return ditl


def test_estimate_gives_the_change_without_a_settling_table() -> None:
    ditl = _ditl(WEIGHT)
    assert not ditl.config.spacecraft_bus.attitude_control.thermal_settling
    start = (ditl.acs.ra, ditl.acs.dec, ditl.acs.roll)
    for target in _targets(ditl.config):
        estimate = ditl._estimate_ppt_slew(target, T0)
        assert estimate.instrument_roll is not None
        expected = sun_vector_change_deg(
            ditl.ephem,
            ditl._ppt_slew_execution_time(T0),
            start,
            (target.ra, target.dec, estimate.instrument_roll),
        )
        assert expected > 1.0
        assert estimate.sun_vector_change_deg == pytest.approx(expected)
    # Without the weight the change is not worked out.
    unweighted = _ditl(0.0)
    for target in _targets(unweighted.config):
        assert unweighted._estimate_ppt_slew(target, T0).sun_vector_change_deg == 0.0


def test_dispatch_prefers_the_slew_that_moves_the_sun_less() -> None:
    weighted = _ditl(WEIGHT)
    first, second = (
        weighted._estimate_ppt_slew(target, T0).sun_vector_change_deg
        for target in _targets(weighted.config)
    )
    # The difference in the penalty is larger than the one point of merit.
    assert WEIGHT * (second - first) > 10.0

    unweighted = _ditl(0.0)
    assert unweighted.calc()
    assert [e.obsid for e in unweighted.plan if e.obsid in (1, 2)][0] == 2

    assert weighted.calc()
    science = [e for e in weighted.plan if e.obsid in (1, 2)]
    assert science[0].obsid == 1
    breakdown = science[0].merit_breakdown
    assert breakdown is not None
    assert breakdown.sun_vector_change == pytest.approx(-WEIGHT * first, abs=1.0)
    assert breakdown.score == pytest.approx(50.0 + breakdown.sun_vector_change)
    # The value frozen onto the entry does not include the cost term.
    assert science[0].merit == 50
    selected = [
        event.description
        for event in weighted.log.events
        if event.description.startswith("Selected 1:")
    ]
    assert "sun_vector_change=-" in selected[0]
