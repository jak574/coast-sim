"""The MIP schedulers' program can value the data the contacts of its horizon
take off a recorder (``downlink_weight``), and not hold the recorder to its
limit only."""

from datetime import timedelta

import pytest

pytest.importorskip("ortools")

from conops import create_ditl  # noqa: E402
from conops.schedulers import MipOnlyScheduler  # noqa: E402
from conops.targets import Plan  # noqa: E402

from .planning_scenario import BEGIN  # noqa: E402
from .test_continuous_contact import (  # noqa: E402
    HIGH_RATE,
    HOURS,
    LOW_RATE,
    STEP,
    _data_target,
    _recorder_config,
)

END = BEGIN + timedelta(hours=HOURS)
FILLS, ADDS_LITTLE = 1, 2


def _planned(weight: float) -> tuple[MipOnlyScheduler, Plan]:
    """Science that adds little data is worth more and could take the whole
    horizon; science that fills the recorder is worth less."""
    config = _recorder_config()
    targets = [
        _data_target(
            config, FILLS, 105.0, 10.0, HIGH_RATE, merit=50, minutes=120, snapshot=20
        ),
        _data_target(
            config,
            ADDS_LITTLE,
            110.0,
            10.0,
            LOW_RATE / 10,
            merit=60,
            minutes=1000,
            snapshot=20,
        ),
    ]
    ditl = create_ditl(config, targets, BEGIN, END)
    planner = MipOnlyScheduler(
        config,
        targets,
        BEGIN,
        END,
        step_size=STEP,
        coverage=ditl.coverage,
        solver="scip",
        solver_time_limit=20.0,
        downlink_weight=weight,
    )
    return planner, planner.schedule()


def _seconds(plan: Plan, obsid: int) -> float:
    return sum(
        float(e.collection_end) - float(e.collection_begin)
        for e in plan
        if e.obsid == obsid
        and e.collection_begin is not None
        and e.collection_end is not None
    )


def test_without_a_weight_the_recorder_is_a_limit_only() -> None:
    planner, _ = _planned(0.0)
    assert planner.solutions[-1].downlink == 0.0


def test_with_a_weight_more_of_the_science_that_fills_the_recorder_is_planned() -> None:
    _, plain = _planned(0.0)
    planner, weighted = _planned(0.5)
    assert planner.solutions[-1].downlink > 0.0
    assert _seconds(weighted, FILLS) > _seconds(plain, FILLS)
