"""The linear build-up model: stored momentum that grows at a fixed rate."""

import numpy as np
import pytest

from conops.config import SchedulerMode, StoredMomentumConfig, ThrusterDumpConfig
from conops.ditl import create_ditl

from .test_momentum_dumps import BEGIN, END, HOURS, STEP, _config, _held

INTERVAL = 3600.0
CAPACITY = 1.0
LEVEL = 0.8


@pytest.mark.parametrize("mode", list(SchedulerMode))
def test_dumps_at_the_configured_interval(mode: SchedulerMode) -> None:
    config = _config()
    config.spacecraft_bus.attitude_control.stored_momentum = StoredMomentumConfig(
        linear_buildup_rate_n_m=LEVEL * CAPACITY / INTERVAL,
        capacity_n_m_s=CAPACITY,
        planning_level=LEVEL,
        thruster_dump=ThrusterDumpConfig(duration_seconds=120.0),
    )
    config.scheduler.mode = mode
    ditl = create_ditl(config, [_held(config)], BEGIN, END)
    ditl.step_size = STEP
    assert ditl.calc()
    norm = np.array(ditl.telemetry.housekeeping.stored_momentum_norm_n_m_s, dtype=float)
    dumps = np.flatnonzero(np.diff(norm) < -0.5 * LEVEL * CAPACITY) * STEP
    assert norm.max() < CAPACITY
    # The level is reached every INTERVAL of build-up; a dump holds for 120 s
    # and a planner may place one earlier, never later.
    gaps = np.diff(np.concatenate([[0.0], dumps, [HOURS * 3600.0]]))
    assert len(dumps) >= HOURS - 1
    assert gaps.max() <= INTERVAL + 300.0
    # Before the first dump the norm is the rate times the elapsed time.
    assert norm[180] == pytest.approx(LEVEL * CAPACITY * 180 * STEP / INTERVAL)
