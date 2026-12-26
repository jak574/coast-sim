"""The linear build-up model: stored momentum that grows at a fixed rate."""

import numpy as np
import pytest

from conops.config import SchedulerMode, StoredMomentumConfig, ThrusterDumpConfig
from conops.ditl import create_ditl
from conops.targets import Pointing
from conops.targets.sequence import ObservationSequence, SequenceStep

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


@pytest.mark.parametrize("mode", list(SchedulerMode))
def test_a_sequence_step_dumps(mode: SchedulerMode) -> None:
    """A visit whose middle step is a momentum dump empties the wheels at
    that step's end; the level is never reached, so no other dump is called."""
    config = _config()
    rate = 0.5 * CAPACITY / (HOURS * 3600.0)
    config.spacecraft_bus.attitude_control.stored_momentum = StoredMomentumConfig(
        linear_buildup_rate_n_m=rate,
        capacity_n_m_s=CAPACITY,
        thruster_dump=ThrusterDumpConfig(),
    )
    config.scheduler.mode = mode
    target = Pointing(
        config=config,
        obsid=2,
        name="Visit",
        ra=80.0,
        dec=-20.0,
        merit=100.0,
        sequence=ObservationSequence(
            steps=[
                SequenceStep(name="before", duration_seconds=600),
                SequenceStep(
                    name="dump", duration_seconds=120, science=False, momentum_dump=True
                ),
                SequenceStep(name="after", duration_seconds=600),
            ]
        ),
        visits=1,
    )
    ditl = create_ditl(config, [target], BEGIN, END)
    ditl.step_size = STEP
    assert ditl.calc()
    norm = np.array(ditl.telemetry.housekeeping.stored_momentum_norm_n_m_s, dtype=float)
    drops = np.flatnonzero(np.diff(norm) < 0)
    assert len(drops) == 1
    dump = next(e for e in ditl.plan if e.step == "dump")
    assert drops[0] * STEP == pytest.approx(
        float(dump.end) - BEGIN.timestamp(), abs=STEP
    )
    assert norm[drops[0] + 1] == pytest.approx(0.0, abs=2 * rate * STEP)


def test_a_dump_step_collects_no_science() -> None:
    with pytest.raises(ValueError, match="science=False"):
        SequenceStep(name="dump", duration_seconds=120, momentum_dump=True)


@pytest.mark.parametrize("mode", list(SchedulerMode))
def test_a_visit_longer_than_the_wheels_hold_is_observed_with_a_dump_step(
    mode: SchedulerMode,
) -> None:
    """A visit whose loading from empty wheels exceeds the capacity is
    observed whole where a dump step splits it into stretches that each fit."""
    config = _config()
    rate = CAPACITY / 2000.0
    config.spacecraft_bus.attitude_control.stored_momentum = StoredMomentumConfig(
        linear_buildup_rate_n_m=rate,
        capacity_n_m_s=CAPACITY,
        thruster_dump=ThrusterDumpConfig(),
    )
    config.scheduler.mode = mode

    def visit(obsid: int, dump: bool) -> Pointing:
        return Pointing(
            config=config,
            obsid=obsid,
            name=f"Visit {obsid}",
            ra=80.0,
            dec=-20.0,
            merit=100.0,
            sequence=ObservationSequence(
                steps=[
                    SequenceStep(name="before", duration_seconds=1200),
                    SequenceStep(
                        name="dump",
                        duration_seconds=120,
                        science=False,
                        momentum_dump=dump,
                    ),
                    SequenceStep(name="after", duration_seconds=1200),
                ]
            ),
            visits=1,
        )

    # The visit builds up 2520 s x rate = 1.26 of the capacity from empty.
    ditl = create_ditl(config, [visit(2, dump=True)], BEGIN, END)
    ditl.step_size = STEP
    assert ditl.calc()
    steps = [e.step for e in ditl.plan if e.obsid == 2 and e.step is not None]
    assert steps == ["before", "dump", "after"]
    norm = np.array(ditl.telemetry.housekeeping.stored_momentum_norm_n_m_s, dtype=float)
    assert norm.max() < CAPACITY
    after = next(e for e in ditl.plan if e.step == "after")
    index = int((float(after.end) - BEGIN.timestamp()) / STEP)
    drops = np.flatnonzero(np.diff(norm[:index]) < 0)
    dump = next(e for e in ditl.plan if e.step == "dump")
    # The wheels are emptied inside the visit at the dump step's end only.
    inside = drops[drops * STEP >= float(dump.begin) - BEGIN.timestamp()]
    assert len(inside) == 1
    assert inside[0] * STEP == pytest.approx(
        float(dump.end) - BEGIN.timestamp(), abs=STEP
    )

    # Without the dump step the same visit does not fit and is not observed.
    ditl = create_ditl(config, [visit(3, dump=False)], BEGIN, END)
    ditl.step_size = STEP
    assert ditl.calc()
    assert not [e for e in ditl.plan if e.obsid == 3]
