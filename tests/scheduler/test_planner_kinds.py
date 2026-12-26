"""Every registered planner kind plans a plain scenario, in both planning
modes, and the run executes the plan it built."""

import pytest

from conops.config import SchedulerKind, SchedulerMode
from conops.ditl import RollingHorizonDITL
from conops.schedulers.registry import SCHEDULERS

from .planning_scenario import (
    KIND_OPTIONS,
    KIND_PARAMS,
    MIN,
    MODE_PARAMS,
    collected_seconds,
    collection_spans,
    make_config,
    patch_targets,
    rolling_run,
    run_kind,
)


def test_the_table_lists_every_registered_kind() -> None:
    assert set(KIND_OPTIONS) == set(SCHEDULERS)


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_open_sky_targets_are_observed_as_planned(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    config = make_config(3, open_sky=True)
    targets = patch_targets(config, 3)
    run = run_kind(config, kind, mode, targets)
    for target in targets:
        assert collected_seconds(run, target.obsid) == 20 * MIN
        ((begin, end),) = collection_spans(run, target.obsid)
        assert end - begin == 20 * MIN


@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_rolling_run_replans_when_asked(kind: SchedulerKind) -> None:
    config = make_config(3, open_sky=True)
    targets = patch_targets(config, 3)
    run = rolling_run(config, kind, targets, replan_seconds=30 * MIN)
    assert isinstance(run, RollingHorizonDITL)
    assert [r.utime - run.ustart for r in run.replans[:2]] == [0, 30 * MIN]
    for target in targets:
        assert collected_seconds(run, target.obsid) == 20 * MIN
