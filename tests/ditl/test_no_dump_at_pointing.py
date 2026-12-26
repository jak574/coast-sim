"""Dispatch takes no thruster dump at the pointing of an observation whose
category refuses one (``ObservationCategory.thruster_dumps_at_pointing``)."""

import numpy as np
import pytest

from conops.common import ACSMode
from conops.config import (
    ActivityAttitude,
    ObservationCategories,
    ObservationCategory,
    ObservationGroup,
    ObservationGroups,
    SchedulerMode,
    StoredMomentumConfig,
    Telescope,
    ThrusterDumpConfig,
)
from conops.ditl import QueueDITL, create_ditl
from conops.targets import Pointing, VisitWindow

from .test_momentum_dumps import BEGIN, END, STEP, _config

CAPACITY = 1.0
LEVEL = 0.5
INTERVAL = 3600.0
"""Seconds of build-up from empty wheels to the planning level; the capacity
is reached in twice as long."""
ELSEWHERE = 100.0
FIELD = 80.0
THIRD = 120.0
"""Right ascensions, in degrees, of three pointings at one declination."""
QUIET = 50
"""The first obsid of the category that takes no dump at its pointing."""


def _run(
    targets: list[tuple[int, float, float]],
    *,
    quiet: bool = True,
    group: list[int] | None = None,
    off_axis: bool = False,
    visit_ra: dict[int, float] | None = None,
    **dump: object,
) -> QueueDITL:
    """Dispatch over ``targets``, each an obsid, an exposure in seconds and a
    right ascension, in the order given, with momentum that builds up at a
    fixed rate. Obsids from ``QUIET`` up are of a category that, with
    ``quiet``, takes no dump at its pointing. With ``off_axis`` the instrument
    is a telescope mounted five degrees off the spacecraft's boresight.
    ``visit_ra`` gives, by obsid, the right ascension of a request's one
    visit where the visit points elsewhere than the request."""
    config = _config()
    if off_axis:
        tilt = np.radians(5.0)
        config.payload.instruments = [
            Telescope(
                name=config.payload.instruments[0].name,
                boresight=(float(np.cos(tilt)), float(np.sin(tilt)), 0.0),
            )
        ]
    # Without the Earth limb every target is visible throughout the run.
    config.constraint.earth_constraint = None
    config.spacecraft_bus.attitude_control.stored_momentum = StoredMomentumConfig(
        linear_buildup_rate_n_m=LEVEL * CAPACITY / INTERVAL,
        capacity_n_m_s=CAPACITY,
        planning_level=LEVEL,
        thruster_dump=ThrusterDumpConfig(
            duration_seconds=120.0,
            **dump,  # type: ignore[arg-type]
        ),
    )
    config.observation_categories = ObservationCategories(
        categories=[
            ObservationCategory(name="Other", obsid_min=1, obsid_max=QUIET),
            ObservationCategory(
                name="Quiet",
                obsid_min=QUIET,
                obsid_max=100,
                thruster_dumps_at_pointing=not quiet,
            ),
        ]
    )
    if group is not None:
        config.observation_groups = ObservationGroups(
            groups=[
                ObservationGroup(
                    name="campaign",
                    members=group,
                    consecutive=True,
                    momentum_dumps_inside=False,
                )
            ]
        )
    pointings = []
    for rank, (obsid, seconds, ra) in enumerate(targets):
        target = Pointing(
            config=config,
            obsid=obsid,
            name=f"Target {obsid}",
            ra=ra,
            dec=-20.0,
            merit=1000.0 - rank,
            ss_min=seconds,
            ss_max=seconds,
        )
        target.exptime = seconds
        if visit_ra and obsid in visit_ra:
            target.visit_windows = [
                VisitWindow(
                    start=BEGIN.timestamp(),
                    deadline=END.timestamp(),
                    ra=visit_ra[obsid],
                    dec=-20.0,
                )
            ]
        pointings.append(target)
    ditl = create_ditl(config, pointings, BEGIN, END)
    assert isinstance(ditl, QueueDITL)
    ditl.step_size = STEP
    assert ditl.calc()
    return ditl


def _dumps(ditl: QueueDITL) -> list[tuple[float, float]]:
    """Each dump fired, as the seconds from the run's start at which it began
    and the right ascension the spacecraft held."""
    firing = np.array(ditl.mode) == ACSMode.DESAT
    begins = np.flatnonzero(firing & ~np.concatenate([[False], firing[:-1]]))
    return [(float(i * STEP), round(float(ditl.ra[i]), 3)) for i in begins]


def _observations(ditl: QueueDITL) -> dict[int, tuple[float, float]]:
    """The begin and end of each target's first observation, in seconds from
    the run's start."""
    start = BEGIN.timestamp()
    spans: dict[int, tuple[float, float]] = {}
    for entry in ditl.plan:
        if not entry.desaturation and entry.obsid not in spans:
            spans[int(entry.obsid)] = (
                float(entry.begin) - start,
                float(entry.end) - start,
            )
    return spans


def _momentum_events(ditl: QueueDITL) -> list[str]:
    return [e.description for e in ditl.log.events if e.event_type == "MOMENTUM"]


CAMPAIGN = [(1, 1200.0, ELSEWHERE), (2, 4000.0, FIELD), (QUIET, 2500.0, FIELD)]
"""A target elsewhere, then a group of a long stare and an observation at
the same pointing whose category takes no dump there. The wheels reach their
capacity during the group's second observation unless they are emptied."""


def test_by_default_the_capacity_dump_is_at_the_pointing_before_the_member() -> None:
    ditl = _run(CAMPAIGN, quiet=False, group=[2, QUIET])
    spans = _observations(ditl)
    between = [
        dump for dump in _dumps(ditl) if spans[2][1] <= dump[0] <= spans[QUIET][0]
    ]
    assert [ra for _, ra in between] == [FIELD]


def test_the_dump_moves_ahead_of_the_slew_to_the_pointing() -> None:
    ditl = _run(CAMPAIGN, group=[2, QUIET])
    spans = _observations(ditl)
    before_field = [dump for dump in _dumps(ditl) if dump[0] <= spans[QUIET][1]]
    # One dump, at the first target's pointing, before the slew to the stare.
    assert len(before_field) == 1
    assert before_field[0][1] == ELSEWHERE
    assert spans[1][1] <= before_field[0][0] < spans[2][0]
    # The second observation follows the stare with no wait for a dump.
    assert spans[QUIET][0] - spans[2][1] <= 2 * STEP
    norm = np.array(ditl.telemetry.housekeeping.stored_momentum_norm_n_m_s, float)
    assert norm[: int(spans[QUIET][1] / STEP)].max() < CAPACITY
    assert any(
        f"by the end of observation {QUIET}, whose category takes no thruster "
        "dump at its pointing: thruster dump before the slew to 2" in description
        for description in _momentum_events(ditl)
    )


def test_the_dump_is_taken_inside_a_group_that_defers_dumps() -> None:
    """The group is under way when the stare is selected, and the dump that
    goes before the slew to it does not wait for the group to end."""
    targets = [(1, 3000.0, ELSEWHERE), (2, 2500.0, FIELD), (QUIET, 2500.0, FIELD)]
    ditl = _run(targets, group=[1, 2, QUIET])
    spans = _observations(ditl)
    dumps = [dump for dump in _dumps(ditl) if dump[0] <= spans[QUIET][1]]
    assert [ra for _, ra in dumps] == [ELSEWHERE]
    assert spans[1][1] <= dumps[0][0] <= spans[1][1] + 3 * STEP
    assert spans[2][0] - spans[1][1] <= 120.0 + 4 * STEP


def test_a_dump_goes_before_the_slew_to_a_single_observation() -> None:
    targets = [(1, 3000.0, ELSEWHERE), (QUIET, 5000.0, FIELD), (2, 300.0, ELSEWHERE)]
    ditl = _run(targets)
    spans = _observations(ditl)
    dumps = _dumps(ditl)
    assert dumps[0][1] == ELSEWHERE
    assert spans[1][1] <= dumps[0][0] < spans[QUIET][0]
    # The observation is whole, and the dump the planning level calls for
    # during it waits until the spacecraft has left its pointing.
    assert spans[QUIET][1] - spans[QUIET][0] >= 5000.0
    assert dumps[1][1] == ELSEWHERE
    assert dumps[1][0] >= spans[2][1]
    assert all(ra != FIELD for _, ra in dumps)


def test_a_dump_at_the_level_waits_for_the_slew_away() -> None:
    targets = [(QUIET, 4000.0, FIELD), (2, 600.0, ELSEWHERE)]
    default = _run(targets, quiet=False)
    assert _dumps(default)[0][1] == FIELD
    ditl = _run(targets)
    spans = _observations(ditl)
    first = _dumps(ditl)[0]
    assert first[1] == ELSEWHERE
    assert first[0] >= spans[2][1]


def test_a_dump_waits_for_the_slew_away_from_where_a_visit_pointed() -> None:
    """The request's one visit points at another right ascension than the
    request itself. The level is reached during the visit, and the dump
    waits for the slew away from where the visit pointed."""
    targets = [(QUIET, 4000.0, ELSEWHERE), (2, 600.0, THIRD)]
    default = _run(targets, quiet=False, visit_ra={QUIET: FIELD})
    assert _dumps(default)[0][1] == FIELD
    ditl = _run(targets, visit_ra={QUIET: FIELD})
    spans = _observations(ditl)
    first = _dumps(ditl)[0]
    assert first[1] == THIRD
    assert first[0] >= spans[2][1]


def test_no_dump_begins_inside_an_interruptible_observation() -> None:
    targets = [(QUIET, 6000.0, FIELD), (2, 600.0, ELSEWHERE)]
    default = _run(targets, quiet=False, inside_interruptible=True)
    assert _dumps(default)[0][1] == FIELD
    ditl = _run(targets, inside_interruptible=True)
    assert _dumps(ditl)[0][1] == ELSEWHERE


def test_no_dump_goes_before_a_slew_from_the_pointing() -> None:
    targets = [(QUIET, 600.0, FIELD), (2, 600.0, ELSEWHERE), (3, 600.0, THIRD)]
    default = _run(targets, quiet=False, before_every_slew=True)
    assert FIELD in [ra for _, ra in _dumps(default)]
    ditl = _run(targets, before_every_slew=True)
    spans = _observations(ditl)
    dumps = _dumps(ditl)
    # A dump before the first slew and before the slew to the last target,
    # and none before the slew that leaves the pointing.
    assert dumps[0][0] < spans[QUIET][0]
    assert not [dump for dump in dumps if spans[QUIET][0] <= dump[0] <= spans[2][0]]
    assert spans[2][1] <= dumps[1][0] < spans[3][0]
    assert all(ra != FIELD for _, ra in dumps)


def test_a_dump_at_the_capacity_is_taken_at_the_pointing_and_logged() -> None:
    """Nothing follows the observation, so the spacecraft stays at its
    pointing until the wheels are full."""
    ditl = _run([(QUIET, 600.0, FIELD)])
    dumps = _dumps(ditl)
    assert dumps and dumps[0][1] == FIELD
    assert dumps[0][0] == pytest.approx(2 * INTERVAL, abs=6 * STEP)
    assert any(
        "emergency thruster dump" in description
        and f"at the pointing of {QUIET}, whose category takes no thruster dump"
        in description
        for description in _momentum_events(ditl)
    )


def test_a_dump_first_that_nothing_prevents_is_logged_with_the_pointing() -> None:
    """The observation that follows does not fit within the capacity from
    the wheels as the first observation leaves them, and it is at the same
    pointing, so the dump cannot fire anywhere else."""
    ditl = _run([(QUIET, 6000.0, FIELD), (2, 2000.0, FIELD)])
    spans = _observations(ditl)
    first = _dumps(ditl)[0]
    assert first[1] == FIELD
    assert spans[QUIET][1] <= first[0] < spans[2][0]
    assert any(
        "thruster dump first, at the pointing of "
        f"{QUIET}, whose category takes no thruster dump there" in description
        for description in _momentum_events(ditl)
    )


def test_a_dump_with_a_fixed_firing_attitude_is_taken_as_without_the_setting() -> None:
    targets = [(QUIET, 4000.0, FIELD), (2, 600.0, ELSEWHERE)]
    firing = ActivityAttitude(kind="fixed", ra_deg=THIRD, dec_deg=-20.0, roll_deg=0.0)
    ditl = _run(targets, attitude=firing)
    spans = _observations(ditl)
    first = _dumps(ditl)[0]
    # The dump follows the observation, after a slew to the firing attitude.
    assert first[1] == THIRD
    assert spans[QUIET][1] <= first[0] < spans[2][0]


@pytest.mark.parametrize("mode", [SchedulerMode.PLANNED, SchedulerMode.ROLLING])
def test_a_planned_run_refuses_the_setting(mode: SchedulerMode) -> None:
    config = _config()
    config.observation_categories = ObservationCategories(
        categories=[
            ObservationCategory(
                name="Quiet", obsid_min=1, obsid_max=2, thruster_dumps_at_pointing=False
            )
        ]
    )
    config.scheduler.mode = mode
    with pytest.raises(ValueError, match="dispatch setting"):
        create_ditl(config, [], BEGIN, END)


def test_the_pointing_is_found_for_an_instrument_mounted_off_the_boresight() -> None:
    """The spacecraft's boresight is then not at the target's coordinates
    while the target is observed, and the dump still waits for the slew away."""
    targets = [(QUIET, 4000.0, FIELD), (2, 600.0, ELSEWHERE)]
    default = _run(targets, quiet=False, off_axis=True)
    assert _dumps(default)[0][0] < _observations(default)[2][0]
    ditl = _run(targets, off_axis=True)
    assert _dumps(ditl)[0][0] >= _observations(ditl)[2][1]


def test_a_dump_needed_at_the_pointing_fires_at_the_next_attitude() -> None:
    """The observation that follows would pass the capacity, so a dump goes
    before it. The spacecraft is at a pointing that takes none, so it slews
    to the next target first and the dump fires there."""
    targets = [(QUIET, 5000.0, FIELD), (2, 5000.0, ELSEWHERE)]
    default = _run(targets, quiet=False)
    assert _dumps(default)[0][1] == FIELD
    ditl = _run(targets)
    spans = _observations(ditl)
    first = _dumps(ditl)[0]
    assert first[1] == ELSEWHERE
    assert spans[QUIET][1] <= first[0] < spans[2][0]
    norm = np.array(ditl.telemetry.housekeeping.stored_momentum_norm_n_m_s, float)
    assert norm.max() < CAPACITY
    assert any(
        "thruster dump first, at the attitude of 2" in description
        for description in _momentum_events(ditl)
    )
