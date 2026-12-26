"""The time dispatch keeps before a request that collects at its opening
(``Pointing.collect_at_opening``): the slew that is flown, a thruster dump
where one may be taken, and the visibility the request needs."""

from collections.abc import Callable
from datetime import timedelta
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import rust_ephem

from conops import QueueDITL
from conops.common.enums import SlewAlgorithm
from conops.config import (
    ActivityAttitude,
    AttitudeControlSystem,
    Battery,
    GroundStationRegistry,
    MissionConfig,
    ObservationTiming,
    RadiatorConfiguration,
    SolarPanelSet,
    SpacecraftBus,
    StarTrackerConfiguration,
    StoredMomentumConfig,
    ThrusterDumpConfig,
)
from conops.targets.target_queue import TargetQueue
from scripts.check_default_plan_output import (
    SCENARIO_BEGIN,
    DeterministicConstraint,
    DeterministicEphemeris,
)

BEGIN = SCENARIO_BEGIN.timestamp()
HOUR = 3600
STEP = 60
OPENING = BEGIN + HOUR
FILLER, TIMED = 12, 13
"""The obsids of the long observation and of the request that follows it."""


def _build(
    *,
    separation: float = 20.0,
    exposure: float = HOUR // 2,
    setup: float = 0.0,
    momentum: StoredMomentumConfig | None = None,
    algorithm: SlewAlgorithm | None = None,
    prepare: Callable[[QueueDITL], None] | None = None,
) -> QueueDITL:
    """A dispatch run of a long low-merit observation and, ``separation``
    degrees from it, a request that collects at its opening an hour in."""
    end = SCENARIO_BEGIN + timedelta(hours=5)
    ephem = DeterministicEphemeris(SCENARIO_BEGIN, end, step_size_seconds=STEP)
    acs = AttitudeControlSystem(
        max_slew_rate=1.0, slew_acceleration=0.5, settle_time=10.0
    )
    if algorithm is not None:
        acs.slew_algorithm = algorithm
    if momentum is not None:
        acs.stored_momentum = momentum
    config = MissionConfig(
        constraint=DeterministicConstraint(),
        ground_stations=GroundStationRegistry(stations=[]),
        solar_panel=SolarPanelSet(panels=[]),
        battery=Battery(watthour=100_000.0),
        spacecraft_bus=SpacecraftBus(
            inertia_tensor_body_kg_m2=np.diag([1000.0, 1200.0, 800.0]),
            attitude_control=acs,
            star_trackers=StarTrackerConfiguration(
                star_trackers=[], min_functional_trackers=0, modes_require_lock=[]
            ),
            radiators=RadiatorConfiguration(radiators=[]),
        ),
    )
    config.payload.observation_timing = ObservationTiming(setup_seconds=setup)
    config.constraint.ephem = ephem
    ditl = QueueDITL(config=config, ephem=ephem, begin=SCENARIO_BEGIN, end=end)
    ditl.queue.add(
        obsid=FILLER,
        name="Filler",
        ra=20.0,
        dec=0.0,
        merit=60.0,
        exptime=3 * HOUR,
        ss_min=600,
        ss_max=3 * HOUR,
    )
    ditl.queue.add(
        obsid=TIMED,
        name="Timed",
        ra=20.0 + separation,
        dec=0.0,
        merit=90.0,
        exptime=exposure,
        ss_min=exposure,
        ss_max=exposure,
        earliest_start=OPENING,
        collect_at_opening=True,
    )
    if prepare is not None:
        prepare(ditl)
    return ditl


def _run(**scenario: Any) -> QueueDITL:
    ditl = _build(**scenario)
    provenance = {"ut1": {"available": False}, "polar_motion": {"available": False}}
    with patch.object(rust_ephem, "get_eop_provenance", lambda: provenance):
        assert ditl.calc()
    return ditl


def _entry(ditl: QueueDITL, obsid: int):  # type: ignore[no-untyped-def]
    return next(e for e in ditl.plan if e.obsid == obsid)


def _idle_before_slew(ditl: QueueDITL) -> float:
    """Seconds between the end of the observation before the timed request
    and the start of the slew to it."""
    return float(_entry(ditl, TIMED).begin - _entry(ditl, FILLER).end)


def _bound_only(ditl: QueueDITL) -> None:
    """Leave dispatch without an estimate of the slew between two targets."""
    ditl.queue.slew_seconds_between = None


def _visible_from(seconds: float) -> Callable[[QueueDITL], None]:
    """Make the timed request visible from ``seconds`` into the run."""

    def prepare(ditl: QueueDITL) -> None:
        timed = next(t for t in ditl.queue.targets if t.obsid == TIMED)
        timed.windows = [[BEGIN + seconds, timed.windows[-1][1]]]

    return prepare


def _dumps(**placement: Any) -> StoredMomentumConfig:
    """Momentum that reaches the planning level 75 minutes from empty
    wheels, with a two-minute thruster dump."""
    return StoredMomentumConfig(
        linear_buildup_rate_n_m=0.5 / 4500.0,
        capacity_n_m_s=1.0,
        planning_level=0.5,
        thruster_dump=ThrusterDumpConfig(duration_seconds=120.0, **placement),
    )


TWO_LEG = {"algorithm": SlewAlgorithm.SUN_LINE_TWO_LEG, "separation": 60.0}


@pytest.mark.parametrize("scenario", [{}, {"setup": 120.0}, TWO_LEG])
def test_the_observation_before_runs_until_the_flown_slew_has_to_begin(
    scenario: dict[str, Any],
) -> None:
    ditl = _run(**scenario)
    timed = _entry(ditl, TIMED)
    assert timed.collection_begin == OPENING
    assert _idle_before_slew(ditl) < 2 * STEP
    # The request arrives and finishes its setup within two steps of the opening.
    ready = timed.begin + timed.slewtime + scenario.get("setup", 0.0)
    assert OPENING - 2 * STEP < ready <= OPENING

    # With the longest slew of the configuration kept instead, the spacecraft
    # is idle for the difference between that slew and the one it flies.
    bound = _run(**scenario, prepare=_bound_only)
    allowance = bound.queue._slew_allowance()
    assert allowance is not None
    assert _entry(bound, TIMED).collection_begin == OPENING
    assert _entry(bound, FILLER).end == pytest.approx(
        OPENING - allowance - scenario.get("setup", 0.0), abs=1e-6
    )
    assert _idle_before_slew(bound) > allowance - STEP - timed.slewtime - STEP
    assert _idle_before_slew(bound) > 2 * STEP
    assert _entry(ditl, FILLER).exposure > _entry(bound, FILLER).exposure


def test_the_cut_is_the_estimated_slew_a_step_and_the_setup_before_the_opening() -> (
    None
):
    ditl = _build(setup=120.0)
    queue = ditl.queue
    assert isinstance(queue, TargetQueue)
    filler = next(t for t in queue.targets if t.obsid == FILLER)
    allowance = queue._slew_allowance()
    assert allowance is not None
    end = BEGIN + 5 * HOUR

    asked: list[tuple[int, int, float]] = []

    def estimate(origin: Any, target: Any, utime: float) -> float | None:
        asked.append((origin.obsid, target.obsid, utime))
        return 100.0

    queue.slew_seconds_between = estimate
    cut = queue.request_cut(filler, queue.request_openings(BEGIN), end)
    # 100 s of slew, a 60 s step and 120 s of setup, taken back to a step.
    assert cut == (OPENING - 300.0, TIMED)
    assert asked == [(FILLER, TIMED, OPENING)]

    # No estimate, or one longer than the longest slew: the longest slew.
    bound = (OPENING - allowance - 120.0, TIMED)
    for seconds in (None, 10 * allowance):
        queue.slew_seconds_between = lambda *_, seconds=seconds: seconds
        assert queue.request_cut(filler, queue.request_openings(BEGIN), end) == bound
    queue.slew_seconds_between = None
    assert queue.request_cut(filler, queue.request_openings(BEGIN), end) == bound


def test_the_time_of_a_dump_is_kept_where_the_spacecraft_has_thrusters() -> None:
    """The planning level is reached during the observation before the
    request, so a dump follows that observation and precedes the slew."""
    momentum = _dumps()
    momentum.linear_buildup_rate_n_m = 0.5 / 3000.0
    ditl = _run(momentum=momentum, **TWO_LEG)
    timed = _entry(ditl, TIMED)
    dump = next(e for e in ditl.plan if e.desaturation)
    assert _entry(ditl, FILLER).end <= dump.begin < dump.end <= timed.begin
    assert timed.collection_begin == OPENING
    # The observation before still ends later than the longest slew requires.
    allowance = ditl.queue._slew_allowance()
    assert allowance is not None
    assert _entry(ditl, FILLER).end > OPENING - allowance


def test_the_time_of_a_dump_is_kept_before_a_slew_near_the_longest() -> None:
    """The slew of 160 degrees takes nearly as long as the longest slew of
    the configuration, and the observation before ends a dump earlier than
    that longest slew requires."""
    momentum = _dumps()
    momentum.linear_buildup_rate_n_m = 0.5 / 3000.0
    ditl = _run(momentum=momentum, separation=160.0)
    timed = _entry(ditl, TIMED)
    dump = next(e for e in ditl.plan if e.desaturation)
    assert _entry(ditl, FILLER).end <= dump.begin < dump.end <= timed.begin
    assert timed.collection_begin == OPENING
    allowance = ditl.queue._slew_allowance()
    assert allowance is not None
    assert _entry(ditl, FILLER).end < OPENING - allowance


def test_a_dump_at_a_fixed_attitude_keeps_the_longest_slew() -> None:
    """The slew to the request would start from the firing attitude."""
    firing = ActivityAttitude(kind="fixed", ra_deg=200.0, dec_deg=0.0, roll_deg=0.0)
    momentum = _dumps(attitude=firing)
    ditl = _run(momentum=momentum)
    allowance = ditl.queue._slew_allowance()
    assert allowance is not None
    assert _entry(ditl, FILLER).end == pytest.approx(OPENING - allowance, abs=1e-6)
    assert _entry(ditl, TIMED).collection_begin == OPENING


def test_a_dump_before_the_request_leaves_it_collecting_at_its_opening() -> None:
    """With ``before_observation`` the forecast over the request calls for
    a dump before it, and the time kept before the opening covers the dump
    (``TargetQueue._dump_lead``)."""
    ditl = _run(momentum=_dumps(before_observation=True))
    timed = _entry(ditl, TIMED)
    dump = next(e for e in ditl.plan if e.desaturation)
    assert _entry(ditl, FILLER).end <= dump.begin < dump.end <= timed.begin
    assert timed.collection_begin == OPENING
    assert any(
        f"during observation {TIMED}: thruster dump first" in event.description
        for event in ditl.log.events
    )

    # Without the dump's time the request is selected a slew before its
    # opening, the dump is taken then, and the opening is missed.
    with patch.object(TargetQueue, "_dump_lead", lambda self: 0.0):
        late = _run(momentum=_dumps(before_observation=True))
    assert _entry(late, TIMED).collection_begin >= OPENING + 120.0


@pytest.mark.parametrize("visible", [3450.0, 3470.0])
def test_a_request_visible_by_its_setup_is_observed_at_its_opening(
    visible: float,
) -> None:
    """With 120 s of setup the slew begins 3420 s into the run and ends at
    3456 s, and the setup begins at 3480 s. The request becomes visible
    during the slew, or between the slew's end and the setup."""
    ditl = _run(setup=120.0, prepare=_visible_from(visible))
    timed = _entry(ditl, TIMED)
    assert timed.begin == BEGIN + 3420.0
    assert timed.begin + timed.slewtime == BEGIN + 3456.0
    assert timed.collection_begin == OPENING
    assert timed.exposure == HOUR // 2


def test_a_request_not_visible_by_its_setup_is_not_selected_ahead() -> None:
    """Visible from 20 s after its setup would begin: it cannot finish its
    setup by the opening, and is selected once it is visible."""
    ditl = _run(setup=120.0, prepare=_visible_from(3500.0))
    timed = _entry(ditl, TIMED)
    assert timed.begin >= BEGIN + 3500.0
    assert timed.collection_begin > OPENING


def test_a_request_visible_after_its_opening_is_not_selected_before_it() -> None:
    visible = HOUR + 300.0
    ditl = _run(setup=120.0, prepare=_visible_from(visible))
    timed = _entry(ditl, TIMED)
    assert timed.begin >= OPENING
    assert timed.collection_begin >= BEGIN + visible
    selected = [
        event.time
        for event in ditl.log.events
        if event.description.startswith(f"Selected {TIMED}:")
    ]
    assert selected and min(selected) >= OPENING
