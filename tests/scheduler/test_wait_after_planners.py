"""``wait_after`` in every planner kind, in a planned run and in a rolling
run: a request begins collecting no sooner than a stated time after the last
end of a request, of an observation category or of a scheduled activity."""

import pytest

from conops.config import (
    Instrument,
    InstrumentMode,
    MissionConfig,
    Payload,
    SchedulerKind,
    SchedulerMode,
)
from conops.config.observation_categories import ObservationCategory
from conops.ditl import DITL, RollingHorizonDITL
from conops.targets import Pointing, ScheduledActivity, WaitAfter

from .planning_scenario import (
    KIND_PARAMS,
    MIN,
    MODE_PARAMS,
    T0,
    collection_spans,
    make_config,
    make_target,
    rolling_run,
    run_kind,
)

HOURS = 4
SOURCE, WAITING, FILLER = 1, 2, 3
WAIT = 30 * MIN
OPENING = 30 * MIN
REPLAN = 30 * MIN
LAMP = "Lamp calibration"
IMAGER, SPECTROGRAPH = "Imager", "Spectrograph"


def _config() -> MissionConfig:
    return make_config(
        HOURS,
        open_sky=True,
        categories=[ObservationCategory(name="Bright", obsid_min=1, obsid_max=2)],
    )


def _targets(config: MissionConfig, *waits: WaitAfter) -> list[Pointing]:
    """A source request that has to begin in the first 15 minutes, a
    request with ``waits`` whose window opens 30 minutes into the run, and
    a filler that ranks last."""
    source = make_target(
        config, SOURCE, 20.0, 0.0, merit=90, minutes=20, deadline=T0 + 15 * MIN
    )
    waiting = make_target(
        config, WAITING, 40.0, 0.0, merit=80, minutes=20, earliest_start=T0 + OPENING
    )
    waiting.wait_after = list(waits)
    filler = make_target(config, FILLER, 60.0, 10.0, merit=30, minutes=30)
    return [source, waiting, filler]


def _only_span(run: DITL, obsid: int) -> tuple[float, float]:
    spans = collection_spans(run, obsid)
    assert len(spans) == 1
    return spans[0]


@pytest.mark.parametrize(
    "wait",
    [
        pytest.param(WaitAfter(request=SOURCE, seconds=WAIT), id="request"),
        pytest.param(WaitAfter(category="Bright", seconds=WAIT), id="category"),
    ],
)
@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_request_begins_a_wait_after_the_source_ends(
    kind: SchedulerKind, mode: SchedulerMode, wait: WaitAfter
) -> None:
    config = _config()
    run = run_kind(config, kind, mode, _targets(config, wait), replan_seconds=REPLAN)
    source_end = _only_span(run, SOURCE)[1]
    begin, end = _only_span(run, WAITING)
    assert end - begin == pytest.approx(20 * MIN)
    # The window opens during the wait, which is what holds the request.
    assert source_end + WAIT > OPENING
    assert begin >= source_end + WAIT
    assert len(collection_spans(run, FILLER)) == 1
    if isinstance(run, RollingHorizonDITL):
        # A plan was built during the wait, from the source's executed end.
        replans = [record.utime - run.ustart for record in run.replans]
        assert any(source_end < at < source_end + WAIT for at in replans)


@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_wait_that_runs_past_the_horizon_holds_in_the_next_plan(
    kind: SchedulerKind,
) -> None:
    """Each plan reaches 40 minutes ahead and a new one is built every 20
    minutes, so the wait ends after the horizon of the plan that observes
    the source."""
    config = _config()
    wait = WaitAfter(request=SOURCE, seconds=WAIT)
    run = rolling_run(
        config,
        kind,
        _targets(config, wait),
        replan_seconds=20 * MIN,
        horizon_seconds=40 * MIN,
    )
    source_end = _only_span(run, SOURCE)[1]
    begin, end = _only_span(run, WAITING)
    assert source_end + WAIT > 40 * MIN
    assert begin >= source_end + WAIT
    assert end - begin == pytest.approx(20 * MIN)


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_source_that_is_not_in_the_run_imposes_no_wait(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    config = _config()
    targets = _targets(
        config,
        WaitAfter(request=99, seconds=2 * WAIT),
        WaitAfter(category="Absent", seconds=2 * WAIT),
        WaitAfter(activity=LAMP, seconds=2 * WAIT),
    )
    targets[1].deadline = T0 + OPENING + MIN
    run = run_kind(config, kind, mode, targets, replan_seconds=REPLAN)
    begin, end = _only_span(run, WAITING)
    assert OPENING <= begin <= OPENING + MIN
    assert end - begin == pytest.approx(20 * MIN)


@pytest.mark.parametrize(
    ("wait", "late"),
    [
        pytest.param(WAIT, 0.0, id="ends-at-the-opening"),
        pytest.param(WAIT + 90.0, 90.0, id="ends-after-the-opening"),
    ],
)
@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_request_collecting_at_its_opening_begins_when_the_wait_ends(
    kind: SchedulerKind, mode: SchedulerMode, wait: float, late: float
) -> None:
    """An activity ends 20 minutes into the run, and the window of a request
    that waits 30 minutes after it opens 50 minutes into the run."""
    config = _config()
    opening = 50 * MIN
    waiting = make_target(
        config,
        WAITING,
        40.0,
        0.0,
        merit=95,
        minutes=20,
        earliest_start=T0 + opening,
        deadline=T0 + opening + 10 * MIN,
    )
    waiting.collect_at_opening = True
    waiting.wait_after = [WaitAfter(activity=LAMP, seconds=wait)]
    lamp = ScheduledActivity(name=LAMP, begin=T0 + 10 * MIN, duration_seconds=10 * MIN)
    run = run_kind(config, kind, mode, [waiting], [lamp], replan_seconds=REPLAN)
    lamp_end = max(float(e.end) for e in run.plan if e.name == LAMP) - run.ustart
    assert lamp_end == 20 * MIN
    begin, end = _only_span(run, WAITING)
    assert begin == pytest.approx(opening + late)
    assert end - begin == pytest.approx(20 * MIN)


def _two_instruments(config: MissionConfig) -> None:
    """Give ``config`` an imager and a spectrograph with a lamp mode."""
    config.payload = Payload(
        instruments=[
            Instrument(
                name=IMAGER,
                modes=[
                    InstrumentMode(name="IDLE", power_w=10.0),
                    InstrumentMode(name="SCIENCE", power_w=20.0),
                ],
            ),
            Instrument(
                name=SPECTROGRAPH,
                modes=[
                    InstrumentMode(name="IDLE", power_w=40.0),
                    InstrumentMode(name="SCIENCE", power_w=50.0),
                    InstrumentMode(name="lamp", power_w=70.0, internal=True),
                ],
            ),
        ]
    )


@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_stretch_of_an_activity_taken_beside_an_observation_counts(
    kind: SchedulerKind,
) -> None:
    """A rolling run takes a lamp calibration beside the filler's observation
    from 10 minutes into the run. Each plan reaches 30 minutes ahead, so the
    request whose window opens an hour into the run is planned once the lamp
    has been taken, and it waits an hour after the lamp's last stretch."""
    config = _config()
    _two_instruments(config)
    opening = 60 * MIN
    wait = 60 * MIN
    waiting = make_target(
        config, WAITING, 40.0, 0.0, merit=95, minutes=20, earliest_start=T0 + opening
    )
    waiting.wait_after = [WaitAfter(activity=LAMP, seconds=wait)]
    filler = make_target(
        config,
        FILLER,
        60.0,
        10.0,
        merit=60,
        minutes=60,
        snapshot=20,
    )
    for target in (waiting, filler):
        target.instrument_modes = {IMAGER: "SCIENCE"}
    lamp = ScheduledActivity(
        name=LAMP,
        begin=T0 + 11 * MIN,
        duration_seconds=10 * MIN,
        slide_seconds=2 * 3600,
        instrument_modes={SPECTROGRAPH: "lamp"},
        for_instrument=SPECTROGRAPH,
        parallel_lead_seconds=MIN,
        parallel_only=True,
    )
    run = rolling_run(
        config,
        kind,
        [waiting, filler],
        [lamp],
        replan_seconds=10 * MIN,
        horizon_seconds=30 * MIN,
    )
    stretches = [
        (float(r["begin"]) - run.ustart, float(r["end"]) - run.ustart)  # type: ignore[arg-type]
        for r in run.parallel_activities
    ]
    assert stretches
    lamp_end = max(end for _, end in stretches)
    begin, end = _only_span(run, WAITING)
    assert lamp_end + wait > opening
    assert begin >= lamp_end + wait
    assert end - begin == pytest.approx(20 * MIN)


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_a_source_is_not_placed_less_than_the_wait_before_the_request(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """The request that waits ranks first and has to begin between 40 and
    45 minutes into the run. The source, 20 minutes long, would fit before it, and would
    then end less than the wait before it."""
    config = _config()
    opening = 40 * MIN
    waiting = make_target(
        config,
        WAITING,
        40.0,
        0.0,
        merit=95,
        minutes=20,
        earliest_start=T0 + opening,
        deadline=T0 + opening + 5 * MIN,
    )
    waiting.wait_after = [WaitAfter(request=SOURCE, seconds=WAIT)]
    source = make_target(config, SOURCE, 20.0, 0.0, merit=50, minutes=20)
    run = run_kind(config, kind, mode, [source, waiting], replan_seconds=REPLAN)
    begin, end = _only_span(run, WAITING)
    assert opening <= begin <= opening + 5 * MIN
    source_begin, source_end = _only_span(run, SOURCE)
    assert source_begin >= end


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_no_stretch_is_taken_inside_the_wait_or_beside_the_request_that_waits(
    kind: SchedulerKind, mode: SchedulerMode
) -> None:
    """A request begins to collect at its opening, an hour into the run, and
    waits 20 minutes after a lamp calibration that may be taken beside
    observations from 30 minutes on. The lamp is begun before the opening
    and stops 20 minutes before it, is not taken beside the request, and
    the rest of its 20 minutes is taken after the request's observation."""
    config = _config()
    _two_instruments(config)
    opening = 60 * MIN
    wait = 20 * MIN
    waiting = make_target(
        config, WAITING, 40.0, 0.0, merit=95, minutes=20, earliest_start=T0 + opening
    )
    waiting.collect_at_opening = True
    waiting.wait_after = [WaitAfter(activity=LAMP, seconds=wait)]
    fillers = [
        make_target(config, FILLER + k, 60.0, 10.0 + 5 * k, merit=60 - k, minutes=20)
        for k in range(6)
    ]
    for target in (waiting, *fillers):
        target.instrument_modes = {IMAGER: "SCIENCE"}
    lamp = ScheduledActivity(
        name=LAMP,
        begin=T0 + 90 * MIN,
        duration_seconds=20 * MIN,
        slide_seconds=2 * 3600,
        instrument_modes={SPECTROGRAPH: "lamp"},
        for_instrument=SPECTROGRAPH,
        parallel_lead_seconds=60 * MIN,
        parallel_only=True,
    )
    run = run_kind(
        config, kind, mode, [waiting, *fillers], [lamp], replan_seconds=10 * MIN
    )
    begin, end = _only_span(run, WAITING)
    assert begin == opening
    stretches = [
        (float(r["begin"]) - run.ustart, float(r["end"]) - run.ustart, r["host_obsid"])
        for r in run.parallel_activities  # type: ignore[arg-type]
    ]
    assert sum(stop - start for start, stop, _ in stretches) == 20 * MIN
    assert WAITING not in {host for _, _, host in stretches}
    assert min(start for start, _, _ in stretches) < begin - wait
    for start, stop, _ in stretches:
        assert stop <= begin - wait or start >= end
