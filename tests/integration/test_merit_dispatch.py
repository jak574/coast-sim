"""End-to-end dispatch behaviour of the dynamic merit model in QueueDITL."""

from collections.abc import Callable, Sequence
from datetime import timedelta
from unittest.mock import patch

import numpy as np
import pytest
import rust_ephem

from conops import QueueDITL, create_ditl
from conops.common import ObsType
from conops.config import (
    AttitudeControlSystem,
    Battery,
    GroundStationRegistry,
    MissionConfig,
    RadiatorConfiguration,
    SolarPanelSet,
    SpacecraftBus,
    StarTrackerConfiguration,
    TargetConfig,
)
from conops.config.observation_categories import (
    ObservationCategories,
    ObservationCategory,
)
from conops.simulation import SAA
from scripts.check_default_plan_output import (
    SCENARIO_BEGIN,
    DeterministicConstraint,
    DeterministicEphemeris,
)
from tests.scheduler.planning_scenario import PATCH, make_config, make_target

BEGIN = SCENARIO_BEGIN.timestamp()
HOUR = 3600


def _run(
    targets: Sequence[dict[str, float | int | str | None]],
    *,
    weights: TargetConfig | None = None,
    categories: Sequence[ObservationCategory] = (),
    toos: Sequence[dict[str, float | int | str | None]] = (),
    hours: int = 4,
    prepare: Callable[[QueueDITL], None] | None = None,
    step_size: int = 300,
    settle_time: float = 10.0,
) -> QueueDITL:
    """Run QueueDITL over an unconstrained sky with the given requests."""
    end = SCENARIO_BEGIN + timedelta(hours=hours)
    ephem = DeterministicEphemeris(SCENARIO_BEGIN, end, step_size_seconds=step_size)
    config = MissionConfig(
        constraint=DeterministicConstraint(),
        ground_stations=GroundStationRegistry(stations=[]),
        solar_panel=SolarPanelSet(panels=[]),
        battery=Battery(watthour=100_000.0),
        spacecraft_bus=SpacecraftBus(
            attitude_control=AttitudeControlSystem(
                max_slew_rate=1.0, slew_acceleration=0.5, settle_time=settle_time
            ),
            star_trackers=StarTrackerConfiguration(
                star_trackers=[], min_functional_trackers=0, modes_require_lock=[]
            ),
            radiators=RadiatorConfiguration(radiators=[]),
        ),
        targets=weights or TargetConfig(),
        observation_categories=ObservationCategories(categories=list(categories)),
    )
    config.constraint.ephem = ephem
    ditl = QueueDITL(config=config, ephem=ephem, begin=SCENARIO_BEGIN, end=end)
    for target in targets:
        ditl.queue.add(**target)  # type: ignore[arg-type]
    for too in toos:
        ditl.submit_too(**too)  # type: ignore[arg-type]
    if prepare is not None:
        prepare(ditl)
    provenance = {"ut1": {"available": False}, "polar_motion": {"available": False}}
    with patch.object(rust_ephem, "get_eop_provenance", lambda: provenance):
        assert ditl.calc()
    return ditl


def _science_order(ditl: QueueDITL) -> list[int]:
    return [int(e.obsid) for e in ditl.plan if e.obstype == ObsType.AT]


# The trade study's Figure 1: a flexible high-merit request (A) and a lower-merit
# request that must start within half an hour (B).
FLEXIBLE = {
    "obsid": 10,
    "name": "A",
    "ra": 20.0,
    "dec": 0.0,
    "merit": 100.0,
    "exptime": HOUR,
    "ss_min": HOUR,
    "ss_max": HOUR,
}
SHORT_WINDOW = {
    "obsid": 11,
    "name": "B",
    "ra": 40.0,
    "dec": 0.0,
    "merit": 70.0,
    "exptime": HOUR // 2,
    "ss_min": HOUR // 2,
    "ss_max": HOUR // 2,
    "deadline": BEGIN + HOUR // 2,
}


class TestUrgency:
    def test_priority_order_observes_both_in_deadline_order(self) -> None:
        """The flexible request has no deadline, so it gives way to the
        short-window request, whose start has come, and follows it."""
        ditl = _run([FLEXIBLE, SHORT_WINDOW])

        assert _science_order(ditl) == [11, 10]

    def test_urgency_observes_both(self) -> None:
        ditl = _run([FLEXIBLE, SHORT_WINDOW], weights=TargetConfig(urgency_weight=50.0))

        assert _science_order(ditl) == [11, 10]

    def test_plan_entry_carries_the_frozen_value(self) -> None:
        ditl = _run([FLEXIBLE, SHORT_WINDOW], weights=TargetConfig(urgency_weight=50.0))

        first = ditl.plan[0]
        assert first.obsid == 11
        assert first.merit == pytest.approx(120.0)
        assert any(
            event.description.startswith("Selected 11:")
            and "urgency=+50.000" in event.description
            for event in ditl.log.events
        )

    def test_target_is_not_selected_after_its_deadline(self) -> None:
        late = {**SHORT_WINDOW, "deadline": BEGIN - 1}

        ditl = _run([late])

        assert _science_order(ditl) == []

    def test_target_is_not_selected_before_its_earliest_start(self) -> None:
        later = {**FLEXIBLE, "earliest_start": BEGIN + HOUR}

        ditl = _run([later])

        (entry,) = (e for e in ditl.plan if e.obstype == ObsType.AT)
        assert entry.collection_begin >= BEGIN + HOUR


class TestTargetOfOpportunity:
    def test_too_interrupts_and_is_observed_before_its_deadline(self) -> None:
        submit = BEGIN + HOUR // 4
        resumable = {**FLEXIBLE, "ss_min": 300}
        ditl = _run(
            [resumable],
            toos=[
                {
                    "obsid": 30001,
                    "ra": 60.0,
                    "dec": 10.0,
                    "merit": 1000.0,
                    "exptime": 600,
                    "name": "GRB",
                    "submit_time": submit,
                    "deadline": submit + HOUR // 2,
                }
            ],
        )

        too = ditl.too_register[0]
        too_entry = next(e for e in ditl.plan if e.obsid == 30001)
        assert too.executed
        assert submit <= too_entry.collection_begin <= submit + HOUR // 2
        assert _science_order(ditl) == [10, 30001, 10]
        assert any("TOO interrupt: GRB" in e.description for e in ditl.log.events)

    def test_lower_value_too_waits_for_the_current_observation(self) -> None:
        ditl = _run(
            [FLEXIBLE],
            toos=[
                {
                    "obsid": 30001,
                    "ra": 60.0,
                    "dec": 10.0,
                    "merit": 50.0,
                    "exptime": 600,
                    "name": "Low",
                    "submit_time": BEGIN + HOUR // 4,
                }
            ],
        )

        assert _science_order(ditl) == [10, 30001]
        assert not any("TOO interrupt" in e.description for e in ditl.log.events)

    def test_unschedulable_too_does_not_interrupt(self) -> None:
        resumable = {**FLEXIBLE, "ss_min": 300}
        ditl = _run(
            [resumable],
            toos=[
                {
                    "obsid": 30001,
                    "ra": 60.0,
                    "dec": 10.0,
                    "merit": 1000.0,
                    "exptime": 120,  # below the 300 s minimum snapshot
                    "name": "Short",
                    "submit_time": BEGIN + HOUR // 4,
                }
            ],
        )

        assert _science_order(ditl) == [10]
        assert not any("TOO interrupt" in e.description for e in ditl.log.events)

    @pytest.mark.parametrize("higher_first", [True, False])
    def test_simultaneous_toos_pick_the_higher_value(self, higher_first: bool) -> None:
        submit = BEGIN + HOUR // 4
        lower = {
            "obsid": 30001,
            "ra": 60.0,
            "dec": 10.0,
            "merit": 500.0,
            "exptime": 600,
            "name": "Lower",
            "submit_time": submit,
        }
        higher = {
            "obsid": 30002,
            "ra": 80.0,
            "dec": -10.0,
            "merit": 1000.0,
            "exptime": 600,
            "name": "Higher",
            "submit_time": submit,
            "deadline": submit + 200,
        }
        resumable = {**FLEXIBLE, "ss_min": 300}

        ditl = _run(
            [resumable],
            toos=[higher, lower] if higher_first else [lower, higher],
        )

        higher_entry = next(e for e in ditl.plan if e.obsid == 30002)
        assert higher_entry.collection_begin <= submit + 200
        assert _science_order(ditl)[:2] == [10, 30002]


class TestCadenceDispatch:
    def test_cadence_credits_the_end_of_the_collected_interval(self) -> None:
        """A visit ending mid-step must not look a full step older than it is."""
        visit = {
            "ra": 20.0,
            "dec": 0.0,
            "exptime": 900,
            "ss_min": 300,
            "ss_max": 300,
        }
        ditl = _run(
            [
                {**visit, "obsid": 10, "name": "A", "merit": 100.0},
                {**visit, "obsid": 11, "name": "B", "merit": 99.0},
            ],
            weights=TargetConfig(cadence_weight=50.0),
            categories=[
                ObservationCategory(
                    name="Monitor", obsid_min=10, obsid_max=12, cadence_seconds=60
                )
            ],
            hours=1,
            step_size=60,
        )

        assert _science_order(ditl)[:6] == [10, 11, 10, 11, 10, 11]

    @pytest.mark.parametrize("cadence_weight", [0.0, 40.0])
    def test_cadence_weight_spaces_an_outranking_targets_visits(
        self, cadence_weight: float
    ) -> None:
        """On the real orbit, cadence counting spaces three visits a cadence
        apart; without it they run back to back."""
        cadence = 2 * HOUR
        config = make_config(
            6,
            weights=TargetConfig(cadence_weight=cadence_weight),
            categories=[
                ObservationCategory(
                    name="Monitoring", obsid_min=1, obsid_max=2, cadence_seconds=cadence
                )
            ],
        )
        target = make_target(config, 1, *PATCH[0], merit=100, minutes=30, snapshot=10)
        filler = make_target(config, 100, *PATCH[1], merit=10, minutes=300, snapshot=20)
        run = create_ditl(config, [target, filler])
        assert run.calc()
        visits = sorted(
            float(e.collection_begin)
            for e in run.plan
            if int(e.obsid) == 1 and e.collection_begin is not None
        )
        assert len(visits) == 3
        gaps = [b - a for a, b in zip(visits, visits[1:])]
        if cadence_weight:
            assert all(gap >= cadence - 60 for gap in gaps)
            assert any("Searching" in e.description for e in run.log.events)
        else:
            assert all(gap < cadence / 2 for gap in gaps)


def _saa_from_start(saa_end: float) -> Callable[[QueueDITL], None]:
    """Attach an SAA interval that runs from the start of the run to ``saa_end``."""

    def attach(ditl: QueueDITL) -> None:
        saa = SAA()
        saa.ephem = ditl.ephem
        saa.saatimes = np.array([[BEGIN, BEGIN + saa_end]])
        saa.calculated = True
        ditl.acs.saa = saa

    return attach


DEADLINE_TARGET = {
    "obsid": 10,
    "name": "A",
    "ra": 20.0,
    "dec": 0.0,
    "merit": 100.0,
    "exptime": 600,
    "ss_min": 100,
    "ss_max": 600,
}


class TestDeadlineScienceAvailability:
    def test_target_is_skipped_when_saa_delays_science_past_its_deadline(
        self,
    ) -> None:
        """The slew fits the deadline, but science only resumes after SAA exit.

        A 25 s settle ends the slew exactly on the +120 s tick, where the
        spacecraft is at rest inside the SAA and collects nothing until +600 s.
        """
        ditl = _run(
            [{**DEADLINE_TARGET, "deadline": BEGIN + 180}],
            hours=1,
            prepare=_saa_from_start(599),
            step_size=60,
            settle_time=25.0,
        )

        assert _science_order(ditl) == []
        assert any(
            "collection would start" in event.description for event in ditl.log.events
        )

    @pytest.mark.parametrize("saa_end", [60, 90])
    def test_saa_exit_before_mid_step_slew_completion_keeps_the_target(
        self, saa_end: int
    ) -> None:
        """The tick before slew completion is SLEWING, not SAA, so science
        starts mid-step when the slew ends (+105 s), inside the +110 s deadline."""
        ditl = _run(
            [{**DEADLINE_TARGET, "deadline": BEGIN + 110}],
            hours=1,
            prepare=_saa_from_start(saa_end),
            step_size=60,
        )

        assert _science_order(ditl) == [10]
        entry = ditl.plan[0]
        assert entry.collection_begin == pytest.approx(BEGIN + 105)
        first = next(
            hk for hk in ditl.telemetry.housekeeping if hk.collection_seconds > 0
        )
        assert first.timestamp.timestamp() == BEGIN + 60
        assert first.collection_seconds == pytest.approx(15)
        assert ditl.validate_plan_matches_execution() == []


# A long, lower-merit request (C) and a higher-merit request (D) whose window
# opens an hour in and allows ten minutes to start.
LONG = {
    "obsid": 12,
    "name": "C",
    "ra": 20.0,
    "dec": 0.0,
    "merit": 60.0,
    "exptime": 3 * HOUR,
    "ss_min": 600,
    "ss_max": 3 * HOUR,
}
TIMED = {
    "obsid": 13,
    "name": "D",
    "ra": 40.0,
    "dec": 0.0,
    "merit": 90.0,
    "exptime": HOUR // 2,
    "ss_min": HOUR // 2,
    "ss_max": HOUR // 2,
    "earliest_start": BEGIN + HOUR,
    "deadline": BEGIN + HOUR + 600,
}


class TestLookAhead:
    def test_a_long_observation_ends_when_a_higher_merit_window_opens(self) -> None:
        """The timed request's ten minutes of slack are spent on the long
        observation, less a step, a slew and the setup; the request then
        starts within its window."""
        ditl = _run([LONG, TIMED], hours=5)

        assert _science_order(ditl) == [12, 13, 12]
        first, timed = ditl.plan[0], next(e for e in ditl.plan if e.obsid == 13)
        assert first.obsid == 12
        allowance = ditl.queue._slew_allowance()
        assert allowance is not None
        setup = ditl.queue.observation_timing.setup_seconds
        assert BEGIN + HOUR < first.end <= BEGIN + HOUR + 600 - allowance - setup
        assert BEGIN + HOUR <= timed.collection_begin <= BEGIN + HOUR + 600
        assert any(
            e.description.startswith("Snapshot of 12 ends at")
            and e.description.endswith("when request 13 must start")
            for e in ditl.log.events
        )

    def test_a_request_with_slack_lets_the_observation_run_to_its_latest_start(
        self,
    ) -> None:
        """With two hours of slack, the long observation runs on past the
        opening and ends at the request's latest start, less a slew and the
        setup; the request then starts by its deadline."""
        slack = {**TIMED, "deadline": BEGIN + HOUR + 2 * HOUR}

        ditl = _run([LONG, slack], hours=6)

        assert _science_order(ditl) == [12, 13, 12]
        first, timed = ditl.plan[0], next(e for e in ditl.plan if e.obsid == 13)
        assert first.obsid == 12
        allowance = ditl.queue._slew_allowance()
        assert allowance is not None
        setup = ditl.queue.observation_timing.setup_seconds
        latest = BEGIN + 3 * HOUR - allowance - setup
        assert first.end > BEGIN + 2 * HOUR
        assert first.end <= latest
        assert timed.collection_begin <= BEGIN + 3 * HOUR
        # Asked to keep its opening, the request starts there as before.
        kept = {**slack, "protect_opening": True}
        ditl = _run([LONG, kept], hours=6)
        assert _science_order(ditl) == [12, 13, 12]
        assert ditl.plan[0].end <= BEGIN + HOUR
        timed = next(e for e in ditl.plan if e.obsid == 13)
        assert timed.collection_begin <= BEGIN + HOUR + 600

    def test_a_request_without_a_deadline_does_not_shorten_the_observation(
        self,
    ) -> None:
        """Unbounded slack: the request waits for the long observation."""
        open_ended = {**TIMED, "deadline": None}

        ditl = _run([LONG, open_ended], hours=5)

        assert _science_order(ditl) == [12, 13]
        assert ditl.plan[0].end >= BEGIN + 3 * HOUR

    def test_a_lower_merit_window_shortens_an_observation_that_can_wait(
        self,
    ) -> None:
        """Ranked below the long request, the timed one still ends the long
        observation at its latest start, since the long request has no
        deadline and can wait; it is observed and the long one resumes."""
        lower = {**TIMED, "merit": 30.0}

        ditl = _run([LONG, lower], hours=5)

        assert _science_order(ditl) == [12, 13, 12]
        allowance = ditl.queue._slew_allowance()
        assert allowance is not None
        setup = ditl.queue.observation_timing.setup_seconds
        # The long observation ends at the timed request's latest start.
        assert ditl.plan[0].end <= BEGIN + HOUR + 600 - allowance - setup
        timed = next(e for e in ditl.plan if e.obsid == 13)
        assert timed.collection_begin <= BEGIN + HOUR + 600

    def test_a_shorter_candidate_is_preferred_when_the_minimum_does_not_fit(
        self,
    ) -> None:
        """The long request needs an hour at least, which does not fit before
        the window opens half an hour in; a ten-minute request does."""
        hour_min = {**LONG, "ss_min": HOUR}
        soon = {
            **TIMED,
            "earliest_start": BEGIN + HOUR // 2,
            "deadline": BEGIN + HOUR // 2 + 600,
        }
        short = {
            "obsid": 14,
            "name": "E",
            "ra": 30.0,
            "dec": 0.0,
            "merit": 40.0,
            "exptime": 600,
            "ss_min": 600,
            "ss_max": 600,
        }

        ditl = _run([hour_min, soon, short], hours=5)

        assert _science_order(ditl) == [14, 13, 12]
        assert any(
            "passed over: their minimum snapshot does not fit before request 13 must start"
            in e.description
            for e in ditl.log.events
        )


class TestCollectAtOpening:
    """A request with ``collect_at_opening`` is collecting when its window
    opens: dispatch selects it a slew and its setup ahead."""

    OPENING = BEGIN + HOUR
    STEP = 60

    @classmethod
    def _timed(cls, **extra: float | bool | None) -> dict:
        return {**TIMED, "deadline": None, **extra}

    @classmethod
    def _entry(cls, ditl: QueueDITL, obsid: int = 13):  # type: ignore[no-untyped-def]
        return next(e for e in ditl.plan if e.obsid == obsid)

    def test_without_it_collection_begins_a_slew_after_the_opening(self) -> None:
        ditl = _run(
            [LONG, self._timed(protect_opening=True)], hours=5, step_size=self.STEP
        )
        timed = self._entry(ditl)
        assert timed.begin == self.OPENING
        assert timed.collection_begin == self.OPENING + timed.slewtime

    def test_collection_begins_at_the_opening(self) -> None:
        ditl = _run(
            [LONG, self._timed(collect_at_opening=True)], hours=5, step_size=self.STEP
        )
        assert _science_order(ditl) == [12, 13, 12]
        first, timed = ditl.plan[0], self._entry(ditl)
        assert timed.collection_begin == self.OPENING
        # The slew begins on the last step from which it arrives in time.
        arrival = timed.begin + timed.slewtime
        assert arrival <= self.OPENING < arrival + self.STEP
        # The observation before ends the slew allowance before the opening.
        allowance = ditl.queue._slew_allowance()
        assert allowance is not None
        assert first.end == pytest.approx(self.OPENING - allowance)
        # Nothing collects between that end and the timed request.
        collected = [
            hk.timestamp.timestamp()
            for hk in ditl.telemetry.housekeeping
            if hk.collection_seconds
        ]
        assert not any(first.end <= t < self.OPENING - self.STEP for t in collected)
        assert timed.exposure == HOUR // 2

    def test_setup_is_finished_by_the_opening(self) -> None:
        from conops.config import ObservationTiming

        def setup(ditl: QueueDITL) -> None:
            timing = ObservationTiming(setup_seconds=120)
            ditl.config.payload.observation_timing = timing
            ditl.queue.observation_timing = timing

        ditl = _run(
            [LONG, self._timed(collect_at_opening=True)],
            hours=5,
            step_size=self.STEP,
            prepare=setup,
        )
        timed = self._entry(ditl)
        assert timed.collection_begin == self.OPENING
        ready = timed.begin + timed.slewtime + 120
        assert ready <= self.OPENING < ready + self.STEP

    def test_a_deadline_at_the_opening_is_met(self) -> None:
        fixed = self._timed(collect_at_opening=True, deadline=self.OPENING)
        ditl = _run([LONG, fixed], hours=5, step_size=self.STEP)
        assert self._entry(ditl).collection_begin == self.OPENING
        # Without the setting the request cannot begin by such a deadline.
        late = _run(
            [LONG, self._timed(deadline=self.OPENING)], hours=5, step_size=self.STEP
        )
        assert 13 not in _science_order(late)

    def test_a_visit_window_opens_the_same_way(self) -> None:
        from conops.targets import VisitWindow

        visit = {
            k: v for k, v in TIMED.items() if k not in ("earliest_start", "deadline")
        }
        visit["exptime"] = None
        windows = [VisitWindow(start=self.OPENING, deadline=self.OPENING + 600)]
        ditl = _run(
            [LONG, {**visit, "visit_windows": windows, "collect_at_opening": True}],
            hours=5,
            step_size=self.STEP,
        )
        assert self._entry(ditl).collection_begin == self.OPENING

    def test_a_group_window_opens_the_same_way(self) -> None:
        from conops.config import ObservationGroup, ObservationGroups

        def group(ditl: QueueDITL) -> None:
            ditl.config.observation_groups = ObservationGroups(
                groups=[
                    ObservationGroup(name="g", members=[13], window_start=self.OPENING)
                ]
            )
            ditl.queue.merit_model.groups = ditl.config.observation_groups

        member = self._timed(collect_at_opening=True, earliest_start=None)
        ditl = _run([LONG, member], hours=5, step_size=self.STEP, prepare=group)
        assert self._entry(ditl).collection_begin == self.OPENING

    def test_the_setting_is_saved_and_passed_to_a_visit(self) -> None:
        from conops.targets import Pointing, VisitWindow

        ditl = _run([LONG], hours=1)
        target = Pointing(
            config=ditl.config,
            obsid=13,
            ra=40.0,
            dec=0.0,
            ss_min=600,
            ss_max=600,
            visit_windows=[
                VisitWindow(
                    start=self.OPENING, deadline=self.OPENING + 600, ra=41.0, dec=0.0
                )
            ],
            collect_at_opening=True,
        )
        assert target.visit_pointing(0).collect_at_opening is True
        dumped = target.model_dump(mode="json")
        assert dumped["collect_at_opening"] is True
        assert "collect_at_opening" not in ditl.queue.targets[0].model_dump(mode="json")

    @classmethod
    def _rising(cls, rise: float, setup: float = 0.0) -> Callable[[QueueDITL], None]:
        """Make request 13 visible from ``rise`` for an hour past the
        opening, with ``setup`` seconds of setup before each observation."""
        from conops.config import ObservationTiming

        def prepare(ditl: QueueDITL) -> None:
            timing = ObservationTiming(setup_seconds=setup)
            ditl.config.payload.observation_timing = timing
            ditl.queue.observation_timing = timing
            request = next(t for t in ditl.queue.targets if t.obsid == 13)
            request.windows = [[rise, cls.OPENING + HOUR]]

        return prepare

    def test_the_slew_begins_before_the_request_is_visible(self) -> None:
        """A request that becomes visible at its opening, which is also its
        deadline, is selected while it is not yet visible."""
        fixed = self._timed(collect_at_opening=True, deadline=self.OPENING)
        ditl = _run(
            [LONG, fixed],
            hours=5,
            step_size=self.STEP,
            prepare=self._rising(self.OPENING),
        )
        timed = self._entry(ditl)
        assert timed.begin < self.OPENING
        assert timed.collection_begin == self.OPENING
        assert timed.exposure == HOUR // 2

    def test_the_request_has_to_be_visible_from_its_setup(self) -> None:
        fixed = self._timed(collect_at_opening=True, deadline=self.OPENING)
        ditl = _run(
            [LONG, fixed],
            hours=5,
            step_size=self.STEP,
            prepare=self._rising(self.OPENING - 120, setup=120),
        )
        timed = self._entry(ditl)
        assert timed.begin + timed.slewtime <= self.OPENING - 120
        assert timed.collection_begin == self.OPENING
        # Visible only from the opening, it is not visible for its setup.
        late = _run(
            [LONG, fixed],
            hours=5,
            step_size=self.STEP,
            prepare=self._rising(self.OPENING, setup=120),
        )
        assert 13 not in _science_order(late)

    def test_a_late_request_is_selected_at_once(self) -> None:
        """Its lead has passed when the run begins: it is selected then."""
        soon = self._timed(collect_at_opening=True, earliest_start=BEGIN + 30)
        ditl = _run([LONG, soon], hours=5, step_size=self.STEP)
        timed = self._entry(ditl)
        assert _science_order(ditl)[0] == 13
        assert timed.begin == BEGIN
        assert timed.collection_begin == BEGIN + timed.slewtime
