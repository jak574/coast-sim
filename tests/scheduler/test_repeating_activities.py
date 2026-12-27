"""An activity that repeats within a range of intervals, and an activity
that keeps clear of the start of named requests or of a category's."""

from datetime import timedelta

import pytest
from pydantic import ValidationError

from conops import QueueDITL, create_ditl
from conops.config import MissionConfig, SchedulerConfig, SchedulerKind, SchedulerMode
from conops.config.observation_categories import (
    ObservationCategories,
    ObservationCategory,
)
from conops.targets import ActivityExclusion, Pointing, ScheduledActivity

from .planning_scenario import BEGIN, HOUR, MIN, PATCH, T0, make_config, make_target
from .test_parallel_activities import IMAGER, SPECTROGRAPH
from .test_parallel_activities import _config as _two_instruments

NAME = "Lamp calibration"
SHORTEST, LONGEST = 2 * HOUR, 3 * HOUR
HOURS = 12


def _config() -> MissionConfig:
    """Twelve hours of open sky with an imager and a spectrograph."""
    config = make_config(HOURS, open_sky=True)
    config.payload = _two_instruments().payload
    return config


def _block(**changes: object) -> ScheduledActivity:
    """Ten minutes with the spacecraft held, first due an hour in."""
    values: dict[str, object] = {
        "name": NAME,
        "begin": T0 + HOUR,
        "duration_seconds": 10 * MIN,
        "instrument_modes": {SPECTROGRAPH: "lamp"},
    }
    values.update(changes)
    return ScheduledActivity(**values)  # type: ignore[arg-type]


def _beside(**changes: object) -> ScheduledActivity:
    """Twenty minutes taken only beside observations, from the run's start."""
    return _block(
        duration_seconds=20 * MIN,
        for_instrument=SPECTROGRAPH,
        parallel_lead_seconds=HOUR,
        parallel_only=True,
        **changes,
    )


def _science(config: MissionConfig, n: int = 12, minutes: int = 50) -> list[Pointing]:
    """Observations with the imager that are each taken whole."""
    targets = [
        make_target(
            config, k + 1, *PATCH[k % len(PATCH)], merit=90 - k, minutes=minutes
        )
        for k in range(n)
    ]
    for target in targets:
        target.instrument_modes = {IMAGER: "SCIENCE"}
    return targets


def _run(
    activity: ScheduledActivity,
    *,
    hours: int = HOURS,
    targets: list[Pointing] | None = None,
    config: MissionConfig | None = None,
) -> QueueDITL:
    config = config or _config()
    ditl = create_ditl(
        config,
        targets or _science(config),
        BEGIN,
        BEGIN + timedelta(hours=hours),
        activities=[activity],
    )
    assert isinstance(ditl, QueueDITL)
    ditl.step_size = 60
    assert ditl.calc()
    return ditl


def _holds(ditl: QueueDITL) -> list[float]:
    """When each block of the activity began to be held."""
    return [
        float(e.activity_hold_begin)  # type: ignore[arg-type]
        for e in ditl.plan
        if e.name == NAME and e.obstype.name == "ACTIVITY"
    ]


def _stretches(ditl: QueueDITL) -> dict[int, list[tuple[float, float, str]]]:
    """The stretches taken beside observations, by the activity's obsid."""
    taken: dict[int, list[tuple[float, float, str]]] = {}
    for r in ditl.parallel_activities:
        taken.setdefault(int(r["obsid"]), []).append(  # type: ignore[call-overload]
            (float(r["begin"]), float(r["end"]), str(r["host_name"]))  # type: ignore[arg-type]
        )
    return taken


class TestTheRules:
    def test_a_repeat_interval_is_a_shortest_and_a_longest(self) -> None:
        for interval in ((0.0, HOUR), (2 * HOUR, HOUR), (HOUR, float("inf"))):
            with pytest.raises(ValidationError):
                _block(repeat_interval_seconds=interval)
        _block(repeat_interval_seconds=(HOUR, HOUR))

    def test_a_fixed_activity_repeats_at_one_interval(self) -> None:
        with pytest.raises(ValidationError, match="fixed"):
            _block(fixed=True, repeat_interval_seconds=(SHORTEST, LONGEST))
        _block(fixed=True, repeat_interval_seconds=(SHORTEST, SHORTEST))

    def test_a_dump_does_not_repeat(self) -> None:
        with pytest.raises(ValidationError, match="repeat"):
            _block(
                instrument_modes={},
                desaturation=True,
                repeat_interval_seconds=(SHORTEST, LONGEST),
            )

    def test_an_exclusion_names_one_owner_and_a_time(self) -> None:
        with pytest.raises(ValidationError):
            ActivityExclusion(before_seconds=HOUR)
        with pytest.raises(ValidationError):
            ActivityExclusion(request="Deep field", category="Faint", inside=True)
        with pytest.raises(ValidationError):
            ActivityExclusion(request="Deep field")
        with pytest.raises(ValidationError):
            ActivityExclusion(request="Deep field", inside=True, after_seconds=1)  # type: ignore[call-arg]
        by_name = ActivityExclusion(request="Deep field", before_seconds=HOUR)
        assert by_name.applies_to("Deep field", "Faint")
        assert not by_name.applies_to("Other", "Faint")
        by_category = ActivityExclusion(category="Faint", inside=True)
        assert by_category.applies_to("Other", "Faint")
        assert not by_category.applies_to("Faint", "Bright")

    def test_the_settings_are_kept_in_json(self) -> None:
        activity = _block(
            repeat_interval_seconds=(SHORTEST, LONGEST),
            exclusions=[
                ActivityExclusion(category="Faint", before_seconds=HOUR),
                ActivityExclusion(request="Deep field", inside=True),
            ],
        )
        assert ScheduledActivity.model_validate_json(activity.model_dump_json()) == (
            activity
        )

    def test_a_fixed_activity_has_no_exclusions(self) -> None:
        with pytest.raises(ValidationError, match="fixed"):
            _block(
                fixed=True,
                exclusions=[
                    ActivityExclusion(request="Deep field", before_seconds=HOUR)
                ],
            )

    def test_the_start_is_moved_clear(self) -> None:
        """Ten minutes that may begin from 100 to 150 min, kept from the
        twenty minutes before a start at 130 min: clear if it ends by 110."""
        activity = _block(begin=100 * MIN, slide_seconds=50 * MIN)
        starts = [(130.0 * MIN, 20.0 * MIN)]
        early = activity.clear_of(starts)
        assert (early.begin, early.latest_start) == (100 * MIN, 100 * MIN)
        later = activity.model_copy(update={"begin": 105 * MIN}).clear_of(starts)
        assert (later.begin, later.latest_start) == (130 * MIN, 155 * MIN)
        shut = activity.model_copy(
            update={"begin": 105 * MIN, "slide_seconds": 10 * MIN}
        ).clear_of(starts)
        assert (shut.begin, shut.slide_seconds) == (130 * MIN, 0.0)
        assert activity.clear_of([]) == activity
        assert activity.kept_from(starts, 109 * MIN, 111 * MIN)
        assert not activity.kept_from(starts, 100 * MIN, 110 * MIN)
        assert not activity.kept_from(starts, 130 * MIN, 131 * MIN)


class TestRepeatsInDispatch:
    def test_held_once_without_a_repeat_interval(self) -> None:
        assert len(_holds(_run(_block()))) == 1

    def test_each_repeat_begins_within_the_range_after_the_one_before(self) -> None:
        ditl = _run(_block(repeat_interval_seconds=(SHORTEST, LONGEST)))
        holds = _holds(ditl)
        assert len(holds) >= 4
        gaps = [later - earlier for earlier, later in zip(holds, holds[1:])]
        assert all(SHORTEST <= gap <= LONGEST for gap in gaps)
        # A repeat waits for the observation under way, so the interval is
        # counted from when the one before began and not from a fixed grid.
        assert any(gap > SHORTEST for gap in gaps)
        # No observation is cut short for a repeat.
        science = [e for e in ditl.plan if e.obstype.name == "AT"]
        assert all(
            float(e.collection_end) - float(e.collection_begin) >= 50 * MIN - 60  # type: ignore[arg-type]
            for e in science[:-1]
        )
        # Each repeat has an obsid of its own, and the run lists it.
        blocks = [e for e in ditl.plan if e.name == NAME]
        assert len({int(e.obsid) for e in blocks}) == len(blocks)
        assert len([a for a in ditl.activities if a.name == NAME]) >= len(blocks)

    def test_an_activity_given_its_own_obsid_repeats(self) -> None:
        """The activity's obsid is below the ones a run gives, so the run
        holds no obsid of that kind when the first repeat is made."""
        ditl = _run(_block(obsid=42, repeat_interval_seconds=(SHORTEST, LONGEST)))
        holds = _holds(ditl)
        assert len(holds) >= 4
        blocks = [int(e.obsid) for e in ditl.plan if e.name == NAME]
        assert blocks[0] == 42
        assert len(set(blocks)) == len(blocks)

    def test_one_interval_gives_repeats_a_fixed_interval_apart(
        self,
    ) -> None:
        """With one interval the repeats are a fixed interval apart."""
        ditl = _run(
            _block(repeat_interval_seconds=(SHORTEST, SHORTEST)),
            targets=_science(_config(), minutes=20),
        )
        holds = _holds(ditl)
        assert len(holds) >= 5
        assert {later - earlier for earlier, later in zip(holds, holds[1:])} == {
            SHORTEST
        }

    def test_a_repeat_taken_beside_observations(self) -> None:
        ditl = _run(_beside(repeat_interval_seconds=(SHORTEST, LONGEST)))
        taken = _stretches(ditl)
        assert len(taken) >= 4
        firsts = [stretches[0][0] for stretches in taken.values()]
        assert all(
            SHORTEST <= later - earlier <= LONGEST + 20 * MIN
            for earlier, later in zip(firsts, firsts[1:])
        )
        assert _holds(ditl) == []
        # The science ends before the run does, and with it the last repeat.
        for stretches in list(taken.values())[:-1]:
            assert sum(end - begin for begin, end, _ in stretches) == 20 * MIN

    def test_a_repeat_left_undone_is_counted_from_its_start(self) -> None:
        """Its own instrument observes throughout, so nothing is taken, and
        the repeats are the shortest interval apart."""
        config = _config()
        targets = _science(config)
        for target in targets:
            target.instrument_modes = {SPECTROGRAPH: "SCIENCE"}
        ditl = _run(
            _beside(repeat_interval_seconds=(SHORTEST, LONGEST)),
            targets=targets,
            config=config,
        )
        assert ditl.parallel_activities == []
        begins = sorted(a.begin for a in ditl.activities if a.name == NAME)
        assert len(ditl.untaken_activities) >= 2
        assert begins[:3] == [T0 + HOUR, T0 + HOUR + SHORTEST, T0 + HOUR + 2 * SHORTEST]


def _deep_field(config: MissionConfig, start: float) -> Pointing:
    """A request named Deep field, in the category Faint, that starts at ``start``."""
    deep = make_target(config, 500, *PATCH[4], merit=99, minutes=50)
    deep.name = "Deep field"
    deep.instrument_modes = {IMAGER: "SCIENCE"}
    deep.earliest_start = start
    return deep


def _with_faint() -> MissionConfig:
    config = _config()
    config.observation_categories = ObservationCategories(
        categories=[ObservationCategory(name="Faint", obsid_min=500, obsid_max=600)]
    )
    return config


class TestExclusionsInDispatch:
    @pytest.mark.parametrize(
        "owner",
        [{"request": "Deep field"}, {"category": "Faint"}],
        ids=["request", "category"],
    )
    def test_a_block_is_moved_out_of_the_time_before_a_start(
        self, owner: dict[str, str]
    ) -> None:
        """Due at two hours and free to slide for two, the block is kept
        from the ninety minutes before a start at three hours."""
        start = T0 + 3 * HOUR

        def run(*exclusions: ActivityExclusion) -> float:
            config = _with_faint()
            ditl = _run(
                _block(
                    begin=T0 + 2 * HOUR,
                    slide_seconds=2 * HOUR,
                    exclusions=exclusions,
                ),
                hours=6,
                targets=[*_science(config, 6), _deep_field(config, start)],
                config=config,
            )
            (hold,) = _holds(ditl)
            return hold

        assert T0 + 2 * HOUR <= run() < start
        kept = run(ActivityExclusion(before_seconds=90 * MIN, **owner))  # type: ignore[arg-type]
        assert start <= kept <= T0 + 4 * HOUR
        # A request the exclusion does not name moves nothing.
        other = run(ActivityExclusion(request="Another", before_seconds=90 * MIN))
        assert other < start

    def test_no_part_is_taken_beside_observations_in_the_time_before_a_start(
        self,
    ) -> None:
        start = T0 + 2 * HOUR

        def run(*exclusions: ActivityExclusion) -> list[tuple[float, float, str]]:
            config = _with_faint()
            ditl = _run(
                _beside(slide_seconds=4 * HOUR, exclusions=exclusions),
                hours=6,
                targets=[*_science(config, 6), _deep_field(config, start)],
                config=config,
            )
            (stretches,) = _stretches(ditl).values()
            assert sum(end - begin for begin, end, _ in stretches) == 20 * MIN
            return stretches

        assert run()[0][0] < start - HOUR
        kept = run(ActivityExclusion(request="Deep field", before_seconds=2 * HOUR))
        assert all(begin >= start for begin, _, _ in kept)

    def test_not_taken_inside_an_observation_of_the_category(self) -> None:
        def run(*exclusions: ActivityExclusion) -> set[str]:
            config = _with_faint()
            ditl = _run(
                _beside(slide_seconds=4 * HOUR, exclusions=exclusions),
                hours=6,
                targets=[*_science(config, 6), _deep_field(config, T0)],
                config=config,
            )
            return {host for s in _stretches(ditl).values() for _, _, host in s}

        assert run() == {"Deep field"}
        hosts = run(ActivityExclusion(category="Faint", inside=True))
        assert hosts and "Deep field" not in hosts


class TestThePlanners:
    @pytest.mark.parametrize("mode", [SchedulerMode.PLANNED, SchedulerMode.ROLLING])
    @pytest.mark.parametrize(
        "setting",
        [
            {"repeat_interval_seconds": (SHORTEST, LONGEST)},
            {
                "exclusions": [
                    ActivityExclusion(request="Deep field", before_seconds=HOUR)
                ]
            },
        ],
        ids=["repeat_interval_seconds", "exclusions"],
    )
    def test_a_planned_run_takes_the_settings(
        self, mode: SchedulerMode, setting: dict[str, object]
    ) -> None:
        """Planned and rolling runs hold the activity and fly their plan.
        ``test_repeating_activities_planners`` checks the rules for every
        planner kind."""
        config = _config()
        config.scheduler = SchedulerConfig(mode=mode, kind=SchedulerKind.PRIORITY)
        ditl = create_ditl(
            config,
            _science(config, 3),
            BEGIN,
            BEGIN + timedelta(hours=4),
            activities=[_block(**setting)],
        )
        assert ditl.calc()
        assert ditl.validate_plan_matches_execution() == []
        held = [e for e in ditl.plan if e.name == NAME]
        assert len(held) == (2 if "repeat_interval_seconds" in setting else 1)
