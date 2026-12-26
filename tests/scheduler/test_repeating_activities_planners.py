"""Every planner kind takes an activity that repeats within a range of
intervals and an activity that keeps clear of requests, in planned and
rolling runs. Each run is flown and must match its plan."""

import pytest

from conops.common import ObsType
from conops.config import MissionConfig, SchedulerKind, SchedulerMode
from conops.ditl import DITL
from conops.targets import ActivityExclusion, Pointing, ScheduledActivity
from conops.targets.activity import assign_obsids, with_repeats

from .planning_scenario import (
    BEGIN,
    HOUR,
    KIND_PARAMS,
    MIN,
    MODE_PARAMS,
    PATCH,
    T0,
    make_target,
    run_kind,
)
from .test_parallel_activities import IMAGER, SPECTROGRAPH
from .test_repeating_activities import (
    LONGEST,
    NAME,
    SHORTEST,
    _beside,
    _block,
    _science,
    _with_faint,
)

REPLAN = 30 * MIN
SCIENCE = (ObsType.PPT, ObsType.AT, ObsType.TOO)


def run(
    kind: SchedulerKind,
    mode: SchedulerMode,
    config: MissionConfig,
    targets: list[Pointing],
    activities: list[ScheduledActivity],
    *,
    hours: int = 6,
    replan_seconds: float = REPLAN,
) -> DITL:
    """Plan and fly ``hours`` of the run; a rolling run replans every
    ``replan_seconds``."""
    return run_kind(
        config,
        kind,
        mode,
        targets,
        activities,
        end=BEGIN.replace(hour=hours),
        replan_seconds=replan_seconds if mode is SchedulerMode.ROLLING else None,
    )


def pinned(
    config: MissionConfig, obsid: int, start: float, *, name: str = "Deep field"
) -> Pointing:
    """Fifty minutes with the imager that begin to collect at ``start``."""
    target = make_target(config, obsid, *PATCH[4], merit=99, minutes=50)
    target.name = name
    target.instrument_modes = {IMAGER: "SCIENCE"}
    target.earliest_start = start
    target.collect_at_opening = True
    return target


def blocks(ditl: DITL) -> dict[int, tuple[float, float]]:
    """When the block of each repeat is held, from and to, by obsid."""
    held: dict[int, tuple[float, float]] = {}
    for entry in ditl.plan:
        if entry.name != NAME or entry.obstype != ObsType.ACTIVITY:
            continue
        begin = float(
            entry.begin
            if entry.activity_hold_begin is None
            else entry.activity_hold_begin
        )
        # A replan that falls inside a block writes the rest of it as a
        # second entry of the same obsid.
        first = held.get(int(entry.obsid), (begin, float(entry.end)))
        held[int(entry.obsid)] = (
            min(first[0], begin),
            max(first[1], float(entry.end)),
        )
    return held


def stretches(ditl: DITL) -> dict[int, list[tuple[float, float, str]]]:
    """The stretches flown beside observations, by the repeat's obsid, each
    with the name of the observation that hosts it."""
    taken: dict[int, list[tuple[float, float, str]]] = {}
    for record in ditl.parallel_activities:
        taken.setdefault(int(record["obsid"]), []).append(  # type: ignore[call-overload]
            (
                float(record["begin"]),  # type: ignore[arg-type]
                float(record["end"]),  # type: ignore[arg-type]
                str(record["host_name"]),
            )
        )
    return taken


def began(ditl: DITL) -> list[float]:
    """When each repeat began, in time order: where its first stretch was
    taken beside an observation, else where its block began."""
    starts = {obsid: begin for obsid, (begin, _) in blocks(ditl).items()}
    for obsid, taken in stretches(ditl).items():
        first = min(begin for begin, _, _ in taken)
        starts[obsid] = min(starts.get(obsid, first), first)
    return sorted(starts.values())


def collection_begins(ditl: DITL, name: str) -> list[float]:
    return [
        float(entry.collection_begin)
        for entry in ditl.plan
        if entry.name == name
        and entry.obstype in SCIENCE
        and entry.collection_begin is not None
    ]


def assert_in_range(starts: list[float]) -> None:
    gaps = [later - earlier for earlier, later in zip(starts, starts[1:], strict=False)]
    assert gaps and all(SHORTEST <= gap <= LONGEST for gap in gaps), gaps


def assert_clear(
    ditl: DITL, name: str, before: float, parts: list[tuple[float, float]]
) -> None:
    """No part of the activity falls within ``before`` seconds before an
    observation of the request ``name`` begins to collect."""
    begins = collection_begins(ditl, name)
    assert begins
    for start in begins:
        for begin, end in parts:
            assert not (begin < start and end > start - before), (begin, end, start)


class TestTheWindows:
    """The windows a plan gives the repeats before any has begun."""

    def test_any_starts_in_two_windows_are_in_range(self) -> None:
        (first,) = assign_obsids(
            [
                _block(
                    slide_seconds=20 * MIN, repeat_interval_seconds=(2 * HOUR, 3 * HOUR)
                )
            ]
        )
        repeats, earliest, begin_by = with_repeats(
            [first], run_begin=T0, run_end=T0 + 12 * HOUR
        )
        assert len(repeats) >= 4
        assert len({a.obsid for a in repeats}) == len(repeats)
        assert all(a.repeat_interval_seconds is None for a in repeats)
        assert (repeats[0].begin, repeats[0].latest_start) == (
            T0 + HOUR,
            T0 + HOUR + 20 * MIN,
        )
        for one, two in zip(repeats, repeats[1:], strict=False):
            assert two.begin - one.latest_start >= 2 * HOUR
            assert two.latest_start - one.begin <= 3 * HOUR
            assert two.latest_start >= two.begin
            assert earliest[two.obsid or 0] == two.begin
            assert begin_by[two.obsid or 0] == two.latest_start

    def test_the_first_slides_no_further_than_the_range_allows(self) -> None:
        (first,) = assign_obsids(
            [
                _block(
                    slide_seconds=2 * HOUR, repeat_interval_seconds=(2 * HOUR, 3 * HOUR)
                )
            ]
        )
        repeats, _, _ = with_repeats([first], run_begin=T0, run_end=T0 + 6 * HOUR)
        assert repeats[0].slide_seconds == HOUR
        assert repeats[1].begin == repeats[0].latest_start + 2 * HOUR
        assert repeats[1].latest_start <= repeats[0].begin + 3 * HOUR

    def test_a_repeat_that_began_sets_the_next_window(self) -> None:
        (first,) = assign_obsids(
            [
                _block(
                    slide_seconds=20 * MIN, repeat_interval_seconds=(2 * HOUR, 3 * HOUR)
                )
            ]
        )
        at = T0 + HOUR + 7 * MIN
        repeats, _, _ = with_repeats(
            [first],
            run_begin=T0,
            run_end=T0 + 6 * HOUR,
            started={first.obsid or 0: at},
        )
        assert (repeats[1].begin, repeats[1].latest_start) == (
            at + 2 * HOUR,
            at + 3 * HOUR,
        )
        again, _, _ = with_repeats([first], run_begin=T0, run_end=T0 + 6 * HOUR)
        assert [a.obsid for a in again[:2]] == [a.obsid for a in repeats[:2]]

    def test_a_repeat_is_moved_clear_like_any_activity(self) -> None:
        (first,) = assign_obsids([_block(repeat_interval_seconds=(2 * HOUR, 3 * HOUR))])
        starts = [(T0 + 3 * HOUR + 20 * MIN, 15.0 * MIN)]
        repeats, _, _ = with_repeats(
            [first],
            run_begin=T0,
            run_end=T0 + 6 * HOUR,
            clear=lambda a: a.clear_of(starts),
        )
        # Ten minutes from three hours on would end five minutes into the
        # quarter of an hour kept clear, so it begins at the start named.
        assert repeats[1].begin == T0 + 3 * HOUR + 20 * MIN
        assert repeats[1].latest_start <= T0 + 3 * HOUR + 30 * MIN


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
class TestRepeats:
    def test_each_repeat_follows_the_one_before_within_the_range(
        self, kind: SchedulerKind, mode: SchedulerMode
    ) -> None:
        """An observation that collects from 30 to 80 minutes holds the
        first repeat, due at 60 minutes, back into the time it may slide.
        The second repeat is counted from where the first began, keeps
        clear of the half hour before a request that starts at 270
        minutes, and is held once. Rolling replans fall inside the first
        block and between the repeats."""
        config = _with_faint()
        early = pinned(config, 500, T0 + 30 * MIN)
        faint = pinned(config, 501, T0 + 270 * MIN, name="Faint field")
        activity = _block(
            slide_seconds=40 * MIN,
            repeat_interval_seconds=(SHORTEST, LONGEST),
            exclusions=[
                ActivityExclusion(request="Faint field", before_seconds=30 * MIN)
            ],
        )
        ditl = run(kind, mode, config, [*_science(config, 6), early, faint], [activity])
        held = blocks(ditl)
        starts = sorted(begin for begin, _ in held.values())
        assert len(starts) >= 2
        # The first waited for the observation that was under way.
        (collects,) = collection_begins(ditl, "Deep field")
        assert collects == T0 + 30 * MIN
        assert T0 + 80 * MIN <= starts[0] <= T0 + 100 * MIN
        assert_in_range(starts)
        assert_clear(ditl, "Faint field", 30 * MIN, list(held.values()))
        # Each repeat is held once, for its ten minutes.
        assert all(end - begin == 10 * MIN for begin, end in held.values())
        assert stretches(ditl) == {}

    def test_a_repeat_taken_early_beside_an_observation_sets_the_next(
        self, kind: SchedulerKind, mode: SchedulerMode
    ) -> None:
        """Twenty minutes due at one hour that may be taken beside an
        observation from half an hour before. The first repeat begins
        early, and the second begins within the range after that."""
        config = _with_faint()
        activity = _block(
            duration_seconds=20 * MIN,
            for_instrument=SPECTROGRAPH,
            parallel_lead_seconds=30 * MIN,
            repeat_interval_seconds=(SHORTEST, LONGEST),
        )
        ditl = run(kind, mode, config, _science(config, 7), [activity])
        starts = began(ditl)
        assert len(starts) >= 2
        assert T0 + 30 * MIN <= starts[0] < T0 + HOUR
        assert_in_range(starts)
        # Each repeat is taken once: its stretches and its block together
        # last twenty minutes, except a repeat the run ends in.
        held = blocks(ditl)
        taken = stretches(ditl)
        seconds = {
            obsid: sum(end - begin for begin, end, _ in taken.get(obsid, []))
            + (held[obsid][1] - held[obsid][0] if obsid in held else 0.0)
            for obsid in {*held, *taken}
        }
        assert all(total <= 20 * MIN for total in seconds.values())
        assert sorted(seconds.values())[-2:] == [20 * MIN, 20 * MIN]

    def test_repeats_that_are_never_a_block(
        self, kind: SchedulerKind, mode: SchedulerMode
    ) -> None:
        config = _with_faint()
        activity = _beside(repeat_interval_seconds=(SHORTEST, LONGEST))
        ditl = run(kind, mode, config, _science(config, 7), [activity])
        assert blocks(ditl) == {}
        starts = began(ditl)
        assert len(starts) >= 2
        assert_in_range(starts)

    def test_a_repeat_that_is_never_a_block_begins_by_its_latest_start(
        self, kind: SchedulerKind, mode: SchedulerMode
    ) -> None:
        """Its own instrument observes for the first 65 minutes, so the
        first repeat, due at one hour, could begin only after its latest
        start. No part of it is taken then, and the repeats that are taken
        begin within the range of each other."""
        config = _with_faint()
        own = make_target(config, 600, *PATCH[4], merit=99, minutes=60)
        own.instrument_modes = {SPECTROGRAPH: "SCIENCE"}
        own.earliest_start = T0 + 5 * MIN
        own.collect_at_opening = True
        activity = _beside(repeat_interval_seconds=(SHORTEST, LONGEST))
        ditl = run(kind, mode, config, [*_science(config, 7), own], [activity])
        assert collection_begins(ditl, str(own.name)) == [T0 + 5 * MIN]
        starts = began(ditl)
        assert len(starts) >= 2
        assert min(starts) >= T0 + HOUR + SHORTEST
        assert_in_range(starts)


@pytest.mark.parametrize("mode", MODE_PARAMS)
@pytest.mark.parametrize("kind", KIND_PARAMS)
class TestExclusions:
    def test_a_block_is_moved_clear_of_a_start_known_ahead(
        self, kind: SchedulerKind, mode: SchedulerMode
    ) -> None:
        """Ten minutes due at two hours that may slide for one keep clear
        of the forty minutes before a request that starts at three hours,
        so the block begins in the first ten minutes of its hour and the
        request begins to collect when it opens."""
        config = _with_faint()
        start = T0 + 3 * HOUR
        faint = pinned(config, 500, start, name="Faint field")
        activity = _block(
            begin=T0 + 2 * HOUR,
            slide_seconds=HOUR,
            exclusions=[ActivityExclusion(category="Faint", before_seconds=40 * MIN)],
        )
        ditl = run(kind, mode, config, [*_science(config, 6), faint], [activity])
        ((begin, end),) = blocks(ditl).values()
        assert T0 + 2 * HOUR <= begin <= T0 + 130 * MIN
        assert collection_begins(ditl, "Faint field") == [start]
        assert_clear(ditl, "Faint field", 40 * MIN, [(begin, end)])

    def test_no_observation_of_the_request_begins_soon_after_a_block(
        self, kind: SchedulerKind, mode: SchedulerMode
    ) -> None:
        """The requests have no start that is known ahead. The plan knows
        when each observation begins, and none begins to collect in the
        half hour after the block. Rolling replans fall inside that half
        hour."""
        config = _with_faint()
        faint = []
        for k in range(4):
            target = make_target(config, 500 + k, *PATCH[k], merit=90 - k, minutes=50)
            target.instrument_modes = {IMAGER: "SCIENCE"}
            faint.append(target)
        activity = _block(
            exclusions=[ActivityExclusion(category="Faint", before_seconds=30 * MIN)]
        )
        ditl = run(kind, mode, config, faint, [activity], replan_seconds=10 * MIN)
        ((begin, end),) = blocks(ditl).values()
        assert (begin, end) == (T0 + HOUR, T0 + 70 * MIN)
        after = [
            float(e.collection_begin)
            for e in ditl.plan
            if e.obstype in SCIENCE
            and e.collection_begin is not None
            and float(e.collection_begin) >= end
        ]
        assert after and min(after) >= end + 30 * MIN
        for target in faint:
            assert_clear(ditl, str(target.name), 30 * MIN, [(begin, end)])

    def test_no_stretch_is_taken_before_or_inside_an_observation_of_the_request(
        self, kind: SchedulerKind, mode: SchedulerMode
    ) -> None:
        """Twenty minutes that may be taken beside observations from half
        an hour into the run keep clear of the twenty minutes before a
        request that begins to collect at one hour, and are not taken
        inside it. Ten minutes are taken before that time and ten after
        the request's observation."""
        config = _with_faint()
        start = T0 + HOUR
        faint = pinned(config, 500, start, name="Faint field")
        activity = _beside(
            begin=T0 + 90 * MIN,
            slide_seconds=4 * HOUR,
            exclusions=[
                ActivityExclusion(category="Faint", before_seconds=20 * MIN),
                ActivityExclusion(category="Faint", inside=True),
            ],
        )
        ditl = run(kind, mode, config, [*_science(config, 6), faint], [activity])
        assert collection_begins(ditl, "Faint field") == [start]
        (taken,) = stretches(ditl).values()
        assert sum(end - begin for begin, end, _ in taken) == 20 * MIN
        assert "Faint field" not in {host for _, _, host in taken}
        assert min(begin for begin, _, _ in taken) < start - 20 * MIN
        assert_clear(
            ditl, "Faint field", 20 * MIN, [(begin, end) for begin, end, _ in taken]
        )
