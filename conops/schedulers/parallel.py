"""The stretches of scheduled activities a plan takes in parallel.

A parallel activity (``ScheduledActivity.parallel_lead_seconds`` or
``during_slew``) is taken on an idle instrument beside an observation, or in
a slew, a settling wait, a setup time or a thruster dump. Dispatch takes it
step by step as the run goes. A plan has every entry's timing ahead of the
run, so the stretches follow from those timings alone:
:func:`parallel_stretches` derives them, and the planners write them on the
host entries, where the simulation that flies the plan reads them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from ..common import ObsType
from ..config import MissionConfig, Payload
from ..targets.activity import ScheduledActivity
from ..targets.plan_entry import ParallelActivity, PlanEntry

_SCIENCE = frozenset({ObsType.PPT, ObsType.AT, ObsType.TOO})

Owner = tuple[int, str, str]
"""The request an observation belongs to: its obsid, name and category."""


@dataclass
class ParallelPlan:
    """What :func:`parallel_stretches` derived for one plan."""

    stretches: dict[int, list[ParallelActivity]] = field(default_factory=dict)
    """The stretches each host entry carries, by the entry's position."""
    taken: dict[int, float] = field(default_factory=dict)
    """Seconds of each activity the stretches take, by the activity's obsid."""
    last_owner: Owner | None = None
    """The request of the plan's last observation."""


@dataclass
class _Span:
    kind: str
    begin: float
    end: float
    limit: float
    """How far a stretch begun in the span may run without a rule of the
    activity extending it."""


def _hold_begin(entry: PlanEntry) -> float:
    hold = entry.activity_hold_begin
    return float(entry.begin) + float(entry.slewtime or 0.0) if hold is None else hold


def collection_begin(entry: PlanEntry) -> float:
    """When the observation ``entry`` begins to collect."""
    return _collection(entry)[0]


def _collection(entry: PlanEntry) -> tuple[float, float]:
    if entry.collection_begin is not None and entry.collection_end is not None:
        return float(entry.collection_begin), float(entry.collection_end)
    timing = entry.step_timing or entry.observation_timing
    return timing.collection_window(
        float(entry.begin), float(entry.slewtime or 0.0), float(entry.end)
    )


def _spans(entry: PlanEntry) -> list[_Span]:
    """The times of ``entry`` an activity may be taken in, in order: the
    slew, the settling wait, the setup time and the collection of an
    observation, or the firing of a thruster dump."""
    begin, end = float(entry.begin), float(entry.end)
    if entry.obstype == ObsType.ACTIVITY:
        if not entry.desaturation:
            return []
        fires = max(begin, _hold_begin(entry))
        return [_Span("dump", fires, end, end)]
    if entry.obstype not in _SCIENCE:
        return []
    arrived = begin + float(entry.slewtime or 0.0)
    stopped = arrived - float(getattr(entry, "settle_seconds", 0.0) or 0.0)
    collects, collected = _collection(entry)
    spans = [
        _Span("slew", begin, stopped, stopped),
        _Span("settle", stopped, arrived, arrived),
        _Span("setup", arrived, collects, collects),
        _Span("collect", collects, collected, collected),
    ]
    return [span for span in spans if span.end > span.begin]


def _setup_until(entry: PlanEntry, payload: Payload, name: str, at: float) -> float:
    """How far a stretch taken at ``at`` in the setup of ``entry`` may run:
    to the start of the next setup step that puts the instrument ``name``
    in an observing mode, or to the start of collection."""
    collects, _ = _collection(entry)
    timing = entry.step_timing or entry.observation_timing
    edge = collects - timing.setup_seconds
    for step in timing.setup_steps:
        mode = entry.instrument_modes_at(edge).get(name)
        if edge > at and mode is not None and payload.observes_in(name, mode):
            return edge
        edge += step.duration_seconds
    return collects


def stretch_data(
    stretch: ParallelActivity,
    begin: float,
    end: float,
    step_size: float,
    config: MissionConfig,
) -> list[PlanEntry]:
    """The data ``stretch`` generates between ``begin`` and ``end`` as the
    run that flies the plan stores it: one activity entry for each
    simulation step, counted from ``begin``, which is itself a step. The
    entry holds the step's share of the stretch's data and names the
    stretch's instrument modes."""
    begin, end = max(begin, float(stretch.begin)), min(end, float(stretch.end))
    pieces: list[PlanEntry] = []
    if stretch.data_gb <= 0.0 or stretch.obsid is None or end <= begin:
        return pieces
    rate = stretch.data_gb / (float(stretch.end) - float(stretch.begin))
    while begin < end:
        piece = PlanEntry(config=config)
        piece.name, piece.obsid = stretch.name, stretch.obsid
        piece.obstype = ObsType.ACTIVITY
        piece.instrument_modes = dict(stretch.instrument_modes)
        piece.begin, piece.end = begin, min(begin + step_size, end)
        piece.fixed_data_gb = rate * (float(piece.end) - begin)
        pieces.append(piece)
        begin += step_size
    return pieces


def parallel_stretches(
    entries: Sequence[PlanEntry],
    activities: Sequence[ScheduledActivity],
    *,
    payload: Payload,
    ceil_step: Callable[[float], float],
    step_size: float,
    run_begin: float,
    owner_of: Callable[[PlanEntry], Owner],
    taken: Mapping[int, float] | None = None,
    slews: Sequence[tuple[float, float]] = (),
    last_owner: Owner | None = None,
    block_begins: Mapping[int, float] | None = None,
    repeat_from: Mapping[int, float] | None = None,
    begin_by: Mapping[int, float] | None = None,
    kept_from: Callable[[ScheduledActivity, PlanEntry, float, float], float]
    | None = None,
) -> ParallelPlan:
    """The stretches of the parallel ``activities`` that ``entries``, a
    plan's entries in time order, have room for.

    A stretch begins on a simulation step, as dispatch begins one, while an
    entry is in a time the activity may be taken in and the activity's
    instrument is in a non-observing mode there. It ends where that time
    ends, where the activity is done, at the cutoff of an activity that is
    never a block (``parallel_until``), or where the activity's own block
    begins. One activity is taken at a time: those tied to the slew under
    way first, then those that are never a block, then the others in the
    order of their starts.

    Args:
        payload: Says which modes of an instrument observe.
        ceil_step: The first simulation step at or after a time.
        step_size: The simulation step, in seconds.
        run_begin: When the run began, from which ``settled_seconds`` counts
            where no slew has been flown.
        owner_of: The request an observation entry belongs to.
        taken: Seconds of each activity that is never a block taken before
            these entries, by obsid.
        slews: When each slew flown before these entries ended, and the
            change of the Sun vector in the body frame over it.
        last_owner: The request of the last observation before these entries.
        block_begins: Where the block of an activity would begin, by obsid,
            for an activity whose block is not among ``entries``.
        repeat_from: The earliest a repeat may be taken, by obsid.
        begin_by: The latest the first stretch of a repeat may begin, by
            obsid. A repeat of which a part is taken goes on after it.
        kept_from: For an activity, a host entry and the time a stretch
            would run from and to: how far the activity's exclusions and
            the requests that wait after it let the stretch run, at most
            its start where no part of it may be taken. A stretch is
            taken as far as the time returned, where that is after its
            start, so the function may count what it lets through.
    """
    result = ParallelPlan(last_owner=last_owner)
    pool = sorted(
        (a for a in activities if a.parallel and a.during_slew is None),
        key=lambda a: (not a.parallel_only, a.begin),
    )
    tied = [a for a in activities if a.during_slew is not None]
    if not pool and not tied:
        return result
    done = dict(taken or {})
    blocks: dict[int, float] = {}
    for entry in entries:
        if entry.obstype == ObsType.ACTIVITY:
            blocks.setdefault(int(entry.obsid), _hold_begin(entry))
    for key, begins in (block_begins or {}).items():
        blocks.setdefault(key, begins)
    flown = list(slews)
    floors = dict(repeat_from or {})
    first_by = dict(begin_by or {})

    def left_of(activity: ScheduledActivity) -> float:
        assert activity.obsid is not None
        return float(activity.duration_seconds) - done.get(activity.obsid, 0.0)

    def settled(activity: ScheduledActivity, at: float) -> bool:
        if activity.settled_seconds <= 0.0:
            return True
        for stopped, change in reversed(flown):
            if change >= activity.settled_sun_vector_change_deg:
                return at - stopped >= activity.settled_seconds
        return at - run_begin >= activity.settled_seconds

    for index, entry in enumerate(entries):
        spans = _spans(entry)
        if not spans:
            continue
        science = entry.obstype in _SCIENCE
        offered: list[ScheduledActivity] = []
        offered_left: dict[int, float] = {}
        if science:
            slewtime = float(entry.slewtime or 0.0)
            if slewtime > 0.0:
                settle = float(getattr(entry, "settle_seconds", 0.0) or 0.0)
                flown.append(
                    (
                        float(entry.begin) + slewtime - settle,
                        float(getattr(entry, "sun_vector_change_deg", 0.0) or 0.0),
                    )
                )
            into = owner_of(entry)
            left, result.last_owner = result.last_owner, into
            # A slew between two observations of one request is not used.
            if tied and slewtime > 0.0 and (left is None or left[0] != into[0]):
                for activity in tied:
                    anchor = activity.during_slew
                    assert anchor is not None
                    side = into if anchor.side == "into" else left
                    if (
                        activity.begin <= float(entry.begin)
                        and side is not None
                        and anchor.applies_to(side[1], side[2])
                    ):
                        offered.append(activity)
                        offered_left[id(activity)] = float(activity.duration_seconds)
        found: list[ParallelActivity] = []
        cursor = float("-inf")
        for span in spans:
            at = max(cursor, ceil_step(span.begin))
            while at < span.end:
                modes = (
                    (entry.slew_instrument_modes() or {})
                    if span.kind in ("slew", "settle")
                    else dict(entry.instrument_modes)
                    if span.kind == "dump"
                    else entry.instrument_modes_at(at)
                )
                chosen: ScheduledActivity | None = None
                until = at
                for activity in (*offered, *pool):
                    name = activity.for_instrument
                    obsid = activity.obsid
                    assert name is not None and obsid is not None
                    in_slew = activity.during_slew is not None
                    left_seconds = (
                        offered_left[id(activity)] if in_slew else left_of(activity)
                    )
                    if left_seconds <= 0.0:
                        continue
                    during = (
                        ("slew", *activity.parallel_during)
                        if in_slew
                        else ("collect", *activity.parallel_during)
                    )
                    if span.kind not in during:
                        continue
                    mode = modes.get(name)
                    if mode is not None and payload.observes_in(name, mode):
                        continue
                    until = span.limit
                    if span.kind == "slew" and "settle" in activity.parallel_during:
                        until = float(entry.begin) + float(entry.slewtime or 0.0)
                    elif span.kind == "setup":
                        until = _setup_until(entry, payload, name, at)
                    if not in_slew:
                        if activity.parallel_from > at or at < floors.get(obsid, at):
                            continue
                        if at > first_by.get(obsid, at) and not done.get(obsid):
                            continue
                        if activity.parallel_only:
                            until = min(until, activity.parallel_until)
                        elif obsid not in blocks:
                            continue
                        else:
                            until = min(until, blocks[obsid])
                        if not settled(activity, at):
                            continue
                    until = min(until, at + left_seconds)
                    if kept_from is not None:
                        until = min(until, kept_from(activity, entry, at, until))
                    if until <= at:
                        continue
                    chosen = activity
                    break
                if chosen is None:
                    at += step_size
                    continue
                assert chosen.obsid is not None
                seconds = until - at
                if chosen.during_slew is not None:
                    offered_left[id(chosen)] -= seconds
                    completes = offered_left[id(chosen)] <= 0.0
                else:
                    done[chosen.obsid] = done.get(chosen.obsid, 0.0) + seconds
                    result.taken[chosen.obsid] = (
                        result.taken.get(chosen.obsid, 0.0) + seconds
                    )
                    completes = left_of(chosen) <= 0.0
                found.append(
                    ParallelActivity(
                        name=chosen.name,
                        obsid=chosen.obsid,
                        begin=at,
                        end=until,
                        instrument_modes=chosen.parallel_mode,
                        data_gb=float(chosen.data_gb)
                        * seconds
                        / float(chosen.duration_seconds),
                        completes=completes,
                    )
                )
                at = ceil_step(until)
            cursor = at
        if found:
            result.stretches[index] = found
    return result
