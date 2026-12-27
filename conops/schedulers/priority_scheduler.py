"""Priority-first construction scheduler.

:class:`PriorityScheduler` reserves ground contacts first, then takes requests
in priority order and places each snapshot in the earliest slot that still fits,
without moving anything already placed. It is fast and deterministic, and its
plans are traceable to the priority order. It is myopic: an early placement can
block a better packing.
"""

import hashlib
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime
from enum import Enum, auto
from functools import wraps
from math import ceil, inf, nextafter
from typing import NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from ..common import ACSMode, ObsType, unixtime2date
from ..common.ephemeris import sun_vector_change_deg
from ..common.numerics import ROLL_TOLERANCE_DEG, TIME_TOLERANCE_S
from ..common.vector import angular_separation, quaternion_attitude_delta
from ..config import MissionConfig
from ..config.acs import scheduled_slew_time
from ..config.activity_attitude import ActivityAttitude
from ..config.observation_categories import ObservationCategory
from ..config.observation_groups import ObservationGroup, group_start_wait
from ..config.observation_timing import ObservationTiming
from ..config.solar_panel import SolarArrayDriveState
from ..ditl.ditl_log import DITLLog
from ..ditl.plan_validator import PLAN_SCIENCE_OBSTYPES, entry_obstype
from ..simulation.coverage import StationCoverage
from ..simulation.passes import Pass
from ..simulation.slew import Slew
from ..targets import (
    DESATURATION_OBSID,
    Plan,
    PlanEntry,
    Pointing,
    ScheduledActivity,
    WaitAfter,
    assign_obsids,
)
from ..targets.activity import (
    CHARGE_OBSID,
    DUMP_WAIT_OBSID,
    SAFE_HOLD_OBSID,
    SLEW_DUMP_OBSID,
    exclusion_starts,
    exclusion_waits,
    uses_instrument,
    with_repeats,
)
from ..targets.merit import MeritBreakdown, MeritModel
from ..targets.plan_entry import (
    ParallelActivity,
    is_rounding_remainder,
    snapshot_min_seconds,
)
from .allocator import AllocatedTime
from .battery import MIN_CHARGE_SECONDS, Addition, Additions, Angles, BatteryLedger
from .context import Attitude, SchedulingContext
from .momentum import MomentumForecast, SpanCache
from .parallel import Owner, collection_begin, parallel_stretches, stretch_data
from .recorder import RecorderAmount, RecorderLedgers, combine_amounts

"""Obsid of the first planned charge; the rest follow."""

TrackingProfile = list[tuple[float, float, float]]


_CHARGE_ENERGY_TOLERANCE_WH = 1e-9

_MAX_DUMPS = 50
_SAME_POINTING_DEG = 1e-3
"""Two pointings within this many degrees are the same pointing, as in
dispatch, where a category takes no thruster dump at its pointing."""
"""How many thruster dumps a plan reserves at most."""


class ActivitySchedulingError(ValueError):
    """A mandatory activity has no safe, reachable reservation in this plan."""

    def __init__(self, activity: ScheduledActivity, reason: str) -> None:
        self.activity = activity
        self.reason = reason
        super().__init__(
            f"Mandatory activity {activity.name} ({activity.obsid}) cannot be reserved "
            f"from {unixtime2date(activity.begin)} to its latest start "
            f"{unixtime2date(activity.latest_start)}: {reason}"
        )


class _Verdict(Enum):
    """Outcome of checking one slew into a timeline block."""

    OK = auto()
    SLEW_NOT_ALLOWED = auto()
    """The slew itself cannot start then; another start time may work."""
    WAIT_NOT_ALLOWED = auto()
    """The wait at the block's attitude fails; earlier starts only lengthen it."""


_SAFE_HOLD_NAME = "Safe attitude hold"
"""The name of the hold reserved after an entry whose attitude cannot be
held (see :meth:`PriorityScheduler._park_tail`)."""

_SAFE_HOLD_POINTINGS = 150
"""The most pointings tried for a safe hold after an entry."""
_SAFE_HOLD_TRIALS = 12
"""Of those, the most whose slew is checked, longest hold first."""
_SAFE_HOLD_LOOKAHEAD_S = 3 * 3600.0
"""How far ahead a safe hold's attitude is checked when it is chosen; a hold
that cannot be kept past this is followed by another."""
_MAX_SAFE_HOLDS = 200
"""The most safe holds reserved one after another at the end of a plan."""

_SAFE_HOLD_CANDIDATES = 50
"""The most attitudes tried for an activity's safe hold (see
:meth:`PriorityScheduler._safe_hold`)."""
_BLOCK_ENERGY_MEMO_SIZE = 20000
"""The most blocks whose battery additions are kept between timeline
totals; the memo is emptied when it holds more."""


class _Block(BaseModel):
    """One commanded activity on the timeline, with the slew that reaches it."""

    entry: PlanEntry
    attitude_in: Attitude
    attitude_out: Attitude
    ready: float
    """When the activity needs its attitude: collection setup, or contact start."""
    end: float
    slew: Slew | None = None
    gspass: Pass | None = None
    steps: list[PlanEntry] = Field(default_factory=list)
    """For a sequence visit, the entries of its steps in order, the first
    reached by the block's slew; empty for anything else."""
    step_slews: list[Slew | None] = Field(default_factory=list)
    """The slew into each step: the block's own for the first, the slew
    between pointings for a later step, None where it stays put."""
    follows: bool = False
    """Whether the block holds the attitude of whatever precedes it, as a
    scheduled activity does: it is reached by no slew, its attitude is set
    again whenever the block before it changes, and the block after it is
    then re-slewed from it."""
    activity: ScheduledActivity | None = None
    """The activity a block that may begin late holds: one with a slide
    window, or one due while another activity is under way. Reserved at
    ``latest_ready``, it settles to follow whatever is placed before it, at
    the activity's start at the earliest (see :meth:`PriorityScheduler._settle_block`)."""
    latest_ready: float | None = None
    """Where such a block was reserved: the latest it may begin."""

    @property
    def is_visit(self) -> bool:
        return bool(self.steps)

    @property
    def is_pass(self) -> bool:
        return self.gspass is not None

    @property
    def is_charge(self) -> bool:
        return entry_obstype(self.entry) == ObsType.CHARGE

    @property
    def is_activity(self) -> bool:
        return entry_obstype(self.entry) == ObsType.ACTIVITY

    @property
    def is_fixed(self) -> bool:
        """A pass, a charge or an activity: not science, never moved."""
        return self.is_pass or self.is_charge or self.is_activity

    @property
    def slew_start(self) -> float:
        assert self.slew is not None
        return float(self.slew.slewstart)

    @property
    def arrival(self) -> float:
        assert self.slew is not None
        return float(self.slew.slewend)


class _BlockEnergy(NamedTuple):
    """A block's battery addition as last found, with what it was found from."""

    block: _Block
    entry: PlanEntry
    slew: Slew | None
    gspass: Pass | None
    values: tuple[object, ...]
    """The entry's begin, slew time, end, attitude and hold start, and the
    block's end, when the addition was found."""
    addition: Addition
    segment: int
    """The ledger segment the addition starts in."""


class StartState(BaseModel):
    """Where the spacecraft is when a plan takes over part-way through a run.

    Attributes:
        time: First time (Unix seconds) a new activity may start; the scheduler
            rounds it up to a simulation step.
        attitude: Body attitude the spacecraft holds from ``time`` until the
            first planned slew.
    """

    model_config = ConfigDict(frozen=True)

    time: float
    attitude: Attitude
    instrument_last_used: dict[str, float] = Field(default_factory=dict)
    """When each instrument last observed before ``time``, in Unix seconds,
    by name; an instrument that has not observed in the run is absent."""
    last_ended: dict[tuple[str, str | int], float] = Field(default_factory=dict)
    """When each activity, request and observation category last ended before
    ``time``, in Unix seconds, keyed as :attr:`WaitAfter.key` is, for the
    requests that wait after it (``Pointing.wait_after``); one that has not
    ended in the run is absent."""
    parallel_taken: dict[int, float] = Field(default_factory=dict)
    """Seconds of each activity that is never held as a block
    (``ScheduledActivity.parallel_only``) taken before ``time`` or in the
    entries committed before it, by the activity's obsid."""
    last_observed: Owner | None = None
    """The request of the last observation flown or committed before
    ``time``: its obsid, name and category, for the activities tied to the
    slew that leaves an observation (``ScheduledActivity.during_slew``)."""
    parallel_slews: tuple[tuple[float, float], ...] = ()
    """When each slew flown or committed before ``time`` ends, and the change
    of the Sun vector in the body frame over it, for the activities that
    wait for the spacecraft to settle (``settled_seconds``)."""
    last_slewed_to: int | None = None
    """The obsid of the request the last observation slew flown or committed
    before ``time`` went to, for the dump taken before a slew to another
    request (``thruster_dump.before_every_slew``); None before the first."""
    dumped_since_slew: bool = False
    """Whether a thruster dump has ended, or is committed to end, since that
    slew: the next slew then takes none."""
    activities_placed: bool = False
    """Whether the activities given with this state are already expanded
    into their repeats and moved clear of their exclusions, as a rolling
    run gives them (see :func:`~conops.targets.activity.with_repeats`)."""
    exclusion_waits: dict[int, tuple[tuple[str, float], ...]] = Field(
        default_factory=dict
    )
    """The time each request leaves after the activities that keep clear of
    it, where the activities are placed (see
    :func:`~conops.targets.activity.exclusion_waits`). A rolling run gives
    it because its later plans no longer hold the activities that are done."""
    repeat_from: dict[int, float] = Field(default_factory=dict)
    """The earliest a part of each repeat may be taken beside an
    observation, by the repeat's obsid, where the activities are placed."""
    repeat_begin_by: dict[int, float] = Field(default_factory=dict)
    """The latest the first part of each repeat may begin, by the repeat's
    obsid, where the activities are placed."""


class _Request(BaseModel):
    """A target being planned, with its remaining exposure."""

    target: Pointing
    merit: MeritBreakdown
    """Merit at the start of the horizon."""
    remaining: float
    windows: list[tuple[float, float]] = Field(default_factory=list)
    category: ObservationCategory
    steady_value: float = 0.0
    """Value of a snapshot apart from the completion deficit, which depends
    on what the plan has collected before it. For allocated time it includes
    the allocation's factor."""
    value_factor: float = 1.0
    """Factor on the completion deficit's value: the allocation's, for
    allocated time, as on the rest of its value."""
    span: tuple[float, float] | None = None
    """The span of allocated time the request is for, if it is for one."""
    whole: bool = False
    """Whether the exposure is placed as one snapshot or not at all: allocated
    time that took the rest of the target's exposure, so that none of it is
    left too short to plan."""
    cadence: float | None = None
    """Seconds a visit waits after the target's last one, when cadence counts."""
    visit_candidates: list[int] = Field(default_factory=list)
    """For a target with visit windows, the windows a visit may still be
    placed in, in order: not visited, not committed, and not yet closed."""
    skipped: set[int] = Field(default_factory=set)
    """Visit windows no placement could meet."""
    visit: int | None = None
    """The visit window the snapshot being placed is for."""
    placed_before: bool = False
    """Whether the plan has placed a snapshot of the target already: its
    remainder may then be shorter than ``ss_min``, as a target that has
    collected anything finishes with one in dispatch."""
    step: float = 0.0
    """The step the plan is built at: a remainder shorter than it is
    rounding, not a snapshot."""
    budget_left: float | None = None
    """Science the target's category and group may still collect within
    their time budgets, as the plan stands; None without a budget."""
    group: ObservationGroup | None = None
    """The observation group the target belongs to, if any: its window
    narrows the request's, its budget caps it, and it may prefer its
    targets one after another."""

    @property
    def budget_takes(self) -> float:
        """The least a placement must be able to collect within the
        category's budget: a visit of a sequence whole, else the minimum
        snapshot."""
        sequence = self.target.sequence
        if sequence is not None:
            return float(sequence.science_seconds)
        return self.minimum_snapshot

    @property
    def minimum_snapshot(self) -> float:
        """The least a snapshot of the request may collect now: ``ss_min``,
        or what remains where that is less and a snapshot has been placed,
        or the target has collected, before (see :func:`snapshot_min_seconds`)."""
        least = float(snapshot_min_seconds(self.target, self.step))
        if self.placed_before and not is_rounding_remainder(
            self.remaining, self.step, self.target.exporig
        ):
            least = min(least, self.remaining)
        return least

    @property
    def short_remainder(self) -> bool:
        """Whether what remains is shorter than ``ss_min`` and may still be
        placed, because a snapshot of the target has been placed or it has
        collected before. Such a remainder is placed after every request
        that can still take a full snapshot (see
        :meth:`PriorityScheduler._place_requests`). A request for a span of
        allocated time is not one: what it cannot place joins another span."""
        return (
            self.span is None
            and 0 < self.remaining < float(snapshot_min_seconds(self.target, self.step))
            and self.remaining >= self.minimum_snapshot
        )

    @property
    def pointing(self) -> Pointing:
        """The pointing the snapshot being placed observes: the target's,
        or the visit's own where its window gives it one."""
        return self.target.visit_pointing(self.visit)

    def select_visit(self, visit: int | None, ctx: SchedulingContext) -> None:
        """Place the next snapshot in visit window ``visit``: a visit with a
        pointing of its own is visible when that pointing is."""
        if visit == self.visit:
            return
        self.visit = visit
        self.windows = ctx.visibility_windows(self.pointing)

    @property
    def wants_more(self) -> bool:
        """Whether enough exposure is left for another snapshot: a remainder
        of any length once one has been placed."""
        if self.remaining <= 0 or self.remaining < self.minimum_snapshot:
            return False
        return self.budget_left is None or self.budget_left >= self.budget_takes

    @property
    def timed(self) -> bool:
        """Whether the target's visits have windows of their own."""
        return bool(self.target.visit_windows)

    @property
    def one_visit(self) -> bool:
        """Whether the target is visited once, in any one of its windows
        (``any_visit_window``): the windows are then alternative placements
        for the one visit."""
        return getattr(self.target, "any_visit_window", False) is True

    def visits_seconds(self, visited: bool = False) -> float:
        """The science of the visits still to place: one for each window a
        visit may go in, or one in all for a target visited in any one of
        its windows, and none once that one is ``visited``."""
        count = len(self.visit_candidates)
        if self.one_visit:
            count = 0 if visited else min(count, 1)
        return float(self.target.per_visit_seconds) * count

    @property
    def earliest_start(self) -> float | None:
        """When the snapshot being placed may begin collecting: its own
        earliest start or its visit window's, narrowed by its group's."""
        own = (
            self.target.visit_windows[self.visit].start
            if self.timed and self.visit is not None
            else self.target.earliest_start
        )
        group_start = self.group.window_start if self.group is not None else None
        if group_start is None:
            return own
        return group_start if own is None else max(own, group_start)

    @property
    def deadline(self) -> float | None:
        """By when the snapshot being placed must begin collecting: its own
        deadline or its visit window's, narrowed by its group's."""
        own = (
            self.target.visit_windows[self.visit].deadline
            if self.timed and self.visit is not None
            else self.target.deadline
        )
        group_deadline = (
            self.group.deadline_for(
                int(self.target.obsid),
                self.placed_before or self.target.collected_seconds > 0,
            )
            if self.group is not None
            else None
        )
        if group_deadline is None:
            return own
        return group_deadline if own is None else min(own, group_deadline)

    def open_visits(
        self,
        last_end: float | None,
        not_before: float,
        *,
        after_visit: int | None = None,
    ) -> list[int]:
        """The windows a visit may still go in, in order: the candidates not
        skipped, after the window of the visit that ended at ``last_end``,
        and still open at ``not_before``."""
        target = self.target
        # Calibration and inter-step slews can extend a sequence beyond the
        # next opening. Its recorded visit is authoritative when available.
        last = after_visit
        if last is None and last_end is not None:
            last = target.visit_index_at(last_end - target.per_visit_seconds)
        return [
            k
            for k in self.visit_candidates
            if k not in self.skipped
            and (last is None or k > last)
            and target.visit_windows[k].deadline >= not_before
        ]

    def next_visit(
        self,
        last_end: float | None,
        not_before: float,
        *,
        after_visit: int | None = None,
    ) -> int | None:
        """The window the next visit goes in, or None when none is left."""
        return next(
            iter(self.open_visits(last_end, not_before, after_visit=after_visit)), None
        )


def program_shares(seconds: Mapping[str, float]) -> dict[str, float]:
    """Return each program's fraction of the science seconds given."""
    total = sum(seconds.values())
    if total <= 0.0:
        return {}
    return {program: value / total for program, value in seconds.items()}


_MAX_DELAYED = 4
"""Most snapshots moved later to fit one before them."""

_BATTERY_RETRIES = 5
"""Later starts tried in a gap for a snapshot the battery refuses."""


class _Visit(NamedTuple):
    """A sequence visit built for one start: its block entry, its steps and
    their slews, where it leaves the spacecraft and when it ends."""

    entry: PlanEntry
    steps: list[PlanEntry]
    slews: list[Slew | None]
    attitude_out: Attitude
    end: float


class _StepPointingKey(BaseModel):
    """A sequence step's fixed geometry within one planning pass."""

    model_config = ConfigDict(frozen=True)

    obsid: int
    index: int
    visit: int | None
    base: tuple[str, str]
    roll: tuple[str | None, str | None]
    instrument_name: str | None


class _Move(NamedTuple):
    """A snapshot placed again later, to make room before it."""

    old_block: _Block
    request: _Request
    new_block: _Block
    slew: Slew
    lost: float
    """Collection seconds the move cut short."""


def _collection_seconds(block: _Block) -> float:
    """Return the science a block collects: a visit's science steps' collection."""
    if block.steps:
        return sum(
            step.collection_seconds_between(step.begin, step.end)
            for step in block.steps
            if not step.calibration
        )
    return block.entry.collection_seconds_between(block.entry.begin, block.entry.end)


def _usable(request: _Request, seconds: float) -> bool:
    """Whether ``seconds`` of the request's exposure are none or a snapshot's worth."""
    return seconds <= 0.0 or seconds >= float(snapshot_min_seconds(request.target))


def _long_enough(collection_seconds: float, ss_min: float) -> bool:
    """Whether a snapshot collects something, and at least ``ss_min``."""
    return collection_seconds > 0 and collection_seconds >= ss_min


def _attaching_parallel(
    schedule: Callable[["PriorityScheduler"], Plan],
) -> Callable[["PriorityScheduler"], Plan]:
    """``schedule`` followed, where it is the outermost call, by
    :meth:`PriorityScheduler._attach_parallel_activities`."""

    @wraps(schedule)
    def attaching(self: "PriorityScheduler") -> Plan:
        depth = self._schedule_depth
        self._schedule_depth = depth + 1
        try:
            plan = schedule(self)
            if depth:
                return plan
            plan = self._attach_parallel_activities(plan)
            beside = self._parallel_beside
            if not beside:
                return plan
            # Stretches took part of a block. Build the plan again with the
            # block shortened by that part, so that science is planned in
            # the time the block no longer holds.
            whole = self.activities
            self._parallel_prior = {
                a.obsid: (a, beside[a.obsid]) for a in whole if a.obsid in beside
            }
            self.activities = [
                a
                if a.obsid not in beside
                else a.model_copy(
                    update={
                        "duration_seconds": a.duration_seconds - beside[a.obsid],
                        "data_gb": a.data_gb
                        * (1.0 - beside[a.obsid] / a.duration_seconds),
                    }
                )
                for a in whole
                if a.obsid not in beside
                or beside[a.obsid] < a.duration_seconds - TIME_TOLERANCE_S
            ]
            try:
                again = self._attach_parallel_activities(schedule(self))
                met = self._parallel_prior_met
            except ActivitySchedulingError:
                met = False
            finally:
                self.activities = whole
                self._parallel_prior = {}
            if met:
                return again
            # The plan built around the shortened block has less room for
            # the stretches, so keep the whole block and shorten its entry.
            return self._attach_parallel_activities(schedule(self))
        finally:
            self._schedule_depth = depth

    return attaching


class PriorityScheduler:
    """Build a plan by placing requests in priority order at their earliest fit.

    Steps:

    1. Locked entries keep their collection windows and are placed first.
    2. Ground passes the spacecraft can reach are reserved.
    3. Requests are sorted by merit value at the start of the
       horizon (see :class:`~conops.targets.merit.MeritModel`). Each request is
       split into snapshots of up to ``ss_max`` seconds, never shorter than
       ``ss_min``, until its ``exptime`` is used or it no longer fits.

       Merit follows the plan as it would follow execution. With a
       completion-deficit weight, programs with a time share are re-ranked
       after every snapshot by the shares the plan delivers so far, counting
       science already collected. With a cadence weight, a target in a
       category with a cadence is visited no sooner than its cadence after
       its last collected visit, and kept a cadence clear of its other
       planned visits, before or after; each visit then has the full
       cadence value.
    4. Each snapshot goes in the earliest slot where every check
       :class:`~conops.ditl.DITL` will apply passes: the slew starts on a step,
       its path and the held attitude clear their mode's constraints, the
       target is visible when the slew starts (or, if ACS may slew before a
       target is visible, when it arrives), collection starts no earlier than
       the target's earliest start and by its deadline, and the following
       activity can still be reached.

    5. The plan keeps the battery above its planning level: every snapshot
       is checked against the energy the plan draws and generates, with a
       charge in every idle sunlit stretch one fits (see
       :class:`~conops.schedulers.BatteryLedger`), and the finished plan
       carries those charges as ``CHARGE`` entries.

    The plan is built for execution by :class:`~conops.ditl.DITL` with the same
    configuration, ephemeris, horizon and step size.

    Args:
        config: Mission configuration, with an ephemeris on its constraint.
        targets: Requests to plan. They are not modified.
        begin: Start of the planning horizon.
        end: End of the planning horizon.
        step_size: Simulation step in seconds; defaults to the ephemeris step.
        include_passes: Whether to reserve spacecraft tracking activities for passes.
        locked: Science entries to keep exactly where their collection windows
            are; the slews into them are recomputed.
        log: Event log for placements and rejections.
        simulation_start: Start of the simulation that will execute the plan,
            when the plan covers only part of it. Defaults to ``begin``.
        simulation_end: End of that simulation. Defaults to ``end``.
        passes: The run's predicted ground passes, where the caller has them;
            the plan then reserves those in its horizon instead of predicting
            the whole simulation's, which takes several seconds a day.
        start_state: Time and attitude the plan starts from, when it takes
            over from activities already committed. Without it the plan
            starts at ``begin`` from a freshly started spacecraft.
        reserved_seconds: Exposure, by obsid, already scheduled outside this
            plan and not yet collected; it is subtracted from each target's
            remaining exposure and counts towards its program's share.
        reserved_visits: When observations scheduled outside this plan and not
            yet collected will finish collecting, by obsid; a cadence target's
            next visit waits for its cadence after them.
        reserved_visit_windows: Last committed window index, by obsid, for
            windowed visits still to collect outside this plan. Merged with
            completed history so the same window cannot be placed again.
            Preferred to inferring a window from ``reserved_visits`` when
            calibration or inter-step slews extend a sequence. None uses
            that time-based fallback; an empty mapping reserves no whole
            window, allowing a pending cut attempt to be retried whole.
        held: Obsids of targets this plan does not place, though their
            science, collected and reserved, counts towards their programs'
            shares as every target's does.
        successor_retries: When a snapshot fits a gap but the activity after
            it cannot then be reached, how many later starts to try in that gap
            before giving up on it (default 3). This plans much faster when many
            requests cannot be placed, but can miss a fit late in a gap. None
            tries every start, which finds every fit.
        start_volume_gb: What is on the recorder when the horizon starts; the
            configured recorder's volume if None.
        start_deficit_wh: How far below full the battery is, in Wh, when the
            horizon starts; the configured battery's charge if None.
        start_drive_state: Where the solar-array drive is when the horizon
            starts; its configured initial state if None.
        allocated: Time allocated to requests, by obsid, such as from
            :meth:`~conops.schedulers.Allocation.allocated`. A request's
            allocated seconds in each span are planned in that span, worth
            ``allocation_bonus`` more; collection starting in the span counts.
            The rest of its exposure, and any allocated seconds that do not fit
            their span, are planned like an unallocated request, which may work
            ahead. None (the default) treats all requests alike.
        allocation_bonus: Fraction of a request's value its allocated time
            gains, so plans trade keeping to the allocation against merit.
            Zero ignores ``allocated`` altogether.
        start_momentum_eci_n_m_s: The stored momentum in inertial coordinates
            when the horizon starts, for the momentum forecast; the configured
            initial momentum if None.
    """

    scheduler_name = "priority"
    """Recorded in the plan's metadata."""
    _schedule_depth = 0
    """How many ``schedule`` calls of this scheduler are under way."""
    _parallel_beside: dict[int | None, float] = {}
    """Seconds the stretches of the last plan take of each activity that
    has a block, by the activity's obsid."""
    _parallel_prior: dict[int | None, tuple[ScheduledActivity, float]] = {}
    """While the plan is built again around shortened blocks: each activity
    whose block was shortened, as given, and the seconds its stretches took
    in the plan before, which this plan has to take again."""
    _parallel_prior_met = True
    """Whether the plan built around shortened blocks took those seconds."""

    def __init__(
        self,
        config: MissionConfig,
        targets: Sequence[Pointing],
        begin: datetime,
        end: datetime,
        *,
        step_size: int | None = None,
        include_passes: bool = True,
        locked: Sequence[PlanEntry] = (),
        log: DITLLog | None = None,
        simulation_start: datetime | None = None,
        simulation_end: datetime | None = None,
        start_state: StartState | None = None,
        reserved_seconds: Mapping[int, float] | None = None,
        reserved_visits: Mapping[int, float] | None = None,
        reserved_visit_windows: Mapping[int, int] | None = None,
        held: Iterable[int] = (),
        successor_retries: int | None = 3,
        start_volume_gb: float | Mapping[str, float] | None = None,
        start_deficit_wh: float | None = None,
        start_drive_state: SolarArrayDriveState | None = None,
        passes: Sequence[Pass] | None = None,
        allocated: Mapping[int, Sequence[AllocatedTime]] | None = None,
        allocation_bonus: float = 0.5,
        coverage: StationCoverage | None = None,
        activities: Sequence[ScheduledActivity] = (),
        start_momentum_eci_n_m_s: Sequence[float] | None = None,
    ) -> None:
        # Revalidate reused configurations before building an ephemeris.
        config.recorder_views(refresh=True)
        self.config = config
        self.targets = list(targets)
        self._targets_by_obsid: dict[int, Pointing] = {
            int(target.obsid): target for target in self.targets
        }
        """The targets by obsid (see :meth:`_target_of`)."""
        self.activities = assign_obsids(activities)
        """Fixed-time activities to reserve, in time order: each repeat of
        a repeating activity is one of them."""
        self._repeat_from: dict[int, float] = {}
        """The earliest a part of each repeat may be taken beside an
        observation, by obsid."""
        self._repeat_begin_by: dict[int, float] = {}
        """The latest the first part of each repeat may begin, by obsid."""
        if start_state is not None and start_state.activities_placed:
            self._repeat_from = dict(start_state.repeat_from)
            self._repeat_begin_by = dict(start_state.repeat_begin_by)
        else:
            self.activities, self._repeat_from, self._repeat_begin_by = with_repeats(
                self.activities,
                run_begin=(simulation_start or begin).timestamp(),
                run_end=(simulation_end or end).timestamp(),
                clear=self._clear_of_requests,
            )
        self._check_parallel_modes()
        self.dumps: list[ScheduledActivity] = []
        self.skipped_activities: list[ScheduledActivity] = []
        """Activities the plan does not reserve, the instrument each serves
        observing nothing around it (see :meth:`_skip_unused_activities`)."""
        self._skipped_activity_ids: set[int] = set()
        self._safe_hold_activities: dict[int, ScheduledActivity] = {}
        """The safe holds the plan placed after entries whose attitude
        cannot be held, by obsid (see :meth:`_park_tail`)."""
        self._dump_waits: dict[int, ScheduledActivity] = {}
        """For a reserved dump whose fixed firing attitude cannot be reached
        from what precedes it, by the dump's obsid, the hold reserved before
        it (see :meth:`_park_before_dump`)."""
        """The thruster dumps this scheduler has reserved where its momentum
        forecast reached the level, in time order."""
        self._firing_away: dict[float, Attitude] = {}
        """Where a dump called for at the time given fires, in place of the
        attitude held then, which is a pointing that takes no dump (see
        :meth:`_dump_away_from_quiet`)."""
        self._fired_at_quiet: set[float] = set()
        """When the dumps begin that stay at a pointing that takes no dump,
        no other place keeping the wheels within their capacity."""
        self._dump_floors: dict[int, float] = {}
        """The earliest each dump the planner called for may be reserved, by
        obsid, once an earlier reservation of it could not be placed (see
        :meth:`_postpone_dump`)."""
        self._slew_dump_memo: dict[tuple[float, Attitude], _Block | None] = {}
        """The dump taken before a slew to another request, by when the
        entry before it ends and the attitude it leaves (see
        :meth:`_slew_dump`)."""
        self._momentum_rejected: set[int] = set()
        self._placing_groups = False
        """Whether the requests being placed are those of consecutive
        observation groups, which are placed before the others."""
        self._placing_openings = False
        """Whether the pass being built places the requests that collect at
        their opening (see :meth:`_place_at_openings`)."""
        self._opening_visits: dict[int, set[int]] = {}
        """The visit windows that pass placed a visit in, by obsid."""
        """Targets whose visit stores more than the wheels' capacity from
        empty, or whose slew asks more of them at the slowest configured
        rate: not planned."""
        self._slew_caps: dict[int, float] = {}
        """The fraction of the configured slew rates the slew into each
        target is flown at, by obsid, where its momentum did not fit the
        wheels at full rate; shared with the context's slews."""
        self._reserving = False
        """Whether the fixed blocks are being placed (see :meth:`_reserve_fixed`)."""
        self._forecast_resets: list[float] = []
        """The ends of the dumps reserved in the current pass, not yet on the
        timeline: the forecast unloads the wheels at each."""
        self._visibility_windows: dict[int, list[tuple[float, float]]] = {}
        """Each target's visibility windows over the horizon, by obsid: the
        same for every pass of a plan, so computed once."""
        self._entry_windows: dict[
            tuple[int, tuple[float, float] | None, float | None], list[list[float]]
        ] = {}
        """Candidate entries' visibility windows (see :meth:`_entry_visibility`)."""
        self._sequence_pointings: dict[_StepPointingKey, Pointing] = {}
        self._science_hold_memo: tuple[
            SchedulingContext | None,
            dict[tuple[Attitude, float, float], float | None],
        ] = (None, {})
        """First science violations already found by the context given, by
        body attitude and span (see :meth:`_first_science_violation`)."""
        self._slew_path_memo: tuple[
            SchedulingContext | None, dict[tuple[object, ...], float | None]
        ] = (None, {})
        """First slew violations already found by the context given, by the
        slew's endpoints, timing and mode (see :meth:`_first_slew_violation`)."""
        self._block_energy_memo: tuple[
            BatteryLedger | None, dict[int, _BlockEnergy]
        ] = (None, {})
        """Each block's battery addition and segment from the ledger given,
        by the block's id, with the block and the values the addition was
        found from (see :meth:`_block_energy`)."""
        self._idle_energy_memo: tuple[
            BatteryLedger | None,
            dict[tuple[Attitude, float, float], tuple[Addition | None, int]],
        ] = (None, {})
        """Each idle hold's battery addition and segment from the ledger
        given, by attitude and span (see :meth:`_idle_energy`)."""
        self._peaks_memo: (
            tuple[BatteryLedger, Sequence[Additions], list[float]] | None
        ) = None
        """The battery peaks of the energy last asked about, with the ledger
        that gave them (see :meth:`_energy_peaks`)."""
        self._flown: list[_Block] = []
        """The blocks the entries of the last finished plan were written
        from (see :meth:`_finish`): the timeline's, with the dumps taken
        before slews and the observations written with a direct slew."""
        self.start_momentum_eci_n_m_s = (
            tuple(float(v) for v in start_momentum_eci_n_m_s)
            if start_momentum_eci_n_m_s is not None
            else None
        )
        """The stored momentum in inertial coordinates when the horizon
        starts; the configured initial momentum if None."""
        self.held = frozenset(int(obsid) for obsid in held)
        self._follows: dict[int, tuple[int, ...]] = {}
        """The requests each request follows (``Pointing.observe_after``), by
        obsid (see :meth:`_rule_release`)."""
        self._waits: dict[int, tuple[WaitAfter, ...]] = {}
        """The waits of each request (``Pointing.wait_after``), by obsid."""
        self._waiters: dict[tuple[str, str | int], list[tuple[int, float]]] = {}
        """The requests that wait after each activity, request and category,
        with the seconds each waits."""
        for target in self.targets:
            after = getattr(target, "observe_after", None)
            waits = getattr(target, "wait_after", None)
            # A test double's target follows nothing and waits for nothing.
            if isinstance(after, list) and after:
                self._follows[int(target.obsid)] = tuple(int(o) for o in after)
            if isinstance(waits, list) and waits:
                self._waits[int(target.obsid)] = tuple(waits)
                for wait in waits:
                    self._waiters.setdefault(wait.key, []).append(
                        (int(target.obsid), float(wait.seconds))
                    )
        self._rule_timeline: Sequence[_Block] | None = None
        """The timeline a placement is being tried on where that is not
        :attr:`timeline`: a decoder's (see :meth:`_rule_release`)."""
        self.start_drive_state = start_drive_state
        """Where the solar-array drive is when the horizon starts; its
        configured initial state if None."""
        self.begin = begin
        self.end = end
        self.step_size = step_size
        self.include_passes = include_passes
        self.locked = list(locked)
        self._owned_locked: list[PlanEntry] | None = None
        self.log = log if log is not None else DITLLog()
        self.simulation_start = simulation_start
        self.simulation_end = simulation_end
        self.passes = passes
        """The run's predicted ground passes, where the caller has them."""
        self.coverage = coverage
        """Link coverage for passes without spacecraft tracking, where the
        caller has it; built from the configuration otherwise."""
        self.start_state = start_state
        self._wait_clear_of_activities()
        self.reserved_seconds = dict(reserved_seconds or {})
        self.reserved_visits = dict(reserved_visits or {})
        self.reserved_visit_windows = (
            None if reserved_visit_windows is None else dict(reserved_visit_windows)
        )
        if successor_retries is not None and successor_retries < 0:
            raise ValueError("successor_retries must not be negative")
        self.successor_retries = successor_retries
        self.start_volume_gb = start_volume_gb
        """What is on the recorder when the horizon starts; the configured
        recorder's volume if None."""
        self.start_deficit_wh = start_deficit_wh
        """How far below full the battery is when the horizon starts; the
        configured battery's charge if None."""
        if allocation_bonus < 0.0:
            raise ValueError("allocation_bonus must not be negative")
        # A bonus of zero ignores when a request was allocated: its seconds
        # are then not held to their spans either.
        self.allocated = (
            None
            if allocated is None or allocation_bonus == 0.0
            else {int(obsid): list(spans) for obsid, spans in allocated.items()}
        )
        self.allocation_bonus = allocation_bonus
        self.unplaced: list[Pointing] = []
        """Targets left with at least ``ss_min`` of exposure unplanned."""
        self.plan = Plan()
        self._rest_of: dict[int, _Request] = {}
        """For each request for allocated time, by id, the request for the
        rest of its target's exposure."""
        self._planned_visits: dict[int, list[_Block]] = defaultdict(list)
        self._safe_holds: dict[int, Attitude | None] = {}
        """The safe hold attitude of each activity that follows, by the
        activity's obsid (see :meth:`_safe_hold`)."""
        self._slew_bound = float(
            Slew.duration_upper_bound(config.spacecraft_bus.attitude_control)
        )
        """The longest a slew takes: an activity that begins later than this
        after the block before it has time to be reached elsewhere."""
        self._cadences: dict[int, float] = {}
        """The cadence of each request that has one, by obsid."""
        """Cadence visits placed so far, by obsid. Allocated time can place
        a later visit first, so a visit is spaced from these on both sides."""
        self._refitting: _Block | None = None
        """A visit being placed again later, not spaced from itself."""
        self._momentum_seed: Plan | None = None
        """The preceding pass's plan, repaired around newly reserved dumps."""
        self._kept: list[_Block] = []
        """Science from the pass before that a pass planning on from a dump
        keeps where it stands (see :meth:`_keep_before`)."""
        self._kept_visits: dict[int, float] = {}
        self._kept_visit_windows: dict[int, int] = {}
        """When each target's last kept visit finishes collecting."""
        self._resume_from: float | None = None
        """Where a pass planning on from a dump places from: the first slew
        start the pass before does not keep; None for a pass that plans the
        whole horizon."""

    # ── Public API ────────────────────────────────────────────────────────

    def __init_subclass__(cls, **kwargs: object) -> None:
        # Each planner ends its own ``schedule`` differently, some changing
        # the plan after ``_finish``, so the stretches of the parallel
        # activities are attached where the outermost ``schedule`` returns.
        super().__init_subclass__(**kwargs)
        own = cls.__dict__.get("schedule")
        if own is not None:
            cls.schedule = _attaching_parallel(own)  # type: ignore[method-assign]

    @_attaching_parallel
    def schedule(self) -> Plan:
        """Build and return the plan, within the wheels' momentum where the
        configuration tracks it (see :meth:`_plan_within_momentum`)."""
        try:
            return self._plan_within_momentum(self._plan_once)
        finally:
            for target in self.targets:
                self._close_planned_series(target)

    @staticmethod
    def _close_planned_series(target: Pointing) -> None:
        """Take back the windows a plan gave the later visits of a series
        that has not begun: they are set when its first visit is flown."""
        if getattr(target, "visit_series", None) is not None:
            target.forget_planned_visits()

    def _plan_later_visits(self, request: _Request, block: _Block) -> None:
        """Open the later visits of a visit series whose first visit this
        plan has just placed, so that the plan holds them too.

        Their windows follow from when the first visit begins collecting. A
        plan that left them for the replan made when the series begins would
        place other science in their windows, which cannot then be moved
        where it is under way or unbroken. The first visit is not moved
        later once the others follow from it.
        """
        target = request.target
        opened = self._open_later_windows(target, block)
        if not opened:
            return
        visits = list(range(1, opened + 1))
        request.visit_candidates = [*request.visit_candidates, *visits]
        request.remaining += target.per_visit_seconds * len(visits)
        self._movable.pop(id(block), None)

    def _open_later_windows(self, target: Pointing, block: _Block) -> int:
        """Give a series that has not begun the windows of its later visits,
        from ``block`` where that is its first visit in this plan. Returns
        how many windows it opened."""
        if (
            getattr(target, "visit_series", None) is None
            or target.series_anchor is not None
            or block.entry.visit != 0
            or len(target.visit_windows) != 1
        ):
            return 0
        began = (
            block.entry.collection_begin
            if block.entry.collection_begin is not None
            else block.entry.begin
        )
        return target.plan_later_visits(float(began), self.ctx.uend)

    def _plan_once(self) -> Plan:
        """Build the plan with the activities and dumps reserved so far."""
        self._reserve_fixed()
        self._place_requests(self._with_allocated_time(self._requests()))
        return self._finish(self.timeline)

    def _plan_within_momentum(self, build: Callable[[], Plan]) -> Plan:
        """Build the plan, and where the forecast of the stored momentum
        along it reaches the level a thruster dump is called for at, reserve
        a dump there and build again, until no dump is called for.

        Each pass keeps the science of the pass before that ends by the dump
        it reserves and plans on from there with the dumps so far as fixed
        activities (see :meth:`_keep_before`), so the plan before a dump is
        the plan that fills the wheels to it; a dump found earlier than one
        already reserved replaces that one and those after it, which the
        next pass finds again if they are still needed. Optimizing planners
        also repair the preceding pass's plan as another incumbent under the
        new dumps; a changed priority order need not discard feasible science.
        Without thrusters
        the forecast is logged where it passes the capacity, and the plan
        stands.

        A dump goes between observations (see :meth:`_dump_placement`): after
        the one the forecast reaches the level inside, where the capacity is
        not reached inside it too; before it, where it is but the observation
        fits from empty wheels; a visit that does not fit from empty is not
        planned, and a plain observation that does not is cut at the level.

        Where the momentum of slews counts, a slew in which the wheels would
        reach the capacity is first flown slower (see :meth:`_cap_slew`), at
        the next configured rate fraction, and the plan built again; at the
        slowest, a dump goes before the observation where its slew fits from
        empty wheels, and the observation is not planned where it does not.
        """
        # Every planner enters here, including those overriding schedule().
        # Share exact integrations across this plan's momentum passes, then
        # start fresh on the next schedule if configuration or state changed.
        self._owned_locked = None
        self._sequence_pointings.clear()
        self._momentum_cache: SpanCache = {}
        self._momentum_seed = None
        self._dump_floors = {}
        self._firing_away = {}
        self._fired_at_quiet = set()
        self._slew_dump_memo = {}
        build = self._postponing_dumps(build)
        plan = build()
        forecast = self._momentum
        if forecast is None:
            return plan
        level = forecast.level_n_m_s
        capacity = forecast.capacity_n_m_s
        dump = self.config.spacecraft_bus.attitude_control.stored_momentum.thruster_dump

        def reserve(begin: float) -> ScheduledActivity | None:
            # Keep the dumps ending by begin and reserve another there.
            kept = [d for d in self.dumps if d.end <= begin]
            reserved = self._dump_activity(begin, DESATURATION_OBSID + len(kept))
            if reserved is None or reserved.end > self.ctx.uend:
                return None
            self.dumps = [*kept, reserved]
            return reserved

        for _ in range(_MAX_DUMPS):
            if capacity is not None:
                capped = self._cap_slew(capacity)
                if capped is True:
                    # A changed speed can alter every later handoff.
                    self._kept = []
                    self._resume_from = None
                    self._momentum_seed = plan
                    plan = build()
                    continue
                if isinstance(capped, tuple):
                    overload, obsid = capped
                    why = (
                        f"The wheels reach the {capacity} N m s capacity in the "
                        f"slew to {obsid} at {unixtime2date(overload)}"
                    )
                    if dump is None:
                        self._log(overload, f"{why}; no thrusters to empty them first")
                    else:
                        block = self._block_of(obsid)
                        assert block is not None
                        begin = self.ctx.floor_step(float(block.entry.begin))
                        if begin + dump.duration_seconds > self.ctx.uend:
                            return plan
                        if any(
                            abs(d.begin - begin) < TIME_TOLERANCE_S for d in self.dumps
                        ):
                            self._log(
                                overload,
                                f"{why} with a dump already reserved; the plan stands",
                            )
                            return plan
                        reserved = reserve(begin)
                        if reserved is None:
                            return plan
                        self._log(
                            begin,
                            f"{why}: thruster dump reserved before observation {obsid}, "
                            "whose slew would reach the capacity",
                            reserved.obsid,
                        )
                        self._keep_before(begin)
                        self._momentum_seed = plan
                        plan = build()
                        continue
            moved = self._move_dump_from_quiet(capacity)
            if moved is not None:
                self._keep_before(moved)
                self._momentum_seed = plan
                plan = build()
                continue
            if level is None:
                self._log_forecast_past_capacity()
                return plan
            assert dump is not None
            # Batch firings that fit existing idle holds without changing
            # attitude. If a firing displaces selected work or changes the
            # hold attitude, rebuild before forecasting later reservations.
            resume: float | None = None
            self._forecast_resets = []
            while len(self.dumps) < _MAX_DUMPS:
                crossing = self._next_momentum_crossing(level, waiting=True)
                if crossing is None:
                    break
                placement = self._dump_away_from_quiet(
                    self._dump_placement(crossing, capacity), capacity
                )
                if placement is None:
                    # The visit the crossing falls in is left out: the plan
                    # before it stands, and what followed it is placed again.
                    resume = crossing if resume is None else min(resume, crossing)
                    break
                begin, where = placement
                if begin + dump.duration_seconds > self.ctx.uend:
                    break
                if any(abs(d.begin - begin) < TIME_TOLERANCE_S for d in self.dumps):
                    # The same dump again: the crossing it answers stands
                    # with the wheels emptied there, so another pass would
                    # not change it.
                    self._log(
                        crossing,
                        f"Stored momentum reaches the planning level {level:.3f} "
                        f"N m s at {unixtime2date(crossing)} with a dump already "
                        f"reserved {where}; the plan stands",
                    )
                    break
                reserved = reserve(begin)
                if reserved is None:
                    break
                changes_timeline = dump.attitude.fixed_pointing is not None or any(
                    float(block.entry.begin) < reserved.end and begin < block.end
                    for block in self.timeline
                )
                self._log(
                    begin,
                    f"Stored momentum reaches the planning level {level:.3f} N m s "
                    f"at {unixtime2date(crossing)}: thruster dump reserved {where} "
                    f"at {unixtime2date(begin)}",
                    reserved.obsid,
                )
                if resume is None:
                    resume = begin
                self._forecast_resets.append(reserved.end)
                if changes_timeline:
                    # Later dump times must follow the displaced work, rather
                    # than preventing it from fitting at its new time.
                    break
            self._forecast_resets = []
            if resume is None:
                self._log_forecast_past_capacity()
                return plan
            self._keep_before(resume)
            self._momentum_seed = plan
            plan = build()
        self._log(
            self.ctx.uend,
            f"{_MAX_DUMPS} thruster dumps reserved; the plan may still fill the wheels",
        )
        return plan

    def _dump_activity(self, begin: float, obsid: int) -> ScheduledActivity | None:
        """Reserve a dump's firing after any configured ingress from ``begin``;
        None where its fixed firing attitude stays blocked to the end of the
        horizon, and the dump is left to the next plan."""
        dump = self.config.spacecraft_bus.attitude_control.stored_momentum.thruster_dump
        assert dump is not None
        away = self._firing_away.get(begin)
        begin = max(begin, self._dump_floors.get(obsid, begin))
        if begin + dump.duration_seconds > self.ctx.uend:
            return None
        fixed = away or dump.attitude.fixed_pointing
        if fixed is not None:
            before = [b for b in self.timeline if b.end <= begin]
            pred = before[-1] if before else self._origin
            slew = self.ctx.slew(
                self._start_attitude(pred, begin),
                fixed,
                begin,
                obstype=ObsType.IDLE,
                obsid=obsid,
            )
            firing = self._firing_start(
                fixed,
                begin,
                self.ctx.ceil_step(float(slew.slewend)),
                dump.duration_seconds,
                obsid,
            )
            if firing is None:
                return None
            begin = firing
        attitude = dump.attitude
        if away is not None:
            attitude = ActivityAttitude(
                kind="fixed", ra_deg=away[0], dec_deg=away[1], roll_deg=away[2]
            )
        return ScheduledActivity(
            name="Desaturation",
            begin=begin,
            duration_seconds=dump.duration_seconds,
            desaturation=True,
            obsid=obsid,
            attitude=attitude,
        )

    def _park_tail(self) -> bool:
        """Reserve a hold at a safe attitude after the timeline's last
        entry, where the attitude that entry leaves cannot be held in IDLE
        until the horizon ends; False where it can, where the timeline is
        empty, or where no safe attitude is found.

        An observation ends when its target is about to set, so the
        attitude it leaves is often one a safety limit is about to cross,
        the Earth's limb for one. Dispatch slews away from such an attitude
        as it flies. A plan has to say so: executed as it stands, the run
        would idle into the keep-out and enter safe mode. It also could not
        place anything later, since the spacecraft could neither stay until
        a later slew nor wait at the next target's attitude.

        The hold is a short activity at a fixed attitude that can be held
        from the slew's end until the horizon ends, reached by a slew whose
        path is clear. The spacecraft stays there afterwards, so whatever is
        placed later is reached from it.
        """
        if not self.timeline:
            return False
        last = self.timeline[-1]
        ctx = self.ctx
        step = ctx.step_size
        bound = self._longest_slew_steps()
        end = ctx.ceil_step(last.end)
        if end + 2 * step >= ctx.uend:
            return False
        unsafe = ctx.first_hold_violation(
            last.attitude_out, end, ctx.uend, ACSMode.IDLE
        )
        if unsafe is None:
            return False
        # The spacecraft stays where it is for as long as it can and still
        # slew away.
        depart = max(end, ctx.floor_step(unsafe - bound))
        window = min(ctx.uend, depart + _SAFE_HOLD_LOOKAHEAD_S)
        obsid = SAFE_HOLD_OBSID + sum(
            1 for block in self.timeline if block.entry.name == _SAFE_HOLD_NAME
        )
        # One roll of each pointing, the first offered, and the pointings
        # that can be held longest first.
        scored: list[tuple[float, Attitude]] = []
        seen: set[tuple[float, float]] = set()
        for pose in ctx.idle_hold_candidates(last.attitude_out, depart):
            pointing = (round(pose[0], 6), round(pose[1], 6))
            if pointing in seen:
                continue
            seen.add(pointing)
            if len(seen) > _SAFE_HOLD_POINTINGS:
                break
            violation = ctx.first_hold_violation(
                pose, depart + bound, window, ACSMode.IDLE
            )
            scored.append((inf if violation is None else violation, pose))
            # Enough pointings that can be held throughout: one of them is
            # reached by a clear slew, as a rule.
            if sum(1 for held, _ in scored if held == inf) >= _SAFE_HOLD_TRIALS:
                break
        scored.sort(key=lambda item: -item[0])
        for held_until, pose in scored[:_SAFE_HOLD_TRIALS]:
            if held_until < depart + 2 * bound:
                break
            slew = ctx.slew(
                last.attitude_out, pose, depart, obstype=ObsType.IDLE, obsid=obsid
            )
            arrival = ctx.ceil_step(float(slew.slewend))
            if (
                arrival + step >= ctx.uend
                or ctx.first_slew_violation(slew, ACSMode.SLEWING) is not None
                or ctx.first_hold_violation(
                    pose, float(slew.slewend), min(held_until, window), ACSMode.IDLE
                )
                is not None
                or ctx.first_hold_violation(
                    pose, arrival, arrival + step, ACSMode.ACTIVITY
                )
                is not None
            ):
                continue
            hold = ScheduledActivity(
                name=_SAFE_HOLD_NAME,
                begin=arrival,
                duration_seconds=step,
                obsid=obsid,
                attitude=ActivityAttitude(
                    kind="fixed", ra_deg=pose[0], dec_deg=pose[1], roll_deg=pose[2]
                ),
            )
            before = len(self.timeline)
            try:
                self._place_activity(hold)
            except ActivitySchedulingError:
                continue
            if len(self.timeline) == before:
                continue
            self._safe_hold_activities = {**self._safe_hold_activities, obsid: hold}
            self._log(
                depart,
                f"The attitude held after {last.entry.obsid} cannot be held past "
                f"{unixtime2date(unsafe)}; a hold at a safe attitude is reserved "
                f"at {unixtime2date(arrival)}",
                obsid,
            )
            return True
        return False

    def _postponing_dumps(self, build: Callable[[], Plan]) -> Callable[[], Plan]:
        """``build``, with a dump the planner called for tried later where
        it cannot be reserved. Such a dump is the planner's own to move; a
        mission activity that cannot be reserved still raises."""

        def postponing() -> Plan:
            while True:
                try:
                    return build()
                except ActivitySchedulingError as error:
                    if not self._postpone_dump(error.activity):
                        raise

        return postponing

    def _postpone_dump(self, activity: ScheduledActivity) -> bool:
        """Move a dump the planner called for later, where it or the hold
        before it could not be reserved: by one longest slew, and again each
        time that fails. The dumps after it are found again from the plan
        built with it. One with no start left inside the horizon is left to
        the next plan. False where ``activity`` is not such a dump."""
        index = next(
            (
                k
                for k, dump in enumerate(self.dumps)
                if activity.obsid == dump.obsid
                or self._dump_waits.get(dump.obsid or -1) is activity
            ),
            None,
        )
        if index is None:
            return False
        dump = self.dumps[index]
        assert dump.obsid is not None
        self.dumps = self.dumps[:index]
        self._dump_waits.pop(dump.obsid, None)
        self._dump_floors[dump.obsid] = dump.begin + self._longest_slew_steps()
        away = dump.attitude.fixed_pointing
        configured = (
            self.config.spacecraft_bus.attitude_control.stored_momentum.thruster_dump
        )
        if (
            away is not None
            and configured is not None
            and configured.attitude.fixed_pointing is None
        ):
            # Tried later, the dump fires at the attitude it was given away
            # from a pointing that takes no dump.
            self._firing_away[dump.begin] = away
        later = self._dump_activity(dump.begin, dump.obsid)
        if later is None:
            self._dump_floors[dump.obsid] = self.ctx.uend
            self._log(
                dump.begin,
                "The dump cannot be reserved before the horizon ends; it is "
                "left to the next plan",
                dump.obsid,
            )
        else:
            self._log(
                dump.begin,
                f"The dump cannot be reserved at {unixtime2date(dump.begin)}; "
                f"it is tried at {unixtime2date(later.begin)}",
                dump.obsid,
            )
            self.dumps.append(later)
        return True

    def _activities_to_reserve(self) -> list[ScheduledActivity]:
        """The activities the plan reserves: the mission's, the dumps the
        planner called for, and the hold before each dump that waits for
        its firing attitude."""
        reserved = {dump.obsid for dump in self.dumps}
        waits = [wait for obsid, wait in self._dump_waits.items() if obsid in reserved]
        held = [
            a
            for a in self.activities
            if a.obsid not in self._skipped_activity_ids
            and not a.parallel_only
            and a.during_slew is None
        ]
        return [*held, *self.dumps, *waits]

    def _category_name(self, target: object) -> str:
        """The name of the observation category of ``target``."""
        categories = self.config.observation_categories
        return str(categories.get_category(int(getattr(target, "obsid"))).name)

    def _clear_of_requests(self, activity: ScheduledActivity) -> ScheduledActivity:
        """``activity`` with its start moved clear of the request starts its
        exclusions name (``ScheduledActivity.exclusions``), as dispatch
        moves it: the starts are the ``earliest_start`` of the requests. An
        activity that is never a block has no start to move."""
        if not activity.exclusions or activity.parallel_only:
            return activity
        return activity.clear_of(
            exclusion_starts(activity, self.targets, self._category_name)
        )

    def _wait_clear_of_activities(self) -> None:
        """Make each request that an activity keeps clear of
        (``ActivityExclusion.before_seconds``) wait that long after the
        activity, as a request with ``Pointing.wait_after`` does. A plan
        knows when each observation begins, so no observation of such a
        request begins to collect within that time after a block of the
        activity, whether or not the request has an ``earliest_start``."""
        state = self.start_state
        waits = (
            state.exclusion_waits
            if state is not None and state.activities_placed
            else exclusion_waits(self.activities, self.targets, self._category_name)
        )
        for obsid, after in waits.items():
            for name, seconds in after:
                self._waits[obsid] = (
                    *self._waits.get(obsid, ()),
                    WaitAfter(activity=name, seconds=seconds),
                )
                self._waiters.setdefault(("activity", name), []).append(
                    (obsid, seconds)
                )

    def _stretch_limit(
        self, entries: Sequence[PlanEntry]
    ) -> Callable[[ScheduledActivity, PlanEntry, float, float], float]:
        """How far a stretch of a parallel activity may run beside one of
        the plan's ``entries``, for
        :func:`~conops.schedulers.parallel.parallel_stretches`: a function
        of the activity, the host entry and the time the stretch would run
        from and to, that gives its start where no part may be taken.

        An activity with exclusions (``ScheduledActivity.exclusions``) is
        not taken beside an observation of a request it is kept from being
        taken inside, and no simulation step of it falls in the time it
        keeps clear before the start of a request: the request's
        ``earliest_start``, as in dispatch, and the time each observation
        of the request in the plan begins to collect.

        A request that waits after an activity (``Pointing.wait_after``)
        was placed from the ends the plan had then, before its stretches
        were derived. So no stretch of the activity is taken beside an
        observation of such a request, as in dispatch, and none ends
        within the wait before such an observation begins to collect."""
        step = float(self.ctx.step_size)
        waiting: dict[str, dict[int, float]] = {}
        for target in self.targets:
            waits = getattr(target, "wait_after", None)
            # A test double's target waits for nothing.
            for wait in waits if isinstance(waits, list) else ():
                if wait.activity is not None:
                    seconds = waiting.setdefault(wait.activity, {})
                    obsid = int(target.obsid)
                    seconds[obsid] = max(seconds.get(obsid, 0.0), float(wait.seconds))
        observed = [
            (collection_begin(entry), self._owner_of(entry))
            for entry in entries
            if entry_obstype(entry) in PLAN_SCIENCE_OBSTYPES
        ]
        zones: dict[int, list[tuple[float, float]]] = {}

        def zones_of(activity: ScheduledActivity) -> list[tuple[float, float]]:
            assert activity.obsid is not None
            if activity.obsid not in zones:
                zones[activity.obsid] = sorted(
                    [
                        *exclusion_starts(activity, self.targets, self._category_name),
                        *(
                            (begins, exclusion.before_seconds)
                            for begins, owner in observed
                            for exclusion in activity.exclusions
                            if exclusion.before_seconds
                            and exclusion.applies_to(owner[1], owner[2])
                        ),
                        *(
                            (begins, waits[owner[0]])
                            for waits in (waiting.get(activity.name, {}),)
                            for begins, owner in observed
                            if owner[0] in waits
                        ),
                    ]
                )
            return zones[activity.obsid]

        def limit(
            activity: ScheduledActivity, entry: PlanEntry, at: float, until: float
        ) -> float:
            if entry_obstype(entry) in PLAN_SCIENCE_OBSTYPES:
                obsid, name, category = self._owner_of(entry)
                if obsid in waiting.get(activity.name, {}) or any(
                    exclusion.inside and exclusion.applies_to(name, category)
                    for exclusion in activity.exclusions
                ):
                    return at
            for start, before in zones_of(activity):
                if start - before < until and at < start:
                    # Whole steps that end before the time kept clear.
                    until = at + max(0.0, (start - before - at) // step) * step
            return until

        return limit

    def _within_resources(
        self,
        entries: Sequence[PlanEntry],
        limit: Callable[[ScheduledActivity, PlanEntry, float, float], float],
    ) -> Callable[[ScheduledActivity, PlanEntry, float, float], float]:
        """``limit`` (see :meth:`_stretch_limit`), followed by a check of
        how far the recorder and the battery let a stretch run beside one
        of the finished plan's ``entries``.

        The plan was checked against the recorder's planning limit and the
        battery's planning level before its stretches were derived. A
        stretch stores its data step by step while it is taken, and its
        instrument draws the power of the activity's mode instead of the
        mode it would otherwise be in. Each stretch is therefore added to
        the plan's recorder ledger at the steps it stores data on, and to
        the plan's battery forecast, and is cut to the whole steps for
        which the recorder stays below its limit and the battery above its
        level. A stretch whose first step does not fit is not taken. Data
        that a stretch takes from a block in the plan is subtracted from
        the block, and each stretch accepted is counted when the later ones
        are checked.

        The battery forecast is made from the blocks the plan's entries
        were written from (see :meth:`_finish`), which include the dumps
        taken before slews and the observations written with a direct slew.
        Where that forecast already goes below the level, no stretch that
        draws more power is taken from that time on, and none is taken
        earlier that would make the forecast reach the level sooner. Where
        ``entries`` are not the entries of those blocks, there is no
        forecast of them, and no stretch that draws more power is taken.
        """
        step = float(self.ctx.step_size)
        recorder = self._recorder_ledger(
            [e for e in entries if entry_obstype(e) == ObsType.GSP]
        )
        volumes = recorder.initial_volumes(entries)
        blocks: dict[int, PlanEntry] = {}
        for entry in entries:
            if (
                entry_obstype(entry) == ObsType.ACTIVITY
                and not entry.desaturation
                and entry.obsid not in self._parallel_prior
            ):
                blocks.setdefault(int(entry.obsid), entry)
        battery = self._battery
        own = {id(e) for block in self._flown for e in (block.steps or [block.entry])}
        energy = (
            self._timeline_energy(self._flown)
            if battery.active and own == {id(e) for e in entries}
            else None
        )
        over = battery.first_over_limit(energy) if energy is not None else None
        drawn: dict[float, float] = {}

        def data(
            activity: ScheduledActivity, at: float, until: float
        ) -> list[tuple[int, RecorderAmount]]:
            seconds = until - at
            stretch = ParallelActivity(
                name=activity.name,
                obsid=activity.obsid,
                begin=at,
                end=until,
                instrument_modes=activity.parallel_mode,
                data_gb=float(activity.data_gb)
                * seconds
                / float(activity.duration_seconds),
            )
            additions = [
                addition
                for piece in stretch_data(stretch, at, until, step, self.config)
                for addition in recorder.activity_additions(piece)
            ]
            block = blocks.get(int(activity.obsid or 0))
            if block is not None and activity.during_slew is None:
                moved = block.model_copy(update={"fixed_data_gb": stretch.data_gb})
                additions.extend(
                    (segment, combine_amounts(0.0, amount, -1.0))
                    for segment, amount in recorder.activity_additions(moved)
                )
            return additions

        def fits(
            additions: list[tuple[int, RecorderAmount]], more: dict[float, float]
        ) -> bool:
            if additions and not recorder.fits_all(volumes, additions):
                return False
            raised = [utime for utime, wh in more.items() if wh > 0.0]
            if not raised:
                return True
            if energy is None:
                return False
            # Nothing more is drawn from the time the plan's own forecast
            # goes below the level, and that time does not come earlier.
            if over is not None and max(raised) >= over:
                return False
            return battery.first_over_limit(energy, {**drawn, **more}) == over

        def within(
            activity: ScheduledActivity, entry: PlanEntry, at: float, until: float
        ) -> float:
            nonlocal volumes
            until = limit(activity, entry, at, until)
            if until <= at:
                return until
            stores = recorder.active and activity.data_gb > 0.0

            def trial(
                end: float,
            ) -> tuple[list[tuple[int, RecorderAmount]], dict[float, float]]:
                return (
                    data(activity, at, end) if stores else [],
                    battery.beside_draw(entry, activity.parallel_mode, at, end)
                    if battery.active
                    else {},
                )

            additions, more = trial(until)
            if not fits(additions, more):
                if not fits(*trial(min(until, at + step))):
                    return at
                # The most whole steps that fit, fewer than the stretch has.
                low, high = 1, ceil((until - at) / step - 1e-9) - 1
                while low < high:
                    middle = (low + high + 1) // 2
                    if fits(*trial(at + middle * step)):
                        low = middle
                    else:
                        high = middle - 1
                until = at + low * step
                additions, more = trial(until)
            volumes = recorder.add_all(volumes, additions)
            drawn.update(more)
            return until

        return within

    def _check_parallel_modes(self) -> None:
        """Raise unless each parallel activity puts its instrument in one of
        that instrument's internal modes, as dispatch requires."""
        for activity in self.activities:
            name = activity.for_instrument
            if not activity.parallel or name is None:
                continue
            instrument = next(
                (i for i in self.config.payload.instruments if i.name == name), None
            )
            own = (
                instrument.mode(activity.instrument_modes[name])
                if instrument is not None
                else None
            )
            if own is None or not own.internal:
                raise ValueError(
                    f"parallel activity {activity.name!r} needs "
                    f"{activity.instrument_modes[name]!r} to be an internal mode "
                    f"of {name!r} (InstrumentMode.internal)"
                )

    def _owner_of(self, entry: PlanEntry) -> Owner:
        """The request an observation entry belongs to: its obsid, the
        request's name and its category's. A step of a sequence visit
        belongs to the visit's request."""
        obsid = int(entry.obsid)
        target = self._targets_by_obsid.get(obsid)
        return (
            obsid,
            str(entry.name if target is None else target.name),
            self.config.observation_categories.get_category(obsid).name,
        )

    def _attach_parallel_activities(self, plan: Plan) -> Plan:
        """Write on the entries of the finished ``plan`` the stretches of
        the parallel activities they have room for (see
        :func:`~conops.schedulers.parallel.parallel_stretches`), and shorten
        the block of each activity by what its stretches take: a block
        taken whole in stretches is left out.

        The stretches follow from the final timings of the entries, so this
        runs once the plan is finished and nothing moves any more. Science
        is not shortened and no block is added for a stretch."""
        prior = self._parallel_prior
        self._parallel_beside = {}
        self._parallel_prior_met = True
        # What the stretches of the plan before took of a shortened block is
        # taken again as an activity of that length, up to where the block
        # begins, or would have begun where it is taken whole.
        wanted = [
            *(a for a in self.activities if a.parallel and a.obsid not in prior),
            *(
                a.model_copy(
                    update={
                        "duration_seconds": beside,
                        "data_gb": a.data_gb * beside / a.duration_seconds,
                    }
                )
                for a, beside in prior.values()
            ),
        ]
        if not wanted:
            return plan
        entries = sorted(plan.entries, key=lambda e: float(e.begin))
        state = self.start_state
        found = parallel_stretches(
            entries,
            [a for a in wanted if a.obsid not in self._skipped_activity_ids],
            payload=self.config.payload,
            ceil_step=self.ctx.ceil_step,
            step_size=float(self.ctx.step_size),
            run_begin=self.ctx.simulation_start.timestamp(),
            owner_of=self._owner_of,
            taken=state.parallel_taken if state is not None else None,
            slews=state.parallel_slews if state is not None else (),
            last_owner=state.last_observed if state is not None else None,
            repeat_from=self._repeat_from,
            begin_by=self._repeat_begin_by,
            kept_from=self._within_resources(entries, self._stretch_limit(entries)),
            block_begins={
                int(a.obsid): a.latest_start
                for a, _ in prior.values()
                if a.obsid is not None
            },
        )
        self._parallel_prior_met = all(
            found.taken.get(int(a.obsid or 0), 0.0) >= beside - TIME_TOLERANCE_S
            for a, beside in prior.values()
        )
        by_obsid = {a.obsid: a for a in wanted}
        kept: list[PlanEntry] = []
        held_again = {
            int(e.obsid) for e in entries if entry_obstype(e) == ObsType.ACTIVITY
        } & {int(obsid or 0) for obsid in prior}
        for index, entry in enumerate(entries):
            if entry_obstype(entry) != ObsType.ACTIVITY or entry.desaturation:
                # A stretch that ends what a shortened block leaves to be
                # taken in parallel does not complete the activity.
                entry.parallel_activities = [
                    stretch.model_copy(update={"completes": False})
                    if stretch.obsid in held_again
                    else stretch
                    for stretch in found.stretches.get(index, [])
                ]
            activity = by_obsid.get(int(entry.obsid))
            beside = found.taken.get(int(entry.obsid), 0.0)
            if (
                entry_obstype(entry) != ObsType.ACTIVITY
                or activity is None
                or beside <= 0.0
                or entry.obsid in prior
            ):
                kept.append(entry)
                continue
            whole = float(activity.duration_seconds)
            self._parallel_beside[activity.obsid] = min(beside, whole)
            if beside >= whole - TIME_TOLERANCE_S:
                continue
            held = (
                float(entry.begin)
                if entry.activity_hold_begin is None
                else float(entry.activity_hold_begin)
            )
            kept.append(
                entry.model_copy(
                    update={
                        "end": min(float(entry.end), held + whole - beside),
                        "activity_hold_end": held + whole - beside,
                        "exptime": whole - beside,
                        "ss_max": whole - beside,
                        "fixed_data_gb": float(activity.data_gb)
                        * (1.0 - beside / whole),
                    }
                )
            )
        plan.entries = kept
        return plan

    def _skip_unused_activities(self) -> bool:
        """Skip each activity that falls inside a consecutive group which
        does not use the activity's instrument, where the group leaves the
        instrument unused for long enough (``skip_if_unused_seconds``).
        Returns whether an activity was newly skipped.

        The groups are on the timeline before any other science, and no
        other science is placed between a group's first block and its last,
        so the instrument is known to observe nothing there. A group that
        began before the plan extends the stretch back to the instrument's
        last observation (``StartState.instrument_last_used``), or to the
        plan's start where it has made none.
        """
        pending = [
            activity
            for activity in self.activities
            if activity.skippable
            and activity.obsid not in self._skipped_activity_ids
            and activity.begin < self.ctx.uend
            and activity.latest_start + activity.duration_seconds > self.ctx.ustart
        ]
        if not pending:
            return False
        last_used = (
            self.start_state.instrument_last_used
            if self.start_state is not None
            else {}
        )
        found = False
        for group in self.config.observation_groups.consecutive:
            members = set(group.members)
            blocks = [
                block
                for block in self.timeline
                if not block.is_fixed and int(block.entry.obsid) in members
            ]
            if not blocks:
                continue
            targets = [
                self._targets_by_obsid[obsid]
                for obsid in group.members
                if obsid in self._targets_by_obsid
            ]
            begin = min(float(block.entry.begin) for block in blocks)
            end = max(float(block.end) for block in blocks)
            begun = any(
                target.collected_seconds > 0.0
                or self.reserved_seconds.get(int(target.obsid), 0.0) > 0.0
                for target in targets
            )
            for activity in pending:
                instrument = activity.for_instrument
                if instrument is None or activity.obsid is None:
                    continue
                if activity.obsid in self._skipped_activity_ids:
                    continue
                if any(uses_instrument(target, instrument) for target in targets):
                    continue
                since = begin
                if begun:
                    since = min(begin, last_used.get(instrument, self.ctx.ustart))
                if not activity.skipped_in(since, end):
                    continue
                self._skipped_activity_ids.add(activity.obsid)
                self.skipped_activities.append(activity)
                found = True
                self._log(
                    self.ctx.ustart,
                    f"Scheduled activity {activity.name} skipped: {instrument} "
                    f"observes nothing from {unixtime2date(since)} to "
                    f"{unixtime2date(end)}, through group {group.name!r}",
                )
        return found

    def _known_activity(self, obsid: int) -> ScheduledActivity | None:
        """The activity with ``obsid`` among those reserved and the safe
        holds this plan placed."""
        return next(
            (
                activity
                for activity in [
                    *self._activities_to_reserve(),
                    *self._safe_hold_activities.values(),
                ]
                if activity.obsid == obsid
            ),
            None,
        )

    def _firing_start(
        self,
        fixed: Attitude,
        called: float,
        arrival: float,
        duration: float,
        obsid: int,
    ) -> float | None:
        """When a dump at the fixed attitude ``fixed`` begins firing: at
        ``arrival``, when the slew from where the dump is called for
        reaches it, or later where the attitude cannot be held from then.

        A fixed firing attitude can be blocked when the dump is called for,
        by the Earth's limb once an orbit for one. The firing then waits
        for the first time the attitude can be held through it, before the
        wheels would reach their capacity, as dispatch waits. The spacecraft
        cannot stay where it is or wait at the firing attitude until then,
        so a hold is reserved from ``called`` until the attitude is allowed,
        at a safe attitude the planner finds as for any activity that holds
        the attitude it has. The firing begins one longest slew after the
        hold ends, so the slew to the firing attitude is flown wholly while
        that attitude is allowed.

        None where the attitude stays blocked to the end of the horizon with
        the wheels under their capacity: the dump is left to the next plan.
        """
        self._dump_waits.pop(obsid, None)
        step = self.ctx.step_size

        def across(begin: float, end: float) -> ScheduledActivity | None:
            # The mission's activity reserved across the approach, the firing
            # or the turn away from it. One that may slide is reserved at its
            # latest start and settles earlier where there is room, so only
            # the time from its latest start is taken.
            return next(
                (
                    a
                    for a in self.activities
                    if a.latest_start < end
                    and a.latest_start + a.duration_seconds > begin
                ),
                None,
            )

        bound = self._longest_slew_steps()
        # Reached directly, only the firing itself has to be allowed where
        # the plan has something after it to turn to. With nothing after it
        # the spacecraft stays at the firing attitude, so that has to be
        # allowed for one longest slew more, the time to leave it.
        followed = any(block.ready >= called for block in self.timeline)
        stay = duration if followed else duration + bound
        if (
            self.ctx.first_hold_violation(fixed, arrival, arrival + stay, ACSMode.DESAT)
            is None
            and across(called, arrival + duration + bound) is None
        ):
            return arrival
        latest = self._dump_latest_start(called, duration)
        search = arrival
        gave_way = False
        while True:
            legal = self.ctx.first_legal_hold(
                fixed, search, duration + bound, ACSMode.DESAT, latest
            )
            if legal is None:
                break
            # The hold before the firing, the slew, the firing and the turn
            # away from it keep clear of the mission's activities: a later
            # start is tried past one.
            other = across(legal - step, legal + bound + duration + bound)
            if other is None:
                break
            gave_way = True
            search = self.ctx.ceil_step(
                other.latest_start + other.duration_seconds + step
            )
        if legal is None and latest >= self.ctx.uend - duration:
            self._log(
                called,
                (
                    "The dump's firing finds no start clear of the scheduled "
                    "activities at which its attitude can be held before the "
                    "horizon ends"
                    if gave_way
                    else "The dump's firing attitude cannot be held before the "
                    "horizon ends"
                )
                + "; the dump is left to the next plan",
                obsid,
            )
            return None
        if legal is None:
            return arrival
        self._log(
            called,
            "The dump's firing attitude cannot be held from "
            f"{unixtime2date(arrival)}; it can from {unixtime2date(legal)}, and "
            f"the firing is reserved at {unixtime2date(legal + bound)}",
            obsid,
        )
        return legal + bound

    def _longest_slew_steps(self) -> float:
        """The longest slew's time, as a whole number of steps."""
        return ceil(self._slew_bound / self.ctx.step_size) * self.ctx.step_size

    def _park_before_dump(self, activity: ScheduledActivity) -> bool:
        """Reserve a hold at a safe attitude just before a dump the planner
        called for, where the dump's fixed firing attitude cannot be reached
        from what precedes it; False where the activity is not such a dump
        or the hold is reserved already.

        The spacecraft can neither stay where it is until the slew to the
        firing attitude nor arrive there early and wait, where both become
        unsafe in between. The hold is an activity that holds the attitude
        it finds, so the planner gives it a safe attitude with a validated
        slew, as for any such activity, and the spacecraft waits there. It
        ends one longest slew before the firing, which is then reached from
        it. Science may still be placed before the hold.
        """
        obsid = activity.obsid
        if (
            obsid is None
            or obsid in self._dump_waits
            or activity.attitude.fixed_pointing is None
            or not any(dump.obsid == obsid for dump in self.dumps)
        ):
            return False
        step = self.ctx.step_size
        begin = activity.begin - self._longest_slew_steps() - step
        if begin < self.ctx.ceil_step(self.ctx.ustart):
            return False
        wait = ScheduledActivity(
            name="Hold before thruster dump",
            begin=begin,
            duration_seconds=step,
            obsid=DUMP_WAIT_OBSID + (obsid - DESATURATION_OBSID),
        )
        self._dump_waits[obsid] = wait
        self._log(
            begin,
            "The dump's firing attitude cannot be reached from what precedes "
            "it; a hold at a safe attitude is reserved before it",
            obsid,
        )
        self._place_activity(wait)
        return True

    def _dump_latest_start(self, begin: float, duration: float) -> float:
        """The latest a dump called for at ``begin`` may start firing: where
        the plan as it stands would reach the wheels' capacity, or the last
        start that ends inside the horizon."""
        latest = self.ctx.uend - duration
        forecast = self._momentum
        capacity = forecast.capacity_n_m_s if forecast is not None else None
        if forecast is not None and capacity is not None:
            crossing = forecast.first_crossing(self.timeline, capacity, after=begin)
            if crossing is not None:
                latest = min(latest, crossing)
        return max(begin, latest)

    def _block_of(self, obsid: int) -> _Block | None:
        """The science block of ``obsid`` on the timeline, if placed."""
        return next(
            (
                b
                for b in self.timeline
                if int(b.entry.obsid) == obsid
                and entry_obstype(b.entry) not in (ObsType.ACTIVITY, ObsType.GSP)
            ),
            None,
        )

    def _cap_slew(self, capacity: float) -> bool | tuple[float, int]:
        """Where the momentum of slews counts and the forecast finds a slew
        in which the wheels reach ``capacity``, slow that observation's slew
        to the next configured rate fraction: True, and the plan is built
        again. At the slowest fraction, where the slew asks more of the
        wheels than the capacity even from empty, the observation is not
        planned: True again. Where it fits from empty, the wheels must be
        emptied before it: when the wheels reach the capacity and the
        observation's obsid, for the caller to reserve the dump. False
        where no slew overloads the wheels."""
        assert self._momentum is not None
        overload = self._momentum.first_slew_overload(self.timeline, capacity)
        if overload is None:
            return False
        utime, slew = overload
        block = next(
            (b for b in self.timeline if b.slew is slew or slew in b.step_slews),
            None,
        )
        if block is None:
            return False
        obsid = int(block.entry.obsid)
        fractions = self.config.spacecraft_bus.attitude_control.stored_momentum.slew_rate_fractions
        current = self._slew_caps.get(obsid, 1.0)
        index = fractions.index(current) if current in fractions else 0
        if index + 1 < len(fractions):
            self._slew_caps[obsid] = fractions[index + 1]
            self._log(
                utime,
                f"The wheels reach the {capacity} N m s capacity in the slew to "
                f"{obsid} at {unixtime2date(utime)}: flown at "
                f"{fractions[index + 1]:g} of the slew rate",
                obsid,
            )
            return True
        loading = self._momentum.loading(block)
        if loading >= capacity:
            self._momentum_rejected.add(obsid)
            self._log(
                float(block.entry.begin),
                f"Observation {obsid} not planned: its slew asks {loading:.3f} N m s "
                f"of the wheels at {fractions[-1]:g} of the slew rate, more than "
                f"the {capacity} N m s capacity from empty",
                obsid,
            )
            return True
        return utime, obsid

    def _keep_before(self, time: float) -> None:
        """Keep the science placed before ``time`` for the next pass.

        The next pass puts the science blocks that end by ``time`` back on
        its timeline as they are, fixed, and places from the first slew
        start it lets go: what was tried before that and did not fit then
        does not fit now, as nothing before it has changed. The science let
        go is placed again, from the dump onwards or in the room an
        observation cut at the level leaves before it. A later dump found
        earlier than this one keeps less.
        """
        kept: list[_Block] = []
        let_go: list[_Block] = []
        for block in self.timeline:
            if block.is_fixed:
                continue
            (kept if block.end <= time else let_go).append(block)
        self._kept = kept
        self._resume_from = min(
            (float(block.entry.begin) for block in let_go), default=time
        )

    def _log_forecast_past_capacity(self) -> None:
        """Say where the plan's forecast reaches the capacity, if it does:
        the dumps reserved could not keep it within."""
        forecast = self._momentum
        if forecast is None or forecast.capacity_n_m_s is None:
            return
        capacity = forecast.capacity_n_m_s
        crossing = forecast.first_crossing(self.timeline, capacity, demand=True)
        if crossing is not None:
            dump = self.config.spacecraft_bus.attitude_control.stored_momentum.thruster_dump
            disposition = (
                "with the dumps reserved"
                if dump is not None
                else "with no thrusters to dump it"
            )
            self._log(
                crossing,
                f"The plan's forecast reaches the {capacity} N m s capacity at "
                f"{unixtime2date(crossing)} {disposition}",
            )

    def _dump_placement(
        self, crossing: float, capacity: float | None
    ) -> tuple[float, str] | None:
        """Where the dump called for by the forecast reaching the level at
        ``crossing`` goes: when it begins and, for the log, where. Between
        observations: at the crossing where no observation is under way
        there; after the observation under way where the capacity is not
        reached inside it; before it where the capacity is but the
        observation fits from empty wheels; at the crossing where a plain
        observation does not fit from empty, which cuts it there. None where
        a visit does not fit from empty: it is left out of the plan and
        nothing is reserved this pass."""
        assert self._momentum is not None
        dump = self.config.spacecraft_bus.attitude_control.stored_momentum.thruster_dump
        assert dump is not None
        run = self._run_without_dumps(crossing)
        if run is not None:
            around = self._dump_around_run(*run, capacity)
            if around is not None:
                return around
        block = next(
            (
                b
                for b in self.timeline
                if float(b.entry.begin) <= crossing < float(b.end) and not b.is_fixed
            ),
            None,
        )
        if block is None:
            return self._dump_around_fixed(crossing, capacity, dump.duration_seconds)
        obsid = int(block.entry.obsid)
        at_capacity = (
            self._next_momentum_crossing(capacity, demand=True)
            if capacity is not None
            else None
        )
        # The wheels go on filling through the dump: it must end within the capacity.
        after = self.ctx.ceil_step(float(block.end))
        if (
            run is None
            and dump.before_observation
            and self._under_level_after_dump(block)
        ):
            return (
                self.ctx.floor_step(float(block.entry.begin)),
                f"before observation {obsid}, which would reach the planning level",
            )
        if run is None and dump.inside_interruptible:
            inside = self._dump_inside(block, crossing, at_capacity)
            if inside is not None:
                return inside
        if at_capacity is None or at_capacity > after + dump.duration_seconds:
            return after, f"after observation {obsid}"
        assert capacity is not None
        loading = self._momentum.loading(block)
        if loading <= capacity:
            return (
                self.ctx.floor_step(float(block.entry.begin)),
                f"before observation {obsid}, which would reach the capacity",
            )
        if block.steps:
            self._momentum_rejected.add(obsid)
            self._log(
                float(block.entry.begin),
                f"Visit of {obsid} not planned: its loading of {loading:.3f} N m s "
                f"from empty wheels exceeds the {capacity} N m s capacity",
                obsid,
            )
            return None
        return (
            self.ctx.ceil_step(crossing),
            f"inside observation {obsid}, which stores more than the capacity",
        )

    def _run_without_dumps(
        self, time: float
    ) -> tuple[ObservationGroup, list[_Block]] | None:
        """The consecutive group that takes no dump between its first
        observation and its last (``ObservationGroup.momentum_dumps_inside``)
        and is under way on the timeline at ``time``, with its members'
        blocks in time order; None where there is none.

        A group is under way from the start of its first block to the end
        of its last. One that collected science before this plan, as a
        rolling run's replan finds a group it cut through, is under way
        from the plan's start."""
        for group in self.config.observation_groups.consecutive:
            if group.momentum_dumps_inside:
                continue
            members = set(group.members)
            blocks = sorted(
                (
                    block
                    for block in self.timeline
                    if not block.is_fixed and int(block.entry.obsid) in members
                ),
                key=lambda block: float(block.entry.begin),
            )
            if not blocks:
                continue
            begin = (
                self.ctx.ustart
                if self._begun_before_horizon(group)
                else float(blocks[0].entry.begin)
            )
            if begin <= time < float(blocks[-1].end):
                return group, blocks
        return None

    def _dump_around_run(
        self, group: ObservationGroup, blocks: Sequence[_Block], capacity: float | None
    ) -> tuple[float, str] | None:
        """Where the dump goes for a crossing of the planning level inside
        the run of a group that takes no dump inside; None where the
        capacity leaves it to the rules for any observation.

        The forecast along the timeline covers the members the group still
        has to observe, with the slews and waits between them. Where the
        group has not begun, and the forecast with the wheels unloaded
        where its first block begins stays under the planning level until
        the group's last block has ended, the dump goes before the first
        block. Otherwise the dump waits for the last block to end, as long
        as the capacity is not reached before the dump would end there.

        Where the capacity would be reached by then, a dump before the
        first block is taken if the group then stays within the capacity.
        If it does not, or the group has begun, the dump goes between two
        members: before the member in which the capacity would be reached,
        or after the last member that ends before it is reached."""
        forecast = self._momentum
        dump = self.config.spacecraft_bus.attitude_control.stored_momentum.thruster_dump
        assert forecast is not None and dump is not None
        level = forecast.level_n_m_s
        assert level is not None
        first, last = blocks[0], blocks[-1]
        begin = self.ctx.floor_step(float(first.entry.begin))
        after = self.ctx.ceil_step(float(last.end))
        clear_by = after + dump.duration_seconds
        name = repr(group.name)
        may_precede = not self._begun_before_horizon(
            group
        ) and not self._unloaded_before(first)

        def reached(limit: float, *, demand: bool = False) -> float | None:
            # When the group reaches ``limit`` with a dump before its first block.
            return forecast.first_crossing(
                self.timeline,
                limit,
                after=begin,
                reset_at=[*self._forecast_resets, begin],
                demand=demand,
            )

        if may_precede:
            at_level = reached(level)
            if at_level is None or at_level > clear_by:
                return begin, f"before group {name}, which takes no dump inside"
        at_capacity = (
            self._next_momentum_crossing(capacity, demand=True)
            if capacity is not None
            else None
        )
        if at_capacity is None or at_capacity > clear_by:
            return after, f"after group {name}, which takes no dump inside"
        assert capacity is not None
        if may_precede:
            full = reached(capacity, demand=True)
            if full is None or full > clear_by:
                return (
                    begin,
                    f"before group {name}, which would reach the capacity inside",
                )
        under_way = [b for b in blocks if float(b.entry.begin) <= at_capacity]
        if not under_way:
            return None
        member = under_way[-1]
        obsid = int(member.entry.obsid)
        before = self.ctx.floor_step(float(member.entry.begin))
        if at_capacity >= float(member.end):
            return (
                self.ctx.ceil_step(float(member.end)),
                f"after observation {obsid} of group {name}: the capacity would "
                "be reached before the group ends",
            )
        if (
            member is not first or self._begun_before_horizon(group)
        ) and at_capacity > before + dump.duration_seconds:
            if self._unloaded_before(member):
                return None
            return (
                before,
                f"before observation {obsid} of group {name}, which would reach "
                "the capacity",
            )
        return None

    def _unloaded_before(self, block: _Block) -> bool:
        """Whether a dump already ends where ``block`` begins: another dump
        before the block would find the wheels as that one leaves them."""
        begin = self.ctx.floor_step(float(block.entry.begin))
        step = self.ctx.step_size
        return any(
            begin - step <= d.begin + d.duration_seconds <= begin + step
            for d in [*self.dumps, *(a for a in self.activities if a.desaturation)]
        )

    def _level_after_dump_before(self, block: _Block) -> float | None:
        """When the forecast reaches the planning level after ``block``
        begins with the wheels unloaded there, as a dump before the block
        would leave them; None where it does not."""
        forecast = self._momentum
        assert forecast is not None
        level = forecast.level_n_m_s
        assert level is not None
        begin = self.ctx.floor_step(float(block.entry.begin))
        return forecast.first_crossing(
            self.timeline,
            level,
            after=begin,
            reset_at=[*self._forecast_resets, begin],
        )

    def _under_level_after_dump(self, block: _Block) -> bool:
        """Whether a dump taken before ``block`` keeps the forecast under the
        planning level until the block has ended
        (``thruster_dump.before_observation``): the forecast along the
        timeline with the wheels unloaded where the block begins, compared
        with the forecast as it stands, which reaches the level inside the
        block. The dump delays the block by its own length, so the second
        forecast has to stay under the level for that much longer."""
        dump = self.config.spacecraft_bus.attitude_control.stored_momentum.thruster_dump
        assert dump is not None
        if self._unloaded_before(block):
            return False
        crossing = self._level_after_dump_before(block)
        return crossing is None or crossing > float(block.end) + dump.duration_seconds

    def _dump_inside(
        self, block: _Block, crossing: float, at_capacity: float | None
    ) -> tuple[float, str] | None:
        """Where a dump called for at ``crossing`` goes for a block that can
        be split (``thruster_dump.inside_interruptible``); None where the
        block is not one.

        A block can be split where it is a plain observation of an
        interruptible category. The dump is reserved as a fixed activity,
        so the pass that follows ends the observation's collection its
        cleanup and handoff budget before the firing, and places what is
        left of its exposure after the dump with the other science. The
        firing begins once that budget is paid from the crossing, where the
        wheels stay under the capacity until the firing ends; at the
        crossing otherwise, with the collection ended that much earlier.

        A plan holds no snapshot shorter than the target's minimum, so
        where the level is reached before that much is collected the dump
        goes before the observation, which then begins after it. A replan
        made where an earlier plan split an observation finds the level
        reached as the second part begins, and reserves the dump there
        again. No dump goes before an observation that would reach the level
        again before its minimum snapshot is collected.
        """
        dump = self.config.spacecraft_bus.attitude_control.stored_momentum.thruster_dump
        assert dump is not None
        entry = block.entry
        obsid = int(entry.obsid)
        target = self._targets_by_obsid.get(obsid)
        if block.steps or target is None or entry.collection_begin is None:
            return None
        if not self._merit_model.category(target).interruptible:
            return None
        if self._quiet_pointing(block, block.attitude_out) is not None:
            return None
        budget = self.ctx.timing_for(obsid).post_collection_seconds
        collects = float(entry.collection_begin)
        ss_min = float(snapshot_min_seconds(target))
        for begin in (
            self.ctx.ceil_step(crossing + budget),
            self.ctx.ceil_step(crossing),
        ):
            if at_capacity is not None and at_capacity <= begin + dump.duration_seconds:
                continue
            if begin < float(block.end) and _long_enough(
                begin - budget - collects, ss_min
            ):
                return begin, f"inside observation {obsid}, which is interruptible"
        if crossing - collects >= ss_min or self._unloaded_before(block):
            return None
        # The dump delays the block by its own length.
        delay = dump.duration_seconds
        later = self._level_after_dump_before(block)
        if (
            later is None
            or later > float(block.end) + delay
            or later - budget - collects - delay >= ss_min
        ):
            return (
                self.ctx.floor_step(float(entry.begin)),
                f"before observation {obsid}, which reaches the planning level "
                "before its minimum snapshot is collected",
            )
        return None

    def _quiet_targets(self) -> list[Pointing]:
        """The targets of the categories that take no thruster dump at the
        pointing of their observations
        (``ObservationCategory.thruster_dumps_at_pointing``); empty where
        the dumps fire at a fixed attitude of their own, which is at no
        target's pointing."""
        dump = self.config.spacecraft_bus.attitude_control.stored_momentum.thruster_dump
        if (
            dump is None
            or dump.attitude.kind != "inherited"
            or all(
                category.thruster_dumps_at_pointing
                for category in self.config.observation_categories.categories
            )
        ):
            return []
        model = MeritModel(self.config)
        return [
            target
            for target in self.targets
            if not model.category(target).thruster_dumps_at_pointing
        ]

    def _quiet_pointing(self, block: _Block | None, attitude: Attitude) -> int | None:
        """The obsid of the target at whose pointing the spacecraft is while
        it holds ``attitude`` after ``block``, where that target's category
        takes no thruster dump there; None where a dump may fire.

        The spacecraft is at a target's pointing after a plain observation
        of the target, wherever a visit window pointed that observation. It
        is also there while the boresight, or the coordinates of the
        observation it holds the attitude of, are those of the target, of
        one of the target's visit windows or of the attitude the target is
        observed at, which differs from the target's coordinates for an
        instrument mounted off the boresight."""
        quiet = self._quiet_targets()
        if not quiet:
            return None
        here = [(float(attitude[0]), float(attitude[1]))]
        if block is not None and block is not self._origin and not block.is_fixed:
            obsid = int(block.entry.obsid)
            if not block.steps and any(int(t.obsid) == obsid for t in quiet):
                return obsid
            here.append((float(block.entry.ra), float(block.entry.dec)))
        for target in quiet:
            body = target.target_body_attitude()
            there = [
                (float(target.ra), float(target.dec)),
                (float(body[0]), float(body[1])),
                *(
                    (float(window.ra), float(window.dec))
                    for window in target.visit_windows
                    if window.ra is not None and window.dec is not None
                ),
            ]
            if any(
                angular_separation(ra, dec, other_ra, other_dec) <= _SAME_POINTING_DEG
                for ra, dec in here
                for other_ra, other_dec in there
            ):
                return int(target.obsid)
        return None

    def _held_at(self, time: float) -> tuple[_Block | None, Attitude]:
        """The attitude a dump that begins at ``time`` would hold, and the
        block the spacecraft was last slewed to; None for the attitude the
        plan starts from. An observation under way at ``time`` is that
        block: a dump reserved inside it follows its first part."""
        ended = [
            block
            for block in sorted(self.timeline, key=lambda b: float(b.entry.begin))
            if float(block.end) <= time + TIME_TOLERANCE_S
            or (
                not block.is_fixed
                and float(block.entry.begin) < time - TIME_TOLERANCE_S
            )
        ]
        if not ended:
            return None, self._start_attitude(self._origin, time)
        attitude = ended[-1].attitude_out
        slewed_to = next(
            (block for block in reversed(ended) if not block.follows), None
        )
        if slewed_to is not None and slewed_to.attitude_out != attitude:
            slewed_to = None
        return slewed_to, attitude

    def _dump_away_from_quiet(
        self, placement: tuple[float, str] | None, capacity: float | None
    ) -> tuple[float, str] | None:
        """``placement``, the place found for a dump, or another place
        where the dump would fire at the pointing of a target whose
        category takes no thruster dump there
        (``ObservationCategory.thruster_dumps_at_pointing``).

        The attitude tested is the one the dump would hold: that of the
        block the spacecraft was last slewed to before the dump begins, or
        the attitude the plan starts from. Where it is such a pointing,
        the forecast along the timeline is followed to the first block
        after it that leaves the spacecraft at another attitude. The
        timeline holds the waits before that block, such as the wait for a
        time with no antenna repoint before an observation that takes
        none, so the forecast covers them. The dump goes, in this order of
        preference:

        * after that block, where the capacity is not reached before the
          dump would end there;
        * before that block, at the attitude of that block, where that
          block is an observation and the capacity is not reached before
          the dump would end;
        * before the slew to the first of the observations that keep the
          spacecraft at the pointing, where the wheels unloaded there stay
          within the capacity until a dump can next be taken;
        * where ``placement`` put it, logged as taken at the pointing,
          where none of these keeps the wheels within the capacity.

        With nothing later on the timeline that leaves the pointing and the
        capacity not reached, the dump is left to the next plan."""
        if placement is None:
            return None
        begin, where = placement
        self._firing_away.pop(begin, None)
        at = self._quiet_pointing(*self._held_at(begin))
        if at is None:
            return placement
        dump = self.config.spacecraft_bus.attitude_control.stored_momentum.thruster_dump
        assert dump is not None and self._momentum is not None
        duration = dump.duration_seconds
        rule = f"the pointing of {at}, whose category takes no thruster dump there"
        blocks = sorted(self.timeline, key=lambda b: float(b.entry.begin))
        at_capacity = (
            self._next_momentum_crossing(capacity, demand=True)
            if capacity is not None
            else None
        )
        # When the last block that keeps the spacecraft at the pointing ends.
        leaves = begin
        away: _Block | None = None
        for block in blocks:
            if float(block.end) <= begin or block.follows:
                continue
            if self._quiet_pointing(block, block.attitude_out) is None:
                away = block
                break
            leaves = max(leaves, self.ctx.ceil_step(float(block.end)))
        until = leaves
        if away is not None:
            name = away.entry.name or str(away.entry.obsid)
            after = self.ctx.ceil_step(float(away.end))
            if at_capacity is None or at_capacity > after + duration:
                return after, f"after {name}, away from {rule}"
            # The slew the block is reached by is flown before the firing.
            fired = leaves + (float(away.ready) - float(away.entry.begin)) + duration
            until = fired
            if not away.is_fixed and at_capacity > fired:
                self._firing_away[leaves] = away.attitude_in
                return leaves, f"at the attitude of {name}, away from {rule}"
        elif at_capacity is None:
            self._log(
                begin,
                f"A thruster dump is called for at {rule}, and nothing planned "
                "later leaves it; the dump is left to the next plan",
            )
            return self.ctx.uend, where
        assert capacity is not None
        earlier = self._dump_before_quiet(begin, until, capacity)
        if earlier is not None:
            first, obsid = earlier
            return (
                first,
                f"before the slew to observation {obsid}: the capacity would be "
                f"reached before a dump can be taken away from {rule}",
            )
        return begin, f"{where}, at {rule}: no earlier dump keeps within the capacity"

    def _move_dump_from_quiet(self, capacity: float | None) -> float | None:
        """Move the first reserved dump that the plan as built leaves at a
        pointing that takes no dump, and return the time to plan on from;
        None where no dump is moved.

        A dump is placed against the plan it was called for in. The plan
        built with the dump reserved can differ before it, for one where a
        planner leaves out the first part of an observation the dump was
        to split, and the dump then holds the attitude of whatever that
        plan has before it. Such a dump is placed again against the plan
        as built (see :meth:`_dump_away_from_quiet`), and the dumps after
        it are found again."""
        if not self._quiet_targets():
            return None
        for index, dump in enumerate(self.dumps):
            begin = dump.begin
            if (
                dump.attitude.fixed_pointing is not None
                or begin in self._fired_at_quiet
                or self._quiet_pointing(*self._held_at(begin)) is None
            ):
                continue
            assert dump.obsid is not None
            placed = self._dump_away_from_quiet(
                (begin, "where it was placed"), capacity
            )
            assert placed is not None
            if placed[0] == begin and begin not in self._firing_away:
                self._fired_at_quiet.add(begin)
                self._log(begin, f"Thruster dump taken {placed[1]}", dump.obsid)
                continue
            self.dumps = self.dumps[:index]
            later = self._dump_activity(placed[0], dump.obsid)
            if later is not None and later.end <= self.ctx.uend:
                self.dumps.append(later)
            self._log(
                begin,
                f"The plan leaves the dump reserved at {unixtime2date(begin)} at "
                f"a pointing that takes none; it is reserved {placed[1]}",
                dump.obsid,
            )
            return min(begin, placed[0])
        return None

    def _dump_before_quiet(
        self, begin: float, until: float, capacity: float
    ) -> tuple[float, int] | None:
        """When a dump goes before the observations that keep the
        spacecraft at a pointing that takes no dump at ``begin``, and the
        obsid of the first of them; None where no such dump keeps the
        wheels within ``capacity`` until ``until``, or the spacecraft has
        been at the pointing since the plan started."""
        assert self._momentum is not None
        ended = [
            block
            for block in sorted(self.timeline, key=lambda b: float(b.entry.begin))
            if float(block.end) <= begin + TIME_TOLERANCE_S and not block.follows
        ]
        first: _Block | None = None
        while ended:
            first = ended.pop()
            before = self._held_at(float(first.entry.begin))
            if self._quiet_pointing(*before) is None:
                break
        else:
            return None
        start = self.ctx.floor_step(float(first.entry.begin))
        if first.is_fixed or start < self.ctx.ustart or self._unloaded_before(first):
            return None
        full = self._momentum.first_crossing(
            self.timeline,
            capacity,
            after=start,
            reset_at=[*self._forecast_resets, start],
            demand=True,
        )
        if full is not None and full <= until:
            return None
        return start, int(first.entry.obsid)

    def _dump_around_fixed(
        self, crossing: float, capacity: float | None, duration: float
    ) -> tuple[float, str]:
        """Where a dump goes for a crossing that falls in no observation: at
        the crossing, unless the crossing falls inside a scheduled activity
        or a contact, which a dump cannot interrupt. Then after that block
        where the capacity is not reached through the dump's own length,
        else before it, so the crossing is addressed rather than a dump held
        after the block for a crossing it leaves standing."""
        inside = next(
            (
                b
                for b in self.timeline
                if float(b.entry.begin) <= crossing < float(b.end)
                and entry_obstype(b.entry) in (ObsType.ACTIVITY, ObsType.GSP)
                and not b.entry.desaturation
            ),
            None,
        )
        if inside is None:
            return self.ctx.ceil_step(crossing), "between observations"
        name = inside.entry.name or str(inside.entry.obsid)
        what = "contact" if inside.is_pass else "activity"
        after = self.ctx.ceil_step(float(inside.end))
        at_capacity = (
            self._next_momentum_crossing(capacity, demand=True)
            if capacity is not None
            else None
        )
        if at_capacity is None or at_capacity > after + duration:
            return after, f"after {what} {name}"
        before = self.ctx.floor_step(float(inside.ready) - duration)
        if before < self.ctx.ustart:
            return after, f"after {what} {name}, which leaves no room before it"
        return before, f"before {what} {name}, which would reach the capacity inside"

    def _next_momentum_crossing(
        self, level: float, *, waiting: bool = False, demand: bool = False
    ) -> float | None:
        """When the forecast first reaches ``level`` that the dumps already
        reserved, or scheduled as activities, do not answer. A crossing
        inside a dump is answered: the wheels are empty when it ends. With
        ``waiting``, so is a crossing a dump follows, as long as the capacity
        is not reached before that dump begins: the dump was reserved to
        follow the observation the crossing falls in."""
        assert self._momentum is not None
        capacity = self._momentum.capacity_n_m_s
        # The dumps reserved and those the configuration schedules alike.
        dumps = sorted(
            [*self.dumps, *(a for a in self.activities if a.desaturation)],
            key=lambda d: d.begin,
        )
        resets = self._forecast_resets
        after: float | None = None
        while True:
            crossing = self._momentum.first_crossing(
                self.timeline, level, after=after, demand=demand, reset_at=resets
            )
            if crossing is None:
                return None
            answered = next(
                (d for d in dumps if d.begin - self.ctx.step_size <= crossing <= d.end),
                None,
            )
            if answered is None and waiting:
                following = next((d for d in dumps if d.begin > crossing), None)
                if following is not None:
                    at_capacity = (
                        self._momentum.first_crossing(
                            self.timeline,
                            capacity,
                            after=crossing,
                            demand=True,
                            reset_at=resets,
                        )
                        if capacity is not None
                        else None
                    )
                    if at_capacity is None or at_capacity >= following.begin:
                        answered = following
            if answered is None:
                return crossing
            after = answered.end

    def _reserve_fixed(self) -> None:
        """Start a timeline holding the locked entries and reachable passes."""
        self._reserving = True
        earlier = getattr(self, "ctx", None)
        self.ctx = SchedulingContext(
            self.config,
            self.begin,
            self.end,
            step_size=self.step_size,
            simulation_start=self.simulation_start,
            simulation_end=self.simulation_end,
            passes=self.passes,
            coverage=self.coverage,
        )
        if (
            isinstance(earlier, SchedulingContext)
            and earlier.config is self.config
            and earlier.ephem is self.ctx.ephem
            and (earlier.ustart, earlier.uend) == (self.ctx.ustart, self.ctx.uend)
        ):
            # Each pass of a plan starts a context of the same configuration
            # and span, in which the slews and rolls of the passes before it
            # are the same.
            self.ctx.share_memos(earlier)
        for target in self.targets:
            own = getattr(target, "own_timing", None)
            if isinstance(own, ObservationTiming):
                self.ctx.register_timing(int(target.obsid), own)
            # A visit series not yet begun is planned from its first visit,
            # in the next span the rest of the series can follow from. The
            # later visits are planned once this plan has placed the first
            # (see :meth:`_plan_later_visits`): each pass places it afresh.
            if getattr(target, "visit_series", None) is not None:
                self._close_planned_series(target)
                target.open_series(self.ctx.ustart)
        self.ctx.slew_rate_fractions = self._slew_caps
        self._battery = self._battery_ledger()
        self._momentum: MomentumForecast | None = None
        if self.config.spacecraft_bus.attitude_control.stored_momentum.enabled:
            self._momentum = MomentumForecast(
                self.config,
                self.ctx,
                start_momentum_eci_n_m_s=self.start_momentum_eci_n_m_s,
                start_attitude=(
                    self.start_state.attitude if self.start_state is not None else None
                ),
                cache=getattr(self, "_momentum_cache", None),
            )
            self._momentum.expand = self._with_slew_dumps
        self._gap_charges_cache: dict[
            tuple[object, ...], tuple[list[_Block], Slew | None]
        ] = {}
        """Charges by gap (see :meth:`_gap_charges`)."""
        self._next_charge_obsid = CHARGE_OBSID
        self._energy: tuple[Additions, ...] = tuple(
            () for _ in range(self._battery.segments)
        )
        """What the plan draws from the battery, by segment and in time order."""
        self.timeline: list[_Block] = []
        self._movable: dict[int, _Request] = {}
        """Science blocks placed by this scheduler that may move later, by id,
        with their requests; locked entries and passes never move."""
        self._successor_blocked = False
        """Whether the last gap searched held a fit that only the activity
        after it prevented."""
        self.unplaced = []
        self._origin: _Block | None = None
        if self.start_state is not None:
            time = self.ctx.ceil_step(self.start_state.time)
            attitude = self.start_state.attitude
            self._origin = _Block(
                entry=PlanEntry(),
                attitude_in=attitude,
                attitude_out=attitude,
                ready=time,
                end=time,
            )

        kept = {id(block.entry) for block in self._kept}
        if self._owned_locked is None:
            # Read caller edits at planning time; reconnect only owned copies.
            self._owned_locked = [entry.model_copy() for entry in self.locked]
        for entry in self._owned_locked:
            if id(entry) not in kept:
                self._place_locked(entry)
        # Mandatory holds reserve their windows before optional contacts;
        # a contact can be acquired later or omitted when it cannot fit.
        for activity in sorted(self._activities_to_reserve(), key=lambda a: a.begin):
            if (
                activity.begin < self.ctx.uend
                and activity.latest_start + activity.duration_seconds > self.ctx.ustart
            ):
                self._place_activity(activity)
        if self.include_passes:
            for gspass in self.ctx.predict_passes():
                if gspass.requires_tracking:
                    self._place_pass(gspass)
        # After the passes and activities, as the science was placed: each
        # kept block keeps its slew and re-slews what now follows it.
        retained = []
        for block in self._kept:
            if self._insert_kept(block):
                retained.append(block)
            else:
                # A rejected retained block must be eligible for placement again,
                # including the time before the previous momentum resume point.
                self._resume_from = min(
                    block.slew_start,
                    self._resume_from
                    if self._resume_from is not None
                    else block.slew_start,
                )
        self._kept = retained
        kept = {id(block.entry) for block in self._kept}
        # A series whose first visit is kept or locked, and not yet flown,
        # has its later visits planned from that visit.
        in_series = {
            int(target.obsid): target
            for target in self.targets
            if getattr(target, "visit_series", None) is not None
        }
        for block in self.timeline:
            begun = in_series.get(int(block.entry.obsid))
            if begun is not None and not block.is_fixed:
                self._open_later_windows(begun, block)
        self._kept_visits = {}
        self._kept_visit_windows = {}
        for block in self._kept:
            end = block.entry.collection_end
            if end is not None:
                obsid = int(block.entry.obsid)
                self._kept_visits[obsid] = max(
                    self._kept_visits.get(obsid, float(end)), float(end)
                )
                if block.entry.visit is not None:
                    self._kept_visit_windows[obsid] = max(
                        self._kept_visit_windows.get(obsid, -1), block.entry.visit
                    )
        self._locked_visits: dict[int, list[tuple[float, float]]] = defaultdict(list)
        """Locked and kept science visits by obsid: when each slew starts
        and its collection ends. Cadence visits are kept clear of them."""
        for block in self.timeline:
            entry = block.entry
            if not block.is_fixed and entry.collection_end is not None:
                self._locked_visits[int(entry.obsid)].append(
                    (float(entry.begin), float(entry.collection_end))
                )
        self._ledger = self._recorder_ledger()
        self._volumes = self._ledger.initial_volumes(
            [block.entry for block in self.timeline if id(block.entry) not in kept]
        )
        """Science volume planned in each of the ledger's segments."""
        for block in self._kept:
            self._volumes = self._ledger.add_all(
                self._volumes, self._block_additions(block)
            )
        self._reserving = False
        for name, ledger, offset in self._ledger.members:
            limit = ledger.limit
            over = max(ledger.peaks(self._volumes[offset : offset + ledger.segments]))
            if limit is not None and over + 1e-9 >= limit:
                self._log(
                    self.ctx.ustart,
                    f"Recorder {name} reaches {over:.2f} Gb, its planning limit being "
                    f"{limit:.2f} Gb from locked entries and housekeeping alone",
                )
        self._energy = self._charged_energy(self.timeline)
        self._place_consecutive_groups()
        self._place_at_openings()
        if self._skip_unused_activities():
            # The group was laid out around an activity that is now skipped:
            # lay the timeline out again without it.
            self._reserve_fixed()

    def _place_consecutive_groups(self) -> None:
        """Place the requests of consecutive observation groups, before any
        other science is planned.

        A group needs time that holds no other science from its first
        observation to its last, so its blocks are placed first and then
        stay where they are: every planner plans the remaining science
        around them (see :meth:`_open_gaps`).
        """
        if not self.config.observation_groups.consecutive:
            return
        self._placing_groups = True
        try:
            self._place_requests(self._with_allocated_time(self._requests()))
        finally:
            self._placing_groups = False

    def _reserves_opening(self, target: Pointing) -> bool:
        """Whether the plan places ``target`` at its opening before it
        places other science: it collects at its opening
        (``Pointing.collect_at_opening``), it is not in a consecutive group,
        and it has an opening after the plan begins (see :meth:`_opens_at`).
        For a target with visit windows that is the opening of a window;
        which of them are still to visit is decided with its request (see
        :meth:`_requests`). For any other target it is its earliest start,
        and none of the target has been collected, committed or placed."""
        obsid = int(target.obsid)
        if getattr(target, "collect_at_opening", False) is not True or any(
            obsid in group.members
            for group in self.config.observation_groups.consecutive
        ):
            return False
        if target.visit_windows:
            return any(
                self._opens_at(target, window.start) > self.ctx.ustart
                for window in target.visit_windows
            )
        return (
            self._opens_at(target, target.earliest_start) > self.ctx.ustart
            and not target.collected_seconds > 0.0
            and not self.reserved_seconds.get(obsid, 0.0) > 0.0
            and not any(
                int(block.entry.obsid) == obsid
                for block in self.timeline
                if not block.is_fixed
            )
        )

    def _opens_at(self, target: Pointing, own: float | None) -> float:
        """When ``target`` may begin collecting, as its request has it (see
        ``_Request.earliest_start``): ``own``, its earliest start or the
        start of one of its visit windows, or the start of its observation
        group's window where that is later. Minus infinity with neither."""
        group = self.config.observation_groups.group_of(int(target.obsid))
        starts = (own, group.window_start if group is not None else None)
        return max(
            (float(start) for start in starts if start is not None), default=-inf
        )

    def _place_at_openings(self) -> None:
        """Place the requests that collect at their opening (see
        :meth:`_reserves_opening`) before any other science is planned: one
        snapshot of a request with an earliest start, and one visit in each
        visit window that opens after the plan begins and is still to visit.

        Each begins collecting at the opening, or as soon after it as the
        fixed blocks allow, and then stays where it is: every planner plans
        the remaining science around it, and a snapshot placed before it
        ends in time for the slew from its own attitude and the setup. The
        rest of the request's exposure, and a visit whose window was open
        when the plan began or has no place in this pass, is placed with the
        other science.
        """
        self._opening_visits = {}
        if not any(self._reserves_opening(target) for target in self.targets):
            return
        placed = {id(block) for block in self.timeline}
        unplaced = list(self.unplaced)
        self._placing_openings = True
        try:
            requests = self._requests()
            for request in requests:
                if not request.timed:
                    request.remaining = min(
                        request.remaining, float(request.target.ss_max)
                    )
            self._rest_of = {}
            self._place_requests(requests)
        finally:
            self._placing_openings = False
        # A request that has no place at its opening is placed with the rest.
        self.unplaced = unplaced
        for block in self.timeline:
            if id(block) in placed:
                continue
            # It does not move later to make room before it.
            self._movable.pop(id(block), None)
            if block.entry.visit is not None and not block.is_fixed:
                self._opening_visits.setdefault(int(block.entry.obsid), set()).add(
                    block.entry.visit
                )

    def _recorder_ledger(
        self, contacts: Sequence[PlanEntry] | None = None
    ) -> RecorderLedgers:
        """The recorder over the horizon with the ground contacts on the
        timeline, or with ``contacts``."""
        return RecorderLedgers(
            self.config,
            self.ctx.ustart,
            self.ctx.uend,
            [block.entry for block in self.timeline if block.is_pass]
            if contacts is None
            else contacts,
            start_volume_gb=self.start_volume_gb,
            step_size=self.ctx.step_size,
            origin=self.ctx.origin,
            coverage=self.ctx.coverage,
        )

    def _ingress_deltas(
        self, block: _Block | None, slew: Slew | None
    ) -> list[tuple[int, float]]:
        if block is None or slew is None or not block.is_pass:
            return []
        return [
            *self._ledger.ingress_additions(
                block.entry, begin=float(slew.slewstart), slewtime=float(slew.slewtime)
            ),
            *((s, -v) for s, v in self._ledger.ingress_additions(block.entry)),
        ]

    def _fixed_data_changes(
        self, before: Sequence[_Block], after: Sequence[_Block]
    ) -> list[tuple[int, RecorderAmount]]:
        """Data moved with activities and pass ingress, excluding new science."""

        def events(
            blocks: Sequence[_Block],
        ) -> dict[int, list[tuple[int, RecorderAmount]]]:
            result: dict[int, list[tuple[int, RecorderAmount]]] = {}
            for block in blocks:
                if block.is_activity:
                    amounts = self._ledger.activity_additions(block.entry)
                elif block.is_pass:
                    amounts = list(self._ledger.ingress_additions(block.entry))
                else:
                    continue
                result[int(block.entry.obsid)] = [(s, v) for s, v in amounts if v]
            return result

        old, new = events(before), events(after)
        changes: list[tuple[int, RecorderAmount]] = []
        for obsid in sorted(old.keys() | new.keys()):
            prior, current = old.get(obsid, []), new.get(obsid, [])
            if prior != current:
                changes.extend((s, combine_amounts(0.0, v, -1.0)) for s, v in prior)
                changes.extend(current)
        return changes

    def _following_data_changes(
        self, pred: _Block, after: Sequence[_Block], slew: Slew | None
    ) -> list[tuple[int, RecorderAmount]]:
        """Preview resource changes along the following reconnection chain."""
        affected: list[_Block] = []
        for block in after:
            affected.append(block)
            if not block.follows:
                break
        # Most gaps have no data-bearing following hold or pass. Preserve that
        # fast path without constructing another connected timeline.
        if not self._fixed_data_changes([], affected):
            return []
        connected = self._reconnected(pred, after, slew)
        return self._fixed_data_changes(after, connected)

    def _battery_ledger(self) -> BatteryLedger:
        """The battery over the horizon, charging in its idle sunlit time."""
        battery = self.config.battery
        start_deficit = (
            self.start_deficit_wh
            if self.start_deficit_wh is not None
            else max(0.0, float(battery.watthour) - float(battery.charge_level))
        )
        return BatteryLedger(
            self.config,
            self.ctx.ustart,
            self.ctx.uend,
            start_deficit_wh=start_deficit,
            step_size=self.ctx.step_size,
            origin=self.ctx.origin,
            drive_state=self.start_drive_state,
        )

    def _first_science_violation(
        self, entry: PlanEntry, attitude: Attitude, begin: float, end: float
    ) -> float | None:
        """The context's first science violation, found once per attitude and span.

        For an entry that does not move, has no eclipse restriction and is
        checked at the body attitude, the context's answer depends only on
        the attitude and the grid steps in ``[begin, end)``, so it is kept
        per context and returned for the same arguments. Any other entry is
        passed to the context every time.
        """
        if (
            entry.moves
            or entry.forbids_eclipse() is True
            or entry.uses_mounted_attitude()
        ):
            return self.ctx.first_science_violation(entry, attitude, begin, end)
        ctx, memo = self._science_hold_memo
        if ctx is not self.ctx:
            memo = {}
            self._science_hold_memo = (self.ctx, memo)
        key = (attitude, float(begin), float(end))
        if key in memo:
            return memo[key]
        violation = self.ctx.first_science_violation(entry, attitude, begin, end)
        memo[key] = violation
        return violation

    def _first_slew_violation(self, slew: Slew, mode: ACSMode) -> float | None:
        """The context's first slew violation, found once per slew and mode.

        A slew's path is fixed by its endpoints, start, rate fraction and
        the kind and target it was built for, so the answer is kept per
        context under those and returned for an equal slew.
        """
        ctx, memo = self._slew_path_memo
        if ctx is not self.ctx:
            memo = {}
            self._slew_path_memo = (self.ctx, memo)
        key = (
            slew.startra,
            slew.startdec,
            slew.startroll,
            slew.endra,
            slew.enddec,
            slew.endroll,
            slew.slewstart,
            slew.slewend,
            slew.obstype,
            slew.obsid,
            slew.rate_fraction,
            mode,
        )
        if key in memo:
            return memo[key]
        violation = self.ctx.first_slew_violation(slew, mode)
        memo[key] = violation
        return violation

    def _energy_peaks(self, energy: Sequence[Additions]) -> list[float]:
        """The battery's peak in each segment for ``energy``, walked once
        when the same energy is asked about again straight after."""
        memo = self._peaks_memo
        if memo is not None and memo[0] is self._battery and memo[1] is energy:
            return memo[2]
        peaks = self._battery.peaks(energy)
        self._peaks_memo = (self._battery, energy, peaks)
        return peaks

    def _timeline_energy(self, timeline: Sequence[_Block]) -> tuple[Additions, ...]:
        """What a timeline draws from the battery, by segment, every span at the
        attitude the spacecraft holds through it: each block over its slew and
        hold, and the idle time between blocks at the attitude the block before
        leaves it in (the start state's, or a freshly started spacecraft's,
        before the first)."""
        ledger = self._battery
        planned: list[list[Addition]] = [[] for _ in range(ledger.segments)]
        cursor = self.ctx.ustart
        held = (
            self._origin.attitude_out
            if self._origin is not None
            else self.ctx.initial_attitude(self.ctx.ustart)
        )
        uend = self.ctx.uend
        block_energy = self._block_energy
        idle_energy = self._idle_energy

        for block in sorted(timeline, key=lambda b: float(b.entry.begin)):
            begin = float(block.entry.begin)
            if begin > cursor:
                idle, segment = idle_energy(held, cursor, begin)
                if idle is not None:
                    planned[segment].append(idle)
            addition, segment = block_energy(block)
            planned[segment].append(addition)
            if addition.end > cursor:
                cursor = addition.end
            held = block.attitude_out
        if uend > cursor:
            idle, segment = idle_energy(held, cursor, uend)
            if idle is not None:
                planned[segment].append(idle)
        return tuple(tuple(sorted(group)) for group in planned)

    def _idle_energy(
        self, held: Attitude, begin: float, end: float
    ) -> tuple[Addition | None, int]:
        """What idling at ``held`` over a span draws from the battery, and
        the segment it starts in: the ledger's hold addition, asked for once
        per ledger for each attitude and span."""
        ledger = self._battery
        owner, memo = self._idle_energy_memo
        if owner is not ledger:
            memo = {}
            self._idle_energy_memo = (ledger, memo)
        key = (held, begin, end)
        found = memo.get(key)
        if found is None:
            addition = ledger.hold_addition(held, ACSMode.IDLE, begin, end)
            found = (
                addition,
                ledger.segment(addition.begin) if addition is not None else 0,
            )
            memo[key] = found
        return found

    def _block_energy(self, block: _Block) -> tuple[Addition, int]:
        """A block's battery addition (see :meth:`_block_addition`) and the
        segment it starts in, asked of the ledger once while the block is
        unchanged.

        The ledger's addition is fixed by the entry, its slew and the times,
        attitude and hold start on the entry and block. The answer is kept
        with those, and used again only for the same block object with the
        same entry and slew objects and equal values; a visit's block is
        asked for every time.
        """
        if block.steps:
            addition = self._block_addition(block)
            return addition, self._battery.segment(addition.begin)
        ledger = self._battery
        owner, memo = self._block_energy_memo
        if owner is not ledger or len(memo) > _BLOCK_ENERGY_MEMO_SIZE:
            memo = {}
            self._block_energy_memo = (ledger, memo)
        entry = block.entry
        values = (
            entry.begin,
            entry.slewtime,
            entry.end,
            entry.ra,
            entry.dec,
            entry.roll,
            entry.activity_hold_begin,
            block.end,
        )
        found = memo.get(id(block))
        if (
            found is not None
            and found.block is block
            and found.entry is entry
            and found.slew is block.slew
            and found.gspass is block.gspass
            and found.values == values
        ):
            return found.addition, found.segment
        addition = self._block_addition(block)
        segment = ledger.segment(addition.begin)
        memo[id(block)] = _BlockEnergy(
            block, entry, block.slew, block.gspass, values, addition, segment
        )
        return addition, segment

    def _block_addition(self, block: _Block) -> Addition:
        """What a block draws from the battery over its slew and hold, with the
        panels' generation along the slew, at the attitude held, or along a
        contact's tracking profile. A contact goes on drawing until the
        spacecraft is at rest after it."""
        slew = block.slew
        if block.steps:
            addition = self._battery.visit_addition(
                block.steps,
                block.step_slews,
                (
                    (float(slew.startra), float(slew.startdec), float(slew.startroll))
                    if slew is not None
                    else None
                ),
            )
            assert addition is not None
            return addition
        addition = self._battery.addition(
            block.entry,
            rest=block.end if block.is_pass or block.entry.moves else None,
            path=slew.attitude if slew is not None else None,
            path_start=(
                (float(slew.startra), float(slew.startdec), float(slew.startroll))
                if slew is not None
                else None
            ),
            track=block.gspass.attitude_at if block.gspass is not None else None,
            path_at=slew.attitudes if slew is not None else None,
        )
        assert addition is not None
        return addition

    def _charged_energy(self, timeline: Sequence[_Block]) -> tuple[Additions, ...]:
        """A timeline's energy with the charges its full forecast requires."""
        charged, energy = self._charged_with_energy(list(timeline))
        return energy if energy is not None else self._timeline_energy(charged)

    def _block_additions(self, block: _Block) -> list[tuple[int, RecorderAmount]]:
        """Each science step's data in its store and contact segment."""
        if block.steps:
            return [
                addition
                for step in block.steps
                for addition in self._ledger.science_additions(
                    step,
                    step.collection_seconds_between(step.begin, step.end),
                    float(step.collection_begin or step.begin),
                )
            ]
        return self._ledger.science_additions(
            block.entry,
            _collection_seconds(block),
            float(block.entry.collection_begin or block.ready),
        )

    def _finish(self, timeline: Sequence[_Block]) -> Plan:
        """Record and return the plan for a finished timeline, with its
        charging; the timeline, charged, is then the scheduler's, which the
        momentum forecast reads and the next pass keeps from."""
        # The plan's last entry leaves the spacecraft where it is until the
        # horizon ends: at a safe attitude, if that one cannot be held.
        self.timeline = list(timeline)
        for _ in range(_MAX_SAFE_HOLDS):
            if not self._park_tail():
                break
        timeline = self._plan_charging(list(self.timeline))
        self._settle_sliding_activities(timeline)
        for block in timeline:
            for step in block.steps:
                step.visit_begin = float(block.entry.begin)
        self.timeline = timeline
        self._flown = self._with_slew_dumps(timeline)
        self.plan = Plan(
            entries=[
                step for block in self._flown for step in (block.steps or [block.entry])
            ],
            ground_contacts=(
                [
                    (span.begin, span.end, span.station)
                    for span in self.ctx.coverage.scheduled_passes
                ]
                if self.ctx.coverage is not None
                else None
            ),
            metadata={
                "scheduler": self.scheduler_name,
                "step_size": self.ctx.step_size,
            },
        )
        self._log_requirements(self.plan)
        return self.plan

    def _log_requirements(self, plan: Plan) -> None:
        """Log each violation of the mission's requirements that the plan
        alone shows, such as a slew over its class's time. The plan is not
        changed."""
        from ..requirements import check_requirements

        for violation in check_requirements(self.config, list(plan)).violations:
            self._log(
                violation.utime,
                f"Requirement {violation.requirement}: {violation}",
                violation.obsid,
            )

    def _place_requests(self, requests: Sequence[_Request]) -> None:
        """Place snapshots of the highest-ranked request at their earliest fit.

        Re-evaluate values after each snapshot: program shares can change,
        and merging leftover allocated seconds can dilute a request's bonus.
        Requests with only a remainder shorter than ``ss_min`` left are
        placed last (see :attr:`_Request.short_remainder`), except one that
        fits directly after the snapshot of it just placed (see
        :meth:`_continues`).
        """
        # The request for the rest of a target's exposure can start with none,
        # all of it allocated, and take allocated seconds that do not fit.
        active = [request for request in requests if request.wants_more]
        self._group_needed: dict[str, float] = defaultdict(float)
        """Time the requests of each consecutive group still take (see
        :meth:`_member_seconds`)."""
        for request in active:
            if request.group is not None and request.group.consecutive:
                self._group_needed[request.group.name] += self._member_seconds(request)
        order = {id(request): k for k, request in enumerate(requests)}
        placed = dict.fromkeys(order, 0)
        self._program_seconds = dict(self._delivered)
        """Science by program: collected, committed and planned so far."""
        self._cut_short: list[_Request] = []
        """Requests a move has cut short since the last placement."""
        following: ObservationGroup | None = self._group_under_way(active)
        """A group that prefers contiguity whose target was just placed: its
        other targets go next, as the queue follows a group in dispatch. A
        consecutive group is followed until it has finished, and from the
        start where it is already under way."""
        continuing: _Request | None = None
        """A request whose remainder, shorter than ``ss_min``, fits directly
        after the snapshot of it just placed. The spacecraft is already at
        the target, so it is placed next and not with the other short
        remainders."""
        continue_from: float | None = None
        """When that snapshot ends."""
        self._ranked_after: _Block | None = None
        """The snapshot placed last, which the next request is ranked as
        slewing from (see :meth:`_ranking_value`)."""
        while active:
            shares = program_shares(self._program_seconds)
            pool = active
            if self._follows:
                # A request waits for the requests it follows to be placed.
                pool = [r for r in active if self._may_follow_now(r)]
            if following is not None:
                members = [r for r in pool if r.group is following and r.wants_more]
                if members:
                    pool = members
                else:
                    following = None
            # A member of a consecutive group waits for the members before it.
            pool = [r for r in pool if self._members_turn(r, active)]
            if not pool:
                # Every remaining request follows a group member that this
                # plan is not placing, so none of them can be placed.
                waiting = len(active)
                self._drop_members_waiting(active)
                if self._follows and len(active) == waiting:
                    self._drop_followers_waiting(active)
                following = None
                continue
            # The original order breaks ties only; a merge can change value
            # even when completion-deficit balancing is disabled. A remainder
            # shorter than ``ss_min`` is placed after every request that can
            # still take a full snapshot, whatever its value: it costs a slew
            # for little science, so it takes only time no full snapshot used.
            request = max(
                pool,
                key=lambda r: (
                    not r.short_remainder or r is continuing,
                    *self._selection_key(r, shares),
                    -order[id(r)],
                ),
            )
            if request.timed:
                # The next window to visit; none left ends the request.
                request.select_visit(
                    request.next_visit(
                        self._last_visit.get(int(request.target.obsid)),
                        self.ctx.ustart,
                        after_visit=self._last_visit_window.get(
                            int(request.target.obsid)
                        ),
                    ),
                    self.ctx,
                )
                if request.visit is None:
                    request.remaining = 0.0
            request.budget_left = self._budget_left_in(
                request, self._category_seconds, self._group_seconds
            )
            not_before = self._cadence_release(request)
            if request is continuing and continue_from is not None:
                not_before = max(not_before or continue_from, continue_from)
            block = (
                self._place_snapshot(request, not_before)
                if request.wants_more
                else None
            )
            if block is None and request.wants_more and self._park_tail():
                # Nothing could follow the last entry, whose attitude cannot
                # be held: the spacecraft could neither stay there until a
                # later slew nor wait at the request's attitude. From a hold
                # at a safe attitude it can, so the request is tried again.
                block = self._place_snapshot(request, not_before)
            self._reactivate_cut_short(active, order)
            continuing = continue_from = None
            if block is None and request.timed and request.visit is not None:
                # This window cannot be met; the later ones may be.
                request.skipped.add(request.visit)
                if not request.one_visit:
                    request.remaining -= request.target.per_visit_seconds
                # A target visited in any one of its windows keeps its one
                # visit for the next window.
                if request.wants_more:
                    continue
            if block is not None:
                # Freeze the value the snapshot was selected at onto its entry,
                # as dispatch does: a Target of Opportunity must beat it to
                # interrupt the observation.
                before = self._programs_before(self.timeline, float(block.entry.begin))
                value = self._value(request, program_shares(before), block.entry)
                for entry in block.steps or [block.entry]:
                    entry.merit = value
                block.entry.merit = value
                collected = _collection_seconds(block)
                request.remaining -= collected
                if request.one_visit:
                    # Its one visit is placed: the other windows are dropped.
                    request.visit_candidates = []
                    request.remaining = 0.0
                request.placed_before = True
                placed[id(request)] += 1
                self._record_visit(request, block)
                self._plan_later_visits(request, block)
                self._ranked_after = block
                if request.short_remainder and self._continues(request, block):
                    continuing, continue_from = request, block.end
                following = self._group_to_follow(request)
                if request.wants_more:
                    continue
            # By identity: a request for allocated time can equal the request
            # for the rest of its target's exposure field for field.
            active[:] = [r for r in active if r is not request]
            unfinished = request.remaining >= max(
                request.minimum_snapshot, self.ctx.step_size
            )
            self._return_allocated_time(request, active, order)
            if unfinished:
                self._end_consecutive_group(request, active)

        # Insertion order need not be chronological: an earlier gap can be
        # filled after a future visit was selected. Refresh owned snapshots
        # from their actual predecessors, preserving committed entries.
        for block in self.timeline:
            placed_request = self._movable.get(id(block))
            if placed_request is None:
                continue
            before = self._programs_before(self.timeline, float(block.entry.begin))
            value = self._value(placed_request, program_shares(before), block.entry)
            for entry in [block.entry, *block.steps]:
                entry.merit = value

        # Checked once all are placed: moving a snapshot later to make room
        # can cut short a request that was already finished.
        for request in requests:
            self._return_allocated_time(request, None, order)
        # Subclasses place again from their own state, in time order.
        self._planned_visits = defaultdict(list)
        for request in requests:
            if id(request) in self._rest_of:
                continue
            request.budget_left = self._budget_left_in(
                request, self._category_seconds, self._group_seconds
            )
            if (
                request.remaining > 0
                and not request.wants_more
                and (
                    request.budget_left is not None
                    and request.budget_left < request.budget_takes
                )
            ):
                self._log(
                    self.ctx.ustart,
                    f"Target {request.target.obsid} left {request.remaining:.0f}s "
                    f"unplanned: its category's time budget leaves "
                    f"{request.budget_left:.0f}s",
                    request.target.obsid,
                )
            if request.wants_more:
                self.unplaced.append(request.target)
                self._log(
                    self.ctx.ustart,
                    f"Target {request.target.obsid} left {request.remaining:.0f}s "
                    f"unplanned after {placed[id(request)]} snapshot(s)",
                    request.target.obsid,
                )

    def _consecutive_group(self, obsid: int) -> ObservationGroup | None:
        """The consecutive observation group ``obsid`` is a member of, if any."""
        group = self._merit_model.groups.group_of(obsid)
        return group if group is not None and group.consecutive else None

    def _members_turn(self, request: _Request, active: Sequence[_Request]) -> bool:
        """Whether a request may be placed now as far as its group's order
        goes: always, unless it is in a consecutive group and a member
        before it still has exposure to collect."""
        return self._waits_for(request, active) is None

    def _waits_for(self, request: _Request, active: Sequence[_Request]) -> int | None:
        """The first member of a consecutive group that ``request`` has to
        follow and that is not finished, or None where it may be placed.

        A member is finished when it has no exposure left once the science
        on the timeline and the science committed outside it are counted.
        An earlier member that still needs exposure blocks ``request`` even
        when this plan is not placing that member (for example because it
        cannot be observed in the horizon). Placing ``request`` would then
        observe it out of order, so it is left for a later plan. A member
        that is not among the scheduler's targets is ignored.
        """
        group = request.group
        if group is None or not group.consecutive:
            return None
        position = group.members.index(int(request.target.obsid))
        placing = {int(r.target.obsid) for r in active}
        placed: dict[int, float] | None = None
        for obsid in group.members[:position]:
            if obsid in placing:
                return obsid
            target = self._targets_by_obsid.get(obsid)
            if target is None or target.done:
                continue
            if placed is None:
                placed = self._reserved_collection()
            exptime = target.exptime if target.exptime is not None else target.ss_max
            left = (
                float(exptime)
                - placed.get(obsid, 0.0)
                - self.reserved_seconds.get(obsid, 0.0)
            )
            if left >= snapshot_min_seconds(target, self.ctx.step_size):
                return obsid
        return None

    def _may_follow_now(self, request: _Request) -> bool:
        """Whether every request that ``request`` follows
        (``Pointing.observe_after``) has its exposure used by what is on the
        timeline, so that ``request`` can be placed after it."""
        return all(
            self._observed_before(obsid, self.timeline)
            for obsid in self._follows.get(int(request.target.obsid), ())
        )

    def _drop_followers_waiting(self, active: list[_Request]) -> None:
        """Remove each request that follows a request
        (``Pointing.observe_after``) whose exposure this plan does not use:
        it is left for a later plan."""
        dropped = [r for r in active if not self._may_follow_now(r)]
        active[:] = [r for r in active if self._may_follow_now(r)]
        for request in dropped:
            self._log(
                self.ctx.ustart,
                f"Target {request.target.obsid} follows "
                f"{list(self._follows[int(request.target.obsid)])}, which this "
                "plan does not observe in full: it is not placed",
                request.target.obsid,
            )

    def _drop_members_waiting(self, active: list[_Request]) -> None:
        """Remove each request whose consecutive group has an earlier member
        that still needs exposure and is not being placed in this plan. Such
        a request cannot be placed without breaking the group's order."""
        placing = {int(r.target.obsid) for r in active}
        waiting: dict[str, tuple[int, list[_Request]]] = {}
        for request in active:
            obsid = self._waits_for(request, active)
            if obsid is None or obsid in placing or request.group is None:
                continue
            waiting.setdefault(request.group.name, (obsid, []))[1].append(request)
        dropped = {id(r) for _, requests in waiting.values() for r in requests}
        active[:] = [r for r in active if id(r) not in dropped]
        for name, (obsid, requests) in waiting.items():
            self._log(
                self.ctx.ustart,
                f"Consecutive group {name!r} waits for member {obsid}, which "
                f"this plan does not place: members "
                f"{sorted({int(r.target.obsid) for r in requests})} are not placed",
                obsid,
            )

    def _group_under_way(self, active: Sequence[_Request]) -> ObservationGroup | None:
        """A consecutive group that has begun and has members still to
        place: one of its members has collected science, or has science
        committed or kept on the timeline. Its remaining members are placed
        before anything else."""
        on_timeline = {
            int(block.entry.obsid) for block in self.timeline if not block.is_fixed
        }
        begun = {
            int(target.obsid)
            for target in self.targets
            if target.done
            or target.collected_seconds > 0.0
            or self.reserved_seconds.get(int(target.obsid), 0.0) > 0.0
        }
        for request in active:
            group = request.group
            if group is None or not group.consecutive:
                continue
            if any(obsid in on_timeline or obsid in begun for obsid in group.members):
                return group
        return None

    def _end_consecutive_group(self, request: _Request, active: list[_Request]) -> None:
        """End a consecutive group at a member that cannot be finished: the
        members after it are not placed, since they follow it in order."""
        group = request.group
        if group is None or not group.consecutive:
            return
        obsid = int(request.target.obsid)
        if any(int(r.target.obsid) == obsid for r in active):
            return
        dropped = [r for r in active if r.group is group]
        if not dropped:
            return
        active[:] = [r for r in active if r.group is not group]
        self._log(
            self.ctx.ustart,
            f"Consecutive group {group.name!r} ends at member {obsid}, which "
            f"cannot be finished in this plan: members "
            f"{sorted({int(r.target.obsid) for r in dropped})} are not placed",
            obsid,
        )

    def _closed_gaps(self, timeline: Sequence[_Block]) -> frozenset[int]:
        """The positions of ``timeline`` between the first and the last
        block of a consecutive group, where no other science is placed."""
        if not self.config.observation_groups.consecutive:
            return frozenset()
        spans: dict[str, tuple[int, int]] = {}
        for index, block in enumerate(timeline):
            if block.is_fixed:
                continue
            group = self._consecutive_group(int(block.entry.obsid))
            if group is not None:
                first, _ = spans.get(group.name, (index, index))
                spans[group.name] = (first, index)
        return frozenset(
            index
            for first, last in spans.values()
            for index in range(first + 1, last + 1)
        )

    def _open_gaps(self, request: _Request) -> tuple[int, int, frozenset[int]]:
        """The timeline positions a snapshot of ``request`` may be placed
        at, as far as consecutive groups go: the first and last position,
        and the positions between them that are closed.

        No science of another target goes between the first and the last
        block of a consecutive group. A member of such a group goes after
        the group's last block and before the next science of another
        target. The group's first block goes where the time before the next
        science of another target is at least the exposure the group's
        requests still have to place, or runs to the end of the horizon.
        """
        timeline = self.timeline
        own = request.group if request.group is not None else None
        if own is not None and not own.consecutive:
            own = None
        spans: dict[str, tuple[int, int]] = {}
        own_members = set(own.members) if own is not None else set()
        for index, block in enumerate(timeline):
            if block.is_fixed:
                continue
            group = self._consecutive_group(int(block.entry.obsid))
            if group is None:
                continue
            first, _ = spans.get(group.name, (index, index))
            spans[group.name] = (first, index)
        closed: set[int] = set()
        for name, (first, last) in spans.items():
            if own is None or name != own.name:
                closed.update(range(first + 1, last + 1))
        lowest, highest = 0, len(timeline)
        if own is None:
            return lowest, highest, frozenset(closed)
        foreign = [
            index
            for index, block in enumerate(timeline)
            if not block.is_fixed and int(block.entry.obsid) not in own_members
        ]
        if own.name in spans:
            lowest = spans[own.name][1] + 1
            highest = next((index for index in foreign if index >= lowest), highest)
            return lowest, highest, frozenset(closed)
        if self._begun_before_horizon(own):
            return lowest, highest, frozenset(closed)
        needed = self._group_needed.get(own.name, 0.0)
        for index in range(len(timeline) + 1):
            following = next((k for k in foreign if k >= index), None)
            if following is None:
                continue
            pred = self._pred_at(index)
            free_from = max(
                self.ctx.ustart, pred.end if pred is not None else self.ctx.ustart
            )
            if float(timeline[following].entry.begin) - free_from < needed:
                closed.add(index)
        return lowest, highest, frozenset(closed)

    def _member_seconds(self, request: _Request) -> float:
        """Seconds a request still takes as a member of a consecutive group:
        the science it has left, the calibration steps and step slews of a
        sequence visit, and its setup and cleanup, as dispatch counts them.
        The slews between members are not counted. A group whose visits are
        mostly calibration runs far longer than its science, and it is the
        whole run that closes another request's window."""
        target = request.target
        timing = self.ctx.timing_for(int(target.obsid))
        overhead = 0.0
        if isinstance(target, Pointing) and target.sequence is not None:
            overhead = target.sequence_overhead_seconds(
                self.config.spacecraft_bus.attitude_control, timing
            )
        return (
            float(request.remaining)
            + float(overhead)
            + float(timing.setup_seconds)
            + float(timing.cleanup_seconds)
        )

    def _group_start_wait(self, request: _Request, block: _Block) -> float | None:
        """Until when the first observation of a consecutive group with no
        window of its own waits, where ``block`` would begin the group and
        close a time-bound request's window; None where the block may be
        placed (see :func:`~conops.config.observation_groups.group_start_wait`).

        The time-bound requests are the targets outside the group that
        have visit windows still to visit, or a deadline. One can go before
        the group where the group begins late enough to leave it a visit,
        or its shortest snapshot, after its window opens, and then the
        longest slew, from the request to the group.
        """
        group = request.group
        if group is None or not group.consecutive or group.has_window:
            return None
        members = set(group.members)
        if self._begun_before_horizon(group) or any(
            not placed.is_fixed and int(placed.entry.obsid) in members
            for placed in self.timeline
        ):
            return None
        needed = self._group_needed.get(group.name, 0.0)
        start = float(block.entry.collection_begin or block.ready)
        slew = self._longest_slew_steps()
        windows: list[tuple[float, float]] = []
        for target in self.targets:
            if int(target.obsid) in members or target.done:
                continue
            if target.visit_windows:
                windows.extend(
                    (
                        window.start + target.per_visit_seconds + slew,
                        window.deadline,
                    )
                    for index, window in enumerate(target.visit_windows)
                    if window.deadline >= self.ctx.ustart
                    and not target.visit_complete(index)
                )
            elif target.deadline is not None and target.deadline >= self.ctx.ustart:
                windows.append(
                    (
                        self.ctx.ustart
                        + snapshot_min_seconds(target, self.ctx.step_size)
                        + slew,
                        float(target.deadline),
                    )
                )
        return group_start_wait(start, needed, windows)

    def _begun_before_horizon(self, group: ObservationGroup) -> bool:
        """Whether a member of ``group`` collected science before this plan."""
        members = set(group.members)
        return any(
            int(target.obsid) in members
            and (
                target.done
                or target.collected_seconds > 0.0
                or self.reserved_seconds.get(int(target.obsid), 0.0) > 0.0
            )
            for target in self.targets
        )

    def _reactivate_cut_short(
        self, active: list[_Request], order: Mapping[int, int]
    ) -> None:
        """Put requests a move cut short back among those still to place.

        A finished request cut short by at least ``ss_min`` can be placed
        again. ``active`` keeps the original tie order; selection uses each
        request's current value. This always ends: a cut is
        only made when it raises the plan's value-weighted science.
        """
        waiting = {id(request) for request in active}
        for request in self._cut_short:
            if id(request) not in waiting and request.wants_more:
                active.append(request)
                waiting.add(id(request))
        self._cut_short = []
        active.sort(key=lambda request: order[id(request)])

    def _return_allocated_time(
        self,
        request: _Request,
        active: list[_Request] | None,
        order: Mapping[int, int],
    ) -> None:
        """Give allocated seconds that did not fit their span to the rest of
        the target's exposure, and put that back among ``active`` if it can
        now take another snapshot."""
        rest = self._rest_of.get(id(request))
        if rest is None or request.remaining <= 0.0:
            return
        sibling = None
        if active is not None and not _usable(rest, rest.remaining + request.remaining):
            # Too few for the rest to plan: a snapshot of the target's
            # allocated time still to place takes them instead.
            sibling = next(
                (
                    r
                    for r in active
                    if r is not request and self._rest_of.get(id(r)) is rest
                ),
                None,
            )
        if sibling is not None:
            self._merge_allocated_time(sibling, request)
            return
        rest.remaining += request.remaining
        request.remaining = 0.0
        if (
            active is not None
            and all(r is not rest for r in active)
            and rest.wants_more
        ):
            active.append(rest)
            active.sort(key=lambda r: order[id(r)])

    def _merge_allocated_time(self, into: _Request, request: _Request) -> None:
        """Move ``request``'s remaining seconds to ``into``, a request for
        allocated time of the same target, with the bonus each part of them
        has in ``into``'s span: the factor becomes their seconds-weighted
        mean. Seconds from another span have none of their bonus there.
        ``into`` is placed whole while one snapshot holds it."""
        seconds = into.remaining + request.remaining
        moved = request.value_factor if request.span == into.span else 1.0
        factor = (into.value_factor * into.remaining + moved * request.remaining) / (
            seconds
        )
        into.steady_value = into.steady_value / into.value_factor * factor
        unallocated = into.merit.value - into.merit.allocation
        into.merit = into.merit.model_copy(
            update={"allocation": (factor - 1.0) * unallocated}
        )
        into.value_factor = factor
        into.remaining = seconds
        into.whole = seconds <= float(into.target.ss_max)
        request.remaining = 0.0

    def _value(
        self,
        request: _Request,
        shares: Mapping[str, float],
        entry: PlanEntry | None = None,
    ) -> float:
        """Snapshot value at its planned decision and preceding delivered shares.

        Without an entry this is the horizon-origin ranking estimate. Once a
        placement exists, urgency uses its own visit, visibility and slew start.
        """
        value = request.steady_value
        urgency = request.merit.urgency
        if entry is not None and self._merit_model.urgency_weight > 0:
            if request.timed and request.visit != entry.visit:
                request = request.model_copy(update={"visit": entry.visit})
            windows = entry.windows or request.windows
            collect = (
                entry.collection_begin
                if entry.collection_begin is not None
                else float(entry.begin)
            )
            window = next((w for w in windows if w[0] <= collect < w[1]), None)
            deadline = (
                request.target.visit_windows[request.visit].deadline
                if request.timed and request.visit is not None
                else request.target.deadline
            )
            close = MeritModel.urgency_close(deadline, windows, window)
            urgency = self._merit_model.urgency_weight * (
                self._merit_model.urgency_factor(float(entry.begin), close)
            )
        if entry is not None:
            # Replacing the origin urgency by subtraction can create a one-ULP
            # advantage over dispatch for an identical decision. Rebuild the
            # terms in the shared model's order, including allocation bonuses.
            deficit = self._deficit_weight * MeritModel.completion_deficit(
                request.category, shares
            )
            value = MeritBreakdown.sum_value_terms(
                request.merit.base,
                urgency,
                self._merit_model.cadence_weight
                if request.cadence is not None
                else 0.0,
                deficit,
            )
            return MeritBreakdown.allocated_value(value, request.value_factor)
        if not self._deficit_weight:
            return value
        return value + request.value_factor * self._deficit_weight * (
            MeritModel.completion_deficit(request.category, shares)
        )

    def _cadence_release(self, request: _Request) -> float | None:
        """Earliest slew start of the request's next visit, if cadence spaces them."""
        if request.cadence is None:
            return None
        # Planned visits are spaced in _next_locked_visit, before or after.
        last = self._visited_before.get(int(request.target.obsid))
        return None if last is None else last + request.cadence

    def _next_locked_visit(
        self, request: _Request, start: float
    ) -> tuple[float, float] | None:
        """Return the first locked or planned visit a cadence visit starting
        at ``start`` must end before.

        Visits are spaced by the cadence: a visit must start at least a
        cadence after another visit's collection ends, or end at least a
        cadence before its slew starts. Returns that visit's slew start and
        collection end, or None if the request has no cadence or ``start`` is
        clear of every other visit.
        """
        if request.cadence is None:
            return None
        obsid = int(request.target.obsid)
        visits = sorted(
            [
                *self._locked_visits.get(obsid, ()),
                *(
                    (float(block.entry.begin), float(block.entry.collection_end))
                    for block in self._planned_visits.get(obsid, ())
                    if block is not self._refitting
                    and block.entry.collection_end is not None
                ),
            ]
        )
        return next(
            (
                (locked_start, locked_end)
                for locked_start, locked_end in visits
                if start < locked_end + request.cadence
            ),
            None,
        )

    @staticmethod
    def _budget_left_in(
        request: _Request,
        categories: Mapping[str, float],
        groups: Mapping[str, float],
    ) -> float | None:
        """Science the request's category and group may still collect within
        their time budgets, with ``categories`` and ``groups`` collected and
        planned; None without a budget."""
        lefts = []
        cap = request.category.time_budget_seconds
        if cap is not None:
            lefts.append(max(0.0, cap - categories.get(request.category.name, 0.0)))
        group = request.group
        if group is not None and group.time_budget_seconds is not None:
            lefts.append(
                max(0.0, group.time_budget_seconds - groups.get(group.name, 0.0))
            )
        return min(lefts) if lefts else None

    def _record_visit(self, request: _Request, block: _Block) -> None:
        """Count a placed snapshot towards its program and the target's last visit."""
        entry = block.entry
        # A sequence's composite span also contains calibration and slews.
        # Science budgets and program shares count only its science steps.
        seconds = _collection_seconds(block)
        program = request.category.program_name
        self._program_seconds[program] = (
            self._program_seconds.get(program, 0.0) + seconds
        )
        name = request.category.name
        self._category_seconds[name] = self._category_seconds.get(name, 0.0) + seconds
        if request.group is not None:
            self._group_seconds[request.group.name] = (
                self._group_seconds.get(request.group.name, 0.0) + seconds
            )
        if (
            request.cadence is not None or request.timed
        ) and entry.collection_end is not None:
            obsid = int(request.target.obsid)
            # Allocated time can place a target's later visit first.
            self._last_visit[obsid] = max(
                self._last_visit.get(obsid, float("-inf")), float(entry.collection_end)
            )
            self._planned_visits[obsid].append(block)
            if entry.visit is not None:
                self._last_visit_window[obsid] = max(
                    self._last_visit_window.get(obsid, -1), entry.visit
                )

    # ── Requests ──────────────────────────────────────────────────────────

    def _requests(self) -> list[_Request]:
        """Return the requests in planning order: value, then a stable tie-break."""
        # Each new pass starts from its own request metadata and configuration.
        # Later placement attempts in this pass only read these pointings.
        self._sequence_pointings.clear()
        merit_model = MeritModel(self.config)
        self._merit_model = merit_model
        self._sun_change_weight = float(self.config.targets.sun_vector_change_weight)
        """Merit points a snapshot loses per degree its slew moves the Sun's
        direction in the body frame."""
        self._ranked_after = None
        # Science committed outside this plan or locked into it will be
        # collected before what this plan places.
        reserved = self._reserved_collection()
        for obsid, seconds in self.reserved_seconds.items():
            reserved[obsid] += seconds
        seed = self.config.random_seed if self.config.random_seed is not None else 0
        self._delivered: dict[str, float] = {}
        """Science collected before the horizon, including external commitments.

        Science reserved inside this timeline belongs to exposure and budget
        accounting immediately, but to delivered shares only after collection.
        """
        self._category_seconds: dict[str, float] = {}
        """Science collected, committed and planned so far, by category, for
        the categories' time budgets."""
        self._group_seconds: dict[str, float] = {}
        """The same by observation group, for the groups' time budgets."""
        self._last_visit: dict[int, float] = {}
        self._last_visit_window = dict(self._kept_visit_windows)
        """When each cadence target was last observed, collected or planned."""
        for target in self.targets:
            obsid = int(target.obsid)
            if target.visit_windows and self.reserved_visit_windows is not None:
                # An explicit empty history must stay empty in decoders too;
                # elapsed time alone cannot complete a delayed cut attempt.
                self._last_visit_window.setdefault(obsid, -1)
            reserved_window = (
                self.reserved_visit_windows.get(obsid)
                if self.reserved_visit_windows is not None
                else None
            )
            reserved_end = self.reserved_visits.get(obsid)
            if (
                reserved_window is None
                and self.reserved_visit_windows is None
                and reserved_end is not None
                and target.visit_windows
            ):
                # Legacy callers give only an end time. A recorded window is
                # authoritative: calibration and slews may cross later openings.
                reserved_window = target.visit_index_at(
                    reserved_end - target.per_visit_seconds
                )
            if reserved_window is not None:
                self._last_visit_window[obsid] = max(
                    self._last_visit_window.get(obsid, -1), reserved_window
                )
            if target.visits_done:
                self._last_visit_window[obsid] = max(
                    self._last_visit_window.get(obsid, -1), *target.visits_done
                )
            delivered = target.collected_seconds + self.reserved_seconds.get(obsid, 0.0)
            if delivered > 0.0:
                program = merit_model.category(target).program_name
                self._delivered[program] = self._delivered.get(program, 0.0) + delivered
            seconds = target.collected_seconds + reserved.get(obsid, 0.0)
            if seconds > 0.0:
                category = merit_model.category(target)
                self._category_seconds[category.name] = (
                    self._category_seconds.get(category.name, 0.0) + seconds
                )
                group = merit_model.group(target)
                if group is not None:
                    self._group_seconds[group.name] = (
                        self._group_seconds.get(group.name, 0.0) + seconds
                    )
            last_collection = target.last_collection_time
            if last_collection is not None and target.visit_windows:
                # A visit cut short is taken again in its window: it is
                # the last visit only once a whole visit has been collected.
                index = target.visit_index_at(last_collection)
                if index is not None and not target.visit_complete(index):
                    last_collection = None
            if last_collection is not None and target.last_observation_cut:
                # Nor is an observation cut short a visit to wait a cadence
                # after: what it left is placed without that wait.
                last_collection = None
            visits = [
                t
                for t in (
                    last_collection,
                    self.reserved_visits.get(obsid),
                    self._kept_visits.get(obsid),
                )
                if t is not None
            ]
            if visits:
                self._last_visit[obsid] = max(visits)
        self._visited_before = dict(self._last_visit)
        """When each cadence target was last observed before this plan."""
        self._planned_visits = defaultdict(list)
        self._refitting = None
        shares = program_shares(self._delivered)
        cadence_weight = merit_model.cadence_weight
        requests = []
        for target in self.targets:
            check = getattr(target, "check_instrument_modes", None)
            if callable(check) and not target.done:
                # A request naming no modes uses every instrument with modes.
                check()
            exptime = target.exptime if target.exptime is not None else target.ss_max
            remaining = float(exptime) - reserved.get(int(target.obsid), 0.0)
            candidates: list[int] = []
            if target.visit_windows:
                # One visit per window still to come: not visited, not after
                # a committed visit's window, and not closed before the plan.
                last = self._last_visit.get(int(target.obsid))
                visited = set(target.visits_done)
                index = self._last_visit_window.get(int(target.obsid))
                if (
                    index is None
                    and last is not None
                    and self.reserved_visit_windows is None
                ):
                    index = target.visit_index_at(last - target.per_visit_seconds)
                if index is not None:
                    visited.update(range(index + 1))
                # Nor one that holds a visit placed at its opening. The pass
                # that places those takes the windows that have yet to open.
                visited.update(self._opening_visits.get(int(target.obsid), ()))
                opens_after = self.ctx.ustart if self._placing_openings else -inf
                candidates = [
                    k
                    for k, window in enumerate(target.visit_windows)
                    if k not in visited
                    and window.deadline >= self.ctx.ustart
                    and self._opens_at(target, window.start) > opens_after
                ]
                remaining = target.per_visit_seconds * len(candidates)
                if getattr(target, "any_visit_window", False) is True:
                    # One visit in all: none once a whole visit is collected
                    # or committed, else one in any window still open.
                    if visited:
                        candidates = []
                    remaining = target.per_visit_seconds * min(len(candidates), 1)
            grouped = merit_model.groups.position(int(target.obsid)) is not None
            if not self._in_this_pass(grouped):
                continue
            if self._placing_openings and not self._reserves_opening(target):
                continue
            if (
                target.done
                or int(target.obsid) in self.held
                or int(target.obsid) in self._momentum_rejected
                or remaining < snapshot_min_seconds(target, self.ctx.step_size)
            ):
                continue
            category = merit_model.category(target)
            merit = merit_model.value_terms(
                target, self.ctx.ustart, delivered_shares=shares
            )
            cadence = category.cadence_seconds if cadence_weight > 0.0 else None
            requests.append(
                _Request(
                    target=target,
                    merit=merit,
                    remaining=remaining,
                    windows=self._windows_of(target),
                    category=category,
                    # Visits wait for their cadence, so each has full pressure.
                    steady_value=merit.base
                    + merit.urgency
                    + (cadence_weight if cadence is not None else 0.0),
                    cadence=cadence,
                    visit_candidates=candidates,
                    group=merit_model.group(target),
                    step=self.ctx.step_size,
                )
            )
        self._deficit_weight = merit_model.completion_deficit_weight
        self._seed = seed
        self._shares = shares
        # Allocated time is worth its request's value plus the bonus.
        self._allocated_factor = 1.0 + self.allocation_bonus
        requests.sort(key=self._rank, reverse=True)
        self._cadences = {
            int(request.target.obsid): request.cadence
            for request in requests
            if request.cadence is not None
        }
        return requests

    def _entry_visibility(self, entry: PlanEntry) -> None:
        """Give a candidate entry its visibility windows: those computed for
        an earlier candidate of the same target at the same pointing and,
        where its roll matters, the same roll, else computed now and kept.
        A moving target's windows follow its track, whatever the candidate's
        pointing along it. Computing them means evaluating the constraints
        over the whole ephemeris, which a moving body makes costly."""
        constraint = entry.constraint
        roll_free = entry.uses_mounted_attitude() or (
            constraint is not None and constraint.ignore_roll
        )
        key = (
            int(entry.obsid),
            None if entry.track else (float(entry.ra), float(entry.dec)),
            None if roll_free else round(float(entry.roll), 6),
        )
        windows = self._entry_windows.get(key)
        if windows is None:
            target = self._target_of(entry) if roll_free else None
            if target is not None:
                # The target's own windows, computed once and kept with
                # it from plan to plan: a candidate at its pointing, or
                # along its track, has the same.
                if not target.windows:
                    target.visibility()
                windows = [list(w) for w in target.windows]
            else:
                entry.visibility()
                windows = [list(w) for w in entry.windows]
            self._entry_windows[key] = windows
        entry.windows = [list(w) for w in windows]

    def _target_of(self, entry: PlanEntry) -> Pointing | None:
        """The target a candidate entry observes, where its windows are the
        target's: a moving target along its track, or a fixed target the
        entry points at exactly; None for a step of a sequence pointing
        elsewhere, or a target the scheduler does not hold."""
        target = self._targets_by_obsid.get(int(entry.obsid))
        if (
            target is None
            or bool(target.track) != bool(entry.track)
            or target.instrument_name != entry.instrument_name
        ):
            return None
        if target.track:
            return target
        if (float(target.ra), float(target.dec)) == (float(entry.ra), float(entry.dec)):
            return target
        return None

    def _windows_of(self, target: Pointing) -> list[tuple[float, float]]:
        """The target's visibility windows over the horizon, computed once
        for every pass of the plan: the horizon and the constraints are the
        same in each."""
        obsid = int(target.obsid)
        windows = self._visibility_windows.get(obsid)
        if windows is None:
            windows = self._visibility_windows[obsid] = self.ctx.visibility_windows(
                target
            )
        return list(windows)

    def _group_to_follow(self, request: _Request) -> ObservationGroup | None:
        """The group whose other targets are placed next, once a snapshot of
        ``request`` has been placed: its own, where that prefers contiguity
        or is consecutive."""
        group = request.group
        if group is not None and (group.prefer_contiguous or group.consecutive):
            return group
        return None

    def _in_this_pass(self, grouped: bool) -> bool:
        """Whether a target is placed by the pass now being built, given
        whether it is in a consecutive group: such groups are placed in a
        pass of their own, before the rest."""
        return grouped == self._placing_groups

    def _selection_key(
        self, request: _Request, shares: Mapping[str, float]
    ) -> tuple[float, ...]:
        """What the next request to place is chosen by, highest first, among
        those that can still take a full snapshot: its value."""
        return (self._ranking_value(request, shares),)

    def _ranking_value(self, request: _Request, shares: Mapping[str, float]) -> float:
        """A request's value less the price of the Sun-vector change of the
        slew to it (``sun_vector_change_weight``), as dispatch ranks its
        candidates.

        The slew is taken to leave the snapshot placed last, when that one
        ends, or the first attitude of the horizon before any is placed: the
        request's own slew is not known until it has a place.
        """
        value = self._value(request, shares)
        if not self._sun_change_weight:
            return value
        pred = self._ranked_after
        utime = self._earliest_start(pred)
        target = request.target
        pointing = target.step_pointing(0) if target.sequence is not None else target
        roll, _ = self.ctx.select_instrument_roll(pointing, utime)
        change = sun_vector_change_deg(
            self.ctx.ephem,
            utime,
            self._start_attitude(pred, utime),
            pointing.target_body_attitude(roll, at=utime),
        )
        return value - self._sun_change_weight * change

    def _sun_change_cost(self, block: _Block) -> float:
        """Merit points the slew into ``block`` costs its snapshot: the
        weight times the degrees the slew moves the Sun's direction in the
        body frame, with the Sun where it is when the slew starts."""
        if not self._sun_change_weight or block.slew is None:
            return 0.0
        return self._sun_change_weight * block.slew.sun_vector_change()

    def _rank(self, request: _Request) -> tuple[float, int]:
        """Planning order: value, then a stable tie-break.

        Ranked by the value of a visit when it is placed, as selection uses:
        a cadence target's visits wait until they are due, so each has the
        full cadence value, not the part it has at the start of the horizon.
        """
        payload = f"{self._seed}:{request.target.obsid}".encode()
        tie_break = int.from_bytes(
            hashlib.blake2b(payload, digest_size=8).digest(), "big"
        )
        return self._value(request, self._shares), tie_break

    def _with_allocated_time(self, requests: Sequence[_Request]) -> list[_Request]:
        """Requests to place: allocated time first, in its span, then the rest.

        Each span of a request's allocated time becomes a request for those
        seconds, limited to the span, its value raised by
        ``_allocated_factor``. Seconds too few for a snapshot stay with the
        rest of the target's exposure. Where the rest would otherwise be too
        few for a snapshot, a span takes them too, in one more snapshot if
        need be; that snapshot is placed whole or not at all, with the bonus
        for its allocated seconds spread over it. Allocated
        seconds that do not fit their span go back to the rest (see
        :meth:`_place_requests`).
        """
        self._rest_of = {}
        if self.allocated is None:
            return list(requests)
        placing = []
        for request in requests:
            rest = request.model_copy()
            left = request.remaining
            ss_min = float(snapshot_min_seconds(request.target))
            ss_max = float(request.target.ss_max)
            for span in self.allocated.get(int(request.target.obsid), []):
                allocated = min(span.seconds, left)
                if allocated <= 0.0 or allocated < ss_min:
                    continue
                # Pieces of the span's time: seconds, the allocated ones among
                # them, and whether they are placed whole.
                pieces = [(allocated, allocated, False)]
                if 0.0 < left - allocated < ss_min:
                    # What is left would be too short for a snapshot of its
                    # own. Take it all, as one snapshot so that cutting it
                    # short strands none, or, if that is longer than a
                    # snapshot, split off a snapshot's worth to take it with.
                    if left - ss_min >= ss_min:
                        first = left - ss_min
                        pieces = [
                            (first, first, False),
                            (ss_min, allocated - first, ss_min <= ss_max),
                        ]
                    else:
                        pieces = [(left, allocated, left <= ss_max)]
                for seconds, bonused, whole in pieces:
                    # The bonus is for the allocated seconds, spread over all.
                    factor = 1.0 + self.allocation_bonus * bonused / seconds
                    part = request.model_copy(
                        update={
                            "remaining": seconds,
                            "windows": [
                                (max(w0, span.begin), min(w1, span.end))
                                for w0, w1 in request.windows
                                if w0 < span.end and span.begin < w1
                            ],
                            "merit": request.merit.model_copy(
                                update={
                                    "allocation": (factor - 1.0) * request.merit.value,
                                }
                            ),
                            "steady_value": request.steady_value * factor,
                            "value_factor": factor,
                            "span": (span.begin, span.end),
                            "whole": whole,
                        }
                    )
                    self._rest_of[id(part)] = rest
                    placing.append(part)
                    left -= seconds
            rest.remaining = left
            placing.append(rest)
        # Stable, so a request's spans keep their time order.
        placing.sort(key=self._rank, reverse=True)
        return placing

    def _reserved_collection(self) -> dict[int, float]:
        """Return the collection seconds the locked and kept science already
        holds per request."""
        reserved: dict[int, float] = defaultdict(float)
        for block in self.timeline:
            if block.is_fixed:
                continue
            reserved[int(block.entry.obsid)] += _collection_seconds(block)
        return reserved

    def _programs_before(
        self, timeline: Sequence[_Block], utime: float
    ) -> dict[str, float]:
        """Delivered science at a decision, excluding future reservations.

        Whole-plan exposure and budget reservations are kept separately. Only
        non-calibration collection after this horizon's origin and before the
        decision is added to its initial delivered history.
        """
        programs = dict(self._delivered)
        self._add_program_collection(programs, timeline, utime)
        return programs

    def _add_program_collection(
        self,
        programs: dict[str, float],
        timeline: Sequence[_Block],
        utime: float,
    ) -> None:
        """Add only the supplied blocks' science collected before a decision."""
        for block in timeline:
            if block.is_fixed:
                continue
            seconds = sum(
                entry.collection_seconds_between(self.ctx.ustart, utime)
                for entry in block.steps or [block.entry]
                if not entry.calibration
            )
            if seconds <= 0.0:
                continue
            program = self.config.observation_categories.get_category(
                int(block.entry.obsid)
            ).program_name
            programs[program] = programs.get(program, 0.0) + seconds

    # ── Timeline neighbours and connections ──────────────────────────────

    def _pred_at(self, index: int) -> _Block | None:
        """Return the block before timeline position ``index``.

        The first position follows the start state, if the plan has one.
        """
        return self.timeline[index - 1] if index > 0 else self._origin

    def _start_attitude(self, pred: _Block | None, utime: float) -> Attitude:
        """Return the attitude a slew starting at ``utime`` leaves from."""
        if pred is None:
            return self.ctx.initial_attitude(utime)
        return pred.attitude_out

    def _earliest_start(self, pred: _Block | None) -> float:
        """Return the first step a slew after ``pred`` can start."""
        if pred is None:
            return self.ctx.ustart
        return self.ctx.ceil_step(pred.end)

    def _idle_limit(self, pred: _Block | None, earliest: float, until: float) -> float:
        """Return the latest step a slew can start while ``pred``'s held attitude stays safe."""
        # The first command also needs a known, safe origin. Autonomous idle
        # recovery cannot be assumed to leave the pose used by this plan.
        violation = self.ctx.first_hold_violation(
            self._start_attitude(pred, earliest), earliest, until, ACSMode.IDLE
        )
        return until if violation is None else violation

    def _connect(
        self,
        pred: _Block | None,
        block: _Block,
        earliest: float,
        attitude_in: Attitude | None = None,
    ) -> Slew | None:
        """Find the slew into ``block`` after ``pred``, starting as late as allowed.

        Starting late keeps any wait at ``pred``'s attitude rather than at the
        block's. Returns None if no start from ``earliest`` reaches the block by
        its ready time with every check passing. A block that follows is
        reached by a slew of no length to the attitude it is at, which it
        must then hold through its length; where that attitude cannot be
        held, through the block or on through the idle time to the block
        after it, the block searches safe hold attitudes with a validated
        ingress instead.

        The latest slew start at which ``pred``'s attitude is still safe to
        hold is the same for every attitude the block could take. Where it
        is before ``earliest``, no slew can start, so the safe hold
        attitudes are not searched.

        A cadence visit already on the timeline keeps its slew start as the
        earliest it may start (see :meth:`_cadence_floor`).

        A block that follows holds the attitude of ``pred`` only where it
        begins too soon after ``pred`` ends for a slew elsewhere. With time
        for one, it is held at its safe hold attitude (see
        :meth:`_safe_hold`). The attitude a block that follows holds is then
        the same whatever science is placed, hours before it, on the far
        side of idle time, and the block after it stays reachable.
        """
        if not block.is_fixed and self._slew_dump_due(pred, int(block.entry.obsid)):
            # The dump comes first, and the slew leaves from where it fires.
            pred = self._slew_dump(pred)
            if pred is None:
                return None
            earliest = max(earliest, self._earliest_start(pred))
        floor = self._cadence_floor(block)
        if floor is not None:
            earliest = max(earliest, floor)
        idle_limit = self._idle_limit(pred, earliest, block.ready)
        if (
            block.follows
            and attitude_in is None
            and pred is not None
            # After science only: a block after a fixed block holds what
            # that block holds, and a dump is a hold at the attitude the
            # spacecraft is at.
            and not pred.is_fixed
            and not block.entry.desaturation
            and self._would_begin(block, pred) - pred.end > self._slew_bound
        ):
            safe = self._safe_hold(block)
            if safe is not None:
                held = self._connect_to(pred, block, earliest, safe, idle_limit)
                if held is not None:
                    return held
        slew = self._connect_to(pred, block, earliest, attitude_in, idle_limit)
        if (
            slew is None
            and block.follows
            and attitude_in is None
            and idle_limit >= earliest
        ):
            mode = block.entry.activity_mode
            for target in self.ctx.idle_hold_candidates(
                self._start_attitude(pred, earliest), block.ready
            ):
                if (
                    self.ctx.first_hold_violation(
                        target,
                        block.ready,
                        self.ctx.ceil_step(self._required_hold_end(block)),
                        mode,
                    )
                    is not None
                ):
                    continue
                slew = self._connect_to(pred, block, earliest, target, idle_limit)
                if slew is not None:
                    break
        return slew

    def _would_begin(self, block: _Block, pred: _Block) -> float:
        """When a following ``block`` begins after ``pred``: where it is,
        or, for one that may begin late, where it settles after ``pred``
        (see :meth:`_settle_block`)."""
        activity = block.activity
        if activity is None:
            return block.ready
        begin = max(
            activity.begin,
            self.ctx.ceil_step(self.ctx.ustart),
            self.ctx.ceil_step(pred.end),
        )
        return min(begin, self._reserved_ready(block))

    def _safe_hold(self, block: _Block) -> Attitude | None:
        """One attitude a following block can hold wherever it is settled,
        idle or in its own mode; None where none of the first candidates
        can be held. Found once for each activity."""
        if not block.is_activity or block.entry.obsid is None:
            return None
        key = int(block.entry.obsid)
        if key in self._safe_holds:
            return self._safe_holds[key]
        # An activity that may begin late is held anywhere from its start to
        # the end of its reservation; any other, where it is.
        activity = block.activity
        if activity is not None:
            begin = max(activity.begin, self.ctx.ceil_step(self.ctx.ustart))
            end = self._activity_end(activity, self._reserved_ready(block))
        else:
            begin, end = block.ready, block.end
        end = self.ctx.ceil_step(end)
        mode = block.entry.activity_mode
        found: Attitude | None = None
        candidates = self.ctx.idle_hold_candidates(
            self.ctx.initial_attitude(begin), begin
        )
        for _, target in zip(range(_SAFE_HOLD_CANDIDATES), candidates):
            if (
                self.ctx.first_hold_violation(target, begin, end, ACSMode.IDLE) is None
                and self.ctx.first_hold_violation(target, begin, end, mode) is None
            ):
                found = target
                break
        self._safe_holds[key] = found
        return found

    def _cadence_floor(self, block: _Block) -> float | None:
        """The earliest the slew into a cadence visit already on the
        timeline may start when the slew is found again: where it starts
        now. None for any other block.

        The visit was placed with its slew starting at least a cadence after
        the request's previous visit ended. A snapshot placed before it can
        make the slew into it longer, and a slew that still arrives when the
        visit begins then starts earlier. Starting no earlier than it did
        keeps the visit's spacing, as a visit moved later keeps it (see
        :meth:`_fit_delaying_run`).
        """
        if block.is_fixed or block.slew is None:
            return None
        if int(block.entry.obsid) not in self._cadences:
            return None
        return float(block.slew.slewstart)

    def _connect_to(
        self,
        pred: _Block | None,
        block: _Block,
        earliest: float,
        attitude_in: Attitude | None,
        idle_limit: float,
    ) -> Slew | None:
        """Find the slew into ``block`` after ``pred`` to ``attitude_in``, or to
        the block's own attitude, or, for a block that follows, the attitude
        it is at. ``idle_limit`` is the latest step the slew can start while
        ``pred``'s attitude stays safe (see :meth:`_idle_limit`)."""
        if block.is_pass:
            obstype = ObsType.GSP
        elif block.is_charge:
            obstype = ObsType.CHARGE
        elif block.is_activity:
            obstype = ObsType.IDLE
        else:
            obstype = ObsType.PPT
        # Every start is a grid step, so the first one to try is the last
        # step at or before both the block's ready time and the idle limit.
        start = self.ctx.floor_step(min(block.ready, idle_limit))
        while start >= earliest:
            if attitude_in is not None:
                target = attitude_in
            elif block.follows:
                # The block takes the attitude it is at: no slew.
                target = self._start_attitude(pred, start)
            else:
                target = block.attitude_in
            slew = self.ctx.slew(
                self._start_attitude(pred, start),
                target,
                start,
                obstype=obstype,
                obsid=block.entry.obsid,
            )
            if slew.slewend > block.ready:
                start = min(
                    start - self.ctx.step_size,
                    self.ctx.floor_step(block.ready - slew.slewtime),
                )
                continue
            verdict = self._connection_verdict(block, slew, target)
            if verdict is _Verdict.OK:
                return slew
            if verdict is _Verdict.WAIT_NOT_ALLOWED:
                # Starting earlier only lengthens the wait that failed.
                return None
            start -= self.ctx.step_size
        return None

    def _connection_verdict(
        self, block: _Block, slew: Slew, target: Attitude
    ) -> "_Verdict":
        """Check a slew into ``block`` and the wait at its attitude before it starts."""
        mode = ACSMode.PASS if block.is_pass else ACSMode.SLEWING
        if self._first_slew_violation(slew, mode) is not None:
            return _Verdict.SLEW_NOT_ALLOWED
        if block.is_pass:
            # After the ingress slew, ACS idles on the track until contact.
            wait_violation = self.ctx.first_hold_violation(
                target,
                slew.slewend,
                self.ctx.ceil_step(block.ready),
                ACSMode.IDLE,
            )
        elif block.is_activity:
            wait_violation = self.ctx.first_hold_violation(
                target, slew.slewend, self.ctx.ceil_step(block.ready), ACSMode.IDLE
            )
            if wait_violation is None:
                mode = block.entry.activity_mode
                wait_violation = self.ctx.first_hold_violation(
                    target,
                    block.ready,
                    self.ctx.ceil_step(self._required_hold_end(block)),
                    mode,
                )
        elif block.is_charge:
            # A following block holds the attitude it is given through its
            # length too; a reserved one was checked when it was placed.
            until = block.end if block.follows else block.ready
            wait_violation = self.ctx.first_hold_violation(
                target, slew.slewend, self.ctx.ceil_step(until), ACSMode.IDLE
            )
        else:
            # ACS only flies a science slew the target is visible for.
            needed = self._visibility_needed_at(slew)
            if not block.entry.visible(needed, needed):
                return _Verdict.SLEW_NOT_ALLOWED
            wait_violation = self._first_science_violation(
                block.entry, target, slew.slewend, block.ready
            )
        return _Verdict.OK if wait_violation is None else _Verdict.WAIT_NOT_ALLOWED

    def _insertion_index(self, ready: float) -> int:
        """Return where a block ready at ``ready`` goes in the timeline."""
        for index, block in enumerate(self.timeline):
            if block.ready > ready:
                return index
        return len(self.timeline)

    def _insert_fixed(self, block: _Block) -> bool:
        """Insert a block whose timing is fixed, reconnecting its successor."""
        index = self._insertion_index(block.ready)
        pred = self._pred_at(index)
        succ = self.timeline[index] if index < len(self.timeline) else None
        if pred is not None and self.ctx.ceil_step(pred.end) > block.ready:
            return False
        slew = self._connect(pred, block, self._earliest_start(pred))
        if slew is None:
            return False
        succ_slew = None
        if succ is not None:
            reached = self._followed(block, slew) if block.follows else block
            chain = self._connect_chain(reached, self.timeline[index:])
            if chain is None:
                return False
            succ_slew = chain[0][1]
        self._commit(index, block, slew, succ, succ_slew)
        return True

    def _insert_kept(self, block: _Block) -> bool:
        """Put a science block kept from the pass before back on the
        timeline with the slew it has, re-slewing what now follows it as
        placing it did. False, and the block is left out to be placed
        again, where what follows it cannot be reached from it."""
        assert block.slew is not None
        # A previously inserted entry may have settled a sliding activity
        # earlier. The retained slew must precede it even when arrival is
        # after its current hold start; reconnecting settles the hold again.
        index = self._insertion_index(block.slew_start)
        if index > 0:
            previous = self.timeline[index - 1]
            if previous.is_activity and previous.ready == block.slew_start:
                # A preceding retained observation can settle a sliding hold to
                # exactly this start. Put this retained slew before the hold and
                # reconnect it; placing it after would overlap the whole hold.
                index -= 1
        pred = self._pred_at(index)
        if pred is not None and self.ctx.ceil_step(pred.end) > block.slew_start:
            return False
        succ = self.timeline[index] if index < len(self.timeline) else None
        succ_slew = None
        if succ is not None:
            succ_slew = self._successor_slew(block, succ, self.timeline[index + 1 :])
            if succ_slew is None:
                self._log(
                    float(block.entry.begin),
                    f"Kept entry {block.entry.obsid} cannot be followed from its "
                    "attitude; placing it again",
                    block.entry.obsid,
                )
                return False
        self._commit(index, block, block.slew, succ, succ_slew)
        return True

    def _commit(
        self,
        index: int,
        block: _Block,
        slew: Slew,
        succ: _Block | None,
        succ_slew: Slew | None,
    ) -> None:
        """Insert ``block`` and record its slew and its successor's new slew.

        A successor that is a contact adds what its slew generates to the
        recorder; once the ledger exists, that is kept current here.
        """
        track_data = not self._reserving and getattr(self, "_ledger", None) is not None
        previous = (
            [
                b.model_copy(update={"entry": b.entry.model_copy()})
                for b in self.timeline
                if b.is_activity or b.is_pass
            ]
            if track_data
            else []
        )
        self._apply_slew(block, slew)
        if succ is not None and succ_slew is not None:
            self._apply_slew(succ, succ_slew)
        self.timeline.insert(index, block)
        if succ is not None and succ.activity is not None:
            # An activity that may begin late follows what is now before it.
            self._settle_block(succ, block.end)
        if block.follows:
            self._reconnect_following(index)
        elif succ is not None and succ.follows:
            self._reconnect_following(index + 1)
        if track_data:
            self._volumes = self._ledger.add_all(
                self._volumes, self._fixed_data_changes(previous, self.timeline)
            )
        if not self._reserving:
            # While the fixed blocks are placed, the energy is taken once at
            # the end (see _reserve_fixed): nothing reads it in between.
            self._energy = self._charged_energy(self.timeline)

    @staticmethod
    def _apply_slew(block: _Block, slew: Slew) -> None:
        """Record a block's incoming slew on the block and its plan entry; a
        following block takes the attitude the slew ends at."""
        block.slew = slew
        entries = [block.entry, *block.steps[:1]]
        for entry in entries:
            entry.begin = float(slew.slewstart)
            entry.slewtime = int(slew.slewtime)
            entry.slew_rate_fraction = float(slew.rate_fraction)
            entry.slewdist = float(slew.slewdist)
            entry.great_circle_deg = float(slew.great_circle_deg)
            entry.sun_vector_change_deg = float(slew.sun_vector_change_deg)
            entry.settle_seconds = float(slew.settle_seconds or 0.0)
        if block.activity is not None:
            # A stale zero-length connection has no ingress to reserve; move
            # it to the settled hold. A real ingress keeps its earlier start.
            if slew.slewtime == 0:
                block.entry.begin = block.ready
                block.slew = slew.model_copy(
                    update={"slewstart": block.ready, "slewend": block.ready}
                )
            block.entry.end = block.end
        if block.step_slews:
            block.step_slews[0] = slew
        if block.follows:
            attitude = (float(slew.endra), float(slew.enddec), float(slew.endroll))
            block.attitude_in = block.attitude_out = attitude
            block.entry.ra, block.entry.dec, block.entry.roll = attitude

    @staticmethod
    def _followed(block: _Block, slew: Slew) -> _Block:
        """A stand-in for a following ``block`` reached by ``slew``, at the
        attitude the slew ends at, for connecting the block after it."""
        attitude = (float(slew.endra), float(slew.enddec), float(slew.endroll))
        return block.model_copy(
            update={"attitude_in": attitude, "attitude_out": attitude, "slew": slew}
        )

    def _connect_chain(
        self, pred: _Block | None, after: Sequence[_Block]
    ) -> list[tuple[_Block, Slew]] | None:
        """The slews into the first of ``after`` from ``pred`` and, while the
        block reached follows, into the block after it, which the following
        block's new attitude must reach; None if any cannot be found."""
        chain: list[tuple[_Block, Slew]] = []
        for block in after:
            slew = self._connect(pred, block, self._earliest_start(pred))
            if slew is None:
                return None
            chain.append((block, slew))
            if not block.follows:
                break
            pred = self._followed(block, slew)
        return chain

    @staticmethod
    def _chain_led(beyond: Sequence[_Block]) -> list[_Block]:
        """The blocks a following block's attitude reaches: those after it
        up to and including the first that does not follow."""
        led: list[_Block] = []
        for block in beyond:
            led.append(block)
            if not block.follows:
                break
        return led

    def _reconnected(
        self, pred: _Block | None, after: Sequence[_Block], first: Slew | None
    ) -> list[_Block]:
        """The blocks ``after`` ``pred`` with the slews a following chain
        needs, on copies: the first takes ``first``, each following block
        the attitude it is given, and the block after a following one a
        slew from it; the rest are as they are."""
        if not after:
            return []
        result: list[_Block] = []
        index = 0
        for index, block in enumerate(after):
            if index == 0:
                slew = first
                if slew is None and block.follows:
                    slew = self._connect(pred, block, self._earliest_start(pred))
            else:
                slew = self._connect(pred, block, self._earliest_start(pred))
            if slew is None and index > 0:
                raise RuntimeError(
                    f"The block after {pred.entry.obsid if pred else 'the start'} "
                    "cannot be reached from the attitude it follows"
                )
            copy = self._copy_for_reconnection(block)
            if slew is not None:
                self._apply_slew(copy, slew)
            if index == 0 and copy.activity is not None:
                # An activity that may begin late follows what is now before it.
                self._settle_block(copy, pred.end if pred is not None else None)
            result.append(copy)
            if not copy.follows:
                break
            pred = copy
        result.extend(after[index + 1 :])
        return result

    def _reconnect_following(self, index: int) -> None:
        """Re-derive, in place, the slews into the blocks after timeline
        position ``index`` while the block before each follows."""
        while index + 1 < len(self.timeline) and self.timeline[index].follows:
            pred, block = self.timeline[index], self.timeline[index + 1]
            if block.activity is not None:
                self._settle_block(block, pred.end)
            slew = self._connect(pred, block, self._earliest_start(pred))
            if slew is None:
                raise RuntimeError(
                    f"Block {block.entry.obsid} cannot be reached from the "
                    f"attitude activity {pred.entry.obsid} follows"
                )
            self._apply_slew(block, slew)
            index += 1

    # ── Locked entries and passes ────────────────────────────────────────

    def _place_locked(self, entry: PlanEntry) -> None:
        """Keep a locked science entry's collection window, recomputing its slew."""
        if entry.collection_begin is None or entry.collection_end is None:
            raise ValueError(
                f"Locked entry {entry.obsid} needs a collection window to keep"
            )
        if (
            float(entry.collection_begin) < self.ctx.ustart
            or float(entry.end) > self.ctx.uend
        ):
            self._log(
                float(entry.begin),
                f"Locked entry {entry.obsid} is outside the planning horizon; "
                "leaving it out",
                entry.obsid,
            )
            return
        if float(entry.collection_end) + self.ctx.post_collection_for(
            int(entry.obsid)
        ) > float(entry.end):
            self._log(
                float(entry.begin),
                f"Locked entry {entry.obsid} does not reserve its post-collection "
                "time; leaving it out",
                entry.obsid,
            )
            return
        Plan(entries=[entry]).bind_runtime(self.config, self.ctx.ephem)
        attitude = entry.target_body_attitude()
        rest, final_attitude = self.ctx.science_rest(entry)
        block = _Block(
            entry=entry,
            attitude_in=attitude,
            attitude_out=final_attitude,
            ready=float(entry.collection_begin) - self.ctx.setup_for(int(entry.obsid)),
            end=rest,
        )
        entry.visibility()
        # The slew in only reaches the attitude; the lock must also hold it for
        # its whole setup, collection and cleanup budget.
        violation = self._first_science_violation(
            entry, attitude, block.ready, self.ctx.ceil_step(block.end)
        )
        if violation is not None:
            self._log(
                violation,
                f"Locked entry {entry.obsid} cannot hold its attitude at "
                f"{unixtime2date(violation)}; leaving it out",
                entry.obsid,
            )
            return
        if not self._insert_fixed(block):
            self._log(
                float(entry.begin),
                f"Locked entry {entry.obsid} cannot be reached; leaving it out",
                entry.obsid,
            )

    def _settle_sliding_activities(self, timeline: Sequence[_Block]) -> None:
        """Hold each activity that may begin late, within a slide window or
        after another activity, from when what precedes it on the timeline
        has ended: at its start at the earliest and where it was reserved at
        the latest, for its length."""
        for index, block in enumerate(timeline):
            if not block.is_activity:
                continue
            previous = timeline[index - 1] if index > 0 else None
            self._settle_block(block, previous.end if previous is not None else None)
            mode = block.entry.activity_mode
            violation = self.ctx.first_hold_violation(
                block.attitude_out,
                block.ready,
                self.ctx.ceil_step(self._required_hold_end(block)),
                mode,
            )
            if block.arrival > block.ready or violation is not None:
                activity = block.activity or self._known_activity(
                    int(block.entry.obsid)
                )
                assert activity is not None
                raise ActivitySchedulingError(
                    activity, "the settled hold is unsafe or its ingress arrives late"
                )

    def _settle_block(self, block: _Block, previous_end: float | None) -> None:
        """Hold a block that may begin late from ``previous_end``, where
        what precedes it ends: at its activity's start at the earliest and
        where it was reserved at the latest, for the activity's length. The
        block, and its entry, then begin and end there, so the time after
        its end is open to what follows."""
        activity = block.activity
        if activity is None:
            return
        begin = max(activity.begin, self.ctx.ceil_step(self.ctx.ustart))
        if previous_end is not None:
            begin = max(begin, self.ctx.ceil_step(previous_end))
        if (
            block.slew is not None
            and block.slew.slewtime > 0
            and (previous_end is None or float(block.slew.slewstart) >= previous_end)
        ):
            begin = max(begin, self.ctx.ceil_step(float(block.slew.slewend)))
        latest = block.latest_ready if block.latest_ready is not None else block.ready
        begin = min(begin, latest)
        block.ready = begin
        block.end = self._activity_end(activity, begin)
        if block.slew is not None and block.slew.slewtime == 0:
            block.slew = block.slew.model_copy(
                update={"slewstart": begin, "slewend": begin}
            )
        block.entry.begin = (
            float(block.slew.slewstart)
            if block.slew is not None and float(block.slew.slewend) <= begin
            else begin
        )
        block.entry.end = block.end
        block.entry.activity_hold_begin = begin
        block.entry.activity_hold_end = begin + activity.duration_seconds

    def _required_hold_end(self, block: _Block) -> float:
        """Validate the whole reservation, even when this horizon exports a fragment."""
        held_end = block.entry.activity_hold_end
        end = block.end if held_end is None else max(block.end, held_end)
        return min(end, self.ctx.simulation_end.timestamp(), self.ctx.ephem_end)

    def _activity_end(self, activity: ScheduledActivity, begin: float) -> float:
        """Reserve the activity's fragment inside this horizon."""
        return min(
            begin + activity.duration_seconds,
            self.ctx.uend,
            self.ctx.simulation_end.timestamp(),
            self.ctx.ephem_end,
        )

    def _activity_ready(self, activity: ScheduledActivity) -> float:
        """When an activity is reserved from: its latest start, or after
        each activity already on the timeline that is under way then, as
        one due while another is under way begins when that one ends."""
        physical_end = min(self.ctx.simulation_end.timestamp(), self.ctx.ephem_end)
        latest_in_run = max(activity.begin, physical_end - activity.duration_seconds)
        ready = min(activity.latest_start, latest_in_run)
        if activity.begin < self.ctx.ustart <= activity.latest_start:
            # With no earlier execution state, an open slide window starts
            # a new whole hold at the partial run's beginning.
            ready = self.ctx.ceil_step(self.ctx.ustart)
        for block in self.timeline:
            if (
                block.is_activity
                and block.ready < ready + activity.duration_seconds
                and block.end > ready
            ):
                ready = max(ready, self.ctx.ceil_step(float(block.end)))
        return ready

    def _place_activity(self, activity: ScheduledActivity) -> None:
        """Reserve an activity as a fixed block in its hold mode.

        It holds the attitude of whatever precedes it: as reserved, the
        block before it or the start attitude, and later the science placed
        before it (see :attr:`_Block.follows`). If that hold is unsafe, the
        connection searches for a whole safe hold with a validated ingress
        slew. An infeasible mandatory reservation raises explicitly.
        """
        run_begin = self.ctx.simulation_start.timestamp()
        hold_begin = activity.hold_start_for_run(run_begin)
        resumed = hold_begin < run_begin
        if activity.latest_start < self.ctx.ustart and not resumed:
            raise ActivitySchedulingError(
                activity, "its start window closed before the committed plan ends"
            )
        ready = max(self._activity_ready(activity), self.ctx.ceil_step(self.ctx.ustart))
        if ready >= self.ctx.uend:
            # Its reservation would have no length inside the horizon: the
            # block is left out, as one that cannot be reached is, and the
            # next plan, whose horizon holds it, reserves it.
            self._log(
                activity.begin,
                f"Activity {activity.name} is reserved from {unixtime2date(ready)}, "
                "at or past the end of the horizon; leaving it out",
                activity.obsid,
            )
            return
        # A reservation beginning within the horizon keeps its tail for the
        # next rolling plan, bounded by the physical run and ephemeris end.
        end = self._activity_end(activity, hold_begin if resumed else ready)
        if end <= ready:
            return
        if ready > activity.latest_start and not resumed:
            self._log(
                activity.begin,
                f"Activity {activity.name} is due during another activity and "
                f"begins when it ends, by {unixtime2date(ready)}",
                activity.obsid,
            )
        before = [b for b in self.timeline if b.end <= ready]
        attitude = (
            before[-1].attitude_out
            if before
            else (
                self._origin.attitude_out
                if self._origin is not None
                else self.ctx.initial_attitude(self.ctx.ustart)
            )
        )
        mode = activity.hold_mode
        fixed_attitude = activity.attitude.fixed_pointing
        explicit = activity.attitude.kind != "inherited"
        if fixed_attitude is not None:
            attitude = fixed_attitude
        entry = activity.plan_entry(self.config, attitude)
        entry.activity_requires_stationary = True
        if resumed:
            entry.begin = ready
            entry.fixed_data_gb = 0.0
        entry.activity_hold_begin = hold_begin if resumed else ready
        entry.activity_hold_end = entry.activity_hold_begin + activity.duration_seconds
        # An activity that may slide, or that waits for another, is reserved
        # from its latest start to its latest end, so science before it may
        # run into its window and nothing is placed where it may still be;
        # its entry begins after what precedes it, at its start at the
        # earliest, when the plan is finished.
        late = (activity.slides or ready > activity.latest_start) and not resumed
        entry.end = end
        block = _Block(
            entry=entry,
            attitude_in=attitude,
            attitude_out=attitude,
            ready=ready,
            end=end,
            follows=not explicit,
            activity=activity if late and not explicit else None,
            latest_ready=ready if late else None,
        )
        if explicit:
            earliest = self.ctx.ceil_step(max(activity.begin, self.ctx.ustart))
            trial = (
                self.ctx.floor_step(ready) if activity.slides and not resumed else ready
            )
            failure = None
            while not activity.slides or resumed or trial >= earliest:
                block.ready = trial
                block.end = self._activity_end(
                    activity, hold_begin if resumed else trial
                )
                block.latest_ready = trial
                block.entry.activity_hold_begin = hold_begin if resumed else trial
                block.entry.activity_hold_end = (
                    block.entry.activity_hold_begin + activity.duration_seconds
                )
                block.entry.end = block.end
                try:
                    for pose in self.ctx.activity_attitudes(
                        activity, trial, self._required_hold_end(block)
                    ):
                        block.attitude_in = block.attitude_out = pose
                        block.entry.ra, block.entry.dec, block.entry.roll = pose
                        if self._insert_fixed(block):
                            return
                except ValueError as exc:
                    failure = exc
                if not activity.slides or resumed:
                    break
                trial -= self.ctx.step_size
            if failure is not None:
                raise ActivitySchedulingError(activity, str(failure)) from failure
            placed = False
        else:
            placed = self._insert_fixed(block)
        if not placed and self._park_before_dump(activity):
            # The dump is reserved again, now reached from the safe hold.
            self._place_activity(activity)
            return
        if not placed:
            error = ActivitySchedulingError(
                activity,
                f"no path-validated {mode.name} attitude holds for its full duration "
                "and connects to the surrounding reservations",
            )
            self._log(activity.begin, str(error), activity.obsid)
            raise error

    def _place_pass(self, gspass: Pass) -> None:
        """Reserve a ground pass at its earliest reachable acquisition step.

        Each step inside the pass is tried in turn, on every tracking profile,
        so a pass whose first step is blocked can still be acquired later.
        """
        acquisitions = self._acquisition_steps(gspass)
        if not acquisitions:
            self._log(
                gspass.begin,
                f"Pass at {gspass.station} has no simulation step left to acquire "
                "it on; not reserved",
                gspass.obsid,
            )
            return
        profiles = gspass.available_tracking_profiles()
        for acquire in acquisitions:
            for profile in profiles:
                block = self._pass_block(gspass, profile, acquire)
                if block is not None and self._insert_fixed(block):
                    gspass.select_tracking_profile(profile)
                    return
        self._log(
            gspass.begin,
            f"Pass at {gspass.station} cannot be reached at any acquisition step "
            "on any safe tracking profile; not reserved",
            gspass.obsid,
        )

    def _acquisition_steps(self, gspass: Pass) -> list[float]:
        """Return the steps a contact could be acquired on, earliest first.

        Contact can only start on a step, where the spacecraft must already
        hold the tracking attitude of that moment. A pass beginning between
        steps is therefore acquired late, and the time before that is lost.
        """
        last_sample = float(gspass.utime[-1]) if gspass.utime else float(gspass.end)
        end = min(float(gspass.end), last_sample)
        return [float(step) for step in self.ctx.steps(gspass.begin, end)]

    def _pass_block(
        self, gspass: Pass, profile: TrackingProfile, acquire: float
    ) -> _Block | None:
        """Build the plan entry and timeline block for a ground contact.

        Returns None if the profile cannot be tracked within the motion limits.
        """
        rest = self.ctx.tracking_rest(gspass, profile, acquire)
        if rest is None:
            return None
        rest_time, rest_attitude = rest
        start = gspass.attitude_for_profile_at(profile, acquire)
        if start is None:
            return None
        finish = profile[-1]
        entry = PlanEntry(config=self.config)
        entry.name = f"{gspass.station}_PASS"
        entry.ra, entry.dec, entry.roll = start
        entry.begin = acquire
        entry.end = gspass.end
        entry.obsid = gspass.obsid
        entry.obstype = ObsType.GSP
        entry.ss_min = 0
        duration = max(0, int(round(gspass.end - acquire)))
        entry.ss_max = duration
        entry.exptime = duration
        entry.station = gspass.station
        try:
            station = self.config.ground_stations.get(gspass.station)
            entry.station_lat_deg = float(station.latitude_deg)
            entry.station_lon_deg = float(station.longitude_deg)
            entry.station_alt_m = float(station.elevation_m)
        except KeyError:
            pass
        # A contact only earns the time from acquisition, but it is still the
        # whole predicted pass: its end identifies which one.
        entry.contact_begin = acquire
        entry.contact_end = gspass.end
        entry.track_start_ra, entry.track_start_dec, entry.track_start_roll = start
        entry.track_end_ra, entry.track_end_dec, entry.track_end_roll = finish
        return _Block(
            entry=entry,
            attitude_in=start,
            # Tracking brakes past the last sample, so the contact leaves the
            # spacecraft at rest later, and elsewhere, than the profile ends.
            attitude_out=rest_attitude,
            ready=acquire,
            end=max(float(gspass.end), rest_time),
            gspass=gspass,
        )

    # ── Science snapshots ────────────────────────────────────────────────

    def _continues(self, request: _Request, block: _Block) -> bool:
        """Whether what remains of ``request`` fits in the gap directly
        after ``block``, the snapshot of it just placed. The spacecraft is
        already at the target there, so the remainder costs no turn to
        another target."""
        index = next(
            (k for k, placed in enumerate(self.timeline) if placed is block), None
        )
        if index is None:
            return False
        request.budget_left = self._budget_left_in(
            request, self._category_seconds, self._group_seconds
        )
        succ = self.timeline[index + 1] if index + 1 < len(self.timeline) else None
        fit = self._fit_in_gap(
            request, block, succ, block.end, beyond=self.timeline[index + 2 :]
        )
        return fit is not None

    def _place_snapshot(
        self, request: _Request, not_before: float | None = None
    ) -> _Block | None:
        """Place one snapshot of a request in the earliest slot that fits,
        or, for a request that must begin by a deadline and fits nowhere,
        in the room an activity that may begin late leaves by beginning
        early (see :meth:`_place_after_early_activity`)."""
        block = self._place_snapshot_as_reserved(request, not_before)
        if block is not None or request.deadline is None:
            return block
        return self._place_after_early_activity(request, not_before)

    def _place_after_early_activity(
        self, request: _Request, not_before: float | None
    ) -> _Block | None:
        """Place a snapshot that has a deadline with one activity that may
        begin late held early instead.

        Such an activity is reserved from its latest start while science is
        placed, so that science before it may run into its window. A
        snapshot that has to begin while the activity might still be under
        way then fits neither before the reservation nor after it, though it
        would fit after the activity begun at its start. Each such activity
        is tried in turn held where it would settle, after what already
        precedes it and at its start at the earliest: it stays there if the
        snapshot is then placed, and goes back to its reservation if not.
        """
        for index, held in enumerate(self.timeline):
            if held.activity is None or held.latest_ready is None:
                continue
            reserved = self._copy_for_reconnection(held)
            previous = self.timeline[index - 1] if index > 0 else None
            self._settle_block(held, previous.end if previous is not None else None)
            volumes, energy = self._volumes, self._energy
            if held.ready < reserved.ready and self._holds_early(held):
                # It no longer slides: nothing placed later may delay it.
                held.latest_ready = held.ready
                changes = self._fixed_data_changes([reserved], [held])
                if self._ledger.fits_all(self._volumes, changes):
                    self._volumes = self._ledger.add_all(self._volumes, changes)
                    self._energy = self._charged_energy(self.timeline)
                    block = self._place_snapshot_as_reserved(request, not_before)
                    if block is not None:
                        self._log(
                            held.ready,
                            f"Activity {held.activity.name} is held from "
                            f"{unixtime2date(held.ready)}, ahead of its latest "
                            f"start, so that {request.target.obsid} begins by "
                            "its deadline",
                            held.entry.obsid,
                        )
                        return block
            # Back to the reservation, as it was.
            held.ready, held.end = reserved.ready, reserved.end
            held.latest_ready, held.slew = reserved.latest_ready, reserved.slew
            for name in ("begin", "end", "activity_hold_begin", "activity_hold_end"):
                setattr(held.entry, name, getattr(reserved.entry, name))
            self._volumes, self._energy = volumes, energy
        return None

    def _holds_early(self, held: _Block) -> bool:
        """Whether an activity settled ahead of its reservation is reached
        in time and holds a safe attitude for its whole length there."""
        if held.slew is not None and held.arrival > held.ready:
            return False
        return (
            self.ctx.first_hold_violation(
                held.attitude_out,
                held.ready,
                self.ctx.ceil_step(self._required_hold_end(held)),
                held.entry.activity_mode,
            )
            is None
        )

    def _place_snapshot_as_reserved(
        self, request: _Request, not_before: float | None = None
    ) -> _Block | None:
        """Place one snapshot of a request in the earliest slot that fits.

        Its slew starts no earlier than ``not_before``, if given. A snapshot
        goes only where the recorder has room for what it generates, before
        the next contact and after; it is never shortened to fit.
        """
        recorder_full = battery_low = False
        lowest, highest, closed = (
            self._open_gaps(request)
            if self.config.observation_groups.consecutive
            else (0, len(self.timeline), frozenset())
        )
        for index in range(lowest, min(highest, len(self.timeline)) + 1):
            if index in closed:
                continue
            pred = self._pred_at(index)
            succ = self.timeline[index] if index < len(self.timeline) else None

            # A flexible-antenna contact can fall inside this gap. Retry
            # placements within it as well as after it when the recorder fills.
            after = not_before
            beyond = self.timeline[index + 1 :]
            while True:
                candidate = self._fit_in_gap(request, pred, succ, after, beyond=beyond)
                if candidate is None:
                    full = False
                    break
                block, slew, succ_slew = candidate
                wait = self._group_start_wait(request, block)
                if wait is not None:
                    # A group with no window does not begin where it would
                    # close a time-bound request's window: try from later.
                    after = self.ctx.ceil_step(wait)
                    continue
                # Include any change to the next tracking pass's ingress.
                additions = [
                    *self._block_additions(block),
                    *self._following_data_changes(
                        block, self.timeline[index:], succ_slew
                    ),
                ]
                if self._ledger.fits_all(self._volumes, additions):
                    full = False
                    break
                recorder_full = full = True
                next_contact = self._ledger.next_contact(
                    float(block.entry.collection_begin or block.ready)
                )
                if next_contact is None:
                    break
                if self.ctx.coverage is not None:
                    minimum = (
                        request.remaining
                        if request.whole
                        else float(snapshot_min_seconds(request.target))
                    )
                    collection_begin = float(
                        block.entry.collection_begin or block.ready
                    )
                    snapshot = min(float(request.target.ss_max), request.remaining)
                    capacity_end = self._ledger.science_retry_end(
                        self._ledger.add_all(
                            self._volumes,
                            self._following_data_changes(
                                block, self.timeline[index:], succ_slew
                            ),
                        ),
                        block.entry,
                        minimum,
                        self.ctx.floor_step(collection_begin),
                        succ.ready if succ is not None else self.ctx.uend,
                        maximum_seconds=snapshot,
                    )
                    if capacity_end is None:
                        break
                    # Even the longest snapshot cannot end before capacity_end.
                    # Allow both partial telemetry steps around its collection.
                    # Jump only over starts this necessary bound rules out;
                    # feasibility can turn false again within a variable link.
                    collection_after = capacity_end - snapshot - 2 * self.ctx.step_size
                    after = self.ctx.ceil_step(
                        float(block.entry.begin)
                        + max(self.ctx.step_size, collection_after - collection_begin)
                    )
                    # Slew duration changes with roll. Retain earlier steps
                    # that could already reach the collection bound.
                    while (
                        after - self.ctx.step_size > float(block.entry.begin)
                        and self._collection_begin_at(
                            request.target, pred, after - self.ctx.step_size
                        )
                        >= collection_after
                    ):
                        after -= self.ctx.step_size
                    continue
                after = next_contact
                if succ is not None and after >= succ.ready:
                    break
            if full:
                # Nothing before the gap's last contact fits: try later gaps.
                continue
            if candidate is not None:
                charged = self._fit_within_battery(
                    request, pred, succ, after, candidate, self.timeline, index
                )
                if charged is None:
                    # A later gap is after more sunlit idle time, which charges.
                    battery_low = True
                    continue
                block, slew, succ_slew = charged
                additions = [
                    *self._block_additions(block),
                    *self._following_data_changes(
                        block, self.timeline[index:], succ_slew
                    ),
                ]
                if not self._ledger.fits_all(self._volumes, additions):
                    recorder_full = True
                    continue
                # _commit adds the contact's change itself.
                self._commit(index, block, slew, succ, succ_slew)
                self._volumes = self._ledger.add_all(
                    self._volumes, self._block_additions(block)
                )
            elif self._can_delay(index):
                # The snapshot fitted, but only the one after it was then
                # unreachable: try again with that one, and any packed behind
                # it, moved later.
                delayed = self._fit_delaying_successors(request, index, after)
                if delayed is None:
                    continue
                block = delayed
            else:
                continue

            self._movable[id(block)] = request
            self._log(
                block.entry.begin,
                f"Placed {request.target.obsid} at "
                f"{unixtime2date(float(block.entry.collection_begin or 0))} "
                f"for {block.entry.exposure}s: {request.merit.describe()}",
                request.target.obsid,
            )
            return block
        if recorder_full:
            snapshot = min(float(request.target.ss_max), request.remaining)
            self._log(
                self.ctx.ustart,
                f"No room on the recorder for {request.target.obsid}: a snapshot "
                f"generates {self._ledger.science_volume(request.target, snapshot):.2f} Gb",
                request.target.obsid,
            )
        if battery_low:
            self._log(
                self.ctx.ustart,
                f"Not enough charge for {request.target.obsid}: a snapshot would "
                f"take the battery below {self.config.battery.planning_level:.0%}",
                request.target.obsid,
            )
        return None

    def _fit_within_battery(
        self,
        request: _Request,
        pred: _Block | None,
        succ: _Block | None,
        not_before: float | None,
        candidate: tuple[_Block, Slew, Slew | None],
        timeline: Sequence[_Block],
        index: int,
    ) -> tuple[_Block, Slew, Slew | None] | None:
        """Keep a fitted snapshot where the battery stays above its level.

        The snapshot is checked in the timeline it would join at ``index``,
        with the activity after it re-slewed from it. If it would take the
        battery below the level there, it is tried again later in the same
        gap, after the charging time its idle sunlit start then leaves, as
        long as that could cover the shortfall. Returns the fit, or None.
        """
        if not self._battery.active:
            return candidate
        until = succ.ready if succ is not None else self.ctx.uend
        target = request.target
        snapshot = min(float(target.ss_max), request.remaining)
        if request.budget_left is not None:
            snapshot = min(snapshot, request.budget_left)
        # The latest a slew can start and still fit the whole snapshot before
        # ``until``, with the longest slew; a later gap holds it otherwise.
        latest = self.ctx.floor_step(
            until
            - snapshot
            - self.ctx.timing_for(int(target.obsid)).total_seconds
            - self._battery.slew_allowance
        )
        for _ in range(_BATTERY_RETRIES + 1):
            block, slew, succ_slew = candidate
            # The candidate's slew is recorded on it only when it is placed.
            # It is priced here on a copy that has the slew, so the check
            # counts the panels' generation along the slew, as the energy
            # stored once the snapshot is placed does.
            priced = self._copy_for_reconnection(block)
            self._apply_slew(priced, slew)
            trial = self._charged_energy(
                self._trial_timeline(timeline, index, priced, succ, succ_slew)
            )
            if self._within_level(trial):
                return candidate
            addition = self._block_addition(priced)
            segment = self._battery.segment(addition.begin)
            limit = self._battery.limit
            assert limit is not None
            excess = max(self._energy_peaks(trial)[segment:]) - limit
            later = self._battery.time_to_fit(
                self._charged_energy(timeline), addition, until, excess
            )
            if later is None:
                return None
            later = min(later, latest)
            if later <= addition.begin:
                return None
            retry = self._fit_in_gap(
                request, pred, succ, later, beyond=timeline[index + 1 :]
            )
            if retry is None:
                return None
            candidate = retry
        return None

    def _trial_timeline(
        self,
        timeline: Sequence[_Block],
        index: int,
        block: _Block,
        succ: _Block | None,
        succ_slew: Slew | None,
    ) -> list[_Block]:
        """The timeline with ``block`` at ``index`` and its successor re-slewed,
        with the chain a following successor leads, on copies, so nothing is
        committed."""
        trial = [*timeline[:index], block]
        if succ is not None:
            trial.extend(self._reconnected(block, timeline[index:], succ_slew))
        return trial

    def _within_level(self, energy: Sequence[Additions]) -> bool:
        """Whether a timeline's energy keeps the battery above its level throughout."""
        limit = self._battery.limit
        if limit is None:
            return True
        return all(peak <= limit + 1e-9 for peak in self._energy_peaks(energy))

    def _can_delay(self, index: int) -> bool:
        """Whether the last gap search failed only because of what follows
        timeline position ``index``, and the first science there may move:
        the block at ``index``, or, where that is an activity that holds the
        attitude of whatever precedes it, the block after the activities it
        leads, which a new attitude can leave unreachable."""
        if not self._successor_blocked:
            return False
        first = index + len(self._followers_at(index))
        return first < len(self.timeline) and self._may_move(self.timeline[first])

    def _followers_at(self, index: int) -> list[_Block]:
        """The blocks from timeline position ``index`` that follow: activities
        holding the attitude of whatever is placed before them."""
        led = self._chain_led(self.timeline[index:])
        return [block for block in led if block.follows]

    def _may_move(self, block: _Block) -> bool:
        """Whether a block may be placed again later to make room before it.

        Only science snapshots this scheduler placed may move. A cadence
        target's visit may move as far as its next visit's spacing allows
        (see :meth:`_fit_delaying_run`); a visit in a window of its own may
        move only if it is the target's latest. Locked entries and passes
        never move.
        """
        request = self._movable.get(id(block))
        if request is None:
            return False
        if (self._follows or self._waits) and self._in_a_rule(request):
            # Its place among the requests it follows, waits after or is
            # waited after by is fixed.
            return False
        if request.group is not None and request.group.consecutive:
            # Its place among its group's blocks is fixed.
            return False
        if not request.timed:
            return True
        end = block.entry.collection_end
        return end is not None and self._last_visit.get(
            int(request.target.obsid)
        ) == float(end)

    def _in_a_rule(self, request: _Request) -> bool:
        """Whether the request follows or waits after something, or another
        request follows it or waits after it or its category
        (``Pointing.observe_after``, ``Pointing.wait_after``)."""
        obsid = int(request.target.obsid)
        return (
            obsid in self._follows
            or obsid in self._waits
            or ("request", obsid) in self._waiters
            or ("category", request.category.name) in self._waiters
            or any(obsid in first for first in self._follows.values())
        )

    def _next_visit_after(self, block: _Block, start: int) -> _Block | None:
        """The next placed visit of ``block``'s target from timeline position
        ``start`` on, if any."""
        obsid = int(block.entry.obsid)
        return next(
            (b for b in self.timeline[start:] if int(b.entry.obsid) == obsid), None
        )

    def _fit_delaying_successors(
        self, request: _Request, index: int, not_before: float | None
    ) -> _Block | None:
        """Fit a snapshot before timeline block ``index`` by moving that block later.

        This handles a gap the snapshot fits, but only if the science snapshot
        after it could start later. Typically that snapshot starts the moment
        its target rises, and the spacecraft could only be there on time by
        staying on the target while it was hidden: anything else placed in
        that time would get there late. Without this, the whole time the
        target was hidden is lost.

        The later snapshot is moved by as little as it can be. When it is
        packed against the snapshots after it, those move too: first the one
        snapshot is tried, then it and the next, and so on, up to
        ``_MAX_DELAYED`` snapshots or the first that may not move. Where the
        block at ``index`` is an activity that holds the attitude of whatever
        precedes it, the new snapshot goes before the activity, which then
        holds the snapshot's attitude, and the run moved is the science
        after the activities it leads, which slews from that attitude.
        Returns the new snapshot's block, or None with the timeline unchanged.
        """
        lead = len(self._followers_at(index))
        for count in range(1, _MAX_DELAYED + 1):
            run = self.timeline[index + lead : index + lead + count]
            if len(run) < count or not self._may_move(run[-1]):
                return None
            block = self._fit_delaying_run(request, index, count, not_before)
            if block is not None:
                return block
        return None

    def _fit_delaying_run(
        self, request: _Request, index: int, count: int, not_before: float | None
    ) -> _Block | None:
        """Fit a snapshot at timeline position ``index``, moving the ``count``
        snapshots there later.

        Moving a snapshot may cut it short, where its target's visibility ends
        sooner after the move. That is accepted only if the trade is worth it:
        the new snapshot's value-weighted seconds exceed those lost. Returns the new
        snapshot's block, or None with the timeline unchanged.
        """
        pred = self._pred_at(index)
        followers = self._followers_at(index)
        start = index + len(followers)
        run = self.timeline[start : start + count]
        end = start + count
        after = self.timeline[end] if end < len(self.timeline) else None
        # Everything placed here must be done before the block after the run.
        until = after.ready if after is not None else None

        # 1. Fit the new snapshot as if the run were not there. The run follows
        #    it, so it need not reach the block after the run itself. Where
        #    activities follow it, it ends before the first, and they must
        #    hold its attitude; the run then slews from that attitude.
        new_fit = self._fit_in_gap(
            request,
            pred,
            None,
            not_before,
            self._reserved_ready(followers[0]) if followers else until,
        )
        if new_fit is None:
            return None
        new_block, new_slew, _ = new_fit
        gained = _collection_seconds(new_block)
        led: list[_Block] = []
        if followers:
            chain = self._connect_chain(new_block, followers)
            if chain is None:
                return None
            led = self._reconnected(new_block, followers, chain[0][1])

        # 2. Fit each snapshot of the run again, in order, after the new one,
        #    for up to the collection time it had. Only the last must reach the
        #    block after the run. Nothing changes until all fit.
        moves: list[_Move] = []
        after_slew = None
        previous = led[-1] if led else new_block
        for position, old_block in enumerate(run):
            old_request = self._movable[id(old_block)]
            seconds = _collection_seconds(old_block)
            same_length = old_request.model_copy(
                update={
                    "remaining": seconds,
                    "visit": old_block.entry.visit,
                    "budget_left": None,
                }
            )
            last = position == len(run) - 1
            moved_until = None if last else until
            if old_request.cadence is not None:
                # A cadence visit moves no further than its next visit's
                # spacing allows: that visit's slew starts a cadence after
                # this one's collection ends, and does not move.
                following = self._next_visit_after(old_block, end)
                if following is not None:
                    latest_end = float(following.entry.begin) - old_request.cadence
                    moved_until = (
                        latest_end
                        if moved_until is None
                        else min(moved_until, latest_end)
                    )
            self._refitting = old_block
            try:
                moved_fit = self._fit_in_gap(
                    same_length,
                    previous,
                    after if last else None,
                    # A cadence visit starts no earlier than it did, which
                    # kept it a cadence after the target's previous visit.
                    not_before=float(old_block.entry.begin)
                    if old_request.cadence is not None
                    else None,
                    until=moved_until,
                    beyond=self.timeline[end + 1 :] if last else (),
                )
            finally:
                self._refitting = None
            if moved_fit is None:
                return None
            moved_block, moved_slew, after_slew = moved_fit
            lost = max(0.0, seconds - _collection_seconds(moved_block))
            moves.append(_Move(old_block, old_request, moved_block, moved_slew, lost))
            previous = moved_block

        # 3. Check the trade, if moving cut anything short, and that the
        #    recorder has room for what the new snapshot adds, less what the
        #    moves cut. The run and the new snapshot are all before the same
        #    contact, so they share a segment.
        if not self._worth_cutting(request, gained, moves):
            return None
        additions = [
            *self._block_additions(new_block),
        ]
        for move in moves:
            additions.extend(
                (s, combine_amounts(0.0, v, -1.0))
                for s, v in self._block_additions(move.old_block)
            )
            additions.extend(self._block_additions(move.new_block))
        trial = [
            *self.timeline[:index],
            new_block,
            *led,
            *(m.new_block for m in moves),
        ]
        if after is not None:
            trial.extend(self._reconnected(previous, self.timeline[end:], after_slew))
        additions.extend(self._fixed_data_changes(self.timeline, trial))
        if not self._ledger.fits_all(self._volumes, additions):
            return None
        if not self._within_level(self._charged_energy(trial)):
            return None
        self._volumes = self._ledger.add_all(self._volumes, additions)

        # 4. Record the new slews and put the blocks in place: the activities
        #    that follow the new snapshot hold its attitude, as copies.
        self._apply_slew(new_block, new_slew)
        for move in moves:
            self._apply_slew(move.new_block, move.slew)
        if after is not None and after_slew is not None:
            self._apply_slew(after, after_slew)
        if after is not None and after.activity is not None:
            # An activity that may begin late follows the run where the run
            # now ends. The trial above settled a copy of it; the block
            # itself is settled here, or it would begin before the moved
            # run has ended.
            self._settle_block(after, previous.end)

        self.timeline[index:end] = [new_block, *led, *(m.new_block for m in moves)]
        if after is not None and after.follows:
            self._reconnect_following(index + 1 + len(led) + len(moves))
        self._energy = self._charged_energy(self.timeline)

        for move in moves:
            # A moved snapshot is a new block, so it takes the old one's place
            # among the blocks that may move again.
            del self._movable[id(move.old_block)]
            self._movable[id(move.new_block)] = move.request
            # It keeps the value it was selected at.
            move.new_block.entry.merit = move.old_block.entry.merit
            moved_end = move.new_block.entry.collection_end
            old_end = move.old_block.entry.collection_end
            obsid = int(move.request.target.obsid)
            if (
                move.request.cadence is not None
                and moved_end is not None
                and old_end is not None
                and self._last_visit.get(obsid) == float(old_end)
            ):
                # The target's latest visit moved: its next visit is spaced
                # from the new end. An earlier visit kept its spacing to the
                # next (see _fit_delaying_run).
                self._last_visit[obsid] = float(moved_end)
            if move.request.cadence is not None:
                visits = self._planned_visits[obsid]
                visits[:] = [
                    move.new_block if block is move.old_block else block
                    for block in visits
                ]
            # Exposure cut short is left for the request to plan elsewhere,
            # and no longer counts towards its program's share.
            move.request.remaining += move.lost
            program = move.request.category.program_name
            self._program_seconds[program] -= move.lost
            self._category_seconds[move.request.category.name] -= move.lost
            if move.request.group is not None:
                self._group_seconds[move.request.group.name] -= move.lost
            if move.lost:
                self._cut_short.append(move.request)
            moved = move.new_block.entry
            self._log(
                float(moved.begin),
                f"Moved {move.request.target.obsid} to "
                f"{unixtime2date(float(moved.collection_begin or 0))}"
                + (f", {move.lost:.0f}s shorter," if move.lost else "")
                + f" to fit {request.target.obsid} before it",
                move.request.target.obsid,
            )
        return new_block

    @staticmethod
    def _worth_cutting(
        request: _Request, gained: float, moves: Sequence["_Move"]
    ) -> bool:
        """Whether a new snapshot is worth the science its moves cut short."""
        cut = [move for move in moves if move.lost > TIME_TOLERANCE_S]
        if not cut:
            return True
        lost_value = sum(move.lost * move.request.steady_value for move in cut)
        return gained * request.steady_value > lost_value

    def _successor_slew(
        self, fitted: _Block, succ: _Block, beyond: Sequence[_Block]
    ) -> Slew | None:
        """The slew from a fitted snapshot into its successor, found with
        the chain the successor leads if it follows; None if unreachable. A
        successor that may begin late is taken where it would settle after
        the snapshot, so the block after it must be reachable from there."""
        if succ.activity is not None:
            settled = succ.model_copy(update={"entry": succ.entry.model_copy()})
            self._settle_block(settled, fitted.end)
            succ = settled
        chain = self._connect_chain(fitted, [succ, *beyond])
        return chain[0][1] if chain is not None else None

    @staticmethod
    def _reserved_ready(block: _Block) -> float:
        """When a block was reserved to begin: the latest a block that may
        begin late does, else when it does."""
        return block.latest_ready if block.latest_ready is not None else block.ready

    def _ends_in(self, block: _Block) -> list[tuple[tuple[str, str | int], float]]:
        """What ``block`` ends, for the requests that wait after it
        (``Pointing.wait_after``), each with when: an activity's block ends
        the activity, an observation's last collection ends its request and
        its category, and a stretch of an activity taken beside an
        observation ends the activity. A block that may begin late counts
        from the latest end it was reserved with."""
        ends: list[tuple[tuple[str, str | int], float]] = []
        entries = block.steps or [block.entry]
        if block.is_activity:
            ends.append((("activity", str(block.entry.name)), float(block.end)))
        elif not block.is_fixed:
            stops = [
                float(entry.collection_end)
                for entry in entries
                if entry.collection_end is not None
            ]
            if stops:
                obsid = int(block.entry.obsid)
                category = self.config.observation_categories.get_category(obsid)
                ends.append((("request", obsid), max(stops)))
                ends.append((("category", category.name), max(stops)))
        for entry in entries:
            for stretch in entry.parallel_activities:
                ends.append((("activity", stretch.name), float(stretch.end)))
        return ends

    def _observed_before(self, obsid: int, before: Sequence[_Block]) -> bool:
        """Whether the request ``obsid`` has used its exposure once the
        blocks ``before`` have run: less is left than a visit of its
        sequence or its minimum snapshot, as dispatch counts a request
        observed. The exposure it has delivered and the science committed
        outside the timeline count with the blocks. A request that is not
        among the targets has not been observed."""
        target = self._targets_by_obsid.get(obsid)
        if target is None:
            return False
        exptime = target.exptime if target.exptime is not None else target.ss_max
        left = (
            float(exptime)
            - self.reserved_seconds.get(obsid, 0.0)
            - sum(
                _collection_seconds(block)
                for block in before
                if not block.is_fixed and int(block.entry.obsid) == obsid
            )
        )
        need = (
            float(target.sequence.science_seconds)
            if target.sequence is not None
            else float(snapshot_min_seconds(target))
        )
        return left <= TIME_TOLERANCE_S or left < need

    def _rule_release(
        self, request: _Request, gap_start: float
    ) -> tuple[float | None, float | None] | None:
        """What the requests a request follows and waits after, and those
        that wait after it, allow a snapshot of it in the gap that opens at
        ``gap_start``: the earliest its collection may begin and the latest
        it may end, each None where nothing bounds it, or None where the
        snapshot may not be placed in the gap at all.

        The timeline is read in time order, whatever order its blocks were
        placed in. A request that follows others (``Pointing.observe_after``)
        is placed only after the blocks that use each one's exposure. A
        request that waits (``Pointing.wait_after``) begins collecting no
        sooner than each wait after the last end, before the gap, of what
        the wait names; an end before the horizon comes from the start
        state. A snapshot of something a placed request waits after ends
        that wait before the request's next collection after the gap.
        """
        obsid = int(request.target.obsid)
        timeline = (
            self._rule_timeline if self._rule_timeline is not None else self.timeline
        )
        follows = self._follows.get(obsid, ())
        waits = self._waits.get(obsid, ())
        before = (
            [b for b in timeline if b.end <= gap_start + TIME_TOLERANCE_S]
            if follows or waits
            else []
        )
        if any(not self._observed_before(first, before) for first in follows):
            return None
        floor: float | None = None
        if waits:
            last = self._last_ended(before)
            floor = max(
                (last[wait.key] + wait.seconds for wait in waits if wait.key in last),
                default=None,
            )
        cap: float | None = None
        waiting = [
            *self._waiters.get(("request", obsid), ()),
            *self._waiters.get(("category", request.category.name), ()),
        ]
        for block in timeline if waiting else ():
            if block.is_fixed or block.end <= gap_start + TIME_TOLERANCE_S:
                continue
            begins = float(block.entry.collection_begin or block.ready)
            for waiter, seconds in waiting:
                if int(block.entry.obsid) == waiter:
                    cap = (
                        begins - seconds if cap is None else min(cap, begins - seconds)
                    )
        return floor, cap

    def _last_ended(
        self, blocks: Sequence[_Block]
    ) -> dict[tuple[str, str | int], float]:
        """When each activity, request and category that a request waits
        after last ended, before the horizon or in ``blocks``."""
        last = (
            {
                key: end
                for key, end in self.start_state.last_ended.items()
                if key in self._waiters
            }
            if self.start_state is not None
            else {}
        )
        for block in blocks:
            for key, end in self._ends_in(block):
                if key in self._waiters and end > last.get(key, -inf):
                    last[key] = end
        return last

    def _fit_in_gap(
        self,
        request: _Request,
        pred: _Block | None,
        succ: _Block | None,
        not_before: float | None = None,
        until: float | None = None,
        beyond: Sequence[_Block] = (),
    ) -> tuple[_Block, Slew, Slew | None] | None:
        """Find the earliest snapshot of ``request`` between ``pred`` and
        ``succ`` (see :meth:`_fit_in_gap_once`), leaving time to slew away
        after a snapshot that nothing follows.

        A snapshot with nothing after it can run until its target sets. The
        attitude it leaves may then be one a safety limit crosses a step
        later, and no slew away from it is clear. Such a snapshot ends one
        longest slew before its attitude can no longer be held in IDLE, as
        dispatch ends an observation to keep its way out. Where no snapshot
        fits that ends by then, the one found is kept.
        """
        fit = self._fit_in_gap_once(request, pred, succ, not_before, until, beyond)
        if fit is None or succ is not None or until is not None:
            return fit
        leave_by = self._leave_by(fit[0])
        if leave_by is None or fit[0].end <= leave_by:
            return fit
        earlier = self._fit_in_gap_once(
            request, pred, None, not_before, leave_by, beyond
        )
        return fit if earlier is None else earlier

    def _leave_by(self, block: _Block) -> float | None:
        """By when the spacecraft has to have begun slewing away from the
        attitude ``block`` leaves: one longest slew before that attitude can
        no longer be held in IDLE, where that is within one longest slew of
        the block's end; None where the attitude can be held that long."""
        bound = self._longest_slew_steps()
        end = self.ctx.ceil_step(block.end)
        violation = self.ctx.first_hold_violation(
            block.attitude_out, end, min(end + bound, self.ctx.uend), ACSMode.IDLE
        )
        return None if violation is None else violation - bound

    def _fit_in_gap_once(
        self,
        request: _Request,
        pred: _Block | None,
        succ: _Block | None,
        not_before: float | None = None,
        until: float | None = None,
        beyond: Sequence[_Block] = (),
    ) -> tuple[_Block, Slew, Slew | None] | None:
        """Find the earliest snapshot of ``request`` between ``pred`` and ``succ``.

        The slew starts no earlier than ``not_before``, if given. Without a
        ``succ``, the snapshot ends by ``until``, if given, rather than the end
        of the horizon. ``beyond`` holds the blocks after ``succ``: a
        successor that follows takes the snapshot's attitude, so the block
        after it must be reachable from there too.
        """
        self._successor_blocked = False
        target = request.pointing
        if succ is not None and self._dump_would_fire_at(target, succ):
            return None
        timing = self.ctx.timing_for(int(target.obsid))
        ss_min = request.remaining if request.whole else request.minimum_snapshot
        budget_left = request.budget_left
        if budget_left is not None and budget_left < request.budget_takes:
            return None
        if self._slew_dump_due(pred, int(request.target.obsid)):
            # The dump comes first, and the slew leaves from where it fires.
            pred = self._slew_dump(pred)
            if pred is None:
                return None
        earliest = self._earliest_start(pred)
        horizon_end = self.ctx.uend if until is None else min(until, self.ctx.uend)
        floor: float | None = None
        if self._follows or self._waits:
            release = self._rule_release(request, earliest)
            if release is None:
                return None
            floor, cap = release
            if cap is not None:
                horizon_end = min(horizon_end, cap)
        gap_end = self._reserved_ready(succ) if succ is not None else horizon_end
        start = earliest
        if not_before is not None:
            start = max(start, self.ctx.ceil_step(not_before))
        if self._resume_from is not None:
            # Before it the pass before is kept, and what was tried there
            # then did not fit.
            start = max(start, self.ctx.ceil_step(self._resume_from))
        if gap_end - start < ss_min:
            return None
        idle_limit = self._idle_limit(pred, earliest, gap_end)
        snapshot = min(float(target.ss_max), request.remaining)
        if budget_left is not None:
            snapshot = min(snapshot, budget_left)
        # Starts at which the snapshot fitted but its successor was unreachable.
        unreachable = 0
        search_end = min(idle_limit, gap_end)

        # A visit arrives at its first step, which may point elsewhere than
        # the target and ask for its own roll.
        arrival_pointing = (
            target.step_pointing(0) if target.sequence is not None else target
        )
        while start <= search_end:
            if (
                target.sequence is not None
                and self._minimum_sequence_end(target, timing, start)
                > min(gap_end, horizon_end) + TIME_TOLERANCE_S
            ):
                # Even zero ingress and inter-step motion cannot fit. Later
                # departures cannot recover the missing collection time.
                return None
            instrument_roll, roll_allowed = self.ctx.select_instrument_roll(
                arrival_pointing, start
            )
            if not roll_allowed:
                # The roll the target asks for is beyond the ACS limit from
                # the power-optimal roll now; it may be within it later.
                start += self.ctx.step_size
                continue
            attitude = arrival_pointing.target_body_attitude(instrument_roll, at=start)
            slew = self.ctx.slew(
                self._start_attitude(pred, start),
                attitude,
                start,
                obsid=target.obsid,
            )
            if arrival_pointing.track:
                # A moving target is pointed at where it is when the slew
                # ends, as dispatch points it: the slew is timed to its
                # position at the start, then once more to the position
                # that gives, and the entry takes that position.
                for _ in range(2):
                    attitude = arrival_pointing.target_body_attitude(
                        instrument_roll, at=float(slew.slewend)
                    )
                    slew = self.ctx.slew(
                        self._start_attitude(pred, start),
                        attitude,
                        start,
                        obsid=target.obsid,
                    )

            # The target must be visible when ACS needs it to be. If it is
            # not, start again when it next becomes visible, less the slew
            # time if the slew may start before then.
            needed = self._visibility_needed_at(slew)
            window = next((w for w in request.windows if w[0] <= needed < w[1]), None)
            if window is None:
                upcoming = [w[0] for w in request.windows if w[0] > needed]
                if not upcoming:
                    return None
                lead = needed - float(slew.slewstart)
                start = max(
                    start + self.ctx.step_size,
                    self.ctx.ceil_step(min(upcoming) - lead),
                )
                continue

            collection_begin = float(slew.slewend) + timing.setup_seconds
            earliest_start = request.earliest_start
            if floor is not None:
                earliest_start = max(earliest_start or floor, floor)
            if (
                earliest_start is not None
                and 0.0 < earliest_start - collection_begin <= self.ctx.step_size
            ):
                # A command starts on a simulation step, but collection need
                # not. Keep the feasible ingress and wait out the fraction
                # of a step rather than delaying the entire observation.
                # _check_snapshot validates the wait along with the hold.
                collection_begin = earliest_start
            if earliest_start is not None and collection_begin < earliest_start:
                # Jump near the opening, retaining the preceding command
                # step when its arrival leaves at most one step to wait.
                # Slew duration can change with the roll at departure, so
                # check earlier steps rather than trusting the estimate.
                jump = max(
                    start + self.ctx.step_size,
                    self.ctx.ceil_step(start + earliest_start - collection_begin),
                )
                jump = min(jump, self.ctx.floor_step(search_end) + self.ctx.step_size)
                while (
                    jump - self.ctx.step_size > start
                    and self._collection_begin_at(
                        target, pred, jump - self.ctx.step_size
                    )
                    >= earliest_start - self.ctx.step_size
                ):
                    jump -= self.ctx.step_size
                start = jump
                continue
            deadline = request.deadline
            # A later departure can have a shorter thermal settle, avoidance
            # path, or return slew. Bound it independently of this attempt's
            # actual duration. Automatic roll and moving pointings also change
            # the arrival pose, so their safe motion lower bound here is zero.
            minimum_slew = (
                self._shortest_slew_seconds(self._start_attitude(pred, start), attitude)
                if not arrival_pointing.moves and arrival_pointing.roll_deg is not None
                else 0.0
            )
            next_collection_bound = (
                start + self.ctx.step_size + minimum_slew + timing.setup_seconds
            )
            if deadline is not None and collection_begin > deadline:
                if next_collection_bound > deadline + TIME_TOLERANCE_S:
                    return None
                start += self.ctx.step_size
                continue
            placement_end = min(gap_end, horizon_end)
            if collection_begin > placement_end:
                # No collection or return can start after this reservation.
                # In particular, do not route a successor slew at a time
                # beyond the ephemeris. A later, shorter ingress can still fit.
                if next_collection_bound > placement_end + TIME_TOLERANCE_S:
                    return None
                start += self.ctx.step_size
                continue

            visit: _Visit | None = None
            departure = attitude
            if target.sequence is not None:
                visit = self._visit(
                    request, slew, attitude, instrument_roll, collection_begin
                )
                if visit is None:
                    # A step cannot be observed from this start; try later.
                    start += self.ctx.step_size
                    continue
                departure = visit.attitude_out

            latest_end = min(window[1], horizon_end)
            succ_slewtime = 0.0
            if succ is not None:
                if not succ.follows:
                    # A following successor is reached by no slew.
                    succ_slewtime = self.ctx.slew(
                        departure, succ.attitude_in, collection_begin
                    ).slewtime
                    succ_slewtime += self._slew_dump_seconds(
                        request.target, departure, succ, collection_begin
                    )
                # The successor's slew must start on a step after this ends;
                # a successor that may begin late settles after it.
                latest_end = min(
                    latest_end,
                    self.ctx.floor_step(self._reserved_ready(succ) - succ_slewtime),
                )
            if visit is not None:
                # A visit runs whole or not at all.
                if visit.end > latest_end:
                    assert target.sequence is not None
                    minimum_visit = sum(
                        step.duration_seconds for step in target.sequence.steps
                    ) + sum(
                        timing.setup_seconds
                        for step in target.sequence.steps[1:]
                        if step.setup
                    )
                    if (
                        next_collection_bound
                        + minimum_visit
                        + timing.post_collection_seconds
                        > min(gap_end, horizon_end) + TIME_TOLERANCE_S
                    ):
                        return None
                    start += self.ctx.step_size
                    continue
                block = _Block(
                    entry=visit.entry,
                    attitude_in=attitude,
                    attitude_out=visit.attitude_out,
                    ready=collection_begin - timing.setup_seconds,
                    end=visit.end,
                    steps=visit.steps,
                    step_slews=visit.slews,
                )
                if (
                    budget_left is not None
                    and _collection_seconds(block) > budget_left + 1e-6
                ):
                    # A visit is taken whole: not within the budget.
                    return None
                fitted = self._check_snapshot(block, slew, ss_min)
                if fitted is not None:
                    succ_slew = None
                    if succ is not None:
                        succ_slew = self._successor_slew(fitted, succ, beyond)
                    if succ is None or succ_slew is not None:
                        return fitted, slew, succ_slew
                    unreachable += 1
                    self._successor_blocked = True
                    if (
                        self.successor_retries is not None
                        and unreachable > self.successor_retries
                    ):
                        return None
                start += self.ctx.step_size
                continue
            # A category that pauses for antenna repoints adds the paused
            # time to the snapshot's length, where the gap leaves room.
            collection_end = min(
                collection_begin
                + self.ctx.paused_span(
                    int(target.obsid),
                    collection_begin,
                    snapshot,
                    latest_end - timing.post_collection_seconds,
                ),
                latest_end - timing.post_collection_seconds,
            )

            # A cadence visit before a locked visit of its target must end a
            # cadence before that visit starts, so try a shorter snapshot that
            # does. If even the shortest is too long, try again a cadence after
            # the locked visit.
            locked = self._next_locked_visit(request, start)
            if locked is not None:
                assert request.cadence is not None
                locked_start, locked_end = locked
                cadence_end = locked_start - request.cadence
                if not _long_enough(cadence_end - collection_begin, ss_min):
                    start = max(
                        start + self.ctx.step_size,
                        self.ctx.ceil_step(locked_end + request.cadence),
                    )
                    continue
                collection_end = min(collection_end, cadence_end)

            if not _long_enough(
                self._unpaused(int(target.obsid), collection_begin, collection_end),
                ss_min,
            ):
                # Use the successor's actual reservation, without subtracting
                # this attempt's return slew: that slew can shorten later too.
                # Stop only when even an optimistic later arrival cannot fit.
                room = (
                    min(window[1], gap_end, horizon_end)
                    - timing.post_collection_seconds
                    - timing.setup_seconds
                    - (start + self.ctx.step_size)
                )
                if room < ss_min + minimum_slew - TIME_TOLERANCE_S:
                    if min(gap_end, horizon_end) <= window[1]:
                        return None
                    upcoming = [w[0] for w in request.windows if w[0] > window[1]]
                    if not upcoming:
                        return None
                    lead = needed - float(slew.slewstart)
                    start = max(
                        start + self.ctx.step_size,
                        self.ctx.ceil_step(min(upcoming) - lead),
                    )
                    continue
                start += self.ctx.step_size
                continue

            entry = self._science_entry(
                request,
                instrument_roll,
                attitude,
                slew,
                collection_begin,
                collection_end,
            )
            rest, final_attitude = self.ctx.science_rest(entry)
            block = _Block(
                entry=entry,
                attitude_in=attitude,
                attitude_out=final_attitude,
                ready=collection_begin - timing.setup_seconds,
                end=rest,
            )
            fitted = self._check_snapshot(block, slew, ss_min)
            if fitted is not None:
                succ_slew = None
                if succ is not None:
                    succ_slew = self._successor_slew(fitted, succ, beyond)
                if succ is None or succ_slew is not None:
                    return fitted, slew, succ_slew
                unreachable += 1
                self._successor_blocked = True
                if (
                    self.successor_retries is not None
                    and unreachable > self.successor_retries
                ):
                    return None
            start += self.ctx.step_size
        return None

    def _dump_would_fire_at(self, target: Pointing, succ: _Block) -> bool:
        """Whether ``succ`` is a dump the planner called for that holds the
        attitude it finds, and an observation of ``target`` placed before
        it would leave the spacecraft at a pointing that takes no thruster
        dump (see :meth:`_quiet_pointing`)."""
        if not (succ.follows and succ.entry.desaturation):
            return False
        if not any(dump.obsid == succ.entry.obsid for dump in self.dumps):
            return False
        quiet = self._quiet_targets()
        if not quiet:
            return False
        if any(int(t.obsid) == int(target.obsid) for t in quiet):
            return True
        return self._quiet_pointing(None, target.target_body_attitude()) is not None

    def _slew_dump_due(self, pred: _Block | None, obsid: int) -> bool:
        """Whether a thruster dump comes before the slew from ``pred`` to an
        observation of the request ``obsid``, as far as ``pred`` alone says
        (``thruster_dump.before_every_slew``).

        Dispatch takes the dump before a slew to another request than the
        last slew's, unless a dump has ended since that slew, a consecutive
        group that takes no dump inside is under way, or the spacecraft is
        at a pointing that takes no dump. Here ``pred`` is taken for the
        last observation where it is one, and a pass, a charge or another
        activity that is no dump for the start of a new stretch, so a slew
        found with this rule has room for every dump dispatch would take.
        :meth:`_with_slew_dumps` leaves out those the entries before
        ``pred`` make unnecessary."""
        dump = self.config.spacecraft_bus.attitude_control.stored_momentum.thruster_dump
        if dump is None or not dump.before_every_slew:
            return False
        group = self._consecutive_group(obsid)
        if group is not None and group.momentum_dumps_inside:
            group = None
        if pred is None or pred is self._origin:
            state = self.start_state
            if state is not None and (
                state.dumped_since_slew or state.last_slewed_to == obsid
            ):
                return False
            if group is not None and self._begun_before_horizon(group):
                return False
        elif pred.is_fixed:
            if pred.entry.desaturation and pred.entry.activity_finishes:
                return False
        else:
            last = (pred.steps or [pred.entry])[-1]
            before = int(pred.entry.obsid)
            if (
                before == obsid
                or (last.desaturation and last.activity_finishes)
                or (group is not None and before in group.members)
            ):
                return False
        attitude = self._start_attitude(pred, self._earliest_start(pred))
        return self._quiet_pointing(pred, attitude) is None

    def _slew_dump(self, pred: _Block | None) -> _Block | None:
        """The thruster dump taken after ``pred`` and before the slew to
        another request: it begins when ``pred`` ends and holds the attitude
        ``pred`` leaves, or is reached by a slew to the dump's fixed firing
        attitude and fires there once that attitude can be held. The slew
        to the observation then leaves from the dump's end and its
        attitude. None where the dump cannot be held or does not end inside
        the horizon. The block is shared: a plan takes a copy."""
        dump = self.config.spacecraft_bus.attitude_control.stored_momentum.thruster_dump
        assert dump is not None
        ctx = self.ctx
        begin = self._earliest_start(pred)
        attitude = self._start_attitude(pred, begin)
        key = (begin, attitude)
        if key in self._slew_dump_memo:
            return self._slew_dump_memo[key]
        duration = dump.duration_seconds
        fixed = dump.attitude.fixed_pointing
        held = attitude if fixed is None else fixed
        slew = ctx.slew(
            attitude, held, begin, obstype=ObsType.IDLE, obsid=SLEW_DUMP_OBSID
        )
        firing: float | None = begin
        if fixed is not None:
            arrival = ctx.ceil_step(float(slew.slewend))
            firing = ctx.first_legal_hold(
                fixed, arrival, duration, ACSMode.DESAT, ctx.uend - duration
            )
            if firing is not None and firing > arrival:
                # The spacecraft stays where it is until the firing attitude
                # can be held, and slews there then.
                depart = max(begin, ctx.floor_step(firing - float(slew.slewtime)))
                if (
                    ctx.first_hold_violation(attitude, begin, depart, ACSMode.IDLE)
                    is not None
                ):
                    firing = None
                else:
                    slew = ctx.slew(
                        attitude,
                        fixed,
                        depart,
                        obstype=ObsType.IDLE,
                        obsid=SLEW_DUMP_OBSID,
                    )
                    firing = max(firing, ctx.ceil_step(float(slew.slewend)))
        block: _Block | None = None
        if firing is not None and firing + duration <= ctx.uend:
            activity = ScheduledActivity(
                name="Desaturation",
                begin=firing,
                duration_seconds=duration,
                desaturation=True,
                obsid=SLEW_DUMP_OBSID,
                attitude=dump.attitude,
            )
            entry = activity.plan_entry(self.config, held)
            entry.activity_requires_stationary = True
            block = _Block(
                entry=entry,
                attitude_in=held,
                attitude_out=held,
                ready=firing,
                end=firing + duration,
                follows=fixed is None,
            )
            if self._connection_verdict(block, slew, held) is _Verdict.OK:
                self._apply_slew(block, slew)
            else:
                block = None
        self._slew_dump_memo[key] = block
        return block

    def _slew_dump_seconds(
        self, target: Pointing, departure: Attitude, succ: _Block, at: float
    ) -> float:
        """How much longer than the slew from ``departure`` it takes to
        reach ``succ`` after an observation of ``target``, where a dump
        comes before that slew (see :meth:`_slew_dump_due`): the dump's
        length in whole steps, and with a fixed firing attitude the longer
        way through it. 0 where no dump comes between the two."""
        dump = self.config.spacecraft_bus.attitude_control.stored_momentum.thruster_dump
        if dump is None or not dump.before_every_slew or succ.is_fixed:
            return 0.0
        obsid, other = int(target.obsid), int(succ.entry.obsid)
        group = self._consecutive_group(other)
        sequence = target.sequence
        if (
            other == obsid
            or (sequence is not None and sequence.steps[-1].momentum_dump)
            or (
                group is not None
                and not group.momentum_dumps_inside
                and obsid in group.members
            )
        ):
            return 0.0
        step = self.ctx.step_size
        hold = ceil(dump.duration_seconds / step) * step
        fixed = dump.attitude.fixed_pointing
        if fixed is None:
            return float(hold)
        there = float(self.ctx.slew(departure, fixed, at).slewtime)
        away = float(self.ctx.slew(fixed, succ.attitude_in, at).slewtime)
        direct = float(self.ctx.slew(departure, succ.attitude_in, at).slewtime)
        return max(0.0, hold + ceil(there / step) * step + away - direct)

    def _with_slew_dumps(self, timeline: Sequence[_Block]) -> list[_Block]:
        """``timeline`` with the thruster dumps taken before its slews to
        another request (``thruster_dump.before_every_slew``), each a copy
        of the block its observation's slew was found from (see
        :meth:`_slew_dump`), moved to end where that slew begins if it holds
        the attitude it finds (see :meth:`_fire_before_slew`). The plan's
        entries and the momentum forecast
        are made from it; the timeline itself holds no such dump, so what
        is placed, moved or removed later needs no dump taken out again.

        A dump is left out where the entries before the observation make it
        unnecessary as dispatch counts: the last observation before a pass,
        a charge or an activity was of the same request, a dump has ended
        since the last observation slew, or a consecutive group that takes
        no dump inside is under way. The time found for it then stays idle.
        With a fixed firing attitude the observation's slew was found from
        that attitude, so the observation is written with a slew from the
        entry before it instead (see :meth:`_slewed_directly`). Where no
        such slew is allowed, the dump is taken and the spacecraft leaves
        from the firing attitude."""
        dump = self.config.spacecraft_bus.attitude_control.stored_momentum.thruster_dump
        if dump is None or not dump.before_every_slew:
            return list(timeline)
        state = self.start_state
        last = state.last_slewed_to if state is not None else None
        dumped = state.dumped_since_slew if state is not None else False
        fixed = dump.attitude.fixed_pointing is not None
        observed: set[int] = set()
        result: list[_Block] = []
        count = 0
        pred = self._origin
        for block in timeline:
            if block.is_fixed:
                if block.entry.desaturation and block.entry.activity_finishes:
                    dumped = True
            else:
                obsid = int(block.entry.obsid)
                if self._slew_dump_due(pred, obsid):
                    group = self._consecutive_group(obsid)
                    under_way = (
                        group is not None
                        and not group.momentum_dumps_inside
                        and (
                            bool(observed & set(group.members))
                            or self._begun_before_horizon(group)
                        )
                    )
                    lead = self._slew_dump(pred)
                    fire = not (dumped or last == obsid or under_way)
                    if (
                        lead is not None
                        and lead.end <= float(block.entry.begin) + TIME_TOLERANCE_S
                    ):
                        direct = None
                        if fixed and not fire:
                            direct = self._slewed_directly(pred, block)
                        if direct is not None:
                            block = direct
                        elif fire or fixed:
                            taken = self._copy_for_reconnection(lead)
                            taken.entry.obsid = SLEW_DUMP_OBSID + count
                            count += 1
                            if not fixed:
                                self._fire_before_slew(taken, float(block.entry.begin))
                            result.append(taken)
                last = obsid
                observed.add(obsid)
                final = (block.steps or [block.entry])[-1]
                dumped = bool(final.desaturation and final.activity_finishes)
            result.append(block)
            pred = block
        return result

    def _slewed_directly(self, pred: _Block | None, block: _Block) -> _Block | None:
        """A copy of the observation ``block`` with the slew into it found
        from ``pred``, for a block whose slew was found from a dump at a
        fixed firing attitude that is not taken. The observation begins to
        collect when it did. None where no slew from ``pred`` is allowed."""
        earliest = self._earliest_start(pred)
        floor = self._cadence_floor(block)
        if floor is not None:
            earliest = max(earliest, floor)
        copy = self._copy_for_reconnection(block)
        limit = self._idle_limit(pred, earliest, copy.ready)
        slew = self._connect_to(pred, copy, earliest, None, limit)
        if slew is None:
            return None
        self._apply_slew(copy, slew)
        return copy

    def _fire_before_slew(self, taken: _Block, slew_start: float) -> None:
        """Move a dump that holds the attitude it finds from the end of the
        entry before it to the last step from which it ends by
        ``slew_start``, as dispatch takes the dump when it selects the next
        observation. The wheels are then unloaded closest to that
        observation. The dump stays where it is where the attitude cannot
        be held idle until then or in the dump's mode from then."""
        duration = float(taken.end) - float(taken.ready)
        late = self.ctx.floor_step(slew_start - duration)
        attitude = taken.attitude_out
        if (
            late <= taken.ready
            or self.ctx.first_hold_violation(attitude, taken.ready, late, ACSMode.IDLE)
            is not None
            or self.ctx.first_hold_violation(
                attitude,
                late,
                self.ctx.ceil_step(late + duration),
                taken.entry.activity_mode,
            )
            is not None
        ):
            return
        taken.ready, taken.end = late, late + duration
        entry = taken.entry
        entry.begin, entry.end = late, late + duration
        entry.activity_hold_begin, entry.activity_hold_end = late, late + duration
        if taken.slew is not None:
            taken.slew = taken.slew.model_copy(
                update={"slewstart": late, "slewend": late}
            )

    @staticmethod
    def _minimum_sequence_end(
        target: Pointing, timing: ObservationTiming, start: float
    ) -> float:
        """An optimistic end with no slew, settle, rounding wait or acquisition.

        Round each addition down so the bound also holds when the executor's
        repeated floating-point clock additions round below the exact sum.
        """
        assert target.sequence is not None
        cursor = nextafter(start + timing.setup_seconds, -inf)
        for index, step in enumerate(target.sequence.steps):
            if index > 0 and step.setup:
                cursor = nextafter(cursor + timing.setup_seconds, -inf)
            cursor = nextafter(cursor + step.duration_seconds, -inf)
        return nextafter(cursor + timing.post_collection_seconds, -inf)

    def _collection_begin_at(
        self, target: Pointing, pred: _Block | None, start: float
    ) -> float:
        """Return when collection of ``target`` begins if the slew to it after
        ``pred`` starts at ``start``."""
        attitude = target.target_body_attitude(
            self.ctx.instrument_roll(target, start), at=start
        )
        slew = self.ctx.slew(
            self._start_attitude(pred, start), attitude, start, obsid=target.obsid
        )
        return float(slew.slewend) + self.ctx.setup_for(int(target.obsid))

    def _shortest_slew_seconds(self, start: Attitude, end: Attitude) -> float:
        """A conservative lower duration bound between fixed endpoint poses.

        The fastest rate bounds any path, including per-axis routing; ignore
        acceleration. The least settle includes the constant fallback used by
        categories that skip the table, whose durations need not be monotonic.
        Do not apply this pose-specific bound across changing rolls or tracks.
        """
        acs = self.config.spacecraft_bus.attitude_control
        distance, _ = quaternion_attitude_delta(*start, *end)
        rate = (
            max(acs.max_slew_rate_body)
            if acs.max_slew_rate_body is not None
            else acs.max_slew_rate
        )
        if distance <= 0 or rate <= 0:
            return 0.0
        settle = min(
            [float(acs.settle_time), *(s.settle_seconds for s in acs.thermal_settling)]
        )
        return float(scheduled_slew_time(distance / rate + settle))

    def _visibility_needed_at(self, slew: Slew) -> float:
        """When a science target must be visible for ACS to fly ``slew`` to it.

        ACS starts the slew only once the target is visible, unless it may
        slew before then (``slew_before_visible``), when the target need only
        be visible on arrival.
        """
        if self.config.spacecraft_bus.attitude_control.slew_before_visible:
            return float(slew.slewend)
        return float(slew.slewstart)

    def _check_snapshot(
        self, block: _Block, slew: Slew, ss_min: float
    ) -> _Block | None:
        """Check a snapshot's slew and observation, shortening it to fit if needed."""
        entry = block.entry
        if self._first_slew_violation(slew, ACSMode.SLEWING) is not None:
            return None
        self._entry_visibility(entry)
        needed = self._visibility_needed_at(slew)
        if not entry.visible(needed, needed):
            return None
        if block.steps:
            # Each step's hold was checked when the visit was built.
            return block
        violation = self._first_science_violation(
            entry, block.attitude_in, slew.slewend, self.ctx.ceil_step(float(entry.end))
        )
        if violation is None:
            return self._science_departure(block, slew)
        # End the observation at the step the attitude stops being allowed.
        assert entry.collection_begin is not None
        collection_end = violation - self.ctx.post_collection_for(int(entry.obsid))
        collected = self._unpaused(
            int(entry.obsid), entry.collection_begin, collection_end
        )
        if not _long_enough(collected, ss_min):
            return None
        entry.collection_end = collection_end
        entry.collection_pauses = self.ctx.repoint_pauses(
            int(entry.obsid), entry.collection_begin, collection_end
        )
        entry.exptime = collected
        entry.end = violation
        block.end = violation
        return self._science_departure(block, slew)

    def _unpaused(self, obsid: int, begin: float, end: float) -> float:
        """The seconds an observation of ``obsid`` collects over
        ``[begin, end)``: the interval less its pauses for antenna repoints."""
        return (
            end
            - begin
            - sum(
                stop - start
                for start, stop in self.ctx.repoint_pauses(obsid, begin, end)
            )
        )

    def _science_departure(self, block: _Block, slew: Slew) -> _Block | None:
        """Finish a science block at the tracked departure state, after braking."""
        rest = self.ctx.science_rest(block.entry, slew)
        if rest is None:
            return None
        block.end, block.attitude_out = rest
        return block

    def _sequence_pointing(self, target: Pointing, index: int) -> Pointing:
        """Reuse a step and its whole-ephemeris visibility for placement attempts.

        Step indices keep different instruments, timing and modes separate even
        when their names or pointings agree. Visits with their own geometry or
        rolls remain distinct. The public factory still returns fresh pointings;
        subclasses retain their custom factory behavior without this reuse.
        """
        if type(target) is not Pointing:
            return target.step_pointing(index)
        ra, dec = target.visit_base_pointing
        roll, offset = target.visit_roll_request
        key = _StepPointingKey(
            obsid=int(target.obsid),
            index=index,
            visit=target.visit,
            # Preserve exact coordinate values, including signed zero, in the
            # fresh factory's serialized fields rather than merging equal floats.
            base=(float(ra).hex(), float(dec).hex()),
            roll=(
                None if roll is None else float(roll).hex(),
                None if offset is None else float(offset).hex(),
            ),
            instrument_name=target.instrument_name,
        )
        pointing = self._sequence_pointings.get(key)
        if pointing is None:
            pointing = target.step_pointing(index)
            self._sequence_pointings[key] = pointing
        return pointing

    def _visit(
        self,
        request: _Request,
        slew: Slew,
        attitude: Attitude,
        instrument_roll: float,
        collection_begin: float,
    ) -> "_Visit | None":
        """Build a visit of a sequence target whose first step's collection
        begins at ``collection_begin``, after ``slew``.

        Each later step follows the one before: a slew where it points
        elsewhere, the setup budget where the step asks, then its duration;
        cleanup and handoff after the last. Each step must be visible and
        allowed throughout, and each slew between steps allowed, else None.
        A visit that runs past the end of the horizon is None too, checked
        before anything is sampled past it: the horizon can end with the
        ephemeris, which has nothing beyond.
        """
        target = request.pointing
        assert target.sequence is not None
        sequence = target.sequence
        # The visit's own budgets, as dispatch reserves them: a step that
        # asks for setup pays the target's, and the last step its cleanup.
        timing = self.ctx.timing_for(int(target.obsid))
        steps: list[PlanEntry] = []
        slews: list[Slew | None] = []
        cursor = collection_begin
        previous = attitude
        previous_roll = instrument_roll
        limit = self.config.spacecraft_bus.attitude_control.max_roll_from_optimum_deg
        first_pointing = self._sequence_pointing(target, 0)
        previous_optimum = self.ctx.optimum_roll(first_pointing, float(slew.slewstart))
        step_slew: Slew | None = slew
        for index, step in enumerate(sequence.steps):
            pointing = self._sequence_pointing(target, index)
            if index > 0:
                # A step at the pointing of the one before keeps the
                # power-optimal roll found there, so its own roll offset is
                # a roll-only slew and no offset leaves it where it is,
                # though ACS still settles as for any commanded slew; one
                # elsewhere slews to its own attitude.
                same_pointing = sequence.pointing_of(
                    index, target.ra, target.dec
                ) == sequence.pointing_of(index - 1, target.ra, target.dec)
                if not same_pointing:
                    previous_optimum = self.ctx.optimum_roll(pointing, cursor)
                requested = pointing.requested_roll(previous_optimum, limit)
                if requested is None:
                    # The step's roll is beyond the ACS limit now.
                    return None
                step_roll = float(requested)
                step_attitude = (
                    previous
                    if same_pointing
                    and abs(step_roll - previous_roll) < ROLL_TOLERANCE_DEG
                    else pointing.target_body_attitude(step_roll, at=cursor)
                )
                # Commands execute on simulation steps: the slew starts on the
                # first step after the collection before it ends.
                slew_begin = self.ctx.ceil_step(cursor)
                step_slew = self.ctx.slew(
                    previous, step_attitude, slew_begin, obsid=target.obsid
                )
                if pointing.moves:
                    for _ in range(2):
                        step_attitude = pointing.target_body_attitude(
                            step_roll, at=float(step_slew.slewend)
                        )
                        step_slew = self.ctx.slew(
                            previous, step_attitude, slew_begin, obsid=target.obsid
                        )
                if float(step_slew.slewend) > self.ctx.uend:
                    return None
                if self._first_slew_violation(step_slew, ACSMode.SLEWING):
                    return None
                cursor = float(step_slew.slewend)
                if step.setup:
                    cursor += timing.setup_seconds
                begin, slewtime = slew_begin, float(step_slew.slewtime)
            else:
                step_attitude = attitude
                step_roll = instrument_roll
                begin, slewtime = float(slew.slewstart), float(slew.slewtime)
            step_begin = cursor
            step_end = cursor + step.duration_seconds
            last = index == len(sequence.steps) - 1
            end = step_end + (timing.post_collection_seconds if last else 0.0)
            if end > self.ctx.uend or not pointing.visible(step_begin, step_end):
                return None
            if (
                self._first_science_violation(
                    pointing, step_attitude, step_begin, self.ctx.ceil_step(end)
                )
                is not None
            ):
                return None
            assert step_slew is not None
            ra, dec = pointing.position_at(float(step_slew.slewend))
            entry = PlanEntry(
                config=self.config,
                name=pointing.name,
                instrument_name=pointing.instrument_name,
                instrument_modes=dict(pointing.instrument_modes),
                science_data=pointing.science_data,
                science_constraint=pointing.science_constraint,
                extra_constraint=pointing.extra_constraint,
                constraint_overrides=pointing.constraint_overrides,
                own_timing=target.own_timing,
                track=list(pointing.track),
                ra=ra,
                dec=dec,
                roll=step_roll,
                spacecraft_attitude=(
                    step_attitude if pointing.uses_mounted_attitude() else None
                ),
                begin=begin,
                slewtime=int(slewtime),
                slewdist=float(step_slew.slewdist) if step_slew is not None else 0.0,
                great_circle_deg=(
                    float(step_slew.great_circle_deg) if step_slew is not None else 0.0
                ),
                sun_vector_change_deg=(
                    float(step_slew.sun_vector_change_deg)
                    if step_slew is not None
                    else 0.0
                ),
                settle_seconds=(
                    float(step_slew.settle_seconds or 0.0)
                    if step_slew is not None
                    else 0.0
                ),
                end=end,
                collection_begin=step_begin,
                collection_end=step_end,
                obsid=target.obsid,
                obstype=target.obstype,
                merit=request.merit.value,
                ss_min=0,
                ss_max=step.duration_seconds,
                step=step.name,
                calibration=not step.science,
                desaturation=step.momentum_dump,
                visit=request.visit if request.timed else None,
            )
            entry.exptime = step.duration_seconds
            # A step keeps its duration: a pause for an antenna repoint is
            # taken from what it collects.
            entry.collection_pauses = self.ctx.repoint_pauses(
                int(target.obsid), step_begin, step_end
            )
            steps.append(entry)
            slews.append(step_slew)
            rest = self.ctx.science_rest(entry, step_slew)
            if rest is None:
                return None
            rest_time, previous = rest
            previous_roll = step_roll
            cursor = max(step_end, rest_time)
        first = steps[0]
        visit_entry = PlanEntry(
            config=self.config,
            name=target.name,
            instrument_name=first.instrument_name,
            instrument_modes=dict(target.instrument_modes),
            science_data=target.science_data,
            science_constraint=first.science_constraint,
            extra_constraint=first.extra_constraint,
            constraint_overrides=first.constraint_overrides,
            own_timing=target.own_timing,
            track=list(first.track),
            ra=first.ra,
            dec=first.dec,
            roll=first.roll,
            spacecraft_attitude=first.spacecraft_attitude,
            begin=float(slew.slewstart),
            slewtime=int(slew.slewtime),
            slewdist=float(slew.slewdist),
            great_circle_deg=float(slew.great_circle_deg),
            sun_vector_change_deg=float(slew.sun_vector_change_deg),
            settle_seconds=float(slew.settle_seconds or 0.0),
            end=steps[-1].end,
            collection_begin=collection_begin,
            collection_end=steps[-1].collection_end,
            obsid=target.obsid,
            obstype=target.obstype,
            merit=request.merit.value,
            ss_min=request.minimum_snapshot,
            ss_max=target.ss_max,
            visit=request.visit if request.timed else None,
        )
        visit_entry.exptime = sequence.science_seconds
        return _Visit(visit_entry, steps, slews, previous, cursor)

    def _science_entry(
        self,
        request: _Request,
        instrument_roll: float,
        attitude: Attitude,
        slew: Slew,
        collection_begin: float,
        collection_end: float,
    ) -> PlanEntry:
        """Build the plan entry for one science snapshot."""
        target = request.pointing
        mounted = target.uses_mounted_attitude()
        end = collection_end + self.ctx.post_collection_for(int(target.obsid))
        # A moving target's entry points where the target is when the slew
        # ends, where the executor takes up its track.
        ra, dec = target.position_at(float(slew.slewend))
        entry = PlanEntry(
            config=self.config,
            name=target.name,
            instrument_name=target.science_instrument_name(),
            instrument_modes=dict(target.instrument_modes),
            own_timing=target.own_timing,
            track=list(target.track),
            science_data=target.science_data,
            science_constraint=target.science_constraint,
            extra_constraint=target.extra_constraint,
            constraint_overrides=target.constraint_overrides,
            ra=ra,
            dec=dec,
            roll=instrument_roll,
            spacecraft_attitude=attitude if mounted else None,
            begin=float(slew.slewstart),
            slewtime=int(slew.slewtime),
            slewdist=float(slew.slewdist),
            great_circle_deg=float(slew.great_circle_deg),
            sun_vector_change_deg=float(slew.sun_vector_change_deg),
            settle_seconds=float(slew.settle_seconds or 0.0),
            end=end,
            collection_begin=collection_begin,
            collection_end=collection_end,
            obsid=target.obsid,
            obstype=target.obstype,
            merit=request.merit.value,
            ss_min=request.minimum_snapshot,
            ss_max=target.ss_max,
            visit=request.visit if request.timed else None,
        )
        entry.collection_pauses = self.ctx.repoint_pauses(
            int(target.obsid), collection_begin, collection_end
        )
        entry.exptime = self._unpaused(
            int(target.obsid), collection_begin, collection_end
        )
        return entry

    # ── Charging ─────────────────────────────────────────────────────────

    def _plan_charging(self, timeline: list[_Block]) -> list[_Block]:
        """Put the charges a finished plan relies on into it.

        Every placement was checked with forecast-driven charges
        (see :meth:`_charged_timeline`); this commits them: each charge
        goes into the plan, and the activity after it is re-slewed from the
        charging attitude.
        """
        if not self._battery.active:
            return timeline
        charged = self._charged_timeline(timeline)
        for block in charged:
            if block.is_charge:
                self._log(
                    float(block.entry.begin),
                    f"Charging at {unixtime2date(block.ready)} for "
                    f"{block.end - block.ready:.0f}s, putting back "
                    f"{self._battery.net_charge(block.attitude_in, block.ready, block.end):.0f} Wh",
                    block.entry.obsid,
                )
        violation = self._battery.first_over_limit(self._timeline_energy(charged))
        if violation is not None:
            self._log(
                violation,
                "The battery goes below its planning level at "
                f"{unixtime2date(violation)}",
            )
        return charged

    @staticmethod
    def _copy_for_reconnection(block: _Block) -> _Block:
        """Copy the mutable entries and slew list before speculative reconnection."""
        return block.model_copy(
            update={
                "entry": block.entry.model_copy(),
                "steps": [step.model_copy() for step in block.steps],
                "step_slews": list(block.step_slews),
            }
        )

    def _charge_excess(self, timeline: Sequence[_Block]) -> float:
        limit = self._battery.limit
        assert limit is not None
        return max(
            0.0, max(self._energy_peaks(self._timeline_energy(timeline))) - limit
        )

    def _replace_charge(
        self, timeline: Sequence[_Block], index: int, replacement: _Block | None
    ) -> list[_Block] | None:
        """Remove/shorten a charge and validate its actual departure connection."""
        pred = replacement or (timeline[index - 1] if index else self._origin)
        after = timeline[index + 1 :]
        if after:
            chain = self._connect_chain(pred, after)
            if chain is None:
                return None
            tail = self._reconnected(pred, after, chain[0][1])
            # A following sliding activity may settle earlier on reconnection.
            first = tail[0]
            if first.is_activity and (
                first.arrival > first.ready
                or self.ctx.first_hold_violation(
                    first.attitude_out,
                    first.ready,
                    self.ctx.ceil_step(first.end),
                    first.entry.activity_mode,
                )
                is not None
            ):
                return None
        else:
            tail = []
        return [*timeline[:index], *([replacement] if replacement else []), *tail]

    def _charged_timeline(self, timeline: Sequence[_Block]) -> list[_Block]:
        """Reserve charging only where the full forecast needs it.

        Price actual ingress, departure and idle generation, with battery
        saturation and finite drives. Removing a candidate must leave a safe
        connection; shortening retains a verified feasible endpoint even when
        drive behaviour makes charge duration non-monotonic.
        """
        return self._charged_with_energy(timeline)[0]

    def _charged_with_energy(
        self, timeline: Sequence[_Block]
    ) -> tuple[list[_Block], tuple[Additions, ...] | None]:
        """The charged timeline (see :meth:`_charged_timeline`), with its
        energy where the timeline needed no charge and its energy was
        therefore already totalled for that check; None otherwise."""
        if not self._battery.active:
            return list(timeline), None
        energy = self._timeline_energy(timeline)
        if self._within_level(energy):
            return list(timeline), energy
        charged = self._all_charge_timeline(timeline)
        excess = self._charge_excess(charged)
        preserved = {b.entry.obsid for b in timeline if b.is_charge}
        # Keep explicit/committed charges. Candidate charges are reversible;
        # work backwards so each accepted removal prices all later loads.
        for index in range(len(charged) - 1, -1, -1):
            block = charged[index]
            if not block.is_charge or block.entry.obsid in preserved:
                continue
            trial = self._replace_charge(charged, index, None)
            if trial is not None:
                trial_excess = self._charge_excess(trial)
                if trial_excess <= max(excess, _CHARGE_ENERGY_TOLERANCE_WH):
                    charged, excess = trial, trial_excess
                    continue
            if excess > _CHARGE_ENERGY_TOLERANCE_WH:
                continue
            # Find a shorter feasible hold on the simulation grid. Every
            # accepted trial includes its outgoing slew and the entire tail.
            lower = self.ctx.ceil_step(block.ready + MIN_CHARGE_SECONDS)
            upper = self.ctx.floor_step(block.end)
            best = charged
            while lower < upper:
                stop = self.ctx.floor_step((lower + upper) / 2)
                shorter = self._copy_for_reconnection(block)
                shorter.end = stop
                shorter.entry.end = stop
                shorter.entry.ss_max = stop - shorter.ready
                shorter.entry.exptime = stop - shorter.ready
                trial = self._replace_charge(charged, index, shorter)
                if trial is not None and self._within_level(
                    self._timeline_energy(trial)
                ):
                    best = trial
                    upper = stop
                else:
                    lower = stop + self.ctx.step_size
            charged = best
        return charged, None

    def _all_charge_timeline(self, timeline: Sequence[_Block]) -> list[_Block]:
        """Generate geometry-feasible candidates in the idle sunlit stretches.

        Reconnect on copies: forecast trials must not change visits or the
        mandatory holds in their input timeline.
        """
        if not self._battery.active:
            return list(timeline)
        charged: list[_Block] = []
        # Where the solar-array drive is as the timeline goes: a charge's
        # attitude depends on it. Idle time holds the drive, so only the
        # blocks move it.
        angles = self._battery.drive_start
        stale = False
        """Whether the block before the gap follows and was given a new
        attitude here, so the block after it must be re-slewed from it."""
        for index in range(len(timeline) + 1):
            pred = timeline[index - 1] if index > 0 else self._origin
            if stale:
                # The block as it is here, on its copy where nothing is committed.
                pred = charged[-1]
            succ = timeline[index] if index < len(timeline) else None
            charges, succ_slew = self._gap_charges(
                pred, succ, angles, timeline[index + 1 :]
            )
            charged.extend(charges)
            for charge in charges:
                angles = self._angles_after(charge, angles)
            if succ is None:
                continue
            if not charges and stale:
                assert pred is not None
                succ_slew = self._connect(pred, succ, self._earliest_start(pred))
                if succ_slew is None:
                    raise RuntimeError(
                        f"Block {succ.entry.obsid} cannot be reached from the "
                        f"attitude activity {pred.entry.obsid} follows"
                    )
            if (charges or stale) and succ_slew is not None:
                succ = self._copy_for_reconnection(succ)
                if succ.activity is not None:
                    # A block that may begin late follows the charges before
                    # it, as the chain into it was checked.
                    before = charged[-1] if charged else self._origin
                    self._settle_block(succ, before.end if before is not None else None)
                self._apply_slew(succ, succ_slew)
            stale = bool(charges or stale) and succ.follows
            charged.append(succ)
            angles = self._angles_after(succ, angles)
        return charged

    def _angles_after(self, block: _Block, angles: Angles) -> Angles:
        """Where the solar-array drive is after ``block``, reached at ``angles``."""
        if not self._battery.driven:
            return angles
        return self._battery.driven_deltas(self._block_addition(block), angles)[1]

    def _gap_charges(
        self,
        pred: _Block | None,
        succ: _Block | None,
        angles: Angles,
        beyond: Sequence[_Block] = (),
    ) -> tuple[list[_Block], Slew | None]:
        """The charges that fit between ``pred`` and ``succ``, and the slew that
        then takes ``succ`` from the last of them.

        Charges are chained through the gap's sunlit stretches, each slewing
        from the block before it, at the charging attitude for where the
        solar-array drive is then (``angles`` as the gap starts, and where
        each charge leaves it after). The last must leave ``succ`` reachable
        from its charging attitude; where it does not, it is shortened, and
        failing that dropped and the one before it tried, until the chain
        connects. A ``succ`` that follows takes the charging attitude, so the
        first block it leads to in ``beyond`` must be reachable from there as
        well. Keyed on what the gap depends on, since the same gap is seen
        again and again as placements are tried around it.
        """
        ledger = self._battery
        led: tuple[tuple[int, float, Attitude], ...] = ()
        if succ is not None and succ.follows:
            led = tuple(
                (id(block), block.ready, block.attitude_in)
                for block in self._chain_led(beyond)
            )
        key = (
            id(pred) if pred is not None else None,
            pred.end if pred is not None else None,
            pred.attitude_out if pred is not None else None,
            id(succ) if succ is not None else None,
            succ.ready if succ is not None else None,
            succ.attitude_in if succ is not None else None,
            led,
            tuple(None if a is None else round(a, 3) for a in angles)
            if ledger.driven
            else (),
        )
        cached = self._gap_charges_cache.get(key)
        if cached is not None:
            return cached
        idle_begin = self._earliest_start(pred)
        idle_end = succ.ready if succ is not None else self.ctx.uend
        chain: list[tuple[_Block, float, float]] = []
        last = pred
        for span_begin, span_end, stretch in ledger.charges_in(idle_begin, idle_end):
            if stretch.attitude is None or last is not None and span_end <= last.end:
                continue
            start = max(span_begin, self._earliest_start(last))
            attitude = (
                ledger.charging_attitude(start, angles)
                if ledger.driven
                else stretch.attitude
            )
            if attitude is None:
                continue
            placed = self._charge_block(last, None, attitude, start, span_end)
            if placed is None:
                continue
            chain.append((placed[0], span_begin, span_end))
            last = placed[0]
            angles = self._angles_after(last, angles)
        succ_slew: Slew | None = None
        while chain and succ is not None:
            block, span_begin, span_end = chain[-1]
            succ_slew = self._successor_slew(block, succ, beyond)
            if succ_slew is not None:
                break
            chain.pop()
            before = chain[-1][0] if chain else pred
            shorter = self._charge_block(
                before,
                succ,
                block.attitude_in,
                max(span_begin, self._earliest_start(before)),
                span_end,
                beyond,
            )
            if shorter is not None:
                chain.append((shorter[0], span_begin, span_end))
                succ_slew = shorter[1]
                break
        result = ([block for block, _, _ in chain], succ_slew)
        self._gap_charges_cache[key] = result
        return result

    def _charge_block(
        self,
        pred: _Block | None,
        succ: _Block | None,
        attitude: Attitude,
        span_begin: float,
        span_end: float,
        beyond: Sequence[_Block] = (),
    ) -> tuple[_Block, Slew | None] | None:
        """Build a charge in a sunlit idle span, or None if none fits.

        The charge slews from ``pred`` as soon as it can, holds the charging
        attitude while it is allowed until the span ends, and ends early
        enough for ``succ`` to be reached from the charging attitude.
        """
        ledger = self._battery
        start = self.ctx.ceil_step(span_begin)
        slew = self.ctx.slew(
            self._start_attitude(pred, start),
            attitude,
            start,
            obstype=ObsType.CHARGE,
            obsid=self._next_charge_obsid,
        )
        if self._first_slew_violation(slew, ACSMode.SLEWING) is not None:
            return None
        hold_begin = self.ctx.ceil_step(float(slew.slewend))
        latest = self.ctx.floor_step(span_end - ledger.slew_allowance)
        violation = self.ctx.first_hold_violation(
            attitude, hold_begin, latest, ACSMode.CHARGING
        )
        if violation is not None:
            latest = min(latest, violation)
        hold_end = latest
        while hold_end - hold_begin >= MIN_CHARGE_SECONDS:
            block = self._charge_entry(attitude, slew, hold_begin, hold_end)
            if succ is None:
                return block, None
            succ_slew = self._successor_slew(block, succ, beyond)
            if succ_slew is not None:
                return block, succ_slew
            hold_end -= self.ctx.step_size
        return None

    def _charge_entry(
        self, attitude: Attitude, slew: Slew, hold_begin: float, hold_end: float
    ) -> _Block:
        """The plan entry and block of a charge holding ``attitude``."""
        ra, dec, roll = attitude
        duration = max(0, int(round(hold_end - hold_begin)))
        entry = PlanEntry(
            config=self.config,
            name="CHARGE",
            ra=ra,
            dec=dec,
            roll=roll,
            begin=float(slew.slewstart),
            slewtime=int(slew.slewtime),
            slewdist=float(slew.slewdist),
            great_circle_deg=float(slew.great_circle_deg),
            sun_vector_change_deg=float(slew.sun_vector_change_deg),
            settle_seconds=float(slew.settle_seconds or 0.0),
            end=hold_end,
            obsid=self._next_charge_obsid,
            obstype=ObsType.CHARGE,
            ss_min=0,
            ss_max=duration,
        )
        entry.exptime = duration
        self._next_charge_obsid += 1
        return _Block(
            entry=entry,
            attitude_in=attitude,
            attitude_out=attitude,
            ready=hold_begin,
            end=hold_end,
            slew=slew,
        )

    def _log(self, utime: float, description: str, obsid: int | None = None) -> None:
        self.log.log_event(
            utime=utime,
            event_type="SCHEDULER",
            description=description,
            obsid=obsid,
            acs_mode=None,
        )
