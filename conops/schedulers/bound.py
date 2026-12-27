"""A time-expanded network of the horizon, and the ceiling it gives on the
merit-weighted science any plan can collect.

**The network.** The horizon is cut into the planner's steps. What is planned
is a list of tasks: a request, or one visit of a request whose visits have
windows of their own. A node is the spacecraft pointed at a task's target,
settled, at the start of a step. From a node the spacecraft either stays for
the step, collecting the seconds of it the target is visible, or slews to
another task, arriving after the least time that slew can take. A plan is one
path through the network from the first step to the last, and its value is
each target's merit times the seconds collected from it (merit-weighted
science).

**What the network holds of a program.**

* *Visibility and placed blocks.* Nothing is collected while a target is not
  visible, or during anything already on the planner's timeline when the
  network is built: ground passes, scheduled activities, locked entries and
  the observations of consecutive groups, which the planner places first.
* *Slews.* A slew from one target to another takes at least the angle between
  their directions, less the angle between the instruments' boresights, at the
  fastest slew rate, plus the shortest settle, the cleanup of the target left
  and the setup of the target arrived at. A moving target is taken where it
  is at the middle of the horizon, less the most it moves from there. After a
  placed block, and at the start of the horizon, the first slew is from the
  attitude the block, or the start, leaves the spacecraft at, and a stay
  before a placed block ends in time for the slew to the block's attitude.
* *Activities.* An activity that holds whatever attitude precedes it, as a
  momentum dump does, interrupts the science and nothing more. One that may
  begin earlier than it is reserved is left out of the ceiling, because the
  time it is reserved for is open when it does.
* *Starts and deadlines.* A stay begins collecting only between the request's
  earliest start and its deadline, narrowed by its observation group's window,
  and for a target with a cadence only once its wait from its last visit
  before the plan is over.
* *Visit windows.* Each visit still to come is a task of its own, at the
  visit's own pointing where it has one, begun only inside its window, and
  collecting one visit's science.
* *Unbroken snapshots.* A stay, once begun, lasts at least the request's
  shortest snapshot, with the target visible throughout. A request whose
  shortest and longest snapshots are the same is therefore collected whole or
  not at all.
* *Sequences.* A visit of a sequence is one stay as long as its steps, which
  collects the sequence's science.
* *Limits.* No target collects more than its remaining exposure, and the
  targets of a category or an observation group with a time budget together
  no more than the budget allows. These are side constraints on the path.
* *The recorder.* Science fills each recorder at the rate of the task
  observed, and a contact takes off what its link allows and no more than is
  there. The level is checked at the end of each stretch between contacts,
  from the planner's own ledger. Each run of stretches is a limit: priced in
  the ceiling, and held along a path a plan is decoded from, where a stay is
  not begun, and is cut short, if the recorder has no room for it.
* *The battery.* Time not spent observing is counted at the best the
  spacecraft can do in it, charging where a sunlit run has a charging
  attitude and idle otherwise. Observing a task adds what its instruments
  draw and what its attitude generates less than that. The deficit is checked
  at the end of each sunlit and eclipsed run, and each run of them is a
  priced limit, in the ceiling and for the path a plan is decoded from, so a
  path prefers attitudes that light the panels where the battery is short.
  The path is not held to the limit: the planner reserves a charge wherever
  its forecast needs one, and the network does not place charges. Where no
  choice of science could take the battery to its limit, it is left out.
* ``slew_before_visible``: where the configuration does not let a slew start
  before its target is visible, a slew starts only in a step its target is
  visible in.

**What it leaves out.** Each of these only forbids plans, so without it the
ceiling stays above every plan: the wait between a cadence target's visits,
the order of a request's visits, the longest snapshot, momentum and its
dumps, a slew's acceleration and avoidance paths,
the slews between a sequence's steps, and constraints that depend on the roll.
A slew into or out of a sequence takes no time.

**The ceiling.** :func:`merit_upper_bound` prices each limit: a target's
merit is reduced by the price of its exposure and of its budgets, and in
each step by the prices of the recorder and battery limits that step counts
against, which are given prices as paths break them; the best
path at those prices is found by dynamic programming over the network, and
that path's value plus the prices times the limits is a ceiling on every
plan, whatever the prices. The prices are then moved against the limits the
path breaks, and the lowest ceiling found is kept (Lagrangian relaxation
with a subgradient search). This approaches the optimum of the network's
linear relaxation. It is a ceiling, not the best plan's value: for a plan
that collects ``v``, ``1 - v / ceiling`` is the most a better plan could
add, and some of that can be the relaxation's and not a plan that exists.
The science of the blocks already on the timeline is part of the ceiling as
it is part of every plan: the ceiling is over the plans that keep them.

**A plan from the network.** :meth:`TimeNetwork.rollout` follows the best
path from the start, holding each target to its limits: at each arrival it
collects what the path collects there, up to what the target has left and
the longest one stay may collect, then finds the best path on from that
state. Here it also keeps the rules the ceiling leaves out that it can: a
cadence target is not entered again until its wait is over, no visit is
taken after a later one, the later visits of a series that has not begun
wait for its first and are then due at its interval from it, and the other
targets of a group that prefers them together are worth more straight after
one of them. A target is worth the value the planner's objective
gives a second of it, not its merit alone.
:class:`~conops.schedulers.TimeNetworkScheduler` decodes such paths with the
planner's exact rules. It follows them on a network built with
``planned=True``: of the requests and budgets as they stood before the plan,
with each slew timed by the planner's slew model, each stay a whole number of
steps, every placed block occupied where it is reserved, and each target
usable only at the times the roll it would be observed at is allowed and
breaks no science constraint.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from ..common.enums import ACSMode
from ..config import MissionConfig
from ..config.acs import scheduled_slew_time
from ..targets import PlanEntry, Pointing
from ..targets.plan_entry import (
    instrument_modes_of,
    observing_constraint_of,
    snapshot_min_seconds,
)
from .priority_scheduler import PriorityScheduler, _Block, _collection_seconds, _Request
from .recorder import amount_total

_Array = npt.NDArray[np.float64]
_Ints = npt.NDArray[np.int64]
_Bools = npt.NDArray[np.bool_]

PRICE_ITERATIONS = 150
"""Price updates of the ceiling's search, by default."""

_NEVER = -1e18
"""The value of a transition the network does not have."""

_FIRST_STEP = 1.0
"""The share of the way to the value aimed at that the first price updates
move."""

_STALLED = 8
"""Price updates without a lower ceiling before the step is halved."""

_CONVERGED = 1e-3
"""The search ends once its step is this share of its first."""

_STAY = -1
"""In a table of moves: stay at the task."""

_TO_ORIGIN = -2
"""In a table of moves: a placed block has just ended, and the path goes on
from the attitude it leaves."""

_EPSILON = 1e-6

_ROLL_SAMPLE = 1200.0
"""Seconds between the times a task's roll is checked at for a plan."""

_ENERGY_SEGMENT = 3 * 3600.0
"""The longest run of sunlight or eclipse the battery's deficit is checked
at the end of, in seconds."""

_HOUR = 3600.0

_TRACK_SAMPLES = 9
"""Times across the horizon a moving target's position is taken at."""


class UpperBound(NamedTuple):
    """The ceiling :func:`merit_upper_bound` finds."""

    merit_weighted_seconds: float
    """No plan collects more merit times seconds of science than this."""
    prices: _Array
    """The price of each limit the ceiling was found at: each task's
    exposure, in the order of the network's tasks, then each time budget."""
    iterations: int
    """Price updates made."""

    def gap(self, merit_weighted_seconds: float) -> float:
        """The most a better plan could add to a plan that collects
        ``merit_weighted_seconds``, as a share of the ceiling."""
        if self.merit_weighted_seconds <= 0:
            return 0.0
        return max(0.0, 1.0 - merit_weighted_seconds / self.merit_weighted_seconds)


class Visit(NamedTuple):
    """One stay at a target on a path through the network."""

    obsid: int
    seconds: float
    """Science collected in the stay."""
    release: float
    """When the slew to the target starts, as a Unix time."""
    visit: int | None = None
    """The visit window the stay is for, for a request whose visits have
    windows."""


class _Stay(NamedTuple):
    target: int
    began: int
    """The step the slew to the task starts in."""
    arrived: int
    """The step the slew ends in, and collection begins in."""
    seconds: float
    """Science the path collects in the stay."""
    leaves: int
    """The step the path leaves the task in."""
    entered: bool
    """Whether the stay begins with an arrival; False where the path goes
    on collecting at the task it is at."""


class _Path(NamedTuple):
    value: float
    collected: _Array
    """Seconds of science collected from each task."""
    stays: list[_Stay]
    data: list[_Array]
    """What the path's science puts on each recorder, by segment."""


class _Store(NamedTuple):
    """Something that builds up over the horizon and must stay below a
    limit: a recorder, which science fills and contacts empty, or the
    battery's deficit, which draws deepen and the panels make good. The
    horizon is cut into segments, and the level is checked at the end of
    each."""

    name: str
    segment: _Ints
    """The segment each step starts in."""
    rate: _Array
    """What a second of each task's science adds in each segment, by
    ``[segment, task]``, in units of the most any does. For the battery it
    is what observing draws beyond what the spacecraft would draw otherwise,
    and is negative where the task's attitude lights the panels better."""
    each: _Array
    """What each snapshot of a task adds besides."""
    room: _Array
    """By ``[i, j]``: the most the science of segments ``i`` to ``j`` may
    add together and keep the level below its limit at the end of ``j``,
    were the store empty at the start of ``i`` (or at its level at the
    start, for the first). Every such pair is a limit, since nothing takes
    off more than is there."""
    hard: bool = True
    """Whether a path a plan is decoded from is held to the limit, as well
    as charged its price. The battery is not: the planner reserves a charge
    wherever its forecast needs one, which the network does not place."""


class _Tables(NamedTuple):
    after: _Array
    """The value of the best path on from each ``[step, task]``, for a
    spacecraft at the task that may leave it."""
    origin: _Array
    """The same by step for a spacecraft that has entered no task since the
    last placed block, or the start."""
    move: _Ints
    """What the best path does at each ``[step, task]``: stay, go on from a
    placed block's attitude, or the task it slews to."""
    origin_move: _Ints
    """The task the best path slews to from the origin in each step, or
    ``_STAY`` to wait."""


class _Task(NamedTuple):
    """One thing the network can observe: a request, or one of its visits."""

    request: _Request
    visit: int | None
    pointing: Pointing
    windows: list[tuple[float, float]]
    opens: float | None
    closes: float | None
    limit: float
    shared: float
    """What the request's visits may collect between them."""


class TimeNetwork:
    """The time-expanded network of a horizon (see the module's description).

    Build one with :meth:`of` from a planner that has reserved its fixed
    blocks, or use :func:`merit_upper_bound`.
    """

    def __init__(
        self,
        *,
        obsids: Sequence[int],
        visits: Sequence[int | None],
        merit: _Array,
        value: _Array,
        limits: _Array,
        usable: _Array,
        enter: _Bools,
        startable: _Bools,
        slews: _Array,
        origin_at: _Ints,
        forced: _Bools,
        busy: _Bools,
        occupancy: _Array,
        yields: _Array,
        cap: _Array,
        repeats: _Bools,
        cadence: _Array,
        pools: _Array,
        pool_limits: _Array,
        pool_keys: Sequence[tuple[str, str]],
        shortest: _Array,
        longest: _Array,
        start: float,
        step: float,
        placed: float = 0.0,
        strict: bool = False,
        stores: Sequence[_Store] = (),
        kin: _Ints | None = None,
        kin_bonus: float = 0.0,
        interval: _Array | None = None,
        slack: _Array | None = None,
    ) -> None:
        self.obsids = list(obsids)
        self.visits = list(visits)
        """The visit window each task is for, or None."""
        self.merit = merit
        self.value = value
        """What the planner's objective gives a second of each task."""
        self.limits = limits
        """The most science each task may still collect."""
        self.usable = usable
        """Seconds of each step each task can be collected in, by
        ``[step, task]``."""
        self.enter = enter
        """Whether a stay at each task may begin collecting in each step."""
        self.startable = startable
        """Whether a slew to each task may start in each step."""
        self.origin_at = origin_at
        """The origin a path that has entered no task leaves from, by step:
        the start of the horizon, or the last placed block ended."""
        self.forced = forced
        """The steps a placed block with an attitude of its own ends in:
        every path goes on from that attitude."""
        self.busy = busy
        """The steps a placed block takes: no slew starts in one or lasts
        through one."""
        self.occupancy = occupancy
        """The least seconds a stay at each task lasts, once begun."""
        self.yields = yields
        """Science collected for each second of a stay: 1, or less for a
        sequence, whose steps are not all science."""
        self.cap = cap
        """The most science one stay at each task collects."""
        self.repeats = repeats
        """Whether a new stay at a task can follow one at the same task."""
        self.cadence = cadence
        """Seconds a visit of each task waits after the one before; 0 for
        none."""
        self.pools = pools
        """Which tasks each time budget covers, by ``[budget, task]``."""
        self.pool_limits = pool_limits
        self.pool_keys = list(pool_keys)
        """The kind and name of each time budget."""
        self.shortest = shortest
        """The least science a snapshot of each task collects."""
        self.longest = longest
        """The most science a snapshot of each task collects."""
        self.start = start
        self.step = step
        self.placed = placed
        """Merit times the science seconds of the blocks on the timeline
        when the network was built."""
        self.strict = strict
        """Whether a stay's least length is rounded up to whole steps, as a
        plan needs, and not down, as the ceiling needs."""
        self.stores = list(stores)
        """The recorders whose limit the science of some task can reach."""
        self._cuts: list[tuple[int, int, int]] = []
        """The recorder limits a price has been given to: a store and the
        first and last segment of the stretch it is a limit on. They are
        found as paths break them (see :meth:`bound`)."""
        self.steps, self.count = usable.shape
        none = np.full(self.count, -1, dtype=np.int64)
        self.kin = none if kin is None else kin
        """The observation group that prefers its targets observed one
        after another that each task is in, or -1."""
        self.kin_bonus = kin_bonus
        """What a second of a task is worth more to a path that has just
        observed another target of its group."""
        self.interval = np.zeros(self.count) if interval is None else interval
        """For a task of a visit series that has not begun: the seconds
        from one visit to the next; 0 for any other task."""
        self.slack = np.zeros(self.count) if slack is None else slack
        """How long after it is due a later visit of the series may begin."""
        self._set_slews(slews)

    def _set_slews(self, slews: _Array) -> None:
        self.slews = slews
        """Seconds of the slew into each task, by ``[from, to]``: from each
        task, then from each origin."""
        step, steps, count = self.step, self.steps, self.count
        whole = np.floor(slews / step).astype(np.int64)
        self._arrive: _Ints = whole
        """Steps from a slew's start to the step it ends in."""
        self._left: _Array = step - (slews - whole * step)
        """Seconds of that step left once the slew has ended."""
        # A stay lasts the landing step and this many whole steps after it.
        blocks = self.occupancy / step
        after = np.ceil(blocks - _EPSILON) if self.strict else np.floor(blocks) - 1
        self._block: _Ints = np.clip(after, 0, None).astype(np.int64)
        self._pad = int(whole.max(initial=0)) + int(self._block.max(initial=0)) + 3
        rows = steps + self._pad
        usable = np.zeros((rows, count))
        usable[:steps] = self.usable
        self._usable = usable
        enter = np.zeros((rows, count), dtype=bool)
        enter[:steps] = self.enter
        self._enter = enter
        # Science and whole steps before each step, for the sums over a block.
        science = np.zeros((rows + 1, count))
        science[1:] = np.cumsum(usable * self.yields, axis=0)
        whole_steps = np.zeros((rows + 1, count))
        whole_steps[1:] = np.cumsum(usable >= step - _EPSILON, axis=0)
        ends = np.minimum(np.arange(rows)[:, None] + self._block[None, :], rows)
        cols = np.arange(count)[None, :]
        begins = np.arange(rows)[:, None]
        self._ends, self._begins, self._cols = ends, begins, cols
        self._block_science: _Array = science[ends, cols] - science[begins, cols]
        """Science a block beginning in each ``[step, task]`` collects."""
        self._block_fits: _Bools = (
            (whole_steps[ends, cols] - whole_steps[begins, cols]) >= self._block
        ) & (begins + self._block[None, :] <= steps)
        """Whether the task is usable for the whole of that block."""
        self._continues: _Bools = self.cap > self.occupancy * self.yields + step
        """Whether a stay goes on collecting after its least length."""
        # The first busy step at or after each step.
        following = np.where(self.busy, np.arange(steps), rows)
        self._next_busy: _Ints = np.minimum.accumulate(following[::-1])[::-1]
        self._longest_slew = int(whole.max(initial=0))
        self._landing: _Ints = whole * count + np.arange(count)[None, :]
        """Where each slew lands, as an offset into the rows from the step
        it starts in of a table by ``[step, task]`` laid out flat."""

    # ── Building ─────────────────────────────────────────────────────────

    @classmethod
    def of(
        cls,
        planner: PriorityScheduler,
        *,
        requests: Sequence[_Request] | None = None,
        remaining: Mapping[int, float] | None = None,
        blocks: Sequence[_Block] | None = None,
        planned: bool = False,
        whole_series: bool | None = None,
    ) -> TimeNetwork | None:
        """The network of ``planner``'s horizon, from its requests and the
        blocks on its timeline; None where it has nothing to plan. The
        planner must have reserved its fixed blocks and placed nothing
        else.

        A planner that has gone on to place science gives the ``requests``
        it decodes with, the exposure each has ``remaining`` and the
        ``blocks`` it keeps. ``planned`` builds the network a plan is found
        on, not a ceiling: slews take what the planner's slew model gives
        them, with the settle that follows, each stay's least length is
        rounded up to whole steps, and a visit series has the windows the
        planner gave it. ``whole_series`` says otherwise: a series that has
        not begun has every visit, the later ones wherever some first visit
        would put them, and a path fixes them as it takes the first."""
        ctx = planner.ctx
        placed_blocks = sorted(
            planner.timeline if blocks is None else blocks, key=lambda block: block.end
        )
        tasks = _tasks(
            planner,
            planner._requests() if requests is None else requests,
            remaining,
            whole_series=not planned if whole_series is None else whole_series,
        )
        start, stop, step = ctx.ustart, ctx.uend, float(ctx.step_size)
        steps = int(np.ceil((stop - start) / step))
        if not tasks or steps < 1:
            return None
        count = len(tasks)
        edges = np.minimum(start + step * np.arange(steps + 1), stop)

        blocked = np.zeros(steps)
        origins: list[_Block | None] = [planner._origin]
        origin_at = np.zeros(steps, dtype=np.int64)
        forced = np.zeros(steps, dtype=bool)
        reached: list[_Block] = []
        for block in placed_blocks:
            # A block is busy from when it needs its attitude: the slew to
            # one with an attitude of its own is from wherever the path is,
            # and one that follows holds the attitude before it. Only a
            # slew into a safe hold is the block's own.
            begin, end = float(block.ready), float(block.end)
            if block.follows:
                if (
                    block.activity is None
                    and block.slew is not None
                    and block.slew.slewtime > 0
                ):
                    begin = min(begin, float(block.slew.slewstart))
                if block.activity is not None and not planned:
                    # It may begin earlier than reserved, and the time it
                    # was reserved for is then open: the ceiling leaves it
                    # out.
                    continue
            blocked += _overlap(edges, begin, end)
            if block.follows:
                continue
            reached.append(block)
            after = int(np.floor((end - start) / step))
            if not 0 <= after < steps:
                continue
            origins.append(block)
            origin_at[after:] = len(origins) - 1
            forced[after] = True
        free = np.clip(np.diff(edges) - blocked, 0.0, None)
        # For a plan, any part of a step; for the ceiling, the whole of it.
        busy = blocked > _EPSILON if planned else free <= _EPSILON

        seen = np.zeros((steps, count))
        enter = np.zeros((steps, count), dtype=bool)
        for k, task in enumerate(tasks):
            for window_begin, window_end in task.windows:
                seen[:, k] += _overlap(edges, window_begin, window_end)
            opens = start if task.opens is None else task.opens
            closes = stop if task.closes is None else task.closes
            enter[:, k] = (edges[1:] > opens) & (edges[:-1] <= closes)
        if planned:
            seen = seen * _roll_legal(planner, tasks, seen > 0, edges)
        usable = np.minimum(seen, free[:, None])
        # A cadence target waits from its last visit before this plan.
        visited = getattr(planner, "_initial_last_visit", None)
        visited = planner._last_visit if visited is None else visited
        waits = np.zeros((steps, count), dtype=bool)
        for k, task in enumerate(tasks):
            last = visited.get(int(task.request.target.obsid))
            if task.request.cadence is not None and last is not None:
                waits[:, k] = edges[1:] <= last + task.request.cadence
        enter &= ~waits

        requests = [task.request for task in tasks]
        timings = [ctx.timing_for(int(r.target.obsid)) for r in requests]
        setup = np.array([float(t.setup_seconds) for t in timings])
        cleanup = np.array([float(t.cleanup_seconds) for t in timings])
        if planned:
            slews, reach = _planned_slews(
                planner, tasks, origins, reached, enter, edges
            )
            # A slew starts on the first step after the cleanup before it.
            tidy = np.ceil(cleanup / step) * step
            # A stay that pauses for antenna repoints lasts longer than its
            # science: the paused time is counted before the slew away.
            tidy = tidy + np.array([_paused_seconds(planner, task) for task in tasks])
            slews[:count] += tidy[:, None] + setup[None, :]
            slews[count:] += setup[None, :]
            reach += tidy[None, :]
        else:
            middle = (start + stop) / 2
            times = np.linspace(start, stop, _TRACK_SAMPLES)
            directions = np.array(
                [_unit(*task.pointing.position_at(middle)) for task in tasks]
            )
            wander = np.array([_wander(task.pointing, middle, times) for task in tasks])
            boresights = np.array([_boresight(task.pointing) for task in tasks])
            sequenced = np.array([r.target.sequence is not None for r in requests])
            between = _shortest_slews(
                planner.config,
                directions,
                boresights,
                directions,
                boresights,
                wander[:, None] + wander[None, :],
            )
            between = between + cleanup[:, None] + setup[None, :]
            between[sequenced, :] = 0.0
            between[:, sequenced] = 0.0
            body_x = np.array([1.0, 0.0, 0.0])
            from_origin = np.zeros((len(origins), count))
            for row, origin in enumerate(origins):
                if origin is None:
                    continue
                ra, dec = float(origin.attitude_out[0]), float(origin.attitude_out[1])
                from_origin[row] = (
                    _shortest_slews(
                        planner.config,
                        _unit(ra, dec)[None, :],
                        body_x[None, :],
                        directions,
                        boresights,
                        wander[None, :],
                    )[0]
                    + setup
                )
                from_origin[row, sequenced] = 0.0
            slews = np.concatenate([between, from_origin])
            # Seconds from the end of a stay at each task to a placed block's
            # attitude, by [block, task].
            reach = np.zeros((len(reached), count))
            for row, block in enumerate(reached):
                ra, dec = float(block.attitude_in[0]), float(block.attitude_in[1])
                reach[row] = (
                    _shortest_slews(
                        planner.config,
                        directions,
                        boresights,
                        _unit(ra, dec)[None, :],
                        body_x[None, :],
                        wander[:, None],
                    )[:, 0]
                    + cleanup
                )
                reach[row, sequenced] = 0.0
        # A stay ends in time for the slew to the next placed block.
        leave = np.zeros((steps, count))
        for row, block in enumerate(reached):
            ready = float(block.ready)
            for k in range(count):
                leave[:, k] += _overlap(edges, ready - reach[row, k], ready)
        usable = np.clip(usable - leave, 0.0, None)
        enter &= usable > 0

        startable = np.ones((steps, count), dtype=bool)
        if not planner.config.spacecraft_bus.attitude_control.slew_before_visible:
            # The slew starts once the cleanup before it is done: in this
            # step or one of those the longest cleanup reaches.
            span = int(np.ceil(float(cleanup.max()) / step)) + 1
            ahead = np.zeros((steps + span, count), dtype=bool)
            ahead[:steps] = seen > 0
            startable = np.zeros((steps, count), dtype=bool)
            for offset in range(span):
                startable |= ahead[offset : offset + steps]
        startable &= ~waits

        # Budgets are what was left when the exposures in ``remaining`` were:
        # before the plan the decoder builds, not after the planner's own.
        spent_by: dict[str, Mapping[str, float]] = {
            "category": planner._category_seconds,
            "group": planner._group_seconds,
        }
        if remaining is not None:
            spent_by = {
                "category": getattr(planner, "_initial_categories", {}),
                "group": getattr(planner, "_initial_groups", {}),
            }
        budgets: dict[tuple[str, str], tuple[float, list[int]]] = {}
        for k, task in enumerate(tasks):
            request = task.request
            for pool, budget in _budgets(request):
                spent = spent_by[pool[0]]
                left = max(0.0, budget - spent.get(pool[1], 0.0))
                budgets.setdefault(pool, (left, []))[1].append(k)
            if task.visit is not None:
                # The visits of one request share what it has left.
                name = ("request", str(int(request.target.obsid)))
                budgets.setdefault(name, (task.shared, []))[1].append(k)
        pools = np.zeros((len(budgets), count))
        for row, (_, members) in enumerate(budgets.values()):
            pools[row, members] = 1.0

        shortest = np.zeros(count)
        longest = np.zeros(count)
        occupancy = np.zeros(count)
        yields = np.ones(count)
        cap = np.zeros(count)
        repeats = np.zeros(count, dtype=bool)
        cadence = np.zeros(count)
        for k, task in enumerate(tasks):
            request, target = task.request, task.request.target
            sequence = target.sequence
            if sequence is not None:
                science = float(sequence.science_seconds)
                lasts = float(sum(s.duration_seconds for s in sequence.steps))
                shortest[k] = longest[k] = cap[k] = science
                occupancy[k] = lasts
                yields[k] = science / lasts if lasts > 0 else 1.0
                repeats[k] = task.limit >= 2 * science
                continue
            least = float(snapshot_min_seconds(target, step))
            shortest[k] = min(least, task.limit)
            longest[k] = float(target.ss_max)
            occupancy[k] = shortest[k]
            once = task.visit is not None or request.cadence is not None
            cap[k] = min(longest[k], task.limit) if once else task.limit
            repeats[k] = request.cadence is not None
            cadence[k] = float(request.cadence or 0.0)

        # Groups that prefer their targets observed one after another, and
        # the visit series that have not begun.
        names: dict[str, int] = {}
        kin = []
        interval = np.zeros(count)
        slack = np.zeros(count)
        for k, task in enumerate(tasks):
            group = task.request.group
            if group is not None and group.prefer_contiguous:
                kin.append(names.setdefault(group.name, len(names)))
            else:
                kin.append(-1)
            series = getattr(task.request.target, "visit_series", None)
            if (
                series is not None
                and task.visit is not None
                and task.request.target.series_anchor is None
            ):
                interval[k] = float(series.interval_seconds)
                slack[k] = float(series.slack_seconds)

        placed = sum(
            float(planner._targets_by_obsid[int(block.entry.obsid)].merit)
            * _collection_seconds(block)
            for block in placed_blocks
            if not block.is_fixed
            and int(block.entry.obsid) in planner._targets_by_obsid
        )
        shares = planner._shares
        return cls(
            obsids=[int(r.target.obsid) for r in requests],
            visits=[task.visit for task in tasks],
            merit=np.array([float(r.target.merit) for r in requests]),
            value=np.array([float(planner._value(r, shares)) for r in requests]),
            limits=np.array([task.limit for task in tasks]),
            usable=usable,
            enter=enter,
            startable=startable,
            slews=slews,
            origin_at=origin_at,
            forced=forced,
            busy=busy,
            occupancy=occupancy,
            yields=yields,
            cap=cap,
            repeats=repeats,
            cadence=cadence,
            pools=pools,
            pool_limits=np.array([left for left, _ in budgets.values()]),
            pool_keys=list(budgets),
            shortest=shortest,
            longest=longest,
            start=start,
            step=step,
            placed=float(placed),
            strict=planned,
            stores=_stores(
                planner,
                tasks,
                edges,
                planned=planned,
                initial=remaining is not None,
            ),
            kin=np.array(kin, dtype=np.int64),
            kin_bonus=float(planner._merit_model.group_contiguity_weight),
            interval=interval,
            slack=slack,
        )

    # ── The best path ────────────────────────────────────────────────────

    def _tables(
        self,
        rate: _Array,
        enter: _Bools,
        continues: _Bools,
        startable: _Bools,
        first: int,
        burden: _Array | None = None,
    ) -> _Tables:
        """The best path on from each node at step ``first`` or later, for
        ``rate`` a second of each task's science (see :class:`_Tables`).
        ``enter`` says when a stay at each task may begin, ``startable``
        when a slew to it may start, and ``continues`` which tasks go on
        collecting after a stay's least length.

        The step a slew lands in counts for what is left of it wherever the
        task can be collected in it at all, which is no less than it
        collects there.

        ``burden`` is what a second of each task's science costs in each
        step besides, by ``[step, task]``: the prices of the recorder limits
        the step counts against. A stay's least length pays it in full; the
        seconds after, and the landing step, are collected only where they
        are worth more than it."""
        steps, count = self.steps, self.count
        rows = steps + self._pad
        after = np.zeros((rows + 1, count))
        tail = np.full((rows + 1, count), _NEVER)
        # The value of a stay whose collection begins in [step, task], apart
        # from that step's.
        entry = np.full((rows + 1, count), _NEVER)
        flat = entry.reshape(-1)
        origin = np.zeros(rows + 1)
        move = np.full((steps, count), _STAY, dtype=np.int64)
        origin_move = np.full(steps, _STAY, dtype=np.int64)
        usable, block = self._usable, self._block
        fits, science = self._block_fits, self._block_science
        per_second = rate * self.yields
        staying = np.where(continues, per_second, 0.0)
        everywhere = np.arange(count)
        # What the landing step is worth, by [from, to]; never for a task
        # worth nothing, or a new stay at a task that has no second visit.
        landing = per_second[None, :] * self._left
        landing[:, rate <= 0] = _NEVER
        own = np.flatnonzero(~self.repeats)
        landing[own, own] = _NEVER
        barred = np.zeros((count, count), dtype=bool)
        barred[:, rate <= 0] = True
        barred[own, own] = True
        closed = np.where(startable, 0.0, _NEVER)
        between, from_origin = self._landing[:count], self._landing[count:]
        gain = np.empty((count, count))
        block_burden = stay_value = costs = None
        if burden is not None:
            weighted = burden[:rows] * usable * self.yields
            summed = np.zeros((rows + 1, count))
            summed[1:] = np.cumsum(weighted, axis=0)
            block_burden = (
                summed[self._ends, self._cols] - summed[self._begins, self._cols]
            )
            stay_value = (
                np.clip(staying[None, :] - burden[:rows] * self.yields, 0.0, None)
                * continues[None, :]
                * usable
            )
            costs = (burden * self.yields).reshape(-1)
            left = self._left
        for t in range(steps - 1, first - 1, -1):
            # A stay whose landing step is t: its block begins in t + 1.
            ends = np.minimum(t + 1 + block, rows)
            worth = rate * science[t + 1]
            if block_burden is not None:
                worth = worth - block_burden[t + 1]
            tail[t + 1] = np.where(fits[t + 1], worth + after[ends, everywhere], _NEVER)
            entry[t] = np.where(enter[t], tail[t + 1], _NEVER)
            if stay_value is None:
                best = staying * usable[t] + after[t + 1]
            else:
                best = stay_value[t] + after[t + 1]
            ahead = flat[t * count :]
            np.take(ahead, between, out=gain, mode="clip")
            if costs is None:
                gain += landing[:count]
            else:
                paid = np.take(costs[t * count :], between, mode="clip")
                landed = np.clip(per_second[None, :] - paid, 0.0, None) * left[:count]
                landed[barred] = _NEVER
                gain += landed
            gain += closed[t]
            clear = int(self._next_busy[t]) - t
            if clear <= self._longest_slew:
                # A placed block begins before the longest slew would end.
                gain[self._arrive[:count] >= clear] = _NEVER
            chosen = gain.argmax(axis=1)
            slewed = gain[everywhere, chosen]
            better = slewed > best
            move[t] = np.where(better, chosen, _STAY)
            best = np.where(better, slewed, best)
            source = self.origin_at[t]
            landed_from = landing[count + source]
            if costs is not None:
                paid = np.take(costs[t * count :], from_origin[source], mode="clip")
                landed_from = np.where(
                    landed_from <= _NEVER,
                    _NEVER,
                    np.clip(per_second - paid, 0.0, None) * left[count + source],
                )
            leaving = (
                np.take(ahead, from_origin[source], mode="clip")
                + landed_from
                + closed[t]
            )
            if clear <= self._longest_slew:
                leaving[self._arrive[count + source] >= clear] = _NEVER
            choice = int(leaving.argmax())
            origin[t] = origin[t + 1]
            if leaving[choice] > origin[t]:
                origin[t] = leaving[choice]
                origin_move[t] = choice
            if self.forced[t]:
                best = np.full(count, origin[t])
                move[t] = _TO_ORIGIN
            after[t] = best
        return _Tables(after, origin, move, origin_move)

    def _walk(
        self,
        rate: _Array,
        continues: _Bools,
        tables: _Tables,
        first: int,
        at: int | None,
        *,
        stays: int | None = None,
        burden: _Array | None = None,
    ) -> _Path:
        """Follow the best path from step ``first``, at task ``at`` or, for
        None, at the origin; for ``stays`` stays at most."""
        steps, count = self.steps, self.count
        collected = np.zeros(count)
        seconds_in = np.zeros(steps)
        task_in = np.full(steps, -1, dtype=np.int64)
        found: list[_Stay] = []
        current = at
        stay = None if at is None else _Stay(at, first, first, 0.0, first, False)
        t = first

        def burden_at(step: int, task: int) -> float:
            return 0.0 if burden is None else float(burden[step, task])

        def close() -> bool:
            nonlocal stay
            if stay is not None and (stay.entered or stay.seconds > 0):
                found.append(stay._replace(leaves=t))
            stay = None
            return stays is not None and len(found) >= stays

        while t < steps:
            if current is None:
                target = int(tables.origin_move[t])
                source = count + int(self.origin_at[t])
            else:
                target = int(tables.move[t, current])
                source = current
                if target == _TO_ORIGIN:
                    if close():
                        break
                    current = None
                    continue
            if target == _STAY:
                if (
                    current is not None
                    and continues[current]
                    and rate[current] > burden_at(t, current)
                ):
                    seconds = self.yields[current] * self._usable[t, current]
                    collected[current] += seconds
                    seconds_in[t], task_in[t] = seconds, current
                    assert stay is not None
                    stay = stay._replace(seconds=stay.seconds + seconds)
                t += 1
                continue
            if close():
                break
            landing = t + int(self._arrive[source, target])
            landed = float(
                self.yields[target]
                * min(self._usable[landing, target], self._left[source, target])
            )
            seconds = landed + float(self._block_science[landing + 1, target])
            collected[target] += seconds
            if landing < steps:
                seconds_in[landing], task_in[landing] = landed, target
            last = min(landing + 1 + int(self._block[target]), steps)
            seconds_in[landing + 1 : last] = (
                self.yields[target] * self._usable[landing + 1 : last, target]
            )
            task_in[landing + 1 : last] = target
            stay = _Stay(target, t, landing, seconds, landing + 1, True)
            current = target
            t = landing + 1 + int(self._block[target])
        else:
            close()
        data = []
        taken = task_in >= 0
        for store in self.stores:
            data.append(
                np.bincount(
                    store.segment[taken],
                    weights=store.rate[store.segment[taken], task_in[taken]]
                    * seconds_in[taken],
                    minlength=store.room.shape[0],
                )
            )
        return _Path(0.0, collected, found, data)

    def best_path(self, rate: _Array, burden: _Array | None = None) -> _Path:
        """The path worth most at ``rate`` a second of each task, less
        ``burden`` (see :meth:`_tables`), without the tasks' limits."""
        tables = self._tables(
            rate, self._enter, self._continues, self.startable, 0, burden
        )
        path = self._walk(rate, self._continues, tables, 0, None, burden=burden)
        return path._replace(value=float(tables.origin[0]))

    def _rate(
        self, prices: _Array, share: float = 1.0, *, valued: bool = False
    ) -> _Array:
        """What a second of each task is worth: its merit, or for ``valued``
        its value in the planner's objective, less ``share`` of the prices
        of its exposure and its budgets."""
        priced = self.count + len(self.pool_limits)
        own, pooled = prices[: self.count], prices[self.count : priced]
        worth = self.value if valued else self.merit
        net = worth - share * (own + pooled @ self.pools)
        return np.asarray(np.clip(net, 0.0, None), dtype=np.float64)

    def _burden(self, prices: _Array, share: float = 1.0) -> _Array | None:
        """What a second of each task's science costs in each step at the
        prices of the recorder limits, by ``[step, task]``; None where no
        such limit has a price."""
        extra = prices[self.count + len(self.pool_limits) :]
        if share <= 0 or not extra.any():
            return None
        rows = self.steps + self._pad
        burden = np.zeros((rows + 1, self.count))
        for m, store in enumerate(self.stores):
            segments = store.room.shape[0]
            change = np.zeros(segments + 1)
            for (owner, i, j), price in zip(self._cuts, extra):
                if owner == m:
                    change[i] += price
                    change[j + 1] -= price
            by_segment = np.cumsum(change)[:segments]
            burden[: self.steps] += (
                share * by_segment[store.segment][:, None] * store.rate[store.segment]
            )
        return burden

    def _over(self, data: Sequence[_Array]) -> list[tuple[int, int, int]]:
        """The recorder limits ``data`` breaks: for each segment a store
        ends above its limit in, the stretch that ends there and is furthest
        over."""
        found = []
        for m, (store, put) in enumerate(zip(self.stores, data)):
            total = np.concatenate([[0.0], np.cumsum(put)])
            excess = total[None, 1:] - total[:-1, None] - store.room
            first = excess.argmax(axis=0)
            for j in np.flatnonzero(excess.max(axis=0) > _EPSILON):
                found.append((m, int(first[j]), int(j)))
        return found

    def _data_share(self, data: Sequence[_Array]) -> float:
        """The share of ``data`` every recorder limit lets through."""
        share = 1.0
        for store, put in zip(self.stores, data):
            total = np.concatenate([[0.0], np.cumsum(put)])
            asked = total[None, 1:] - total[:-1, None]
            held = asked > store.room
            if held.any():
                share = min(share, float((store.room[held] / asked[held]).min()))
        return max(share, 0.0)

    def _free(self, data: Sequence[_Array]) -> list[_Array]:
        """What each segment of each recorder can still take with ``data``
        on it: the least room of the stretches the segment is in."""
        free = []
        for store, put in zip(self.stores, data):
            total = np.concatenate([[0.0], np.cumsum(put)])
            slack = store.room - (total[None, 1:] - total[:-1, None])
            segments = len(put)
            free.append(np.array([slack[: s + 1, s:].min() for s in range(segments)]))
        return free

    def bound(
        self,
        *,
        iterations: int = PRICE_ITERATIONS,
        lower: float = 0.0,
        prices: _Array | None = None,
    ) -> UpperBound:
        """The ceiling on merit-weighted science seconds (see the module's
        description). ``lower`` is what a known plan collects, which the
        search aims its steps by; any value keeps the ceiling valid. The
        search starts from ``prices``, or from none."""
        limits = np.concatenate([self.limits, self.pool_limits])
        prices = np.zeros(len(limits)) if prices is None else prices.copy()
        best, best_prices = np.inf, prices.copy()
        scale, stalled, made = _FIRST_STEP, 0, 0
        aim = lower - self.placed
        while made < max(1, iterations):
            made += 1
            # A recorder limit is given a price once a path breaks it.
            cuts = len(limits) + len(self._cuts)
            prices = np.concatenate([prices, np.zeros(cuts - len(prices))])
            room = np.array([self.stores[m].room[i, j] for m, i, j in self._cuts])
            path = self.best_path(self._rate(prices), self._burden(prices))
            every = np.concatenate([limits, room])
            ceiling = path.value + float(prices @ every)
            if not np.isfinite(best) or ceiling < best * (1.0 - 1e-9):
                best, best_prices, stalled = ceiling, prices.copy(), 0
            else:
                stalled += 1
            broken = [cut for cut in self._over(path.data) if cut not in self._cuts]
            self._cuts.extend(broken)
            if stalled >= _STALLED and not broken:
                scale, stalled = scale / 2, 0
                if scale < _CONVERGED * _FIRST_STEP:
                    break
                prices = best_prices.copy()
                continue
            put = np.array(
                [float(path.data[m][i : j + 1].sum()) for m, i, j in self._cuts]
            )
            every = np.concatenate(
                [limits, room, [self.stores[m].room[i, j] for m, i, j in broken]]
            )
            prices = np.concatenate([prices, np.zeros(len(broken))])
            used = np.concatenate([path.collected, self.pools @ path.collected, put])
            over = every - used
            norm = float(over @ over)
            if norm <= 0:
                break
            # The path cut to every limit collects no more than the best
            # plan of the network, which is below the ceiling's least value:
            # the value to aim the step at.
            aim = max(
                aim,
                self._within_limits(path.collected) * self._data_share(path.data),
            )
            if ceiling - aim <= _CONVERGED * ceiling and not broken:
                break
            prices = np.clip(prices - scale * (ceiling - aim) / norm * over, 0.0, None)
        cuts = len(limits) + len(self._cuts)
        best_prices = np.concatenate([best_prices, np.zeros(cuts - len(best_prices))])
        return UpperBound(float(best) + self.placed, best_prices, made)

    def _within_limits(self, collected: _Array) -> float:
        """The merit-weighted science of ``collected`` cut to each task's
        exposure and then, in turn, to each time budget."""
        kept = np.minimum(collected, self.limits)
        for members, limit in zip(self.pools, self.pool_limits):
            used = float(members @ kept)
            if used > limit:
                # The least valuable seconds of the budget's tasks go first.
                excess = used - limit
                for k in np.argsort(self.merit):
                    if members[k] > 0 and excess > 0:
                        cut = min(excess, float(kept[k]))
                        kept[k] -= cut
                        excess -= cut
        return float(self.merit @ kept)

    def _keys(self) -> list[tuple[object, ...]]:
        keys: list[tuple[object, ...]] = [
            ("task", obsid, visit) for obsid, visit in zip(self.obsids, self.visits)
        ]
        keys += [("budget", *key) for key in self.pool_keys]
        keys += [("data", self.stores[m].name, i, j) for m, i, j in self._cuts]
        return keys

    def priced(self, prices: _Array) -> dict[tuple[object, ...], float]:
        """``prices`` by what each is the price of: a task's exposure, by
        its obsid and visit; a time budget, by its kind and name; or a
        recorder limit, by its store and the segments it is over."""
        return dict(zip(self._keys(), (float(p) for p in prices)))

    def prices_of(self, priced: dict[tuple[object, ...], float]) -> _Array:
        """The prices of this network's limits from those found on another
        network of the same requests; 0 for a limit that one did not have."""
        names = {store.name: m for m, store in enumerate(self.stores)}
        for key in priced:
            if key[0] != "data" or key[1] not in names:
                continue
            m, i, j = names[str(key[1])], int(str(key[2])), int(str(key[3]))
            segments = self.stores[m].room.shape[0]
            if i <= j < segments and (m, i, j) not in self._cuts:
                self._cuts.append((m, i, j))
        return np.array([priced.get(key, 0.0) for key in self._keys()])

    # ── A plan ───────────────────────────────────────────────────────────

    def rollout(self, prices: _Array, *, price_share: float = 1.0) -> list[Visit]:
        """Follow the best path from the start, holding each task to its
        limits, and return the stays that collect science (see the module's
        description). A task is worth its value less ``price_share`` of its
        prices."""
        worth = self._rate(prices, price_share, valued=True)
        burden = self._burden(prices, price_share)
        put = [np.zeros(store.room.shape[0]) for store in self.stores]
        left = self.limits.copy()
        pool_left = self.pool_limits.copy()
        enter = self._enter.copy()
        startable = self.startable.copy()
        continues = self._continues.copy()
        once = self.cap < self.limits - _EPSILON
        visits: list[Visit] = []
        t = 0
        current: int | None = None
        free = self._free(put)
        full = True
        following = -1
        # The later visits of a series that has not begun wait for its
        # first, which says when they are due.
        firsts = {
            self.obsids[k]
            for k in range(self.count)
            if self.visits[k] == 0 and self.interval[k] > 0
        }
        waiting = {
            k: enter[:, k].copy()
            for k in range(self.count)
            if self.visits[k] and self.interval[k] > 0 and self.obsids[k] in firsts
        }
        for k in waiting:
            enter[:, k] = False
        while t < self.steps:
            if full:
                # A stay is not begun where a recorder has no room for its
                # least length.
                for store, space in zip(self.stores, free):
                    if not store.hard:
                        continue
                    need = store.rate * self.shortest[None, :] + store.each[None, :]
                    fits = space[:, None] >= need - _EPSILON
                    enter[: self.steps] &= fits[store.segment]
                full = False
            room = left.copy()
            for members, budget in zip(self.pools, pool_left):
                room = np.where(members > 0, np.minimum(room, budget), room)
            rate = np.where(room >= self.shortest - _EPSILON, worth, 0.0)
            if not rate.any():
                break
            if following >= 0 and current is not None:
                # The other targets of the group just observed go next
                # where they can.
                others = (self.kin == following) & (rate > 0)
                others &= np.array(self.obsids) != self.obsids[current]
                rate = rate + self.kin_bonus * others
            tables = self._tables(rate, enter, continues, startable, t, burden)
            ahead = self._walk(
                rate, continues, tables, t, current, stays=1, burden=burden
            ).stays
            if not ahead:
                break
            stay = ahead[0]
            k = stay.target
            reached = stay.seconds
            if stay.entered and reached >= self.shortest[k] - self.step:
                # The landing step is counted for what the slew leaves of
                # it; the stay is one of the least length all the same.
                reached = max(reached, float(self.shortest[k]))
            wanted = min(float(room[k]), float(self.cap[k]), reached)
            last = max(stay.arrived, min(stay.leaves, self.steps) - 1)
            for store, space in zip(self.stores, free):
                if not store.hard:
                    continue
                span = store.segment[stay.arrived : last + 1]
                most = float(store.rate[span.min() : span.max() + 1, k].max())
                if most > 0:
                    # No more than the store has room for while it lasts.
                    spare = float(space[span.min() : span.max() + 1].min())
                    wanted = min(wanted, max(0.0, spare - store.each[k]) / most)
            if wanted < self.shortest[k] - _EPSILON:
                # Too little to observe there: not that stay.
                if stay.entered:
                    enter[stay.arrived, k] = False
                else:
                    continues[k] = False
                continue
            visits.append(
                Visit(
                    self.obsids[k],
                    wanted,
                    self.start + stay.began * self.step,
                    self.visits[k],
                )
            )
            left[k] -= wanted
            pool_left -= self.pools[:, k] * wanted
            done = self._collected_by(stay, wanted)
            if self.stores:
                during = np.arange(stay.arrived, max(done, stay.arrived + 1))
                during = during[during < self.steps]
                share = self._usable[during, k]
                if share.sum() <= 0:
                    share = np.ones(len(during))
                asked = Visit(self.obsids[k], wanted, 0.0, self.visits[k])
                pieces = len(self.snapshots(asked))
                for store, on in zip(self.stores, put):
                    if not store.hard:
                        continue
                    np.add.at(
                        on,
                        store.segment[during],
                        store.rate[store.segment[during], k]
                        * wanted
                        * share
                        / share.sum(),
                    )
                    on[store.segment[stay.arrived]] += store.each[k] * pieces
                    full = True
                if full:
                    free = self._free(put)
            t = max(done, t + 1)
            current = k
            following = int(self.kin[k]) if self.kin_bonus > 0 else -1
            if self.visits[k] == 0 and self.interval[k] > 0:
                # The first visit of a series: each later visit is due its
                # interval after, and may begin for the slack after that.
                for other, could in waiting.items():
                    if self.obsids[other] != self.obsids[k]:
                        continue
                    visit = self.visits[other] or 0
                    due = stay.arrived * self.step + visit * self.interval[k]
                    opens = int(np.ceil(due / self.step))
                    closes = int(np.floor((due + self.slack[k]) / self.step))
                    enter[opens : closes + 1, other] = could[opens : closes + 1]
            if once[k] or self.repeats[k]:
                # One stay is one visit: the next is entered anew.
                continues[k] = False
            if self.cadence[k] > 0:
                due = t + int(np.floor(self.cadence[k] / self.step))
                enter[:due, k] = False
                startable[:due, k] = False
            if self.visits[k] is not None:
                # No visit is taken after a later one.
                for other in range(self.count):
                    earlier = self.visits[other]
                    if (
                        self.obsids[other] == self.obsids[k]
                        and earlier is not None
                        and earlier < (self.visits[k] or 0)
                    ):
                        left[other] = 0.0
        return visits

    def _collected_by(self, stay: _Stay, wanted: float) -> int:
        """The step a stay has collected ``wanted`` by: the step the path
        leaves in, or sooner where the stay is cut short of what the path
        collects, though not before its least length."""
        if wanted >= stay.seconds - _EPSILON:
            return stay.leaves
        k = stay.target
        least = stay.arrived + (1 + int(self._block[k]) if stay.entered else 0)
        done, got = stay.arrived, 0.0
        while done < stay.leaves:
            got += self.yields[k] * self._usable[done, k]
            done += 1
            if got >= wanted - _EPSILON and done >= least:
                break
        return done

    def snapshots(self, visit: Visit) -> list[float]:
        """The lengths of the snapshots a stay's science is collected in:
        as few as its target's longest snapshot allows, of equal length."""
        k = next(
            n
            for n, obsid in enumerate(self.obsids)
            if obsid == visit.obsid and self.visits[n] == visit.visit
        )
        pieces = max(1, int(np.ceil(visit.seconds / self.longest[k] - _EPSILON)))
        while pieces > 1 and visit.seconds / pieces < self.shortest[k]:
            pieces -= 1
        return [min(visit.seconds / pieces, float(self.longest[k]))] * pieces


def merit_upper_bound(
    config: MissionConfig,
    targets: Sequence[Pointing],
    begin: datetime,
    end: datetime,
    *,
    step_size: int | None = None,
    include_passes: bool = True,
    locked: Sequence[PlanEntry] = (),
    iterations: int = PRICE_ITERATIONS,
    lower: float = 0.0,
) -> UpperBound:
    """Return a ceiling on the merit-weighted science any plan of ``targets``
    over ``[begin, end)`` can collect (see the module's description).

    ``step_size``, ``include_passes`` and ``locked`` are as for the
    schedulers, and must match the plan the ceiling is compared with.
    ``lower`` is what a known plan collects, in merit times seconds; given
    one, the search settles in fewer price updates.
    """
    planner = PriorityScheduler(
        config,
        targets,
        begin,
        end,
        step_size=step_size,
        include_passes=include_passes,
        locked=locked,
    )
    planner._reserve_fixed()
    network = TimeNetwork.of(planner)
    if network is None:
        return UpperBound(_placed_science(planner), np.zeros(0), 0)
    return network.bound(iterations=iterations, lower=lower)


def _placed_science(planner: PriorityScheduler) -> float:
    """Merit times the science seconds of the blocks on the timeline."""
    return float(
        sum(
            float(planner._targets_by_obsid[int(block.entry.obsid)].merit)
            * _collection_seconds(block)
            for block in planner.timeline
            if not block.is_fixed
            and int(block.entry.obsid) in planner._targets_by_obsid
        )
    )


def _groups_past_start(
    planner: PriorityScheduler, requests: Sequence[_Request]
) -> set[str]:
    """Names of the groups no plan can observe: each has a
    ``start_deadline``, has not begun (its first member has no snapshot
    placed and no science collected or scheduled before the plan), and its
    first member is not visible between its earliest start and the
    deadline. The planner places no member of such a group, so none of them
    is a task."""
    closed: set[str] = set()
    for request in requests:
        target, group = request.target, request.group
        obsid = int(target.obsid)
        if (
            group is None
            or group.start_deadline is None
            or obsid != group.members[0]
            or request.placed_before
            or target.collected_seconds > 0.0
            or planner.reserved_seconds.get(obsid, 0.0) > 0.0
        ):
            continue
        opens = max(planner.ctx.ustart, request.earliest_start or planner.ctx.ustart)
        windows = request.windows or planner.ctx.visibility_windows(target)
        if not group.can_begin(opens, windows):
            closed.add(group.name)
    return closed


def _tasks(
    planner: PriorityScheduler,
    requests: Sequence[_Request],
    remaining: Mapping[int, float] | None,
    *,
    whole_series: bool,
) -> list[_Task]:
    """What the planner has to place, as the network's tasks: each request
    with exposure left and a time it is visible, and for a request whose
    visits have windows, each visit still to come.

    A visit series that has not begun has only its first window. With
    ``whole_series`` its later visits are tasks too, each open for as long
    as some first visit would open it: any plan's visits are within those."""
    ctx = planner.ctx
    tasks: list[_Task] = []
    closed = _groups_past_start(planner, requests)
    for request in requests:
        target, group = request.target, request.group
        if group is not None and group.name in closed:
            continue
        left = (
            float(request.remaining)
            if remaining is None
            else float(remaining.get(int(target.obsid), 0.0))
        )
        if remaining is None and request.budget_left is not None:
            left = min(left, float(request.budget_left))
        if left <= 0:
            continue
        group_opens = group.window_start if group is not None else None
        group_closes = group.window_deadline if group is not None else None
        if not request.timed:
            if request.windows:
                tasks.append(
                    _Task(
                        request,
                        None,
                        target,
                        request.windows,
                        _latest(target.earliest_start, group_opens),
                        _earliest(target.deadline, group_closes),
                        left,
                        left,
                    )
                )
            continue
        each = float(target.per_visit_seconds)
        spans = [
            (
                visit,
                target.visit_windows[visit].start,
                target.visit_windows[visit].deadline,
            )
            for visit in request.visit_candidates
        ]
        series = getattr(target, "visit_series", None)
        if (
            whole_series
            and series is not None
            and target.series_anchor is None
            and 0 in request.visit_candidates
        ):
            # The window of the first visit as it was before any plan gave
            # the later visits theirs from where it placed the first.
            first = getattr(target, "_window_before_plan", None)
            if first is None:
                first = target.visit_windows[0]
            spans = [(0, first.start, first.deadline)]
            for visit in range(1, series.count):
                opens = first.start + visit * series.interval_seconds
                closes = first.deadline + visit * series.interval_seconds
                if opens < ctx.uend:
                    spans.append((visit, opens, closes + series.slack_seconds))
            left = each * len(spans)
        for visit, opens, closes in spans:
            known = visit < len(target.visit_windows)
            pointing = target.visit_pointing(visit) if known else target
            windows = ctx.visibility_windows(pointing)
            if not windows:
                continue
            tasks.append(
                _Task(
                    request,
                    visit,
                    pointing,
                    windows,
                    _latest(opens, group_opens),
                    _earliest(closes, group_closes),
                    min(left, each),
                    left,
                )
            )
    return tasks


def _paused_seconds(planner: PriorityScheduler, task: _Task) -> float:
    """Seconds of antenna-repoint pauses in a stay at ``task`` that begins
    collecting at the task's opening and collects all the task may: zero
    for a task with no opening, whose stay can begin anywhere, and for a
    sequence, whose steps keep their length through a pause. The decoder
    places the pauses a stay has where it is put."""
    if task.opens is None or task.request.target.sequence is not None:
        return 0.0
    seconds = min(float(task.limit), float(task.request.target.ss_max))
    span = planner.ctx.paused_span(
        int(task.request.target.obsid), float(task.opens), seconds, float("inf")
    )
    return span - seconds


def _planned_slews(
    planner: PriorityScheduler,
    tasks: Sequence[_Task],
    origins: Sequence[_Block | None],
    reached: Sequence[_Block],
    enter: _Bools,
    edges: _Array,
) -> tuple[_Array, _Array]:
    """Seconds of the slew into each task as the planner's slew model times
    it, with the settle that follows, by ``[from, to]``: from each task,
    then from each origin; and of the slew from each task to each placed
    block in ``reached``, by ``[block, task]``. Each task is at the attitude
    it would be observed at in the middle of the time a stay at it may
    begin."""
    ctx = planner.ctx
    arrive: list[tuple[float, float, float]] = []
    depart: list[tuple[float, float, float]] = []
    times: list[float] = []
    for k, task in enumerate(tasks):
        open_in = np.flatnonzero(enter[:, k])
        middle = int(open_in[len(open_in) // 2]) if open_in.size else len(edges) // 2
        utime = float(edges[min(middle, len(edges) - 2)])
        times.append(utime)
        target = task.request.target
        steps = len(target.sequence.steps) if target.sequence is not None else 0
        ends = (
            [planner._sequence_pointing(task.pointing, n) for n in (0, steps - 1)]
            if steps
            else [task.pointing, task.pointing]
        )
        for pointing, attitudes in zip(ends, (arrive, depart)):
            roll, _ = ctx.select_instrument_roll(pointing, utime)
            attitudes.append(pointing.target_body_attitude(roll, at=utime))
    # A plan with no start state begins at the attitude a fresh run idles at.
    opening = planner._start_attitude(None, ctx.ustart)
    starts = [*depart, *(opening if o is None else o.attitude_out for o in origins)]
    destinations = [
        (arrive[k], times[k], int(task.request.target.obsid))
        for k, task in enumerate(tasks)
    ]
    slews = ctx.slew_seconds_matrix(starts, destinations, skip_diagonal=True)
    reached_destinations = [
        (block.attitude_in, float(block.ready), int(block.entry.obsid))
        for block in reached
    ]
    reach = ctx.slew_seconds_matrix(depart, reached_destinations).T.copy()
    return slews, reach


def _latest(one: float | None, two: float | None) -> float | None:
    if one is None or two is None:
        return one if two is None else two
    return max(one, two)


def _earliest(one: float | None, two: float | None) -> float | None:
    if one is None or two is None:
        return one if two is None else two
    return min(one, two)


def _roll_legal(
    planner: PriorityScheduler,
    tasks: Sequence[_Task],
    visible: _Bools,
    edges: _Array,
) -> _Bools:
    """Whether each task can be observed in each step at the roll the
    planner would observe it at then, by ``[step, task]``: the roll it asks
    for is within the limit from the power-optimal roll, and the attitude
    at that roll breaks no science constraint.

    Asked only where the task is ``visible``, every
    :data:`_ROLL_SAMPLE` seconds, and at every step between two samples
    that differ."""
    ctx = planner.ctx
    steps, count = visible.shape
    step = float(edges[1] - edges[0]) if steps else 1.0
    stride = max(1, int(round(_ROLL_SAMPLE / step)))
    legal = np.ones((steps, count), dtype=bool)

    def allowed(pointing: Pointing, t: int) -> bool:
        utime = float(edges[t])
        roll, within = ctx.select_instrument_roll(pointing, utime)
        if not within:
            return False
        attitude = pointing.target_body_attitude(roll, at=utime)
        return ctx.science_violation(pointing, attitude, utime) is None

    for k, task in enumerate(tasks):
        pointing = task.pointing
        asked: dict[int, bool] = {}
        sampled = [t for t in range(0, steps, stride) if visible[t, k]]
        constraint = observing_constraint_of(pointing, planner.config.constraint)
        with constraint.held_over([float(edges[t]) for t in sampled]):
            for t in sampled:
                asked[t] = allowed(pointing, t)
        for t in sampled:
            after = t + stride
            last = min(after, steps)
            if asked.get(after, asked[t]) == asked[t]:
                legal[t:last, k] = asked[t]
                continue
            for between in range(t, last):
                legal[between, k] = not visible[between, k] or allowed(
                    pointing, between
                )
    return legal


def _stores(
    planner: PriorityScheduler,
    tasks: Sequence[_Task],
    edges: _Array,
    *,
    planned: bool,
    initial: bool,
) -> list[_Store]:
    """The planner's recorders as the network holds them: those with a limit
    that some task's science adds to.

    ``initial`` takes what is on each recorder before the plan the decoder
    builds, and not what the planner's own plan has put there. For a plan
    the level is checked at the end of each segment, before the contact that
    ends it has taken anything off, as the ledger's segments have it. Where
    contacts downlink while science is collected, that is more than the
    level reaches, so the ceiling counts the contact that ends the stretch
    as well: no plan is over that."""
    ledgers = planner._ledger
    volumes = planner._volumes
    if initial:
        volumes = getattr(planner, "_initial_volumes", None) or volumes
    stores = []
    for name, ledger, offset in ledgers.members:
        if ledger.limit is None:
            continue
        rate = np.array(
            [
                ledger.science_volume(task.pointing, 1.0)
                - ledger.science_volume(task.pointing, 0.0)
                for task in tasks
            ]
        )
        each = np.array([ledger.science_volume(task.pointing, 0.0) for task in tasks])
        if not (rate > 0).any():
            continue
        segments = ledger.segments
        fixed = np.array(
            [
                amount_total(volumes[offset + k]) + ledger.accrual[k]
                for k in range(segments)
            ]
        )
        # What the contact that begins each segment takes off, less what
        # accrues during it.
        credit = np.array(ledger.removal) - np.array(ledger.removal_accrual)
        generous = not planned and ledger._timed_science
        room = np.full((segments, segments), np.inf)
        for i in range(segments):
            total = float(ledger.limit) - (ledger.start if i == 0 else 0.0)
            for j in range(i, segments):
                if j > i:
                    total += credit[j]
                total -= fixed[j]
                after = credit[j + 1] if generous and j + 1 < segments else 0.0
                room[i, j] = max(0.0, total + after)
        segment = np.array(
            [ledger.segment(float(edge)) for edge in edges[:-1]], dtype=np.int64
        )
        # In seconds of the science that fills the recorder fastest, so a
        # price on its limits is on the scale of the prices of exposure.
        unit = float(rate.max())
        if not planned:
            each = np.zeros(len(tasks))
        by_segment = np.tile(rate / unit, (segments, 1))
        stores.append(_Store(name, segment, by_segment, each / unit, room / unit))
    battery = _battery_store(planner, tasks, edges, planned=planned)
    if battery is not None:
        stores.append(battery)
    return stores


def _battery_store(
    planner: PriorityScheduler,
    tasks: Sequence[_Task],
    edges: _Array,
    *,
    planned: bool,
) -> _Store | None:
    """The battery's deficit as the network holds it, or None where no
    choice of science could take it to its limit.

    Time not spent observing is counted at the best the spacecraft can do
    in it: charging where a sunlit run has a charging attitude, and idle
    otherwise. Observing a task then adds what its instruments draw and what
    its attitude generates less than that, by the task's attitude in the
    middle of each segment. The segments are the sunlit and eclipsed runs,
    cut every :data:`_ENERGY_SEGMENT` seconds. A deficit is never below
    zero, so every run of segments is a limit; for a plan it is counted from
    the level the planner lets a charge reach."""
    ledger = planner._battery
    if ledger.limit is None or not len(ledger.grid) or not tasks:
        return None
    starts = edges[:-1]
    steps = len(starts)
    step = float(edges[1] - edges[0])
    at = np.array([ledger.index(float(t)) for t in starts])
    eclipse = np.asarray(ledger.eclipse, dtype=bool)[at]
    charge = np.zeros(len(ledger.grid))
    for stretch in ledger.stretches:
        if stretch.attitude is None:
            continue
        first = ledger.index(stretch.begin)
        charge[first : first + len(stretch.charge)] = stretch.charge
    idle = np.minimum(ledger.idle_rate, ledger.slew_rate)[at]
    free = np.where(charge[at] > 0, -charge[at], idle)
    # A new segment where the eclipse begins or ends, and every so often.
    every = max(1, int(round(_ENERGY_SEGMENT / step)))
    cut = np.zeros(steps, dtype=bool)
    cut[1:] = eclipse[1:] != eclipse[:-1]
    cut[::every] = True
    cut[0] = False
    segment = np.cumsum(cut).astype(np.int64)
    segments = int(segment[-1]) + 1
    rate = np.zeros((segments, len(tasks)))
    fixed = np.zeros(segments)
    ctx = planner.ctx
    for k in range(segments):
        inside = np.flatnonzero(segment == k)
        middle = float(starts[inside[len(inside) // 2]])
        dark = bool(eclipse[inside[0]])
        otherwise = float(free[inside].mean())
        fixed[k] = float(free[inside].sum()) * step / _HOUR
        for n, task in enumerate(tasks):
            pointing = task.pointing
            draws = ledger._watts(ACSMode.SCIENCE, dark, instrument_modes_of(pointing))
            makes = 0.0
            if not dark:
                roll = ctx.instrument_roll(pointing, middle)
                makes = ledger.generation_watts(
                    (float(pointing.ra), float(pointing.dec), float(roll)), middle
                )
            rate[k, n] = (draws - makes - otherwise) / _HOUR
    floor = min(ledger.start, ledger.recharge_floor) if planned else 0.0
    room = np.full((segments, segments), np.inf)
    worst = np.clip(rate, 0.0, None).max(axis=1) * np.bincount(segment) * step
    binds = False
    for i in range(segments):
        total = float(ledger.limit) - (ledger.start if i == 0 else floor)
        asked = 0.0
        for j in range(i, segments):
            total -= fixed[j]
            asked += worst[j]
            room[i, j] = max(0.0, total)
            binds = binds or asked > room[i, j]
    unit = float(np.abs(rate).max())
    if not binds or unit <= 0:
        return None
    none = np.zeros(len(tasks))
    return _Store("battery", segment, rate / unit, none, room / unit, hard=False)


def _budgets(request: _Request) -> list[tuple[tuple[str, str], float]]:
    """The time budgets the request's science counts against, by
    ``(kind, name)``: its category's and its group's."""
    budgets: list[tuple[tuple[str, str], float]] = []
    category, group = request.category, request.group
    if category.time_budget_seconds is not None:
        budgets.append((("category", category.name), category.time_budget_seconds))
    if group is not None and group.time_budget_seconds is not None:
        budgets.append((("group", group.name), group.time_budget_seconds))
    return budgets


def _overlap(edges: _Array, begin: float, end: float) -> _Array:
    """Seconds of each step inside ``[begin, end)``."""
    inside = np.minimum(edges[1:], end) - np.maximum(edges[:-1], begin)
    return np.asarray(np.clip(inside, 0.0, None), dtype=np.float64)


def _shortest_slews(
    config: MissionConfig,
    from_directions: _Array,
    from_boresights: _Array,
    to_directions: _Array,
    to_boresights: _Array,
    slack_deg: _Array,
) -> _Array:
    """The least seconds a slew from each of one set of attitudes to each of
    another takes, by ``[from, to]``, whatever the roll at either end.

    A rotation that turns one instrument from its target to another's turns
    by at least the angle between the targets less the angle between the two
    instruments' boresights. ``slack_deg`` is taken off the angle as well:
    what the targets may have moved by.
    """
    acs = config.spacecraft_bus.attitude_control
    rate = (
        max(acs.max_slew_rate_body)
        if acs.max_slew_rate_body is not None
        else acs.max_slew_rate
    )
    settle = min(
        [float(acs.settle_time), *(s.settle_seconds for s in acs.thermal_settling)]
    )
    apart = np.degrees(np.arccos(np.clip(from_directions @ to_directions.T, -1.0, 1.0)))
    offset = np.degrees(
        np.arccos(np.clip(from_boresights @ to_boresights.T, -1.0, 1.0))
    )
    angle = np.clip(apart - offset - slack_deg, 0.0, None)
    slews: _Array = np.zeros(angle.shape, dtype=np.float64)
    if rate > 0:
        turning = angle > 0
        slews[turning] = [
            float(scheduled_slew_time(a / rate + settle)) for a in angle[turning]
        ]
    return slews


def _wander(pointing: Pointing, middle: float, times: _Array) -> float:
    """The most a moving target is from where it is at ``middle``, over
    ``times``, in degrees; 0 for a fixed one."""
    if not pointing.moves:
        return 0.0
    centre = _unit(*pointing.position_at(middle))
    cosines = [float(centre @ _unit(*pointing.position_at(float(t)))) for t in times]
    return float(np.degrees(np.arccos(np.clip(min(cosines), -1.0, 1.0))))


def _unit(ra: float, dec: float) -> _Array:
    ra_rad, dec_rad = np.radians(ra), np.radians(dec)
    return np.array(
        [
            np.cos(dec_rad) * np.cos(ra_rad),
            np.cos(dec_rad) * np.sin(ra_rad),
            np.sin(dec_rad),
        ],
        dtype=np.float64,
    )


def _boresight(target: Pointing) -> _Array:
    """The body axis the target is observed along, as a unit vector: its
    telescope's boresight, or the bus's +X for a plain instrument."""
    telescope = target.science_telescope()
    axis = (
        np.asarray(telescope.boresight, dtype=np.float64)
        if telescope is not None
        else np.array([1.0, 0.0, 0.0])
    )
    norm = float(np.linalg.norm(axis))
    return axis / norm if norm > 0 else np.array([1.0, 0.0, 0.0])
