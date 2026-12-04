"""A time-expanded network of the horizon, and the ceiling it gives on the
merit-weighted science any plan can collect.

**The network.** The horizon is cut into the planner's steps. A node is the
spacecraft pointed at a target, settled, at the start of a step. From a node
the spacecraft either stays for the step, collecting the seconds of it the
target is visible, or slews to another target, arriving after the least time
that slew can take and collecting what is left of the step it arrives in. A
plan is one path through the network from the first step to the last, and
its value is each target's merit times the seconds collected from it
(merit-weighted science). The targets' limits are side constraints on the
path: no target collects more than its remaining exposure, and the targets
of a category or an observation group with a time budget together no more
than the budget allows.

Because the path keeps the order of the observations, a slew costs what that
pair of targets needs, when it is made.

**What the network holds of the planning rules.**

* A slew from one target to another takes at least the angle between their
  directions, less the angle between the instruments' boresights, at the
  fastest slew rate, plus the shortest settle, the cleanup of the target left
  and the setup of the target arrived at.
* Where the configuration does not let a slew start before its target is
  visible (``slew_before_visible``), a slew starts only in a step its target
  is visible in.
* Nothing is collected during a fixed block: a ground pass, a locked entry or
  a scheduled activity.

**What it leaves out.** Each of these only forbids plans, so without it the
ceiling stays above every plan: the minimum and maximum snapshot, earliest
starts and deadlines, visit windows, cadence, consecutive groups, the
recorder, the battery, momentum and its dumps, and a slew's acceleration and
avoidance paths. After a fixed block, and at the start of the horizon, the
spacecraft is at any target without a slew. Slews into a member of an
observation group, and into or out of a moving target or a visit sequence,
take no time.

**The ceiling.** :func:`merit_upper_bound` prices each limit: a target's
merit is reduced by the price of its exposure and of its budgets, the best
path at those prices is found by dynamic programming over the network, and
that path's value plus the prices times the limits is a ceiling on every
plan, whatever the prices. The prices are then moved against the limits the
path breaks, and the lowest ceiling found is kept (Lagrangian relaxation
with a subgradient search). This approaches the optimum of the network's
linear relaxation. It is a ceiling, not the best plan's value: for a plan
that collects ``v``, ``1 - v / ceiling`` is the most a better plan could
add, and some of that can be the relaxation's and not a plan that exists.

**A plan from the network.** :meth:`TimeNetwork.rollout` follows the best
path from the start, holding each target to its limit: at each arrival it
collects what the path collects there, up to what the target has left, then
finds the best path on from that state.
:class:`~conops.schedulers.TimeNetworkScheduler` decodes such paths with the
planner's exact rules.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from ..config import MissionConfig
from ..config.acs import scheduled_slew_time
from ..targets import PlanEntry, Pointing
from ..targets.plan_entry import snapshot_min_seconds
from .priority_scheduler import PriorityScheduler, _Request

_Array = npt.NDArray[np.float64]
_Ints = npt.NDArray[np.int64]
_Tables = tuple[_Array, _Ints, _Ints]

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


class UpperBound(NamedTuple):
    """The ceiling :func:`merit_upper_bound` finds."""

    merit_weighted_seconds: float
    """No plan collects more merit times seconds of science than this."""
    prices: _Array
    """The price of each limit the ceiling was found at: each target's
    exposure, in the order of the network's targets, then each time budget."""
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


class _Stay(NamedTuple):
    target: int
    began: int
    """The step the slew to the target starts in."""
    arrived: int
    """The step the slew ends in."""
    leaves: int
    """The step the path leaves the target at."""
    origin: int | None
    """The target slewed from; None at the start and after a fixed block."""


class _Path(NamedTuple):
    value: float
    collected: _Array
    """Seconds collected from each target."""
    stays: list[_Stay]


class TimeNetwork:
    """The time-expanded network of a horizon (see the module's description).

    Build one with :meth:`of` from a planner that has reserved its fixed
    blocks, or use :func:`merit_upper_bound`.
    """

    def __init__(
        self,
        *,
        obsids: Sequence[int],
        merit: _Array,
        limits: _Array,
        visible: _Array,
        slews: _Array,
        startable: npt.NDArray[np.bool_],
        unslewed: npt.NDArray[np.bool_],
        pools: _Array,
        pool_limits: _Array,
        shortest: _Array,
        longest: _Array,
        start: float,
        step: float,
    ) -> None:
        self.obsids = list(obsids)
        self.merit = merit
        self.limits = limits
        """The most science each target may still collect."""
        self.visible = visible
        """Seconds of each step each target can be collected in, by
        ``[step, target]``."""
        self.startable = startable
        """Whether a slew to each target may start in each step."""
        self.unslewed = unslewed
        """The steps the spacecraft is at any target at, without a slew: the
        first, and the first after each fixed block."""
        self.pools = pools
        """Which targets each time budget covers, by ``[budget, target]``."""
        self.pool_limits = pool_limits
        self.shortest = shortest
        """The least a snapshot of each target collects."""
        self.longest = longest
        """The most a snapshot of each target collects."""
        self.start = start
        self.step = step
        self.steps, self.count = visible.shape
        self._set_slews(slews)

    def _set_slews(self, slews: _Array) -> None:
        self.slews = slews
        whole = np.floor(slews / self.step).astype(np.int64)
        self._arrive: _Ints = whole
        """Steps from a slew's start to the step it ends in."""
        self._left: _Array = self.step - (slews - whole * self.step)
        """Seconds of that step left once the slew has ended."""
        self._pad = int(whole.max()) + 2 if whole.size else 2
        padded = np.zeros((self.steps + self._pad, self.count))
        padded[: self.steps] = self.visible
        self._visible = padded

    def with_slews(self, factor: float, extra: float) -> TimeNetwork:
        """The network with every slew lengthened. Plans are built with
        slews nearer what the planner's exact rules find than the least a
        slew can take, which the ceiling needs."""
        other = object.__new__(TimeNetwork)
        other.__dict__.update(self.__dict__)
        other._set_slews(np.where(self.slews > 0, self.slews * factor + extra, 0.0))
        return other

    # ── Building ─────────────────────────────────────────────────────────

    @classmethod
    def of(cls, planner: PriorityScheduler) -> TimeNetwork | None:
        """The network of ``planner``'s horizon, from its requests and the
        fixed blocks on its timeline; None where it has nothing to plan.
        The planner must have reserved its fixed blocks and placed nothing
        else."""
        ctx = planner.ctx
        requests = [
            request
            for request in planner._requests()
            if _limit(request) > 0 and request.windows
        ]
        start, stop, step = ctx.ustart, ctx.uend, float(ctx.step_size)
        steps = int(np.ceil((stop - start) / step))
        if not requests or steps < 1:
            return None
        count = len(requests)
        edges = np.minimum(start + step * np.arange(steps + 1), stop)

        blocked = np.zeros(steps)
        unslewed = np.zeros(steps, dtype=bool)
        unslewed[0] = True
        for block in planner.timeline:
            if not block.is_fixed:
                continue
            begin, end = float(block.entry.begin), float(block.end)
            blocked += _overlap(edges, begin, end)
            after = int(np.floor((end - start) / step))
            if 0 <= after < steps:
                unslewed[after] = True
        free = np.clip(np.diff(edges) - blocked, 0.0, None)

        seen = np.zeros((steps, count))
        for k, request in enumerate(requests):
            for window_begin, window_end in request.windows:
                seen[:, k] += _overlap(edges, window_begin, window_end)
        visible = np.minimum(seen, free[:, None])

        timings = [ctx.timing_for(int(r.target.obsid)) for r in requests]
        setup = np.array([float(t.setup_seconds) for t in timings])
        cleanup = np.array([float(t.cleanup_seconds) for t in timings])
        slews = _shortest_slews(planner.config, requests)
        slews = slews + cleanup[:, None] + setup[None, :]
        np.fill_diagonal(slews, 0.0)

        startable = np.ones((steps, count), dtype=bool)
        if not planner.config.spacecraft_bus.attitude_control.slew_before_visible:
            # The slew starts once the cleanup before it is done: in this
            # step or one of those the longest cleanup reaches.
            reach = int(np.ceil(float(cleanup.max()) / step)) + 1
            ahead = np.zeros((steps + reach, count), dtype=bool)
            ahead[:steps] = seen > 0
            startable = np.zeros((steps, count), dtype=bool)
            for offset in range(reach):
                startable |= ahead[offset : offset + steps]

        budgets: dict[tuple[str, str], tuple[float, list[int]]] = {}
        for k, request in enumerate(requests):
            for pool, budget in _budgets(request):
                spent = (
                    planner._category_seconds
                    if pool[0] == "category"
                    else planner._group_seconds
                )
                left = max(0.0, budget - spent.get(pool[1], 0.0))
                budgets.setdefault(pool, (left, []))[1].append(k)
        pools = np.zeros((len(budgets), count))
        for row, (_, members) in enumerate(budgets.values()):
            pools[row, members] = 1.0

        return cls(
            obsids=[int(r.target.obsid) for r in requests],
            merit=np.array([float(r.target.merit) for r in requests]),
            limits=np.array([_limit(r) for r in requests]),
            visible=visible,
            slews=slews,
            startable=startable,
            unslewed=unslewed,
            pools=pools,
            pool_limits=np.array([left for left, _ in budgets.values()]),
            shortest=np.array(
                [float(snapshot_min_seconds(r.target, step)) for r in requests]
            ),
            longest=np.array([float(r.target.ss_max) for r in requests]),
            start=start,
            step=step,
        )

    # ── The best path ────────────────────────────────────────────────────

    def _tables(self, rate: _Array, first: int) -> _Tables:
        """The value of the best path on from each node at step ``first``
        or later, for ``rate`` a second of each target; what the path does
        at each node (-1 stays, else the target slewed to); and, for the
        steps the spacecraft is at any target at, the target it is best at."""
        steps, count = self.steps, self.count
        value = np.zeros((steps + self._pad, count))
        move = np.full((steps, count), -1, dtype=np.int64)
        best_at = np.full(steps, -1, dtype=np.int64)
        visible, arrive, left = self._visible, self._arrive, self._left
        rows = np.arange(count)
        for t in range(steps - 1, first - 1, -1):
            best = rate * visible[t] + value[t + 1]
            open_to = np.flatnonzero(self.startable[t])
            if open_to.size:
                at = t + arrive[:, open_to]
                gain = (
                    rate[open_to] * np.minimum(visible[at, open_to], left[:, open_to])
                    + value[at + 1, open_to]
                )
                gain[open_to, np.arange(open_to.size)] = _NEVER
                chosen = gain.argmax(axis=1)
                slewed = gain[rows, chosen]
                better = slewed > best
                move[t] = np.where(better, open_to[chosen], -1)
                best = np.where(better, slewed, best)
            if self.unslewed[t]:
                best_at[t] = int(best.argmax())
                best = np.full(count, best.max())
            value[t] = best
        return value, move, best_at

    def _walk(
        self,
        rate: _Array,
        tables: _Tables,
        first: int,
        at: int | None,
        *,
        stays: int | None = None,
    ) -> _Path:
        """Follow the best path from step ``first``, at target ``at`` or, for
        None, wherever is best; for ``stays`` stays at most."""
        _, move, best_at = tables
        steps = self.steps
        collected = np.zeros(self.count)
        found: list[_Stay] = []
        current = at
        stay = _Stay(-1 if at is None else at, first, first, first, None)
        t = first
        while t < steps:
            if best_at[t] >= 0 and best_at[t] != current:
                if current is not None:
                    found.append(stay._replace(leaves=t))
                    if stays is not None and len(found) >= stays:
                        return _Path(0.0, collected, found)
                current = int(best_at[t])
                stay = _Stay(current, t, t, t, None)
            assert current is not None
            target = int(move[t, current])
            if target < 0:
                if rate[current] > 0:
                    collected[current] += self._visible[t, current]
                t += 1
                continue
            found.append(stay._replace(leaves=t))
            if stays is not None and len(found) >= stays:
                return _Path(0.0, collected, found)
            landing = t + int(self._arrive[current, target])
            if rate[target] > 0:
                collected[target] += min(
                    self._visible[landing, target], self._left[current, target]
                )
            stay = _Stay(target, t, landing, landing, current)
            current = target
            t = landing + 1
        if current is not None:
            found.append(stay._replace(leaves=steps))
        return _Path(0.0, collected, found)

    def best_path(self, rate: _Array) -> _Path:
        """The path worth most at ``rate`` a second of each target, without
        the targets' limits."""
        tables = self._tables(rate, 0)
        path = self._walk(rate, tables, 0, None)
        return path._replace(value=float(tables[0][0].max()))

    def _rate(self, prices: _Array, share: float = 1.0) -> _Array:
        """What a second of each target is worth: its merit less ``share`` of
        the prices of its exposure and its budgets."""
        own, pooled = prices[: self.count], prices[self.count :]
        priced = self.merit - share * (own + pooled @ self.pools)
        return np.asarray(np.clip(priced, 0.0, None), dtype=np.float64)

    # ── The ceiling ──────────────────────────────────────────────────────

    def bound(
        self,
        *,
        iterations: int = PRICE_ITERATIONS,
        lower: float = 0.0,
    ) -> UpperBound:
        """The ceiling on merit-weighted science seconds (see the module's
        description). ``lower`` is what a known plan collects, which the
        search aims its steps by; any value keeps the ceiling valid."""
        limits = np.concatenate([self.limits, self.pool_limits])
        prices = np.zeros(len(limits))
        best, best_prices = np.inf, prices.copy()
        scale, stalled, made = _FIRST_STEP, 0, 0
        aim = lower
        while made < max(1, iterations):
            made += 1
            path = self.best_path(self._rate(prices))
            ceiling = path.value + float(prices @ limits)
            if not np.isfinite(best) or ceiling < best * (1.0 - 1e-9):
                best, best_prices, stalled = ceiling, prices.copy(), 0
            else:
                stalled += 1
            if stalled >= _STALLED:
                scale, stalled = scale / 2, 0
                if scale < _CONVERGED * _FIRST_STEP:
                    break
                prices = best_prices.copy()
                continue
            used = np.concatenate([path.collected, self.pools @ path.collected])
            over = limits - used
            norm = float(over @ over)
            if norm <= 0:
                break
            # The path cut to every limit is a path too, so what it collects
            # is below the ceiling's least value: the value to aim the step at.
            aim = max(aim, self._within_limits(path.collected))
            if ceiling - aim <= _CONVERGED * ceiling:
                break
            prices = np.clip(prices - scale * (ceiling - aim) / norm * over, 0.0, None)
        return UpperBound(float(best), best_prices, made)

    def _within_limits(self, collected: _Array) -> float:
        """The merit-weighted science of ``collected`` cut to each target's
        exposure and then, in turn, to each time budget."""
        kept = np.minimum(collected, self.limits)
        for members, limit in zip(self.pools, self.pool_limits):
            used = float(members @ kept)
            if used > limit:
                # The least valuable seconds of the budget's targets go first.
                excess = used - limit
                for k in np.argsort(self.merit):
                    if members[k] > 0 and excess > 0:
                        cut = min(excess, float(kept[k]))
                        kept[k] -= cut
                        excess -= cut
        return float(self.merit @ kept)

    # ── A plan ───────────────────────────────────────────────────────────

    def rollout(self, prices: _Array, *, price_share: float = 1.0) -> list[Visit]:
        """Follow the best path from the start, holding each target to its
        exposure, and return the stays that collect science (see the
        module's description). A target is worth its merit less
        ``price_share`` of its prices."""
        worth = self._rate(prices, price_share)
        left = self.limits.copy()
        visits: list[Visit] = []
        t = 0
        current: int | None = None
        rate = worth
        tables: _Tables | None = None
        while t < self.steps:
            usable = np.where(left >= self.shortest, worth, 0.0)
            if not usable.any():
                break
            if tables is None or not np.array_equal(usable, rate):
                rate = usable
                tables = self._tables(rate, t)
            ahead = self._walk(rate, tables, t, current, stays=2).stays
            if not ahead:
                break
            stay = ahead[0]
            if current is not None and stay.leaves <= t:
                # The path leaves at once: its next stay is the one to take.
                if len(ahead) < 2:  # noqa: PLR2004
                    break
                stay = ahead[1]
            seconds = self._visible[max(stay.arrived, t) : stay.leaves, stay.target]
            seconds = seconds.copy()
            if stay.origin is not None and seconds.size:
                # The step the slew ends in is collected in part.
                seconds[0] = min(seconds[0], self._left[stay.origin, stay.target])
            reached = np.cumsum(seconds)
            most = float(reached[-1]) if reached.size else 0.0
            wanted = min(float(left[stay.target]), most)
            current = stay.target
            if wanted < self.shortest[stay.target]:
                # Too little to observe: wait out the path's time there.
                t = max(stay.leaves, t + 1)
                continue
            begins = max(stay.began, t)
            visits.append(
                Visit(self.obsids[stay.target], wanted, self.start + begins * self.step)
            )
            left[stay.target] -= wanted
            done = int(np.searchsorted(reached, wanted - 1e-6)) + 1
            t = max(min(stay.leaves, max(stay.arrived, t) + done), t + 1)
        return visits

    def snapshots(self, visit: Visit) -> list[float]:
        """The lengths of the snapshots a stay's science is collected in:
        as few as its target's longest snapshot allows, of equal length."""
        k = self.obsids.index(visit.obsid)
        pieces = max(1, int(np.ceil(visit.seconds / self.longest[k])))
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
        return UpperBound(0.0, np.zeros(0), 0)
    return network.bound(iterations=iterations, lower=lower)


def _limit(request: _Request) -> float:
    """The most science a target may still collect: its remaining exposure,
    within its time budget."""
    if request.budget_left is None:
        return float(request.remaining)
    return float(min(request.remaining, request.budget_left))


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


def _shortest_slews(config: MissionConfig, requests: Sequence[_Request]) -> _Array:
    """The least seconds a slew from each target to each other takes, by
    ``[from, to]``, whatever the roll at either end.

    A rotation that turns one instrument from its target to another's turns
    by at least the angle between the targets less the angle between the two
    instruments' boresights. A slew into a member of an observation group,
    which can follow without one, and a slew into or out of a moving target
    or a visit sequence, whose attitude is not its catalogue position, are
    taken as free.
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
    directions = np.array([_unit(r.target.ra, r.target.dec) for r in requests])
    boresights = np.array([_boresight(r.target) for r in requests])
    apart = np.degrees(np.arccos(np.clip(directions @ directions.T, -1.0, 1.0)))
    offset = np.degrees(np.arccos(np.clip(boresights @ boresights.T, -1.0, 1.0)))
    angle = np.clip(apart - offset, 0.0, None)
    slews: _Array = np.zeros(angle.shape, dtype=np.float64)
    if rate > 0:
        turning = angle > 0
        slews[turning] = [
            float(scheduled_slew_time(a / rate + settle)) for a in angle[turning]
        ]
    for k, request in enumerate(requests):
        target = request.target
        if target.moves or target.sequence is not None:
            slews[:, k] = 0.0
            slews[k, :] = 0.0
        elif request.group is not None:
            slews[:, k] = 0.0
    return slews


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
