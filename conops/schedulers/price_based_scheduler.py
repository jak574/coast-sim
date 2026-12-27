"""A planner that prices time, and places requests by what they pay for it.

:class:`PriceBasedScheduler` does not decide by an order of requests. It
first finds a price for every stretch of the horizon, then builds the plan
from those prices.

**Pricing.** The horizon is cut into bins, each with a price per second,
zero at first. Every request then chooses for itself the placement worth
most to it: its merit times the science it would collect, less the price of
the time it would occupy. A visit with a window of its own can only choose
within the window; a consecutive group chooses the stretch its whole run
costs least in; a request that can be observed whenever it is visible takes
the cheapest of its visible time. Where the requests together ask for more
time than a bin has, the bin's price rises, and where they ask for less it
falls. This is repeated. A request with somewhere cheaper to go moves there
as a price rises, and one with nowhere else stays for as long as its merit
covers the price, so time goes to the request that has no other use for
another time, not to the request that was placed first.

**Building the plan.** Requests are then placed, with the placement checks
of :class:`~conops.schedulers.PriorityScheduler`, in the order of what each
pays for its time above the cheapest time in the horizon: those in
contested time first, by merit among those that pay alike, and those the
prices leave out last. A consecutive group is placed from the stretch it
chose.

**The bound.** The prices also give :attr:`PriceBasedScheduler.upper_bound_seconds`,
a ceiling on the merit-weighted science any plan can collect in the horizon
under the pricing model: no slews between requests, no minimum snapshot,
and of each request's time budgets only one. A plan cannot collect more, so
the difference from what a plan does collect is the most that a better
plan, or the slews, could account for. It is a ceiling for the model's
time grid, which is the scheduler's own step.

The method is Lagrangian relaxation of the one-observation-at-a-time rule,
with a subgradient update of the prices. A request is valued at its merit
alone, as in :class:`~conops.schedulers.ConstrainedFirstScheduler`, whose
one-timeline construction this planner uses.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from ..targets import Plan, Pointing
from .constrained_first_scheduler import ConstrainedFirstScheduler
from .priority_scheduler import _Block, _Request

_Array = npt.NDArray[np.float64]


class _Fluid(NamedTuple):
    """A request that takes any of its visible time, in any amounts."""

    requests: tuple[int, ...]
    merit: float
    wanted: float
    available: _Array
    """Seconds of each bin the request may be observed in."""
    pool: str | None


class _Job(NamedTuple):
    """Something placed whole: a visit in its window, or a consecutive
    group's run."""

    requests: tuple[int, ...]
    value: float
    """Merit-weighted science seconds of the whole job."""
    science: float
    length: float
    """Seconds it occupies, calibration, setup and cleanup included."""
    starts: _Array
    """The times it may begin occupying."""
    pool: str | None
    placed_from_start: bool = False
    """Whether the plan places it no earlier than the start it chose: a
    job that could begin at other times, which chose this one for its price."""


class _Piece(NamedTuple):
    """Part of a request's chosen placement: science at one net value."""

    density: float
    """Merit less price paid, per second of science."""
    seconds: float
    item: int
    usage: _Array
    """Seconds of each bin the piece occupies."""


class Prices(NamedTuple):
    """The price of time over a horizon."""

    edges: _Array
    """Bin edges, Unix seconds: one more than there are bins."""
    per_second: _Array
    """Each bin's price, in merit per second of time."""


class PriceBasedScheduler(ConstrainedFirstScheduler):
    """Price the horizon's time, then place requests by what they pay for it
    (see the module's description).

    Args:
        price_step: Length of a price bin, in seconds.
        price_iterations: Price updates per plan.
        price_levels: How finely what requests pay is told apart when they
            are ordered: the number of steps between the cheapest time and
            the highest merit.
    """

    def __init__(
        self,
        *args: Any,
        price_step: float = 1800.0,
        price_iterations: int = 200,
        price_levels: int = 20,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if price_step <= 0 or price_iterations < 1 or price_levels < 1:
            raise ValueError(
                "price_step must be positive, and price_iterations and "
                "price_levels at least 1"
            )
        self.price_step = float(price_step)
        self.price_iterations = int(price_iterations)
        self.price_levels = int(price_levels)
        self.prices: Prices | None = None
        """The prices the plan last built was placed by."""
        self.upper_bound_seconds: float | None = None
        """The ceiling on merit-weighted science seconds in the horizon, for
        the plan last built (see the module's description)."""
        self._paid: dict[int, float] = {}
        self._chosen: set[int] = set()
        self._release: dict[int, float] = {}
        self._priced = False

    def schedule(self) -> Plan:
        self.prices = self.upper_bound_seconds = None
        self._priced = False
        return super().schedule()

    # ── Placement by price ────────────────────────────────────────────────

    def _place_requests(self, requests: Sequence[_Request]) -> None:
        self._price(requests)
        super()._place_requests(requests)

    def _selection_key(
        self, request: _Request, shares: Mapping[str, float]
    ) -> tuple[float, ...]:
        """Chosen by the prices first, then what it pays, then merit."""
        return (
            float(id(request) in self._chosen),
            self._paid.get(id(request), 0.0),
            self._ranking_value(request, shares),
        )

    def _cadence_release(self, request: _Request) -> float | None:
        """Not before the start a job chose for its price, as well."""
        release = super()._cadence_release(request)
        chosen = self._release.get(id(request))
        if chosen is None:
            return release
        return chosen if release is None else max(release, chosen)

    def _place_snapshot(
        self, request: _Request, not_before: float | None = None
    ) -> _Block | None:
        """Place a snapshot from the start its job chose where it fits
        there, and wherever it fits otherwise: the start is where the time
        was cheapest in the pricing model, not a limit of the request's."""
        block = super()._place_snapshot(request, not_before)
        if block is None and id(request) in self._release:
            block = super()._place_snapshot(request, super()._cadence_release(request))
        return block

    # ── Pricing ───────────────────────────────────────────────────────────

    def _price(self, requests: Sequence[_Request]) -> None:
        """Find prices for the horizon and what each request pays at them."""
        self._paid, self._chosen, self._release = {}, set(), {}
        begin, end = self.ctx.ustart, self.ctx.uend
        active = [request for request in requests if request.wants_more]
        if not active or end <= begin:
            return
        count = max(1, int(np.ceil((end - begin) / self.price_step)))
        edges = np.minimum(begin + self.price_step * np.arange(count + 1), end)
        lengths = np.diff(edges)
        capacity = lengths.copy()
        for block in self.timeline:
            capacity -= _overlap(edges, float(block.entry.begin), float(block.end))
        capacity = np.clip(capacity, 0.0, None)
        fluids, jobs = self._items(active, edges)
        pools = self._pools(active)
        top = max(float(request.merit.base) for request in active)
        if top <= 0:
            return

        price = np.zeros(count)
        bound = np.inf
        settled: tuple[tuple[float, float], _Array, list[_Piece]] | None = None
        for iteration in range(self.price_iterations):
            pieces = self._responses(fluids, jobs, edges, lengths, price, pools)
            usage = np.zeros(count)
            for piece in pieces:
                usage += piece.usage
            net = sum(piece.density * piece.seconds for piece in pieces)
            # Every set of prices gives a ceiling; the lowest is kept.
            bound = min(bound, net + float(price @ capacity))
            # The plan is placed by the prices at which the requests ask
            # for least time that is not there, and then for most science:
            # at the prices of the lowest ceiling they can still collide.
            over = float(np.clip(usage - capacity, 0.0, None).sum())
            asked = (round(over), -(net + float(price @ usage)))
            if settled is None or asked < settled[0]:
                settled = (asked, price.copy(), pieces)
            # Each price moves towards the demand for its bin by a step that
            # shrinks, so the prices settle. However many requests ask for a
            # bin, its price moves by no more than the step, and never past
            # the highest merit: no request pays more than its own.
            step = 0.25 * top / (1.0 + 20.0 * iteration / self.price_iterations)
            excess = np.clip((usage - capacity) / np.maximum(lengths, 1.0), -1.0, 1.0)
            price = np.clip(price + step * excess, 0.0, top)
        assert settled is not None
        _, price, pieces = settled
        if not self._priced:
            self.upper_bound_seconds = bound
            self.prices = Prices(edges=edges, per_second=price)
            self._priced = True
        self._order_by(pieces, fluids, jobs, active, edges, lengths, price, top)

    def _order_by(
        self,
        pieces: Sequence[_Piece],
        fluids: Sequence[_Fluid],
        jobs: Sequence[_Job],
        active: Sequence[_Request],
        edges: _Array,
        lengths: _Array,
        price: _Array,
        top: float,
    ) -> None:
        """Record what each request pays above the cheapest time, in levels,
        and where a consecutive group chose to run."""
        open_bins = lengths > 0
        floor = float(price[open_bins].min()) if open_bins.any() else 0.0
        level = max(top - floor, 1e-9) / self.price_levels
        items: list[_Fluid | _Job] = [*fluids, *jobs]
        cost: dict[int, float] = defaultdict(float)
        time: dict[int, float] = defaultdict(float)
        first: dict[int, float] = {}
        for piece in pieces:
            cost[piece.item] += float(price @ piece.usage)
            time[piece.item] += float(piece.usage.sum())
            used = np.flatnonzero(piece.usage > 0)
            if used.size:
                first[piece.item] = min(
                    first.get(piece.item, np.inf), float(edges[used[0]])
                )
        for index, item in enumerate(items):
            if time[index] <= 0:
                continue
            paid = max(0.0, cost[index] / time[index] - floor)
            for position in item.requests:
                request = active[position]
                self._chosen.add(id(request))
                self._paid[id(request)] = max(
                    self._paid.get(id(request), 0.0), float(np.floor(paid / level))
                )
                if isinstance(item, _Job) and item.placed_from_start and index in first:
                    # A bin early: the bins are coarser than the plan, and
                    # what precedes the job may end inside the bin before.
                    self._release[id(request)] = self.ctx.floor_step(
                        first[index] - self.price_step
                    )

    def _pools(self, active: Sequence[_Request]) -> dict[str, float]:
        """Science each time budget still allows, by the pool it limits. A
        request is held to one budget: its category's, or else its group's."""
        pools: dict[str, float] = {}
        for request in active:
            name = self._pool_of(request)
            if name is None or name in pools:
                continue
            category, group = request.category, request.group
            if category.time_budget_seconds is not None:
                used = self._category_seconds.get(category.name, 0.0)
                pools[name] = max(0.0, category.time_budget_seconds - used)
            elif group is not None and group.time_budget_seconds is not None:
                used = self._group_seconds.get(group.name, 0.0)
                pools[name] = max(0.0, group.time_budget_seconds - used)
        return pools

    @staticmethod
    def _pool_of(request: _Request) -> str | None:
        if request.category.time_budget_seconds is not None:
            return f"category {request.category.name}"
        group = request.group
        if group is not None and group.time_budget_seconds is not None:
            return f"group {group.name}"
        return None

    def _occupied(self, request: _Request, science: float) -> float:
        """Seconds a snapshot or visit of ``science`` seconds occupies."""
        target = request.target
        timing = self.ctx.timing_for(int(target.obsid))
        overhead = 0.0
        if isinstance(target, Pointing) and target.sequence is not None:
            overhead = target.sequence_overhead_seconds(
                self.config.spacecraft_bus.attitude_control, timing
            )
        return (
            science
            + float(overhead)
            + float(timing.setup_seconds)
            + float(timing.cleanup_seconds)
        )

    def _items(
        self, active: Sequence[_Request], edges: _Array
    ) -> tuple[list[_Fluid], list[_Job]]:
        """What the requests ask of the horizon's time."""
        begin, end = float(edges[0]), float(edges[-1])
        grid = float(self.ctx.step_size)
        fluids: list[_Fluid] = []
        jobs: list[_Job] = []
        runs: dict[str, list[int]] = defaultdict(list)
        on_timeline = {
            int(block.entry.obsid) for block in self.timeline if not block.is_fixed
        }
        for position, request in enumerate(active):
            target = request.target
            merit = float(request.merit.base)
            pool = self._pool_of(request)
            group = request.group
            if (
                group is not None
                and group.consecutive
                and not group.has_window
                and not self._begun_before_horizon(group)
                and not on_timeline.intersection(group.members)
            ):
                runs[group.name].append(position)
                continue
            setup = float(self.ctx.timing_for(int(target.obsid)).setup_seconds)
            if request.timed:
                science = float(target.per_visit_seconds)
                length = self._occupied(request, science)
                for visit in request.visit_candidates:
                    if visit in request.skipped:
                        continue
                    window = target.visit_windows[visit]
                    starts = _grid(
                        max(begin, float(window.start) - setup),
                        min(float(window.deadline) - setup, end - grid),
                        grid,
                    )
                    if starts.size:
                        jobs.append(
                            _Job(
                                (position,),
                                merit * science,
                                science,
                                length,
                                starts,
                                pool,
                            )
                        )
                continue
            opens = max(begin, float(request.earliest_start or begin))
            closes = end
            if request.remaining <= float(target.ss_max):
                # One snapshot, collected whole while the target is visible
                # and begun by the deadline where there is one.
                latest = end if request.deadline is None else float(request.deadline)
                starts = np.concatenate(
                    [
                        _grid(
                            max(opens, visible_from) - setup,
                            min(latest, visible_to - request.remaining, end - grid)
                            - setup,
                            grid,
                        )
                        for visible_from, visible_to in request.windows
                    ]
                    or [np.zeros(0)]
                )
                starts = starts[starts >= begin]
                if starts.size:
                    jobs.append(
                        _Job(
                            (position,),
                            merit * request.remaining,
                            request.remaining,
                            self._occupied(request, request.remaining),
                            starts,
                            pool,
                            placed_from_start=True,
                        )
                    )
                continue
            if request.deadline is not None:
                # The deadline is for a snapshot's beginning.
                closes = min(end, float(request.deadline) + float(target.ss_max))
            available = np.zeros(len(edges) - 1)
            for visible_from, visible_to in request.windows:
                available += _overlap(
                    edges, max(opens, visible_from), min(closes, visible_to)
                )
            if available.any():
                fluids.append(
                    _Fluid((position,), merit, request.remaining, available, pool)
                )
        for members in runs.values():
            science = sum(active[k].remaining for k in members)
            length = sum(
                self._occupied(active[k], active[k].remaining) for k in members
            )
            value = sum(
                float(active[k].merit.base) * active[k].remaining for k in members
            )
            starts = np.asarray(edges[:-1], dtype=float)
            jobs.append(
                _Job(tuple(members), value, science, length, starts, None, True)
            )
        return fluids, jobs

    @staticmethod
    def _responses(
        fluids: Sequence[_Fluid],
        jobs: Sequence[_Job],
        edges: _Array,
        lengths: _Array,
        price: _Array,
        pools: Mapping[str, float],
    ) -> list[_Piece]:
        """What every request takes at these prices: each its most valuable
        placement, and within a time budget the most valuable science."""
        count = len(lengths)
        end = float(edges[-1])
        pooled: dict[str | None, list[_Piece]] = defaultdict(list)
        cheapest = np.argsort(price, kind="stable")
        for index, fluid in enumerate(fluids):
            left = fluid.wanted
            for bin_index in cheapest:
                net = fluid.merit - float(price[bin_index])
                if net <= 0 or left <= 0:
                    break
                seconds = min(left, float(fluid.available[bin_index]))
                if seconds <= 0:
                    continue
                usage = np.zeros(count)
                usage[bin_index] = seconds
                pooled[fluid.pool].append(_Piece(net, seconds, index, usage))
                left -= seconds
        cumulative = np.concatenate([[0.0], np.cumsum(price * lengths)])
        for offset, job in enumerate(jobs):
            stops = np.minimum(job.starts + job.length, end)
            cost = np.interp(stops, edges, cumulative) - np.interp(
                job.starts, edges, cumulative
            )
            # A run the horizon ends inside collects its share of the science.
            inside = (stops - job.starts) / job.length
            net = job.value * inside - cost
            chosen = int(np.argmax(net))
            if net[chosen] <= 0:
                continue
            science = job.science * float(inside[chosen])
            usage = _overlap(edges, float(job.starts[chosen]), float(stops[chosen]))
            pooled[job.pool].append(
                _Piece(
                    float(net[chosen]) / science, science, len(fluids) + offset, usage
                )
            )
        taken: list[_Piece] = list(pooled.pop(None, []))
        for name, pieces in pooled.items():
            left = pools.get(str(name), np.inf)
            for piece in sorted(pieces, key=lambda p: p.density, reverse=True):
                if left <= 0:
                    break
                share = min(1.0, left / piece.seconds)
                taken.append(
                    piece._replace(
                        seconds=piece.seconds * share, usage=piece.usage * share
                    )
                )
                left -= piece.seconds * share
        return taken


def _overlap(edges: _Array, begin: float, end: float) -> _Array:
    """Seconds of each bin inside ``[begin, end)``."""
    inside = np.minimum(edges[1:], end) - np.maximum(edges[:-1], begin)
    return np.asarray(np.clip(inside, 0.0, None), dtype=np.float64)


def _grid(first: float, last: float, step: float) -> _Array:
    """The times from ``first`` to ``last`` a ``step`` apart; none where
    ``last`` is before ``first``."""
    if last < first:
        return np.zeros(0)
    steps = np.arange(int(np.floor((last - first) / step)) + 1, dtype=np.float64)
    return np.asarray(first + step * steps, dtype=np.float64)
