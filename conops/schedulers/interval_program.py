"""The CP-SAT interval models that
:class:`~conops.schedulers.CpSatOnlyScheduler` plans a horizon with.

:class:`IntervalProgram` is built over a
:class:`~conops.schedulers.bound.TimeNetwork` and is not a time-indexed
program: time is in seconds and nothing is held to a slot.

**Candidates.** For each task (a request, or one visit of a request whose
visits have windows) and each stretch of the horizon it is visible for with
no placed block in it, there is one optional interval: a stay at the task in
that stretch. Its science begins at a second in a step the task may be
entered in and ends inside the stretch, and it collects between the task's
shortest snapshot and all the task has left, in an amount whole snapshots
add up to. A stay at a sequence, or at a
task one stay of which collects a set amount, has that length.

**Order and slews.** A circuit through the stays kept gives their order. The
slew to a stay starts in a simulation step the network lets a slew to its
task start in, not before the step after the stay before it ends, and its
science begins no sooner than the slew between the two tasks later. The
first stay is given the slew from where the spacecraft is.

**Limits.** The stays of a task collect no more than it has left, a visit is
taken once, the tasks of a time budget collect no more than is left of it,
and two stays at a task with a cadence begin at least the cadence apart.

**Objective.** The planner's value of a second of each task times the
seconds collected.

**Recorders.** A stay's data goes on each recorder in the segment, between
contacts, that its science begins in, and every run of segments holds no
more than the network gives it room for.

The battery and momentum are not in the model; the decoder checks them, as
it checks the recorders exactly.

**Search.** A circuit over every stay a horizon could hold has an arc for
each pair of them, and CP-SAT does not improve an order of a few hundred
stays in minutes. The model is therefore solved a neighborhood at a time.
An order of the whole horizon is built first: at each time, the stay that
gains the most value for the time until it ends, by three rules for what
"most" is, of which the order worth most is kept. Then, again and again, a
run of consecutive stays of the order is taken out, and CP-SAT is given the
model of that stretch of the horizon alone: the stays taken out and the
stays not in the order that gain most there, between the stay before the
stretch and the stay after it, with everything outside the stretch as it is
(its exposure, its budgets and its data on the recorders). Whatever CP-SAT
returns is worth at least what was taken out. The neighborhoods move
through the order and overlap. A neighborhood's model is first given a
short time, and twice as long each time its run comes round with the model
unfinished, up to a limit; a run whose model finished, or had the limit, is
left until the order changes. The search ends at the time limit, when a
whole pass has nothing left to try, or within ``gap`` of the bound.

**Reservations.** A consecutive group can be given as one run the order
holds whole or not at all: a task of its own with a stay of the run's
length, from any step nothing fixed is in, worth the run's value. Its
length holds the slew to it and the usual slew before each of its
observations.

**Bound.** The most the horizon's time, each task's exposure and visibility
and the time budgets allow, with no slews and no recorder. No plan collects
more, and it is loose.

The GPU backend evaluates batches of stay orders in oxmip, with the same
visibility, slew and capacity data as the CP-SAT model.
"""

from __future__ import annotations

import math
import time
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Sequence
from importlib import import_module
from operator import itemgetter
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from .bound import TimeNetwork
from .mip_scheduler import Reservation, Solution, Stay

__all__ = ["IntervalProgram"]

_EPSILON = 1e-6

_VALUE = 1000
"""The whole number the model is given for a second of the task worth
most; the others are in proportion."""

_HOUR = 3600

_DATA = 1000
"""A recorder's level is counted in this many parts of the network's unit of
it, so that the model has whole numbers."""

_POWERS = (1.0, 0.5, 0.0)
"""The rules of the first orders: a stay's value is divided by the time
until it ends raised to each of these."""

_SEEDS = 2**31
"""Seeds CP-SAT accepts are 0 up to this, exclusive."""

_MODEL_SECONDS = 4.0
"""The most seconds one neighborhood's model is given, unless told."""

_FIRST_SHARE = 8.0
"""A neighborhood's model is first given this share of the most it may
have, and twice what it had each time it comes round unfinished."""

_GPU_BATCH = 4096
_GPU_RETRY_SECONDS = 0.25
_GPU_MIN_RETRY_CANDIDATES = 8
_GPU_MAX_CANDIDATES = 128
_GPU_INT_LIMIT = 2**31 - 1

_LEAST_SECONDS = 0.2
"""With less of the time limit left than this the search ends."""

_Order = list[tuple[int, int, int, int]]
"""Stays in the order they are observed, each as ``(candidate, the step its
slew starts in, the second its science begins in, seconds of science)``."""


def _cp_model(backend: str = "ortools") -> Any:
    """Load the modeling API for this backend."""
    if backend in ("gpu", "oxmip"):
        return import_module("oxmip.sat.python.cp_model")
    try:
        return import_module("ortools.sat.python.cp_model")
    except ImportError as error:  # pragma: no cover - optional dependency
        raise ImportError(
            "CpSatOnlyScheduler needs OR-Tools: install coast-sim[cpsat]"
        ) from error


def _backend(backend: str) -> str:
    if backend not in ("auto", "gpu", "oxmip", "ortools"):
        raise ValueError(f"unknown CP-SAT backend: {backend!r}")
    if backend in ("auto", "gpu"):
        try:
            packing = import_module("oxmip.sat.packing")
        except ImportError:
            packing = None
        if packing is not None and packing.gpu_available():
            return "gpu"
        if backend == "gpu":
            raise RuntimeError(
                "the GPU backend needs a GPU-enabled oxmip build and adapter"
            )
        backend = "ortools"
    _cp_model(backend)
    return backend


class _Candidate(NamedTuple):
    """A stay the model may keep: one task in one stretch it is visible for."""

    task: int
    opens: int
    """The second the stretch opens in, from the start of the horizon."""
    closes: int
    begins: list[tuple[int, int]]
    """The runs of seconds its science may begin in."""
    slew_steps: list[int]
    """The steps the slew to it may start in."""
    least: int
    """The least science it collects, in seconds."""
    most: int
    lasts: int | None
    """Seconds a stay of a set length lasts; None where the stay lasts as
    long as its science."""
    origin: int
    """Seconds of the slew to it from where the spacecraft is before it,
    with no stay between."""
    worth: float
    """The value of a second of its science."""


class IntervalProgram:
    """The interval model of a horizon (see the module's description).

    Args:
        network: The network, built with ``planned=True``.
        idle_weight: Value added for each second of science kept, whatever
            its task.
        window: How many consecutive stays of the order one
            neighborhood takes out.
        max_candidates: The most stays the model of a neighborhood holds:
            those taken out, then those not in the order that gain the most
            value there.
        backend: Selected interval search backend.
        reservations: Runs the order holds whole, at most once each, from
            any step nothing fixed is in: consecutive groups.
    """

    def __init__(
        self,
        network: TimeNetwork,
        *,
        idle_weight: float = 0.0,
        window: int = 10,
        max_candidates: int = 60,
        reservations: Sequence[Reservation] = (),
        backend: str = "ortools",
    ) -> None:
        self.network = network
        self.idle_weight = idle_weight
        self.window = max(1, window)
        self.max_candidates = max(1, max_candidates)
        self.backend = backend
        self.step = int(round(network.step))
        count = network.count
        self.slews: npt.NDArray[np.int64] = np.ceil(
            network.slews[:count, :count] - _EPSILON
        ).astype(np.int64)
        """Whole seconds of the slew between each pair of tasks."""
        self.limits: npt.NDArray[np.float64] = network.limits.astype(float)
        self.pools: npt.NDArray[np.float64] = np.asarray(network.pools, dtype=float)
        self.cadence: npt.NDArray[np.float64] = network.cadence.astype(float)
        self.visits: list[int | None] = list(network.visits)
        self.candidates: list[_Candidate] = self._candidates()
        self.reservations = tuple(reservations)
        self.reserved: dict[str, int] = {}
        """The step the run of each reservation the last solution kept
        begins in, the time left for the slew to it included."""
        if self.reservations:
            self._reserve()
        self._duration_domains: dict[
            tuple[int, int, int, int | None], list[tuple[int, int]]
        ] = {}
        self._usual_slews = (
            np.median(self.slews, axis=0) if len(self.slews) else np.empty(0)
        )
        self.placed: list[tuple[Stay, int, int]] = []
        """Each stay of the last solution with the step its slew starts in
        and the step its science begins in."""
        self.earlier: list[list[tuple[Stay, int, int]]] = []
        """The stays of the two orders the last solve held before its last
        improvement, the later first."""
        self._largest = (0, 0)
        self.rounds = 0
        """Neighborhoods CP-SAT was given in the last solve."""
        self.improvements = 0
        """How many of them improved the order."""
        self.first_value = 0.0
        """The value of the order the last solve started from."""

    # ── Candidates ───────────────────────────────────────────────────────

    def _candidates(self) -> list[_Candidate]:
        network, step = self.network, self.step
        steps, count = network.steps, network.count
        full = network.usable >= network.step - _EPSILON
        busy_before = np.full(steps + 1, -1, dtype=np.int64)
        for t in range(steps):
            busy_before[t + 1] = t if network.busy[t] else busy_before[t]
        longest_slew = int(self.slews.max(initial=0)) // step + 2
        found: list[_Candidate] = []
        for k in range(count):
            least = float(network.shortest[k])
            limit = float(network.limits[k])
            if limit < least - _EPSILON:
                continue
            cap, gain = float(network.cap[k]), float(network.yields[k])
            set_length = (
                cap < limit - _EPSILON
                or network.occupancy[k] > least + _EPSILON
                or gain < 1.0 - _EPSILON
            )
            if set_length:
                science = min(cap, limit)
                lasts: int | None = math.ceil(
                    max(float(network.occupancy[k]), science / gain) - _EPSILON
                )
                low = high = math.floor(science + _EPSILON)
            else:
                lasts = None
                low = math.ceil(least - _EPSILON)
                high = math.floor(min(cap, limit) + _EPSILON)
            if high < 1 or high < low:
                continue
            worth = float(network.value[k]) + self.idle_weight
            column = np.append(full[:, k] & ~network.busy, False)
            edges = np.flatnonzero(np.diff(np.concatenate([[False], column])))
            for first, after in zip(edges[::2], edges[1::2]):
                first, after = int(first), int(after)
                free_from = int(busy_before[first]) + 1
                origin = int(network.origin_at[min(free_from, steps - 1)])
                from_origin = math.ceil(
                    float(network.slews[count + origin, k]) - _EPSILON
                )
                room = lasts if lasts is not None else low
                last_begin = after * step - room
                earliest = max(first * step, free_from * step + from_origin)
                begins: list[tuple[int, int]] = []
                for entry in np.flatnonzero(network.enter[first:after, k]) + first:
                    lower = max(int(entry) * step, earliest)
                    upper = min((int(entry) + 1) * step - 1, last_begin)
                    if lower > upper:
                        continue
                    if begins and begins[-1][1] + 1 == lower:
                        begins[-1] = (begins[-1][0], upper)
                    else:
                        begins.append((lower, upper))
                if not begins:
                    continue
                since = max(free_from, first - longest_slew)
                slew_steps = [
                    int(t)
                    for t in np.flatnonzero(network.startable[since:after, k]) + since
                    if not network.busy[t]
                ]
                if not slew_steps:
                    continue
                most = (
                    high
                    if lasts is not None
                    else min(high, after * step - begins[0][0])
                )
                if most < low:
                    continue
                found.append(
                    _Candidate(
                        task=k,
                        opens=first * step,
                        closes=after * step,
                        begins=begins,
                        slew_steps=slew_steps,
                        least=low,
                        most=most,
                        lasts=lasts,
                        origin=from_origin,
                        worth=worth,
                    )
                )
        found.sort(key=lambda c: (c.opens, c.closes, c.task))
        return found

    def _reserve(self) -> None:
        """Add each reservation as a task of its own with one candidate for
        each stretch of the horizon nothing fixed is in: a stay of the
        run's whole length, worth the run's value."""
        network, step = self.network, self.step
        count, extra = network.count, len(self.reservations)
        usual = (
            np.median(self.slews, axis=0).astype(np.int64)
            if count
            else np.zeros(0, dtype=np.int64)
        )
        slews = np.zeros((count + extra, count + extra), dtype=np.int64)
        slews[:count, :count] = self.slews
        # The run's length holds the slew to it; the slew from it is the
        # usual one to the task that follows.
        slews[count:, :count] = usual[None, :]
        self.slews = slews
        self.limits = np.concatenate([self.limits, np.zeros(extra)])
        self.pools = np.concatenate(
            [self.pools, np.zeros((self.pools.shape[0], extra))], axis=1
        )
        self.cadence = np.concatenate([self.cadence, np.zeros(extra)])
        self.visits += [None] * extra
        between = int(np.median(usual)) if count else 0
        free = np.append(~network.busy, False)
        edges = np.flatnonzero(np.diff(np.concatenate([[False], free])))
        for which, run in enumerate(self.reservations):
            length = (
                math.ceil(
                    (run.seconds + run.pointings * between + run.lead) / step - _EPSILON
                )
                * step
            )
            if length <= 0 or run.worth <= 0:
                continue
            self.limits[count + which] = length
            for first, after in zip(edges[::2], edges[1::2]):
                first, after = int(first), int(after)
                if (after - first) * step < length:
                    continue
                self.candidates.append(
                    _Candidate(
                        task=count + which,
                        opens=first * step,
                        closes=after * step,
                        begins=[(first * step, after * step - length)],
                        slew_steps=list(range(first, after)),
                        least=length,
                        most=length,
                        lasts=length,
                        origin=0,
                        worth=run.worth / length,
                    )
                )
        self.candidates.sort(key=lambda c: (c.opens, c.closes, c.task))

    def _lengths(self, candidate: _Candidate) -> list[tuple[int, int]]:
        """The runs of seconds of science a stay may collect: what whole
        snapshots of its task add up to."""
        if candidate.lasts is not None:
            return [(candidate.least, candidate.most)]
        key = (candidate.task, candidate.least, candidate.most, candidate.lasts)
        if key in self._duration_domains:
            return self._duration_domains[key]
        k = candidate.task
        shortest = max(1, math.ceil(float(self.network.shortest[k]) - _EPSILON))
        longest = max(shortest, math.floor(float(self.network.longest[k]) + _EPSILON))
        runs: list[tuple[int, int]] = []
        pieces = 1
        while pieces * shortest <= candidate.most:
            low = max(candidate.least, pieces * shortest)
            high = min(candidate.most, pieces * longest)
            if low <= high:
                if runs and runs[-1][1] + 1 >= low:
                    runs[-1] = (runs[-1][0], max(runs[-1][1], high))
                else:
                    runs.append((low, high))
            if runs and runs[-1][1] >= candidate.most:
                break
            pieces += 1
        self._duration_domains[key] = runs
        return runs

    def _whole(self, candidate: _Candidate, seconds: float) -> int:
        """The most science of whole snapshots a stay may collect in
        ``seconds``; 0 where it is less than one snapshot."""
        lengths = self._lengths(candidate)
        at = bisect_right(lengths, seconds, key=itemgetter(0))
        return min(lengths[at - 1][1], int(seconds)) if at else 0

    # ── Recorders ────────────────────────────────────────────────────────

    def _segment_starts(self, store: int) -> list[int]:
        """The second each segment of a recorder starts in."""
        segment = self.network.stores[store].segment
        firsts = np.flatnonzero(np.diff(segment, prepend=segment[0] - 1))
        return [int(t) * self.step for t in firsts]

    def _segment_of(self, store: int, second: int) -> int:
        segment = self.network.stores[store].segment
        return int(segment[min(len(segment) - 1, second // self.step)])

    def _adds(self, store: int, candidate: _Candidate, segment: int) -> tuple[int, int]:
        """What a stay adds to a recorder where its science begins in
        ``segment``, in parts of the unit: for each second of science, and
        for the stay besides (its snapshots)."""
        held = self.network.stores[store]
        k = candidate.task
        if k >= self.network.count:
            return 0, 0
        each = float(held.each[k])
        pieces = max(
            1, math.ceil(candidate.most / max(1.0, float(self.network.longest[k])))
        )
        return (
            math.ceil(float(held.rate[segment, k]) * _DATA - _EPSILON),
            math.ceil(each * pieces * _DATA - _EPSILON) if each > 0 else 0,
        )

    def _hard_stores(self) -> list[int]:
        return [n for n, held in enumerate(self.network.stores) if held.hard]

    def _slack(
        self, store: int, totals: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """The most a stay may still add in each segment of a recorder that
        holds ``totals``, in parts of the unit."""
        room = self.network.stores[store].room * _DATA
        count = len(totals)
        running = np.concatenate([[0.0], np.cumsum(totals)])
        held = running[None, 1:] - running[:-1, None]
        free = np.where(
            np.triu(np.ones((count, count), dtype=bool)), room - held, np.inf
        )
        slack = np.full(count, np.inf)
        for g in range(count):
            slack[g] = free[: g + 1, g:].min()
        return slack

    # ── A first order ────────────────────────────────────────────────────

    def _first_order(self, power: float = 1.0) -> _Order:
        """An order to start the search from: at each time, the stay with
        the most value for the time until it ends, raised to ``power``."""
        network, step = self.network, self.step
        cands = self.candidates
        opens = [c.opens for c in cands]
        tasks = np.array([c.task for c in cands], dtype=np.intp)
        closes = np.array([c.closes for c in cands])
        minimum = np.array([c.least for c in cands])
        begin_ends = [tuple(hi for _, hi in c.begins) for c in cands]
        available = np.ones(len(cands), dtype=bool)
        left = self.limits.copy()
        pools = network.pool_limits.copy()
        last_begin: dict[int, int] = {}
        stores = self._hard_stores()
        totals = {m: np.zeros(network.stores[m].room.shape[0]) for m in stores}
        slack = {m: self._slack(m, totals[m]) for m in stores}
        used_task: set[int] = set()
        order: _Order = []
        free, before = 0, None
        horizon = network.steps
        while free < horizon:
            free_seconds = free * step
            room_by_task = left.copy()
            for members, balance in zip(self.pools, pools):
                np.minimum(room_by_task, balance, out=room_by_task, where=members > 0)
            eligible = available & (closes > free_seconds)
            eligible &= room_by_task[tasks] + _EPSILON >= minimum
            best: tuple[float, int, int, int, int] | None = None
            for n in np.flatnonzero(eligible).tolist():
                c = cands[n]
                k = c.task
                if self.visits[k] is not None and k in used_task:
                    continue
                index = bisect_left(c.slew_steps, free)
                if index == len(c.slew_steps):
                    continue
                at = c.slew_steps[index]
                slew = c.origin if before is None else int(self.slews[before, k])
                arrive = at * step + slew
                cadence = float(self.cadence[k])
                if cadence > 0 and k in last_begin:
                    arrive = max(arrive, last_begin[k] + math.ceil(cadence))
                window = bisect_left(begin_ends[n], arrive)
                if window == len(c.begins):
                    continue
                begin = max(c.begins[window][0], arrive)
                room = float(room_by_task[k])
                if c.lasts is not None:
                    science, lasts = c.most, c.lasts
                    if science > room + _EPSILON:
                        continue
                else:
                    science = self._whole(c, min(c.most, room, c.closes - begin))
                    lasts = science
                    if science < c.least:
                        continue
                if begin + lasts > c.closes:
                    continue
                gain = c.worth * science / max(1, begin + lasts - free_seconds) ** power
                if best is not None and gain <= best[0]:
                    continue
                if any(
                    rate * science + once > slack[m][segment]
                    for m in stores
                    for segment in (self._segment_of(m, begin),)
                    for rate, once in (self._adds(m, c, segment),)
                ):
                    continue
                best = (gain, n, at, begin, science)
            if best is None:
                later = bisect_right(opens, free_seconds)
                if later == len(opens):
                    break
                free = max(free + 1, opens[later] // step)
                continue
            _, n, at, begin, science = best
            c = cands[n]
            available[n] = False
            used_task.add(c.task)
            left[c.task] -= science
            pools -= self.pools[:, c.task] * science
            last_begin[c.task] = begin
            for m in stores:
                g = self._segment_of(m, begin)
                rate, once = self._adds(m, c, g)
                totals[m][g] += rate * science + once
                slack[m] = self._slack(m, totals[m])
            order.append((n, at, begin, science))
            ends = begin + (c.lasts if c.lasts is not None else science)
            free, before = math.ceil(ends / step), c.task
        return order

    # ── The search ───────────────────────────────────────────────────────

    def _value(self, order: _Order) -> float:
        return float(sum(self.candidates[n].worth * got for n, _, _, got in order))

    def _ends(self, entry: tuple[int, int, int, int]) -> int:
        """The second a stay of an order ends in."""
        n, _, begins, got = entry
        lasts = self.candidates[n].lasts
        return begins + (lasts if lasts is not None else got)

    def _ceiling(self) -> float:
        """The most value the horizon's time, each task's exposure and
        visibility and the time budgets allow."""
        cp_model = _cp_model(self.backend)
        network = self.network
        horizon = network.steps * self.step
        visible: dict[int, int] = {}
        worth: dict[int, float] = {}
        for c in self.candidates:
            visible[c.task] = visible.get(c.task, 0) + (c.closes - c.opens)
            worth[c.task] = c.worth
        if not visible:
            return 0.0
        per = _VALUE / max(max(worth.values()), _EPSILON)
        model = cp_model.CpModel()
        collected = {
            k: model.new_int_var(
                0, min(seconds, math.floor(float(self.limits[k]) + _EPSILON)), ""
            )
            for k, seconds in visible.items()
        }
        model.add(sum(collected.values()) <= horizon)
        for members_of, budget in zip(self.pools, network.pool_limits):
            inside = [x for k, x in collected.items() if members_of[k] > 0]
            if inside:
                model.add(sum(inside) <= math.floor(float(budget) + _EPSILON))
        model.maximize(
            sum(math.ceil(worth[k] * per - _EPSILON) * x for k, x in collected.items())
        )
        search = cp_model.CpSolver()
        search.parameters.max_time_in_seconds = 5.0
        search.parameters.num_workers = 1
        search.solve(model)
        return float(search.best_objective_bound) / per

    def solve(
        self,
        *,
        time_limit: float = 60.0,
        gap: float = 0.05,
        workers: int = 0,
        seed: int = 0,
        model_time: float | None = None,
        verbose: bool = False,
    ) -> Solution:
        """Build an order of the horizon and improve it a neighborhood at
        a time (see the module's description). ``model_time`` is the most
        seconds one neighborhood's model is given; left out, it is four
        seconds, or less where ``time_limit`` is under a minute."""
        started = time.perf_counter()
        _cp_model(self.backend)
        self.placed = []
        self.rounds = self.improvements = 0
        self._largest = (0, 0)
        cands = self.candidates
        if not cands:
            return Solution("optimal", 0.0, 0.0, 0, 0, 0.0, [])
        order = max((self._first_order(power) for power in _POWERS), key=self._value)
        self.first_value = self._value(order)
        bound = max(self.first_value, self._ceiling())
        accepted: list[_Order] = [order]
        rng = np.random.default_rng(seed)
        taken = self.window
        stride = max(1, taken // 2)
        most = (
            model_time
            if model_time is not None
            else min(_MODEL_SECONDS, max(1.0, time_limit / 15.0))
        )
        # What each neighborhood was last given: the seconds, whether CP-SAT
        # finished, and how many improvements the order had had.
        tried: dict[tuple[tuple[int, int, int, int], ...], tuple[float, bool, int]] = {}
        position, skipped = 0, 0
        while True:
            remaining = time_limit - (time.perf_counter() - started)
            if remaining < _LEAST_SECONDS or self._value(order) >= (1.0 - gap) * bound:
                break
            if skipped > math.ceil((len(order) + 1) / stride) + 1:
                # A whole pass with nothing left to try.
                break
            first = min(position, len(order))
            last = min(len(order), first + taken)
            position = first + stride
            if position > len(order):
                position = int(rng.integers(0, stride))
            key = tuple(order[max(0, first - 1) : last + 1])
            seconds = most / _FIRST_SHARE
            if key in tried:
                given, finished, version = tried[key]
                if version == self.improvements and (finished or given >= most):
                    skipped += 1
                    continue
                seconds = given if finished else min(most, 2.0 * given)
            skipped = 0
            seconds = min(seconds, remaining)
            improved, finished = self._improve(
                order,
                first,
                last,
                seconds=seconds,
                workers=workers,
                seed=seed + self.rounds,
                verbose=verbose,
            )
            self.rounds += 1
            if improved is None:
                tried[key] = (seconds, finished, self.improvements)
            else:
                order = improved
                accepted.append(order)
                self.improvements += 1

        stays, self.placed, self.reserved = self._stays(order)
        earlier = list(reversed(accepted[-3:-1]))
        if self.backend == "gpu" and earlier and earlier[-1] is not accepted[0]:
            earlier.append(accepted[0])
        self.earlier = [self._stays(one)[1] for one in earlier]
        value = self._value(order)
        return Solution(
            status="optimal" if value >= (1.0 - gap) * bound else "feasible",
            objective=value,
            bound=bound,
            variables=self._largest[0],
            constraints=self._largest[1],
            seconds=time.perf_counter() - started,
            stays=stays,
            reserved=dict(self.reserved),
        )

    def _stays(
        self, order: _Order
    ) -> tuple[list[Stay], list[tuple[Stay, int, int]], dict[str, int]]:
        """The stays of an order, each with the step its slew starts in and
        the step its science begins in, and the step each reservation's run
        begins in."""
        step, count = self.step, self.network.count
        stays: list[Stay] = []
        placed: list[tuple[Stay, int, int]] = []
        reserved: dict[str, int] = {}
        for n, at, begins, got in order:
            c = self.candidates[n]
            if c.task >= count:
                # The slew to a run starts with the run.
                reserved[self.reservations[c.task - count].name] = begins // step
                continue
            length = c.lasts if c.lasts is not None else got
            stay = Stay(
                task=c.task,
                begins=begins // step,
                steps=max(1, math.ceil(length / step)),
                lead=max(0, begins // step - at),
                seconds=float(got),
            )
            stays.append(stay)
            placed.append((stay, at, begins // step))
        return stays, placed, reserved

    def _improve(
        self,
        order: _Order,
        first: int,
        last: int,
        *,
        seconds: float,
        workers: int,
        seed: int,
        verbose: bool,
    ) -> tuple[_Order | None, bool]:
        """``order`` with the stays from ``first`` up to ``last`` replaced
        by what CP-SAT keeps between the stay before them and the stay after
        them, where that is worth more, and None where it is not; and
        whether CP-SAT finished its search of the model."""
        network, step, cands = self.network, self.step, self.candidates
        horizon = network.steps * step
        out = order[first:last]
        rest = order[:first] + order[last:]
        before = order[first - 1] if first > 0 else None
        after = order[last] if last < len(order) else None
        opens = self._ends(before) if before is not None else 0
        free_from = math.ceil(opens / step)
        closes = after[2] if after is not None else horizon
        before_task = cands[before[0]].task if before is not None else None

        def slew_from_before(c: _Candidate) -> int:
            if before_task is None:
                return c.origin
            return int(self.slews[before_task, c.task])

        def latest(slew: int) -> int:
            """The last step a slew of ``slew`` seconds to the stay after
            may start in; -1 where none reaches it in time."""
            if after is None:
                return int(network.steps)
            allowed = cands[after[0]].slew_steps
            last = bisect_right(allowed, (after[2] - slew) // step)
            return allowed[last - 1] if last else -1

        # What everything outside the neighborhood leaves.
        left = self.limits.astype(float).copy()
        pools = network.pool_limits.astype(float).copy()
        begun: dict[int, list[int]] = {}
        stores = self._hard_stores()
        held = {m: np.zeros(network.stores[m].room.shape[0]) for m in stores}
        for n, _, begins, got in rest:
            c = cands[n]
            left[c.task] -= got
            pools -= self.pools[:, c.task] * got
            begun.setdefault(c.task, []).append(begins)
            for m in stores:
                g = self._segment_of(m, begins)
                rate, once = self._adds(m, c, g)
                held[m][g] += rate * got + once

        rooms: dict[int, float] = {}

        def room_of(c: _Candidate) -> float:
            if c.task in rooms:
                return rooms[c.task]
            inside = self.pools[:, c.task] > 0
            most = float(left[c.task])
            if inside.any():
                most = min(most, float(pools[inside].min()))
            rooms[c.task] = most
            return most

        def begins_of(c: _Candidate) -> list[tuple[int, int]]:
            """Where the stay's science may begin in the neighborhood."""
            lasts = c.lasts if c.lasts is not None else c.least
            runs = [
                (max(lo, opens), min(hi, closes - lasts))
                for lo, hi in c.begins
                if max(lo, opens) <= min(hi, closes - lasts)
            ]
            apart = math.ceil(float(self.cadence[c.task]) - _EPSILON)
            if apart > 0:
                for other in begun.get(c.task, []):
                    cut: list[tuple[int, int]] = []
                    for lo, hi in runs:
                        if lo <= other - apart:
                            cut.append((lo, min(hi, other - apart)))
                        if hi >= other + apart:
                            cut.append((max(lo, other + apart), hi))
                    runs = cut
            return runs

        def steps_of(c: _Candidate) -> list[int]:
            steps = c.slew_steps
            return steps[
                bisect_left(steps, free_from) : bisect_right(
                    steps, (closes - 1) // step
                )
            ]

        runs_by_stay = {}
        steps_by_stay = {}

        def fits(n: int) -> bool:
            c = cands[n]
            if self.visits[c.task] is not None and c.task in begun:
                return False
            if (
                c.closes <= opens
                or c.opens >= closes
                or room_of(c) < c.least - _EPSILON
            ):
                return False
            runs_by_stay[n] = begins_of(c)
            if not runs_by_stay[n]:
                return False
            steps_by_stay[n] = steps_of(c)
            return bool(steps_by_stay[n])

        members = [n for n, _, _, _ in out if fits(n)]
        in_order = {n for n, _, _, _ in order}
        usual = self._usual_slews

        def gain(n: int) -> float:
            c = cands[n]
            got = min(float(c.most), room_of(c))
            lasts = c.lasts if c.lasts is not None else got
            return c.worth * got / max(1.0, lasts + float(usual[c.task]))

        others = sorted(
            (n for n in range(len(cands)) if n not in in_order and fits(n)),
            key=gain,
            reverse=True,
        )
        chosen = members + others[: max(0, self.max_candidates - len(members))]
        if not chosen:
            return None, True

        most_worth = max(cands[n].worth for n in chosen)
        per = _VALUE / most_worth if most_worth > 0 else 1.0
        runs_by_stay = {n: runs_by_stay[n] for n in chosen}

        lengths_by_stay = {}
        for n in chosen:
            most = min(cands[n].most, math.floor(room_of(cands[n]) + _EPSILON))
            lengths_by_stay[n] = [
                (low, min(high, most))
                for low, high in self._lengths(cands[n])
                if low <= most
            ]
        if self.backend == "gpu" and len(chosen) <= _GPU_MAX_CANDIDATES:
            packed = self._pack_neighborhood(
                chosen,
                out,
                runs_by_stay,
                steps_by_stay,
                lengths_by_stay,
                left,
                pools,
                stores,
                held,
                closes,
                free_from,
                before_task,
                after,
                latest,
                per,
                seed,
                _GPU_BATCH if seconds < _GPU_RETRY_SECONDS else 2 * _GPU_BATCH,
            )
            if packed is not None:
                # Larger neighborhoods get a second seed before this pass
                # stops revisiting the unchanged order.
                finished = (
                    len(chosen) < _GPU_MIN_RETRY_CANDIDATES
                    or seconds >= _GPU_RETRY_SECONDS
                )
                return self._replace(order, first, last, packed, finished)

        cp_model = _cp_model(self.backend)
        model = cp_model.CpModel()
        domain = cp_model.Domain
        present: dict[int, Any] = {}
        begin: dict[int, Any] = {}
        science: dict[int, Any] = {}
        slew_step: dict[int, Any] = {}
        free_step: dict[int, Any] = {}
        intervals = []
        earliest_end: dict[int, int] = {}
        last_begin: dict[int, int] = {}
        for n in chosen:
            c = cands[n]
            runs = runs_by_stay[n]
            most = min(c.most, math.floor(room_of(c) + _EPSILON))
            lengths = lengths_by_stay[n]
            p = model.new_bool_var(f"present{n}")
            b = model.new_int_var_from_domain(
                domain.from_intervals([list(run) for run in runs]), f"begin{n}"
            )
            s = model.new_int_var_from_domain(
                domain.from_intervals([[0, 0], *lengths]), f"science{n}"
            )
            if not lengths:
                model.add(p == 0)
            model.add(s >= c.least).only_enforce_if(p)
            model.add(s == 0).only_enforce_if(p.negated())
            if c.lasts is None:
                length = model.new_int_var(c.least, max(c.least, most), f"lasts{n}")
                model.add(length == s).only_enforce_if(p)
            else:
                length = model.new_constant(c.lasts)
            e = model.new_int_var(opens, min(c.closes, closes), f"end{n}")
            model.add(e == b + length)
            g = model.new_int_var_from_domain(
                domain.from_values(steps_by_stay[n]), f"slew{n}"
            )
            q = model.new_int_var(0, network.steps, f"free{n}")
            model.add(step * q >= e)
            model.add(b >= step * g)
            present[n], begin[n], science[n] = p, b, s
            slew_step[n], free_step[n] = g, q
            intervals.append(model.new_optional_interval_var(b, length, e, p, ""))
            lasts = c.lasts if c.lasts is not None else c.least
            earliest_end[n] = runs[0][0] + lasts
            last_begin[n] = runs[-1][1]
        model.add_no_overlap(intervals)

        # The order: node 0 is the stay before the neighborhood and the
        # stay after it.
        node = {n: i + 1 for i, n in enumerate(chosen)}
        arcs = []
        if after is None or latest(slew_from_before(cands[after[0]])) >= free_from:
            arcs.append((0, 0, model.new_bool_var("none")))
        follows: dict[tuple[int, int], Any] = {}
        starts: dict[int, Any] = {}
        for n in chosen:
            c = cands[n]
            starts[n] = model.new_bool_var("")
            arcs.append((0, node[n], starts[n]))
            model.add(
                begin[n] >= step * slew_step[n] + slew_from_before(c)
            ).only_enforce_if(starts[n])
            arcs.append((node[n], node[n], present[n].negated()))
            if after is None:
                arcs.append((node[n], 0, model.new_bool_var("")))
            else:
                reach = latest(int(self.slews[c.task, cands[after[0]].task]))
                if reach >= 0:
                    ends_it = model.new_bool_var("")
                    arcs.append((node[n], 0, ends_it))
                    model.add(free_step[n] <= reach).only_enforce_if(ends_it)
            for m in chosen:
                if m == n:
                    continue
                slew = int(self.slews[c.task, cands[m].task])
                if earliest_end[n] + slew > last_begin[m]:
                    continue
                literal = model.new_bool_var("")
                follows[n, m] = literal
                arcs.append((node[n], node[m], literal))
                model.add(slew_step[m] >= free_step[n]).only_enforce_if(literal)
                model.add(begin[m] >= step * slew_step[m] + slew).only_enforce_if(
                    literal
                )
        model.add_circuit(arcs)

        # Exposure, visits, budgets and cadence.
        by_task: dict[int, list[int]] = {}
        for n in chosen:
            by_task.setdefault(cands[n].task, []).append(n)
        for k, same in by_task.items():
            model.add(
                sum(science[n] for n in same) <= math.floor(float(left[k]) + _EPSILON)
            )
            if self.visits[k] is not None:
                model.add_at_most_one(present[n] for n in same)
            apart = math.ceil(float(self.cadence[k]) - _EPSILON)
            if apart > 0:
                for i, one in enumerate(same):
                    for two in same[i + 1 :]:
                        sooner = model.new_bool_var("")
                        both = [present[one], present[two]]
                        model.add(begin[two] >= begin[one] + apart).only_enforce_if(
                            [*both, sooner]
                        )
                        model.add(begin[one] >= begin[two] + apart).only_enforce_if(
                            [*both, sooner.negated()]
                        )
        for which, members_of in enumerate(self.pools):
            inside = [n for n in chosen if members_of[cands[n].task] > 0]
            if inside:
                model.add(
                    sum(science[n] for n in inside)
                    <= math.floor(float(pools[which]) + _EPSILON)
                )

        # Recorders: with what the stays outside the neighborhood add.
        for m in stores:
            store = network.stores[m]
            firsts = self._segment_starts(m)
            segments = len(firsts)
            lasts_at = [*firsts[1:], horizon + step]
            added: dict[int, list[Any]] = {}
            most_added: dict[int, int] = {}
            for n in chosen:
                c = cands[n]
                runs = runs_by_stay[n]
                reached = [
                    g
                    for g in range(segments)
                    if any(lo < lasts_at[g] and hi >= firsts[g] for lo, hi in runs)
                ]
                inside_of = []
                for g in reached:
                    rate, once = self._adds(m, c, g)
                    if len(reached) == 1:
                        here = present[n]
                    else:
                        here = model.new_bool_var("")
                        model.add(begin[n] >= firsts[g]).only_enforce_if(here)
                        model.add(begin[n] < lasts_at[g]).only_enforce_if(here)
                        model.add_implication(here, present[n])
                        inside_of.append(here)
                    if c.least == c.most:
                        added.setdefault(g, []).append((rate * c.most + once) * here)
                    else:
                        data = model.new_int_var(0, rate * c.most + once, "")
                        model.add(data >= rate * science[n] + once).only_enforce_if(
                            here
                        )
                        added.setdefault(g, []).append(data)
                    most_added[g] = most_added.get(g, 0) + rate * c.most + once
                if inside_of:
                    model.add_exactly_one([*inside_of, present[n].negated()])
            if not added:
                continue
            touched = sorted(added)
            # One variable for each segment's data, so that a row over a run
            # of segments has a term for each segment and not for each stay.
            level: dict[int, Any] = {}
            for g in touched:
                level[g] = model.new_int_var(0, most_added[g], "")
                model.add(level[g] == sum(added[g]))
            running = np.concatenate([[0.0], np.cumsum(held[m])])
            for i in range(touched[-1] + 1):
                for j in range(max(i, touched[0]), segments):
                    room = float(store.room[i, j])
                    if not math.isfinite(room):
                        continue
                    inside_run = [g for g in touched if i <= g <= j]
                    if not inside_run:
                        continue
                    free = math.floor(room * _DATA - (running[j + 1] - running[i]))
                    if sum(most_added[g] for g in inside_run) <= free:
                        continue
                    model.add(sum(level[g] for g in inside_run) <= free)

        model.maximize(
            sum(math.ceil(cands[n].worth * per - _EPSILON) * science[n] for n in chosen)
        )

        # Where the search starts: what was taken out.
        taken_out = {n: (at, begins, got) for n, at, begins, got in out}
        previous: int | None = None
        for n in chosen:
            if n not in taken_out:
                model.add_hint(present[n], False)
                model.add_hint(science[n], 0)
        for n, at, begins, got in out:
            if n not in present:
                continue
            model.add_hint(present[n], True)
            model.add_hint(slew_step[n], at)
            model.add_hint(begin[n], begins)
            model.add_hint(science[n], got)
            if previous is None:
                model.add_hint(starts[n], True)
            elif (previous, n) in follows:
                model.add_hint(follows[previous, n], True)
            previous = n

        search = cp_model.CpSolver()
        search.parameters.log_search_progress = verbose
        search.parameters.max_time_in_seconds = seconds
        search.parameters.random_seed = seed % _SEEDS
        # Probing takes most of a second of presolve on a model this size,
        # three times over, which is as long as the search then needs.
        search.parameters.cp_model_probing_level = 0
        if workers > 0:
            search.parameters.num_workers = workers
        code = search.solve(model)
        if hasattr(model, "num_variables"):
            size = (model.num_variables, model.num_constraints)
        else:
            proto = model.proto
            size = (len(proto.variables), len(proto.constraints))
        self._largest = max(self._largest, size)
        finished = code in (cp_model.OPTIMAL, cp_model.INFEASIBLE)
        if code not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return None, finished
        kept: _Order = sorted(
            (
                (
                    n,
                    int(search.value(slew_step[n])),
                    int(search.value(begin[n])),
                    int(search.value(science[n])),
                )
                for n in chosen
                if search.value(present[n])
            ),
            key=lambda entry: entry[2],
        )
        return self._replace(order, first, last, kept, finished)

    def _replace(
        self,
        order: _Order,
        first: int,
        last: int,
        kept: _Order,
        finished: bool,
    ) -> tuple[_Order | None, bool]:
        out = order[first:last]
        before = order[first - 1] if first > 0 else None
        after = order[last] if last < len(order) else None
        cands, step = self.candidates, self.step
        if self._value(kept) <= self._value(out) * (1.0 + _EPSILON) + _EPSILON:
            return None, finished
        tail = order[last:]
        if after is not None:
            # The slew to the stay after starts once the last stay kept ends.
            ahead = kept[-1] if kept else before
            c = cands[after[0]]
            if ahead is None:
                slew, since = c.origin, 0
            else:
                slew = int(self.slews[cands[ahead[0]].task, c.task])
                since = math.ceil(self._ends(ahead) / step)
            reached = [
                g for g in c.slew_steps if g >= since and step * g + slew <= after[2]
            ]
            if not reached:
                return None, True
            tail = [(after[0], reached[0], after[2], after[3]), *tail[1:]]
        return [*order[:first], *kept, *tail], finished

    def _pack_neighborhood(
        self,
        chosen: list[int],
        out: _Order,
        runs: dict[int, list[tuple[int, int]]],
        steps: dict[int, list[int]],
        lengths: dict[int, list[tuple[int, int]]],
        left: npt.NDArray[np.float64],
        pools: npt.NDArray[np.float64],
        stores: list[int],
        held: dict[int, npt.NDArray[np.float64]],
        closes: int,
        free_from: int,
        before_task: int | None,
        after: tuple[int, int, int, int] | None,
        latest: Callable[[int], int],
        per: float,
        seed: int,
        batch: int,
    ) -> _Order | None:
        """Pack a batch of routes, preserving visibility and every capacity row."""
        step, cands = self.step, self.candidates
        after_task = cands[after[0]].task if after is not None else None
        tasks = sorted({cands[n].task for n in chosen})
        task_rows = {task: row for row, task in enumerate(tasks)}
        capacity = [math.floor(float(left[task]) + _EPSILON) for task in tasks]
        shared: dict[int, list[tuple[int, int, int]]] = {
            task: [(task_rows[task], 1, 0)] for task in tasks
        }
        for task in tasks:
            if self.visits[task] is not None:
                shared[task].append((len(capacity), 0, 1))
                capacity.append(1)
        for p, members in enumerate(self.pools):
            inside = [task for task in tasks if members[task] > 0]
            if inside:
                for task in inside:
                    shared[task].append((len(capacity), 1, 0))
                capacity.append(math.floor(float(pools[p]) + _EPSILON))

        # Segment membership fixes both the recorder rate and the capacity
        # rows charged at a start. Collapse rows with the same touched segments.
        starts: dict[int, list[int]] = {}
        recorder_rows: dict[int, dict[int, list[int]]] = {}
        for m in stores:
            firsts = self._segment_starts(m)
            starts[m] = firsts
            last_at = [*firsts[1:], self.network.steps * step + step]
            touched = [
                g
                for g in range(len(firsts))
                if any(
                    a < last_at[g] and b >= firsts[g]
                    for windows in runs.values()
                    for a, b in windows
                )
            ]
            room = self.network.stores[m].room
            running = np.concatenate([[0.0], np.cumsum(held[m])])
            bounds: dict[tuple[int, ...], int] = {}
            for i in range(len(firsts)):
                for j in range(i, len(firsts)):
                    if not math.isfinite(float(room[i, j])):
                        continue
                    segments = tuple(g for g in touched if i <= g <= j)
                    if segments:
                        free = math.floor(
                            float(room[i, j]) * _DATA - (running[j + 1] - running[i])
                        )
                        bounds[segments] = min(free, bounds.get(segments, free))
            rows: dict[int, list[int]] = {g: [] for g in touched}
            for segments, free in bounds.items():
                for g in segments:
                    rows[g].append(len(capacity))
                capacity.append(free)
            recorder_rows[m] = rows

        cuts = sorted({second for firsts in starts.values() for second in firsts})
        visits = []
        for n in chosen:
            c = cands[n]
            windows = []
            for low, high in runs[n]:
                split = [
                    low,
                    *cuts[bisect_right(cuts, low) : bisect_right(cuts, high)],
                    high + 1,
                ]
                for a, b in zip(split, split[1:]):
                    charges = list(shared[c.task])
                    for m, firsts in starts.items():
                        segment = bisect_right(firsts, a) - 1
                        rate, once = self._adds(m, c, segment)
                        if rate or once:
                            charges.extend(
                                (row, rate, once) for row in recorder_rows[m][segment]
                            )
                    windows.append((a, b - 1, charges))
            tail = (
                closes
                if after_task is None
                else step * latest(int(self.slews[c.task, after_task]))
            )
            visits.append(
                (
                    c.task,
                    math.ceil(float(self.cadence[c.task]) - _EPSILON),
                    c.lasts or 0,
                    min(c.closes, closes),
                    math.ceil(c.worth * per - _EPSILON),
                    tail,
                    steps[n],
                    lengths[n],
                    windows,
                )
            )
        transitions = [
            int(self.slews[cands[i].task, cands[j].task])
            for i in chosen
            for j in chosen
        ] + [
            cands[j].origin
            if before_task is None
            else int(self.slews[before_task, cands[j].task])
            for j in chosen
        ]
        indices = {n: i for i, n in enumerate(chosen)}
        try:
            packed = import_module("oxmip.sat.packing").pack(
                step,
                free_from,
                visits,
                transitions,
                [min(value, _GPU_INT_LIMIT) for value in capacity],
                [indices[n] for n, _, _, _ in out if n in indices],
                True,
                seed % _SEEDS,
                batch,
            )
        except OverflowError:
            # The exact CPU model also supports horizons and capacities over i32.
            return None
        if packed is None:
            return None
        self._largest = max(self._largest, (len(chosen), len(capacity)))
        return [(chosen[i], at, begin, science) for i, at, begin, science in packed]
