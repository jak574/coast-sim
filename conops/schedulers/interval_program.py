"""The CP-SAT model of a whole horizon that
:class:`~conops.schedulers.CpSatOnlyScheduler` plans from.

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
it checks the recorders exactly. **Search.** A circuit over every stay a horizon could hold has an arc for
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
through the order and overlap, and the search ends at the time limit, when
no neighborhood of a whole pass improves the order, or within ``gap`` of
the bound.

**Bound.** The most the horizon's time, each task's exposure and visibility
and the time budgets allow, with no slews and no recorder. No plan collects
more, and it is loose.

Needs OR-Tools: ``coast-sim[cpsat]``.
"""

from __future__ import annotations

import math
import time
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from .bound import TimeNetwork
from .mip_scheduler import Solution, Stay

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

_Order = list[tuple[int, int, int, int]]
"""Stays in the order they are observed, each as ``(candidate, the step its
slew starts in, the second its science begins in, seconds of science)``."""


def _cp_model() -> Any:
    """OR-Tools' CP-SAT model builder, imported when a plan is built."""
    try:
        from ortools.sat.python import cp_model
    except ImportError as error:  # pragma: no cover - optional dependency
        raise ImportError(
            "CpSatOnlyScheduler needs OR-Tools: install coast-sim[cpsat]"
        ) from error
    return cp_model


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
    """

    def __init__(
        self,
        network: TimeNetwork,
        *,
        idle_weight: float = 0.0,
        window: int = 10,
        max_candidates: int = 60,
    ) -> None:
        self.network = network
        self.idle_weight = idle_weight
        self.window = max(1, window)
        self.max_candidates = max(1, max_candidates)
        self.step = int(round(network.step))
        count = network.count
        self.slews: npt.NDArray[np.int64] = np.ceil(
            network.slews[:count, :count] - _EPSILON
        ).astype(np.int64)
        """Whole seconds of the slew between each pair of tasks."""
        self.candidates: list[_Candidate] = self._candidates()
        self.placed: list[tuple[Stay, int, int]] = []
        """Each stay of the last solution with the step its slew starts in
        and the step its science begins in."""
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

    def _lengths(self, candidate: _Candidate) -> list[tuple[int, int]]:
        """The runs of seconds of science a stay may collect: what whole
        snapshots of its task add up to."""
        if candidate.lasts is not None:
            return [(candidate.least, candidate.most)]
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
        return runs

    def _whole(self, candidate: _Candidate, seconds: float) -> int:
        """The most science of whole snapshots a stay may collect in
        ``seconds``; 0 where it is less than one snapshot."""
        fits = [
            min(high, int(seconds))
            for low, high in self._lengths(candidate)
            if low <= seconds
        ]
        return max(fits, default=0)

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
        left = network.limits.astype(float).copy()
        pools = network.pool_limits.astype(float).copy()
        last_begin: dict[int, int] = {}
        stores = self._hard_stores()
        totals = {m: np.zeros(network.stores[m].room.shape[0]) for m in stores}
        slack = {m: self._slack(m, totals[m]) for m in stores}
        taken: set[int] = set()
        used_task: set[int] = set()
        order: _Order = []
        free, before = 0, None
        horizon = network.steps
        while free < horizon:
            best: tuple[float, int, int, int, int] | None = None
            for n, c in enumerate(cands):
                if n in taken or c.closes <= free * step:
                    continue
                k = c.task
                if network.visits[k] is not None and k in used_task:
                    continue
                at = next((t for t in c.slew_steps if t >= free), None)
                if at is None:
                    continue
                slew = c.origin if before is None else int(self.slews[before, k])
                arrive = at * step + slew
                cadence = float(network.cadence[k])
                if cadence > 0 and k in last_begin:
                    arrive = max(arrive, last_begin[k] + math.ceil(cadence))
                begin = next(
                    (max(lo, arrive) for lo, hi in c.begins if hi >= arrive), None
                )
                if begin is None:
                    continue
                room = left[k]
                members = network.pools[:, k] > 0
                if members.any():
                    room = min(room, float(pools[members].min()))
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
                if any(
                    rate * science + once > slack[m][self._segment_of(m, begin)]
                    for m in stores
                    for rate, once in (self._adds(m, c, self._segment_of(m, begin)),)
                ):
                    continue
                gain = c.worth * science / max(1, begin + lasts - free * step) ** power
                if best is None or gain > best[0]:
                    best = (gain, n, at, begin, science)
            if best is None:
                later = [c.opens for c in cands if c.opens > free * step]
                if not later:
                    break
                free = max(free + 1, min(later) // step)
                continue
            _, n, at, begin, science = best
            c = cands[n]
            taken.add(n)
            used_task.add(c.task)
            left[c.task] -= science
            pools -= network.pools[:, c.task] * science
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
        cp_model = _cp_model()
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
                0, min(seconds, math.floor(float(network.limits[k]) + _EPSILON)), ""
            )
            for k, seconds in visible.items()
        }
        model.add(sum(collected.values()) <= horizon)
        for members_of, budget in zip(network.pools, network.pool_limits):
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
        verbose: bool = False,
    ) -> Solution:
        """Build an order of the horizon and improve it a neighborhood at
        a time (see the module's description)."""
        started = time.perf_counter()
        _cp_model()
        self.placed = []
        self.rounds = self.improvements = 0
        self._largest = (0, 0)
        cands = self.candidates
        if not cands:
            return Solution("optimal", 0.0, 0.0, 0, 0, 0.0, [])
        order = max((self._first_order(power) for power in _POWERS), key=self._value)
        self.first_value = self._value(order)
        bound = max(self.first_value, self._ceiling())
        rng = np.random.default_rng(seed)
        taken = self.window
        stride = max(1, taken // 2)
        each = min(5.0, max(1.0, time_limit / 30.0))
        position, stalled = 0, 0
        while True:
            remaining = time_limit - (time.perf_counter() - started)
            if remaining < 1.0 or self._value(order) >= (1.0 - gap) * bound:
                break
            passes = math.ceil((len(order) + 1) / stride) + 1
            if stalled >= 2 * passes:
                break
            first = min(position, len(order))
            last = min(len(order), first + taken)
            improved = self._improve(
                order,
                first,
                last,
                seconds=min(each, remaining),
                workers=workers,
                seed=seed + self.rounds,
                verbose=verbose,
            )
            self.rounds += 1
            if improved is None:
                stalled += 1
            else:
                order, stalled = improved, 0
                self.improvements += 1
            position = first + stride
            if position > len(order):
                position = int(rng.integers(0, stride))

        step = self.step
        stays: list[Stay] = []
        for n, at, begins, got in order:
            c = cands[n]
            length = c.lasts if c.lasts is not None else got
            stay = Stay(
                task=c.task,
                begins=begins // step,
                steps=max(1, math.ceil(length / step)),
                lead=max(0, begins // step - at),
                seconds=float(got),
            )
            stays.append(stay)
            self.placed.append((stay, at, begins // step))
        value = self._value(order)
        return Solution(
            status="optimal" if value >= (1.0 - gap) * bound else "feasible",
            objective=value,
            bound=bound,
            variables=self._largest[0],
            constraints=self._largest[1],
            seconds=time.perf_counter() - started,
            stays=stays,
        )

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
    ) -> _Order | None:
        """``order`` with the stays from ``first`` up to ``last`` replaced
        by what CP-SAT keeps between the stay before them and the stay after
        them, where that is worth more; None where it is not."""
        cp_model = _cp_model()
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
            reached = [
                g for g in cands[after[0]].slew_steps if step * g + slew <= after[2]
            ]
            return max(reached, default=-1)

        # What everything outside the neighborhood leaves.
        left = network.limits.astype(float).copy()
        pools = network.pool_limits.astype(float).copy()
        begun: dict[int, list[int]] = {}
        stores = self._hard_stores()
        held = {m: np.zeros(network.stores[m].room.shape[0]) for m in stores}
        for n, _, begins, got in rest:
            c = cands[n]
            left[c.task] -= got
            pools -= network.pools[:, c.task] * got
            begun.setdefault(c.task, []).append(begins)
            for m in stores:
                g = self._segment_of(m, begins)
                rate, once = self._adds(m, c, g)
                held[m][g] += rate * got + once

        def room_of(c: _Candidate) -> float:
            inside = network.pools[:, c.task] > 0
            most = float(left[c.task])
            if inside.any():
                most = min(most, float(pools[inside].min()))
            return most

        def begins_of(c: _Candidate) -> list[tuple[int, int]]:
            """Where the stay's science may begin in the neighborhood."""
            lasts = c.lasts if c.lasts is not None else c.least
            runs = [
                (max(lo, opens), min(hi, closes - lasts))
                for lo, hi in c.begins
                if max(lo, opens) <= min(hi, closes - lasts)
            ]
            apart = math.ceil(float(network.cadence[c.task]) - _EPSILON)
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
            return [g for g in c.slew_steps if g >= free_from and g * step < closes]

        def fits(n: int) -> bool:
            c = cands[n]
            if network.visits[c.task] is not None and c.task in begun:
                return False
            return (
                room_of(c) >= c.least - _EPSILON
                and bool(begins_of(c))
                and bool(steps_of(c))
            )

        members = [n for n, _, _, _ in out if fits(n)]
        in_order = {n for n, _, _, _ in order}
        usual = np.median(self.slews, axis=0)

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
            return None

        most_worth = max(cands[n].worth for n in chosen)
        per = _VALUE / most_worth if most_worth > 0 else 1.0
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
            runs = begins_of(c)
            most = min(c.most, math.floor(room_of(c) + _EPSILON))
            lengths = [
                [low, min(high, most)] for low, high in self._lengths(c) if low <= most
            ]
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
                domain.from_values(steps_of(c)), f"slew{n}"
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
            if network.visits[k] is not None:
                model.add_at_most_one(present[n] for n in same)
            apart = math.ceil(float(network.cadence[k]) - _EPSILON)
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
        for which, members_of in enumerate(network.pools):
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
                runs = begins_of(c)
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
                    model.add(sum(x for g in inside_run for x in added[g]) <= free)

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
        if workers > 0:
            search.parameters.num_workers = workers
        code = search.solve(model)
        proto = model.proto
        size = (len(proto.variables), len(proto.constraints))
        self._largest = max(self._largest, size)
        if code not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return None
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
        if self._value(kept) <= self._value(out) * (1.0 + _EPSILON) + _EPSILON:
            return None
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
                return None
            tail = [(after[0], reached[0], after[2], after[3]), *tail[1:]]
        return [*order[:first], *kept, *tail]
