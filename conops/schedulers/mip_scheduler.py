"""Plan with a mixed-integer programming solver through OR-Tools MathOpt.

:class:`MipScheduler` is :class:`~conops.schedulers.CpSatScheduler` with each
chunk's model solved by a MIP solver, SCIP or HiGHS, instead of CP-SAT. The
chunks, the candidates, the starting solution, the exact decoding of every
chunk and the passes for thruster dumps are CP-SAT's, unchanged; only the
model of a chunk and its search differ.

**The model** is CP-SAT's, written as a mixed-integer program:

* a binary variable for each candidate (whether it is observed) and for each
  transition between two tasks (whether one directly follows the other);
* each task observed has exactly one transition in and one out, which with
  the start closes a circuit;
* a constraint that holds only for the candidates and transitions chosen is
  switched off otherwise by a large constant ("big-M"), sized for each
  constraint from its variables' bounds;
* along every transition except those from the start, the next task arrives
  later than the one before it, which rules out circuits that skip the start;
* visit windows, cadence spacing, exposure and category budgets, allocated
  time, the recorder and the battery, as in CP-SAT;
* capacity constraints: observations never overlap, so the slews, overheads
  and collections of the tasks that must lie inside a stretch of time fit in
  its length. These are implied by the rest, but only through big-M terms,
  which a fractional transition switches off; stated directly they keep the
  linear relaxation from observing everything at once.

Slew start steps are integer variables; arrival and collection times are
continuous, and a collection is rounded to whole seconds when read.

**Where the model is not CP-SAT's.** A mixed-integer program has no product
of two variables and no table lookup, so the parts of the objective that
CP-SAT states with them are approximated. None of them is a constraint, and
every chunk is decoded exactly and kept only if the plan then scores at
least as well by the scheduler's own objective, so an approximation costs
quality of search and never validity:

* the discount for a late arrival, and for a cadence visit past its due
  time, multiplies a collection by a time. The model uses the product's
  linear lower bounds, which are exact for a snapshot of full length and
  count less discount for a shorter one;
* a cadence visit's due time is the request's first, not a cadence after
  the visit the model places before it;
* urgency is taken at the candidate's first possible slew step, not at the
  step chosen;
* the value of a program's completion deficit is as at the chunk's origin,
  not as it changes along the chunk;
* a mandatory hold that keeps the attitude before it is followed by the
  shortest slew from any task, not the slew from that attitude.

**The search.** A whole chunk is too large a program to improve much in the
time a plan is given, while a short stretch of it solves in moments. So by
default each chunk is improved window by window (fix-and-optimize): starting
from the plan the chunk had, the solver re-optimizes the part in one short
time window, with everything outside it held where it is, and keeps any
improvement. Only the highest-ranked candidates not yet in the plan may join
a window, so its model stays small. The window slides across the chunk, and
widens after a pass that finds nothing.

The search is limited by wall-clock time, so unlike CP-SAT with a
deterministic budget its result can differ with the load on the machine.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from ..config import MissionConfig
from ..targets import Pointing
from .cpsat_scheduler import (
    _KB_PER_GB,
    CpSatScheduler,
    SpanKey,
    _ceil,
    _ChunkBattery,
    _ChunkRecorder,
    _floor,
    _Task,
    _TaskHint,
)
from .local_search_scheduler import _Snapshot

if TYPE_CHECKING:
    from ortools.math_opt.python.variables import Variable

SOLVERS = ("scip", "highs")
"""MIP solvers :class:`MipScheduler` can use; both come with OR-Tools."""

WINDOW_CANDIDATES = 10
"""Candidates not in the plan that one window may add, at most."""

CAPACITY_GRID = 900.0
"""Seconds between the edges of the stretches of time whose capacity the model
states directly."""

_CAPACITY_EDGES = 48
"""The most edges those stretches have: a longer chunk has longer stretches."""

_WATT_HOUR = 3600.0
"""The battery's constraints are stated in watt-hours, and the recorder's in
gigabits, so that their coefficients are of the size of the others."""

_ON = 0.5
"""A binary variable above this in a solution is on."""

_GAIN = 1e-9
"""The least a solution must improve the objective by, as a fraction of it,
to replace the best so far."""


class _MipChunkModel:
    """The mixed-integer program of one chunk, with the interface of
    CP-SAT's chunk model (see the module description for the model)."""

    solve_cache: object | None = None
    """Unused: a MIP search limited by wall-clock time is not repeatable, so
    its response is not reused."""

    def __init__(
        self,
        tasks: Sequence[_Task],
        slews: npt.NDArray[np.int64],
        step: int,
        chunk_seconds: int,
        budget: dict[int, float],
        recorder: _ChunkRecorder | list[_ChunkRecorder] | None = None,
        battery: _ChunkBattery | None = None,
        allocated_left: Mapping[SpanKey, float] | None = None,
        category_caps: Sequence[tuple[int, Sequence[int]]] = (),
        delivered_history: Mapping[str, float] | None = None,
        *,
        solver: str = "scip",
        window: float | None = 1200.0,
    ) -> None:
        mathopt = _mathopt()

        self.tasks = tasks
        self.slews = slews
        self.step = step
        self.chunk_seconds = chunk_seconds
        self.solver = solver
        self.window = window
        self.category_caps = list(category_caps)
        self.recorders = (
            recorder
            if isinstance(recorder, list)
            else ([] if recorder is None else [recorder])
        )
        self.battery = battery
        self.allocated_left = dict(allocated_left or {})
        model = self.model = mathopt.Model(name="chunk")
        last_step = max(task.arrival[1] for task in tasks) // step
        self.last_slew = step * last_step
        """The latest a new snapshot's step-aligned slew can start."""
        self.arrival = [
            model.add_variable(
                lb=task.arrival[0], ub=task.arrival[1], name=f"arrival{k}"
            )
            for k, task in enumerate(tasks)
        ]
        self.present: dict[int, Variable] = {
            k: model.add_binary_variable(name=f"present{k}")
            for k, task in enumerate(tasks)
            if task.optional
        }
        """Whether each candidate is observed; the start and the fixed tasks
        always are."""
        self.collection: dict[int, Variable] = {
            k: model.add_variable(lb=0.0, ub=task.collection[1], name=f"collection{k}")
            for k, task in enumerate(tasks)
            if task.optional
        }
        """A candidate's collection, 0 where it is not observed."""
        self.slew_step: dict[int, Variable] = {
            k: model.add_integer_variable(lb=0, ub=last_step, name=f"slew{k}")
            for k, task in enumerate(tasks)
            if task.optional
        }
        """The step a candidate's slew starts on."""
        self.fixed_slew_start: dict[int, Variable] = {
            k: model.add_variable(lb=0.0, ub=task.arrival[1], name=f"fixed_slew{k}")
            for k, task in enumerate(tasks)
            if not task.optional
        }
        """When the slew into a fixed task starts: it need not be on a step."""
        self.arc: dict[tuple[int, int], Variable] = {}
        """Whether task ``j`` directly follows task ``i``, by ``(i, j)``."""
        self.span_seconds: dict[tuple[int, int], Variable] = {}
        self._objective: list[Any] = []
        for k, task in enumerate(tasks):
            if task.optional:
                p, c = self.present[k], self.collection[k]
                model.add_linear_constraint(c >= task.collection[0] * p)
                model.add_linear_constraint(c <= task.collection[1] * p)
        self._add_snapshot_constraints()
        self._add_visit_windows()
        self._add_cadence_spacing()
        self._add_circuit()
        self._add_capacity()
        self._add_objective(budget)
        for one in self.recorders:
            self._add_recorder(one)
        self._add_battery()
        model.maximize(mathopt.fast_sum(self._objective))
        self.hint: dict[Variable, float] = {}
        """The starting solution, for the variables that say what is
        observed, when, and in what order."""

    # ── Small helpers ────────────────────────────────────────────────────

    def _is_on(self, k: int) -> Any:
        """Whether task ``k`` is observed: its variable, or 1 for a fixed task."""
        return self.present.get(k, 1.0)

    def _seconds(self, k: int) -> Any:
        """Task ``k``'s collection: its variable, or 0 for a fixed task."""
        return self.collection.get(k, 0.0)

    def _slew_start(self, k: int) -> Any:
        """When the slew into task ``k`` starts, in seconds."""
        start = self.fixed_slew_start.get(k)
        return start if start is not None else self.step * self.slew_step[k]

    def _latest_slew_start(self, k: int) -> float:
        return (
            float(self.tasks[k].arrival[1])
            if k in self.fixed_slew_start
            else float(self.last_slew)
        )

    # ── Constraints ──────────────────────────────────────────────────────

    def _add_snapshot_constraints(self) -> None:
        """Keep each candidate observed in its window and the chunk."""
        model, step, tasks = self.model, self.step, self.tasks
        for k, task in enumerate(tasks):
            if not task.optional:
                continue
            p, c = self.present[k], self.collection[k]
            # Collection, cleanup and handoff finish inside the window.
            big = max(0.0, task.arrival[1] + task.overhead - task.window[1])
            model.add_linear_constraint(
                self.arrival[k] + task.overhead + c <= task.window[1] + big * (1 - p)
            )
            # ACS starts a slew only once its target is visible.
            model.add_linear_constraint(step * self.slew_step[k] >= task.window[0] * p)
            # The chunk holds the snapshots whose slews start in it.
            big = max(0.0, self.last_slew - (self.chunk_seconds - 1))
            model.add_linear_constraint(
                step * self.slew_step[k] <= self.chunk_seconds - 1 + big * (1 - p)
            )
            if (
                task.copy > 0
                and tasks[k - 1].key == task.key
                and tasks[k - 1].visit == task.visit
            ):
                # Copies of the same visit are used in order.
                before = tasks[k - 1]
                model.add_linear_constraint(p <= self.present[k - 1])
                big = max(
                    0.0,
                    before.arrival[1]
                    + task.overhead
                    + before.collection[1]
                    - task.arrival[0],
                )
                model.add_linear_constraint(
                    self.arrival[k]
                    >= self.arrival[k - 1]
                    + task.overhead
                    + self.collection[k - 1]
                    - big * (1 - p)
                )

    def _add_visit_windows(self) -> None:
        """Take at most one candidate per visit window of a target with
        visit windows."""
        mathopt = _mathopt()

        by_visit: dict[tuple[int, int], list[int]] = {}
        for k, task in enumerate(self.tasks):
            if task.visit is not None and task.obsid is not None:
                by_visit.setdefault((task.obsid, task.visit), []).append(k)
        for candidates in by_visit.values():
            if len(candidates) > 1:
                self.model.add_linear_constraint(
                    mathopt.fast_sum(self.present[k] for k in candidates) <= 1
                )

    def _add_cadence_spacing(self) -> None:
        """Keep a cadence request's visits at least its cadence apart, and
        measure how late each visit is against the request's first due time."""
        model, step, tasks = self.model, self.step, self.tasks
        visits_of: dict[int, list[int]] = {}
        for k, task in enumerate(tasks):
            if task.spacing is not None and task.obsid is not None:
                visits_of.setdefault(task.obsid, []).append(k)
        self.lateness: dict[int, Variable] = {}
        """Seconds a cadence candidate's slew starts after it is due, up to
        a cadence; 0 where it is not observed."""
        for visits in visits_of.values():
            visits.sort(key=lambda k: (tasks[k].arrival[0], tasks[k].copy))
            for n, i in enumerate(visits):
                before = tasks[i]
                spacing = before.spacing
                assert spacing is not None
                ends = before.arrival[1] + before.collection[1] + spacing
                for j in visits[n + 1 :]:
                    model.add_linear_constraint(
                        step * self.slew_step[j]
                        >= self.arrival[i]
                        + self.collection[i]
                        + spacing
                        - ends * (2 - self.present[i] - self.present[j])
                    )
                if before.next_visit is not None:
                    big = max(0.0, ends - before.next_visit)
                    model.add_linear_constraint(
                        self.arrival[i] + self.collection[i] + spacing
                        <= before.next_visit + big * (1 - self.present[i])
                    )
            if tasks[visits[0]].late == 0.0:
                continue
            for j in visits:
                task = tasks[j]
                if task.cadence <= 0:
                    continue
                late = self.lateness[j] = model.add_variable(
                    lb=0.0, ub=task.cadence, name=f"lateness{j}"
                )
                # Late by its slew's start past the due time, or by a whole
                # cadence where that is less: the solver takes whichever
                # costs less, which is the smaller.
                capped = model.add_binary_variable(name=f"late_capped{j}")
                big = max(0.0, self.last_slew - task.due)
                model.add_linear_constraint(
                    late
                    >= step * self.slew_step[j]
                    - task.due
                    - big * (1 - self.present[j])
                    - big * capped
                )
                model.add_linear_constraint(late >= task.cadence * capped)
                model.add_linear_constraint(capped <= self.present[j])

    def _arc_slew(self, i: int, j: int) -> int:
        """Seconds the model allows for the slew from task ``i`` to ``j``."""
        before, after = self.tasks[i], self.tasks[j]
        if after.inherits_attitude:
            return 0
        if before.inherits_attitude:
            return int(self.slews[:, j].min())
        return int(self.slews[i, j])

    def _add_circuit(self) -> None:
        """Order the tasks by a circuit from the start, timing each slew.

        An arc joins two tasks only if the second can be reached in time
        straight after the first.
        """
        mathopt = _mathopt()

        model, step, tasks = self.model, self.step, self.tasks
        leaves = [task.arrival[0] + task.shortest for task in tasks]
        opens = [_ceil(task.window[0], step) if task.optional else 0 for task in tasks]
        into: list[list[Variable]] = [[] for _ in tasks]
        out_of: list[list[Variable]] = [[] for _ in tasks]
        self.empty = model.add_binary_variable(name="empty")
        """Whether the chunk observes nothing."""
        for i, before in enumerate(tasks):
            for j in range(1, len(tasks)):
                if i == j:
                    continue
                after = tasks[j]
                earliest = max(
                    _ceil(leaves[i], step) if after.optional else leaves[i], opens[j]
                )
                slew = self._arc_slew(i, j)
                if earliest + slew > after.arrival[1]:
                    continue
                x = self.arc[(i, j)] = model.add_binary_variable(name=f"arc{i}_{j}")
                out_of[i].append(x)
                into[j].append(x)
                ends = before.duration + before.overhead
                finish = self.arrival[i] + ends + self._seconds(i)
                longest = before.arrival[1] + ends + before.collection[1]
                if before.optional and not after.optional:
                    # The slew from a new snapshot into a fixed block starts
                    # on a step, so the snapshot ends by the last step from
                    # which the block is still reached.
                    by = _floor(after.arrival[1] - slew, step)
                    big = max(
                        0.0,
                        before.arrival[1] + before.overhead + before.collection[1] - by,
                    )
                    model.add_linear_constraint(
                        self.arrival[i] + before.overhead + self._seconds(i)
                        <= by + big * (1 - x)
                    )
                # The slew starts once the task before has finished.
                model.add_linear_constraint(
                    self._slew_start(j) >= finish - longest * (1 - x)
                )
                big = max(0.0, self._latest_slew_start(j) + slew - after.arrival[0])
                model.add_linear_constraint(
                    self.arrival[j] >= self._slew_start(j) + slew - big * (1 - x)
                )
                if i != 0:
                    # Arrivals rise along every other transition, so a
                    # circuit must pass through the start.
                    rise = min(1, ends + before.collection[0] + slew)
                    big = max(0.0, before.arrival[1] + rise - after.arrival[0])
                    model.add_linear_constraint(
                        self.arrival[j] >= self.arrival[i] + rise - big * (1 - x)
                    )
            if i != 0:
                closing = self.arc[(i, 0)] = model.add_binary_variable(name=f"arc{i}_0")
                out_of[i].append(closing)
                into[0].append(closing)
        for k in range(len(tasks)):
            on = 1 - self.empty if k == 0 else self._is_on(k)
            model.add_linear_constraint(mathopt.fast_sum(into[k]) == on)
            model.add_linear_constraint(mathopt.fast_sum(out_of[k]) == on)

    def _add_capacity(self) -> None:
        """State directly that the tasks which must lie inside a stretch of
        time fit in its length (see the module description)."""
        mathopt = _mathopt()

        tasks = self.tasks
        slew_in: dict[int, int] = {}
        for i, j in self.arc:
            if j != 0:
                slew = self._arc_slew(i, j)
                slew_in[j] = min(slew_in.get(j, slew), slew)
        busy: list[tuple[float, float, Any]] = []
        for k, task in enumerate(tasks):
            if k == 0 or k not in slew_in:
                continue
            used: Any
            if task.optional:
                # The slew starts once the target is visible.
                first = float(task.window[0])
                last = float(task.arrival[1] + task.overhead + task.collection[1])
                used = (slew_in[k] + task.overhead) * self.present[k] + self.collection[
                    k
                ]
            else:
                # A fixed task's slew may end well before it begins, so only
                # the task itself is counted.
                first = float(task.arrival[0])
                last = float(task.arrival[1] + task.duration)
                used = float(task.duration)
            busy.append((max(0.0, first), last, used))
        if not busy:
            return
        # No more than _CAPACITY_EDGES edges, however long the chunk: the
        # stretches are every pair of them.
        horizon = max(last for _, last, _ in busy)
        grid = max(CAPACITY_GRID, horizon / _CAPACITY_EDGES)
        edges = np.arange(0.0, horizon + grid, grid)
        for n, low in enumerate(edges):
            for high in edges[n + 1 :]:
                inside = [
                    used for first, last, used in busy if first >= low and last <= high
                ]
                if len(inside) > 1:
                    self.model.add_linear_constraint(
                        mathopt.fast_sum(inside) <= float(high - low)
                    )

    def _product_at_least(
        self, k: int, name: str, other: Any, upper: float
    ) -> Variable:
        """A variable no less than candidate ``k``'s collection times
        ``other``, a variable between 0 and ``upper``: the product's linear
        lower bounds, exact where the collection is at either of its bounds
        or ``other`` at either of its own."""
        longest = float(self.tasks[k].collection[1])
        product: Variable = self.model.add_variable(
            lb=0.0, ub=longest * upper, name=name
        )
        self.model.add_linear_constraint(
            product >= upper * self.collection[k] + longest * other - longest * upper
        )
        return product

    def _add_objective(self, budget: dict[int, float]) -> None:
        """Maximize the value of the collection, within each request's budget."""
        mathopt = _mathopt()

        model, tasks, objective = self.model, self.tasks, self._objective
        totals: dict[int, list[Variable]] = {}
        factor: dict[int, float] = {}
        for k, task in enumerate(tasks):
            obsid = task.obsid
            if obsid is None:
                continue
            c = self.collection[k]
            totals.setdefault(obsid, []).append(c)
            objective.append((task.rate + task.offset) * c)
            urgency = task.urgency
            earliness = task.earliness
            late = task.late
            if urgency is not None:
                # Urgency at the candidate's first possible slew step.
                first = min(
                    _ceil(task.window[0], self.step) // self.step,
                    len(urgency.values) - 1,
                )
                factor[k] = urgency.weight * urgency.values[max(0, first)]
                factor[k] /= urgency.scale
                objective.append(factor[k] * (1 + urgency.offset) * c)
                earliness += factor[k] * urgency.earliness
                late += factor[k] * urgency.late
            if earliness > 0.0:
                # A late snapshot loses a fraction of its value per second
                # of collection.
                delayed = self._product_at_least(
                    k, f"delayed{k}", self.arrival[k], float(task.arrival[1])
                )
                model.add_linear_constraint(delayed >= task.arrival[0] * c)
                objective.append(-earliness * delayed)
            if k in self.lateness and late > 0.0:
                overdue = self._product_at_least(
                    k, f"overdue{k}", self.lateness[k], float(task.cadence)
                )
                objective.append(-late * overdue)
        for obsid, counted in totals.items():
            model.add_linear_constraint(mathopt.fast_sum(counted) <= int(budget[obsid]))
        # A snapshot below the request's minimum is the remainder of its
        # exposure: at most one per request, and only where the chunk's
        # snapshots of it take all the exposure the chunk may place.
        remainders: dict[int, list[Variable]] = {}
        for k, task in enumerate(tasks):
            obsid = task.obsid
            if obsid is None or task.whole is None:
                continue
            remainder = model.add_binary_variable(name=f"remainder{k}")
            model.add_linear_constraint(remainder <= self.present[k])
            model.add_linear_constraint(
                self.collection[k] >= task.whole * (self.present[k] - remainder)
            )
            model.add_linear_constraint(
                mathopt.fast_sum(totals[obsid])
                >= int(budget[obsid]) - int(budget[obsid]) * (1 - remainder)
            )
            remainders.setdefault(obsid, []).append(remainder)
        for literals in remainders.values():
            model.add_linear_constraint(mathopt.fast_sum(literals) <= 1)
        for cap, members in self.category_caps:
            model.add_linear_constraint(
                mathopt.fast_sum(self.collection[k] for k in members) <= cap
            )
        # Allocated seconds: collection that starts in a span of the
        # request's allocated time, up to what is left of it, is worth more.
        used: dict[SpanKey, list[Variable]] = {}
        for k, task in enumerate(tasks):
            for n, span in enumerate(task.spans):
                within = model.add_binary_variable(name=f"in_span{k}_{n}")
                seconds = self.span_seconds[(k, n)] = model.add_variable(
                    lb=0.0, ub=task.collection[1], name=f"span_seconds{k}_{n}"
                )
                model.add_linear_constraint(within <= self.present[k])
                big = max(0.0, span.arrival[0] - task.arrival[0])
                model.add_linear_constraint(
                    self.arrival[k] >= span.arrival[0] - big * (1 - within)
                )
                big = max(0.0, task.arrival[1] - span.arrival[1])
                model.add_linear_constraint(
                    self.arrival[k] <= span.arrival[1] + big * (1 - within)
                )
                model.add_linear_constraint(seconds <= self.collection[k])
                model.add_linear_constraint(seconds <= task.collection[1] * within)
                used.setdefault(span.key, []).append(seconds)
                rate = span.rate
                urgency = task.urgency
                if urgency is not None:
                    rate += factor[k] * urgency.allocation_bonus
                objective.append(rate * seconds)
        for key, seconds_list in used.items():
            left = self.allocated_left.get(key, 0.0)
            if np.isfinite(left):
                model.add_linear_constraint(mathopt.fast_sum(seconds_list) <= int(left))

    def _add_recorder(self, recorder: _ChunkRecorder) -> None:
        """Keep the recorder within its limit at the end of every segment
        (see CP-SAT's model), in gigabits."""
        mathopt = _mathopt()

        model, scale = self.model, 1.0 / _KB_PER_GB
        segments = len(recorder.accrual)
        starts = [-(2**40), *recorder.edges]
        ends = [*recorder.edges, 2**40]
        volume: list[list[Any]] = [[] for _ in range(segments)]
        for k, task in enumerate(self.tasks):
            data = task.data if recorder.data is None else recorder.data[k]
            if not task.optional or data == (0, 0):
                continue
            per_second, fixed = data
            total = scale * (per_second * self.collection[k] + fixed * self.present[k])
            lo = task.arrival[0] + task.setup
            hi = task.arrival[1] + task.setup
            possible = [s for s in range(segments) if starts[s] <= hi and lo < ends[s]]
            if len(possible) == 1:
                volume[possible[0]].append(total)
                continue
            bound = scale * (per_second * task.collection[1] + fixed)
            literals = []
            begins = self.arrival[k] + task.setup
            for s in possible:
                literal = model.add_binary_variable(name=f"segment{k}_{s}")
                literals.append(literal)
                if s > 0:
                    big = max(0.0, starts[s] - lo)
                    model.add_linear_constraint(
                        begins >= starts[s] - big * (1 - literal)
                    )
                if s < segments - 1:
                    big = max(0.0, hi - (ends[s] - 1))
                    model.add_linear_constraint(
                        begins <= ends[s] - 1 + big * (1 - literal)
                    )
                # At least the snapshot's data where it is in the segment: a
                # larger value only tightens the limits.
                part = model.add_variable(lb=0.0, ub=bound, name=f"volume{k}_{s}")
                model.add_linear_constraint(part >= total - bound * (1 - literal))
                volume[s].append(part)
            model.add_linear_constraint(mathopt.fast_sum(literals) == self.present[k])
        level: Any = scale * recorder.entering
        for s in range(segments):
            if s > 0:
                carry = model.add_variable(
                    lb=0.0,
                    ub=scale * (recorder.limit + recorder.removal_accrual[s]),
                    name=f"carry{s}",
                )
                model.add_linear_constraint(
                    carry
                    >= level
                    + scale * (recorder.removal_accrual[s] - recorder.removal[s])
                )
                level = carry
            level = (
                level
                + scale * (recorder.accrual[s] + recorder.fixed[s])
                + mathopt.fast_sum(volume[s])
            )
            model.add_linear_constraint(level <= scale * recorder.limit)

    def _add_battery(self) -> None:
        """Keep the battery above its level at the end of every run (see
        CP-SAT's model), in watt-hours."""
        battery = self.battery
        if battery is None:
            return
        mathopt = _mathopt()

        model, scale = self.model, 1.0 / _WATT_HOUR
        runs = len(battery.idle)
        starts = [-(2**40), *battery.edges]
        ends = [*battery.edges, 2**40]
        lengths = [
            min(ends[r], battery.horizon) - max(starts[r], 0) for r in range(runs)
        ]
        energy: list[list[Any]] = [[] for _ in range(runs)]
        for k, task in enumerate(self.tasks):
            if not task.optional:
                continue
            p = self.present[k]
            longest = task.collection[1] + task.overhead
            occupied = self.collection[k] + task.overhead * p
            lo, hi = task.arrival
            possible = [r for r in range(runs) if starts[r] <= hi and lo < ends[r]]
            # What spills past each run's end: the seconds of the candidate
            # after it, exactly, as its power in the run after can be more
            # or less than in this one.
            beyond: dict[int, Variable] = {}
            for b in range(runs - 1):
                most = hi + longest - ends[b]
                if most <= 0:
                    continue
                spill = beyond[b] = model.add_variable(
                    lb=0.0, ub=most, name=f"spill{k}_{b}"
                )
                past = self.arrival[k] + occupied - ends[b]
                model.add_linear_constraint(spill >= past)
                spills = model.add_binary_variable(name=f"spills{k}_{b}")
                model.add_linear_constraint(spill <= most * spills)
                least = lo - ends[b]
                model.add_linear_constraint(
                    spill <= past - min(0.0, least) * (1 - spills)
                )

            def rate(r: int, task: _Task = task) -> int:
                return (task.power[0] if battery.sunlit[r] else task.power[1]) - (
                    battery.idle[r]
                )

            literals = []
            for r in possible:
                slew_change = (battery.slew[r] - battery.idle[r]) * task.slew_in
                changes: dict[int, Any] = {}
                inside = occupied - beyond[r] if r in beyond else occupied
                changes[r] = scale * (rate(r) * inside + slew_change * p)
                bound = scale * (max(abs(rate(r)), 1) * longest + abs(slew_change))
                # How large each change can be for any arrival, not only one
                # in this run: off this run, a change is still evaluated and
                # must be cancelled by the big-M below. Arriving after the
                # run ends, the seconds inside it are negative, down to
                # ends[r] - hi; and what spills past the run before q can be
                # as long as that spill's own bound.
                reach = {
                    r: scale
                    * (
                        abs(rate(r)) * (longest + max(0.0, hi - ends[r]))
                        + abs(slew_change)
                    )
                }
                q = r + 1
                while q - 1 in beyond:
                    past_q: Any = beyond[q] if q in beyond else 0.0
                    changes[q] = scale * rate(q) * (beyond[q - 1] - past_q)
                    bound += scale * abs(rate(q)) * longest
                    reach[q] = scale * abs(rate(q)) * beyond[q - 1].upper_bound
                    q += 1
                if len(possible) == 1:
                    for q, change in changes.items():
                        energy[q].append(change)
                    continue
                literal = model.add_binary_variable(name=f"run{k}_{r}")
                literals.append(literal)
                if r > 0:
                    big = max(0.0, starts[r] - lo)
                    model.add_linear_constraint(
                        self.arrival[k] >= starts[r] - big * (1 - literal)
                    )
                if r < runs - 1:
                    big = max(0.0, hi - (ends[r] - 1))
                    model.add_linear_constraint(
                        self.arrival[k] <= ends[r] - 1 + big * (1 - literal)
                    )
                for q, change in changes.items():
                    part = model.add_variable(
                        lb=-bound, ub=bound, name=f"energy{k}_{r}_{q}"
                    )
                    model.add_linear_constraint(part <= bound * literal)
                    model.add_linear_constraint(part >= -bound * literal)
                    big = bound + reach[q]
                    model.add_linear_constraint(part <= change + big * (1 - literal))
                    model.add_linear_constraint(part >= change - big * (1 - literal))
                    energy[q].append(part)
            if len(possible) > 1:
                model.add_linear_constraint(mathopt.fast_sum(literals) == p)
        limit = scale * battery.limit
        floor = scale * battery.floor
        level: Any = scale * battery.entering
        entering: Any = scale * battery.entering
        entering_is_fixed = True
        for r in range(runs):
            level = (
                level
                + scale * (battery.idle[r] * lengths[r] + battery.fixed[r])
                + mathopt.fast_sum(energy[r])
            )
            model.add_linear_constraint(level <= limit)
            if r < runs - 1:
                carry = model.add_variable(lb=0.0, ub=limit, name=f"level{r + 1}")
                model.add_linear_constraint(carry >= level)
                if floor > 0:
                    if entering_is_fixed:
                        model.add_linear_constraint(carry >= min(entering, floor))
                    else:
                        # At least the smaller of the floor and the deficit
                        # entering the run.
                        under = model.add_binary_variable(name=f"under{r + 1}")
                        model.add_linear_constraint(carry >= entering - limit * under)
                        model.add_linear_constraint(carry >= floor * under)
                level = carry
                entering = carry
                entering_is_fixed = False

    # ── The starting solution ────────────────────────────────────────────

    def add_hint(self, hint: dict[int, _TaskHint]) -> None:
        """Take the hinted tasks, in time order, as the starting solution:
        what is observed, when and for how long, and in what order."""
        values = self.hint = {}
        chain = [0, *hint, 0]
        on_chain = set(zip(chain, chain[1:]))
        values[self.empty] = float(len(chain) == len((0, 0)))
        for arc, x in self.arc.items():
            values[x] = float(arc in on_chain)
        fixed_starts = {0: 0}
        free = 0
        for k, task_hint in hint.items():
            task = self.tasks[k]
            if not task.optional:
                fixed_starts[k] = free
            free = (
                task_hint.arrival + task.duration + task.overhead + task_hint.collection
            )
        for k, task in enumerate(self.tasks):
            first_step = _ceil(task.window[0], self.step) // self.step
            slew_step, arrival, collection = hint.get(
                k, (first_step, task.arrival[0], task.collection[0])
            )
            values[self.arrival[k]] = float(arrival)
            if not task.optional:
                values[self.fixed_slew_start[k]] = float(
                    fixed_starts.get(k, task.arrival[0])
                )
                continue
            values[self.slew_step[k]] = float(slew_step)
            values[self.present[k]] = float(k in hint)
            values[self.collection[k]] = float(collection) if k in hint else 0.0

    # ── Solving ──────────────────────────────────────────────────────────

    def solve(
        self,
        time_limit: float,
        workers: int,
        seed: int,
        origin_time: float,
        deterministic_time: float | None = None,
    ) -> tuple[str, str, list[_Snapshot] | None]:
        """Solve, returning a status, what ended the search and the chosen
        snapshots in order, or None where no solution was found in time.

        ``deterministic_time`` is not used: the search ends at ``time_limit``
        seconds of wall-clock time, or sooner where it proves its answer.
        """
        self._workers, self._seed = workers, seed
        deadline = time.perf_counter() + time_limit
        if self.window is None:
            status, values, _ = self._run(self.hint, time_limit)
        else:
            status, values = self._search_windows(deadline, time_limit)
        ended = "optimal" if status == "OPTIMAL" else "wall clock"
        if values is None:
            return status, "solver" if status == "INFEASIBLE" else ended, None
        return status, ended, self._chosen_snapshots(values, origin_time)

    def _run(
        self, start: Mapping[Variable, float], time_limit: float
    ) -> tuple[str, dict[Variable, float] | None, float | None]:
        """Solve the model as its bounds now stand, from the solution
        ``start``. Returns a status, the best solution or None, and its
        objective."""
        mathopt = _mathopt()

        # Values a restricted model does not use, such as where a candidate
        # left out would arrive, can fall outside its bounds; a solver may
        # reject such a start.
        start = {
            variable: min(max(value, variable.lower_bound), variable.upper_bound)
            for variable, value in start.items()
        }
        result = mathopt.solve(
            self.model,
            mathopt.SolverType.GSCIP
            if self.solver == "scip"
            else mathopt.SolverType.HIGHS,
            params=mathopt.SolveParameters(
                time_limit=timedelta(seconds=max(time_limit, 0.05)),
                random_seed=self._seed % 2**31,
                # One thread for SCIP: with more it runs concurrent solvers,
                # which can all stop with status unknown, and MathOpt then
                # raises instead of returning the solutions found. HiGHS
                # takes its thread count from its own globals only.
                threads=1 if self.solver == "scip" else None,
            ),
            model_params=mathopt.ModelSolveParameters(
                solution_hints=[mathopt.SolutionHint(variable_values=start)]
            ),
        )
        reason = result.termination.reason
        if not result.has_primal_feasible_solution():
            infeasible = reason == mathopt.TerminationReason.INFEASIBLE
            return "INFEASIBLE" if infeasible else "UNKNOWN", None, None
        status = (
            "OPTIMAL" if reason == mathopt.TerminationReason.OPTIMAL else "FEASIBLE"
        )
        return status, dict(result.variable_values()), float(result.objective_value())

    def _search_windows(
        self, deadline: float, time_limit: float
    ) -> tuple[str, dict[Variable, float] | None]:
        """Improve the starting solution window by window until the time
        runs out.

        The starting solution is first completed to every variable, with
        what it observes held as it is. Once the windows cover the whole
        chunk and a pass finds nothing more, the rest of the time goes to
        the whole model, from the best solution.
        """
        assert self.window is not None
        fixed = self._fix_outside(self.hint, 0.0, 0.0)
        try:
            _, best, best_objective = self._run(self.hint, max(1.0, time_limit / 4))
        finally:
            self._restore(fixed)
        if best is None or best_objective is None:
            # The model does not hold the starting solution, which the
            # decoder's exact checks allowed: solve it whole.
            left = deadline - time.perf_counter()
            status, values, _ = self._run(self.hint, max(left, 0.05))
            return status, values
        status = "FEASIBLE"
        width = float(self.window)
        while True:
            starts = np.arange(0.0, self.chunk_seconds, width / 2)
            # Each window may use its share of the time, and at least a second.
            share = max(1.0, time_limit / len(starts))
            improved = False
            for begin in starts:
                left = deadline - time.perf_counter()
                if left <= 0:
                    return status, best
                fixed = self._fix_outside(best, float(begin), float(begin) + width)
                try:
                    _, values, objective = self._run(best, min(share, left))
                finally:
                    self._restore(fixed)
                if values is None or objective is None:
                    continue
                if objective > best_objective + _GAIN * max(1.0, abs(best_objective)):
                    best, best_objective, improved = values, objective, True
            if not improved and width >= self.chunk_seconds:
                left = deadline - time.perf_counter()
                if left <= 0:
                    return status, best
                status, values, objective = self._run(best, left)
                if (
                    values is not None
                    and objective is not None
                    and objective > best_objective
                ):
                    return status, values
                return "FEASIBLE", best
            if not improved:
                width *= 2

    @staticmethod
    def _restore(
        changed: list[tuple[Variable, float, float]],
    ) -> None:
        # In reverse, so a variable changed twice gets its first bounds back.
        for variable, lower, upper in reversed(changed):
            variable.lower_bound, variable.upper_bound = lower, upper

    def _fix_outside(
        self,
        values: Mapping[Variable, float],
        begin: float,
        end: float,
    ) -> list[tuple[Variable, float, float]]:
        """Hold the solution ``values`` fixed outside arrivals ``[begin, end)``.

        Inside, candidates are free to be observed or not, in any order, but
        must arrive in the window. The tasks just before and after it, and
        fixed tasks in it, keep their times but may be reconnected.
        Transitions the window's times rule out are fixed off, so the solver
        gets a small model. An empty window holds everything observed as it
        is. Returns each changed variable's bounds, to restore.
        """
        tasks = self.tasks

        def observed(k: int) -> bool:
            return k not in self.present or values[self.present[k]] > _ON

        def arrives(k: int) -> float:
            return values[self.arrival[k]]

        inside = {
            k for k in range(1, len(tasks)) if observed(k) and begin <= arrives(k) < end
        }
        # Candidates not observed that could arrive in the window may join,
        # the highest ranked first, so the window's model stays small.
        joining = [
            k
            for k, task in enumerate(tasks)
            if k in self.present
            and not observed(k)
            and task.arrival[1] >= begin
            and task.arrival[0] < end
        ]
        free = {k for k in inside if k in self.present}
        if end > begin:
            free |= set(joining[:WINDOW_CANDIDATES])
        order = sorted((k for k in range(1, len(tasks)) if observed(k)), key=arrives)
        before = [k for k in order if arrives(k) < begin]
        after = [k for k in order if arrives(k) >= end]
        reconnect = inside | {before[-1] if before else 0, after[0] if after else 0}

        changed: list[tuple[Variable, float, float]] = []

        def limit(variable: Variable, lower: float, upper: float) -> None:
            changed.append((variable, variable.lower_bound, variable.upper_bound))
            variable.lower_bound, variable.upper_bound = lower, upper

        def fix(variable: Variable, value: float) -> None:
            # Within the variable's bounds, and whole if it must be, despite
            # the solver's rounding.
            value = min(max(value, variable.lower_bound), variable.upper_bound)
            if variable.integer:
                value = round(value)
            limit(variable, value, value)

        # Each open task's earliest and latest arrival in this window.
        arrival_range: dict[int, tuple[float, float]] = {0: (0.0, 0.0)}
        for k in range(1, len(tasks)):
            if k in free:
                low = max(float(tasks[k].arrival[0]), begin)
                high = min(float(tasks[k].arrival[1]), end)
                if low <= high:
                    limit(self.arrival[k], low, high)
                    arrival_range[k] = (low, high)
                    continue
            if k in self.present:
                fix(self.present[k], values[self.present[k]])
                fix(self.collection[k], values[self.collection[k]])
            if observed(k):
                fix(self.arrival[k], arrives(k))
                arrival_range[k] = (arrives(k), arrives(k))
                if k not in reconnect:
                    # Its slew comes from the same task as before.
                    start = (
                        self.slew_step[k]
                        if k in self.slew_step
                        else self.fixed_slew_start[k]
                    )
                    fix(start, values[start])
            else:
                arrival_range[k] = (
                    float(tasks[k].arrival[0]),
                    float(tasks[k].arrival[1]),
                )

        step = self.step
        open_tasks = free | reconnect
        for (i, j), x in self.arc.items():
            if i not in open_tasks or j not in open_tasks:
                # A task outside the window keeps its transitions.
                fix(x, values[x])
                continue
            if j == 0:
                continue
            # Ruled out if task i, arriving as early as it can here and
            # collecting as little as it can, still leaves no time to slew
            # to task j before j's latest arrival.
            leaving = tasks[i]
            ends = arrival_range[i][0] + leaving.duration + leaving.overhead
            if i in free:
                ends += leaving.collection[0]
            elif i in self.collection and observed(i):
                ends += values[self.collection[i]]
            earliest = -(-int(np.ceil(ends)) // step) * step
            if earliest + self._arc_slew(i, j) > arrival_range[j][1]:
                fix(x, 0.0)
        return changed

    def _chosen_snapshots(
        self, values: Mapping[Variable, float], origin_time: float
    ) -> list[_Snapshot]:
        """The snapshots observed in the solution ``values``, in arrival order."""
        chosen = sorted(
            (values[self.arrival[k]], k)
            for k, p in self.present.items()
            if values[p] > _ON
        )
        snapshots = []
        for _, k in chosen:
            task = self.tasks[k]
            obsid = task.obsid
            assert obsid is not None
            # Whole seconds within the snapshot's bounds, as CP-SAT chooses.
            seconds = float(
                min(
                    max(round(values[self.collection[k]]), task.collection[0]),
                    task.collection[1],
                )
            )
            release = None
            for n, span in enumerate(task.spans):
                if values[self.span_seconds[(k, n)]] > _ON:
                    slew = self.step * round(values[self.slew_step[k]])
                    release = origin_time + max(slew, _ceil(span.arrival[0], self.step))
            snapshots.append(
                _Snapshot(
                    obsid=obsid, seconds=seconds, release=release, visit=task.visit
                )
            )
        return snapshots


class MipScheduler(CpSatScheduler):
    """Plan chunk by chunk with a MIP solver, decoding each chunk exactly.

    Works as :class:`~conops.schedulers.CpSatScheduler` does, with each
    chunk's model solved by a mixed-integer programming solver instead of
    CP-SAT (see the module description for the model, where it differs from
    CP-SAT's, and the search). The plan returned is never worse than the
    priority-first plan.

    Takes the arguments of :class:`~conops.schedulers.CpSatScheduler`, with a
    longer ``chunk`` (3 hours) and more ``max_candidates`` (120) by default,
    as a window keeps each model small. ``solver_deterministic_time`` has no
    effect: a MIP search is limited by wall-clock time. ``workers`` has no
    effect either: SCIP runs on one thread, as its concurrent solvers can
    end a search without a result. Also:

    Args:
        solver: ``"scip"`` (the default) or ``"highs"``.
        window: Length of the time window re-optimized at a time, at first;
            None solves each chunk whole.
    """

    def __init__(
        self,
        config: MissionConfig,
        targets: Sequence[Pointing],
        begin: datetime,
        end: datetime,
        *,
        solver: str = "scip",
        window: timedelta | None = timedelta(minutes=20),
        chunk: timedelta = timedelta(hours=3),
        max_candidates: int = 120,
        **options: Any,
    ) -> None:
        super().__init__(
            config,
            targets,
            begin,
            end,
            chunk=chunk,
            max_candidates=max_candidates,
            **options,
        )
        if solver not in SOLVERS:
            raise ValueError(f"solver must be one of {', '.join(SOLVERS)}")
        if window is not None and window <= timedelta(0):
            raise ValueError("window must be positive")
        self.solver = solver
        self.window = window
        _require_mathopt()

    def _chunk_model(self, *args: Any, **kwargs: Any) -> Any:
        return _MipChunkModel(
            *args,
            solver=self.solver,
            window=None if self.window is None else self.window.total_seconds(),
            **kwargs,
        )


def _mathopt() -> Any:
    """OR-Tools' MathOpt, imported where it is used: it is optional."""
    from ortools.math_opt.python import mathopt

    return mathopt


def _require_mathopt() -> None:
    """Raise an ImportError that says how to install OR-Tools if its MathOpt
    is missing."""
    try:
        from ortools.math_opt.python import mathopt  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "MipScheduler needs OR-Tools (the ortools package); install it "
            'with pip install "coast-sim[cpsat]", or use LocalSearchScheduler'
        ) from exc
