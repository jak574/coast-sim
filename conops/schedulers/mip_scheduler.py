"""A planner that chooses what to observe, and roughly when, with a
mixed-integer program, and decodes the answer with the planner's exact rules.

:class:`MipScheduler` plans in the phases of a time-indexed scheduler.

**Selection.** The horizon is cut into slots, 15 minutes by default. For each
task (a request, or one visit of a request whose visits have windows) and each
slot a stay could begin in, there is a binary variable for each length the
stay may have: the task is observed from that slot for that long. The program
maximizes the value of the science selected, the planner's value of a second
of each task times the seconds collected, subject to:

* *One thing at a time.* Each slot is taken by at most one stay. A stay takes
  the slots of its science and those of the slew before it, at the slew a
  stay at that task usually needs: the median over the other tasks.
* *Visibility and placed blocks.* A stay begins only where the task may be
  entered and is visible, at the roll it would be observed at, for the whole
  stay, clear of ground passes, scheduled activities, locked entries and the
  observations of consecutive groups, and with room for the slew from the
  block before it.
* *Starts, deadlines and visit windows.* They are part of where a task may
  be entered. A visit is taken at most once, in its own window.
* *Exposure.* The stays of a task collect no more than it has left, and the
  visits of a request no more than the request has left.
* *Time budgets.* The tasks of a category or observation group with a time
  budget collect no more together than is left of it.
* *Cadence.* Two stays at a target with a cadence begin at least the cadence
  apart.
* *Recorders.* The science between contacts fits the room each recorder has,
  from the planner's own ledger, for every run of stretches between
  contacts.

**Order.** The stays selected are put in an order that shortens the slews: a
2-opt search that reverses a run of stays where that saves slew time and every
stay still fits where it may be observed.

**Decoding.** Each order is decoded with the exact placement rules of
:class:`~conops.schedulers.LocalSearchScheduler`, once with each stay held to
the time the program gave it and once packed from the start of the horizon.
Every snapshot is checked as that scheduler checks it: slews as the slew model
times them, the battery, the recorders, momentum and every constraint. A
snapshot that does not fit is left out.

**Filling.** The best decoded plan is kept if it scores higher than the plan
found without the program, local search then improves it for ``time_limit``
seconds, and the planner's final pass fills what idle time is left with the
science not selected.

The plan is therefore never worse than
:class:`~conops.schedulers.PriorityScheduler`'s, and executes as planned.

The program's own bound is on its model, which times slews approximately and
cuts time into slots. It is not a ceiling on what a plan can collect;
:attr:`~conops.schedulers.TimeNetworkScheduler.upper_bound_seconds` is.

The solver is SCIP, HiGHS or CBC, which come with OR-Tools (needs
``coast-sim[cpsat]``), Gurobi where OR-Tools finds a licensed installation,
or oxmip, through its own Python package.
"""

from __future__ import annotations

import importlib
import math
import time
from bisect import bisect_right
from collections.abc import Iterable, Sequence
from copy import copy
from datetime import datetime, timedelta
from typing import Any, NamedTuple, cast

import numpy as np
import numpy.typing as npt

from ..config import MissionConfig
from ..ditl.ditl_log import DITLLog
from ..targets import Plan, Pointing
from .bound import TimeNetwork, Visit
from .group_choices import LEFT_OUT, GroupChoices, _left_to_collect
from .local_search_scheduler import _Decoded, _Snapshot
from .priority_scheduler import ActivitySchedulingError
from .time_network_scheduler import TimeNetworkScheduler

_Array = npt.NDArray[np.float64]
_Ints = npt.NDArray[np.int64]

SOLVERS: tuple[str, ...] = ("scip", "highs", "cbc", "gurobi", "oxmip")
"""The solvers :class:`MipScheduler` can use."""

_GAP_PARAMETER = {
    "scip": "limits/gap = {gap}",
    "cbc": "ratioGap {gap}",
    "gurobi": "MIPGap {gap}",
}
"""How each solver is given its relative gap. OR-Tools gives HiGHS none: it
stops at its own gap or the time limit."""

_HINTED = ("scip", "gurobi")
"""The solvers OR-Tools gives a plan to start from. HiGHS through OR-Tools
fails on one."""

_EPSILON = 1e-6

_FILLS = 0.5
"""The share of the fastest task's rate at which a task counts as one that
fills a recorder, where a unit of downlink is priced."""

_EARLY = 1e-3
"""The share of a stay's value it loses by beginning at the end of the
horizon and not its start: between equal plans, the earlier science."""

_REVERSAL_REACH = 30
"""The longest run of stays the ordering reverses."""

_SHORTEST_TOUR = 4
"""The fewest stays an order has for a reversal to change its slews."""

_ORDER = 0.05
"""The share of its value above the least merit wanting time that science
which can wait keeps in the program of a run that goes on."""

_CHOSEN = 0.5
"""The value above which the solver's binary variable counts as chosen."""


def _oxmip() -> Any:
    """The oxmip solver's Python package, imported when a plan is built."""
    try:
        oxmip = importlib.import_module("oxmip")
    except ImportError as error:  # pragma: no cover - optional dependency
        raise ImportError(
            "the oxmip solver needs the oxmip Python package, built from "
            "the pyoxmip directory of an oxmip checkout"
        ) from error
    return oxmip


def _pywraplp() -> Any:
    """OR-Tools' linear solver wrapper, imported when a plan is built."""
    try:
        from ortools.linear_solver import pywraplp  # type: ignore[import-untyped]
    except ImportError as error:  # pragma: no cover - optional dependency
        raise ImportError(
            "MipScheduler needs OR-Tools: install coast-sim[cpsat]"
        ) from error
    return pywraplp


class _Row:
    """One row of a program: its bounds and the coefficient of each
    variable in it."""

    __slots__ = ("lower", "terms", "upper")

    def __init__(self, lower: float, upper: float) -> None:
        self.lower = lower
        self.upper = upper
        self.terms: dict[int, float] = {}

    def __setitem__(self, variable: int, coefficient: float) -> None:
        self.terms[variable] = coefficient


class _Model:
    """A program to maximize, held as data so that any of the solvers can
    be given it. A variable is its place in the program."""

    def __init__(self) -> None:
        self.lower: list[float] = []
        self.upper: list[float] = []
        self.whole: list[bool] = []
        self.cost: dict[int, float] = {}
        self.rows: list[_Row] = []

    def binary(self) -> int:
        return self._variable(0.0, 1.0, True)

    def number(self, lower: float, upper: float) -> int:
        return self._variable(lower, upper, False)

    def _variable(self, lower: float, upper: float, whole: bool) -> int:
        self.lower.append(lower)
        self.upper.append(upper)
        self.whole.append(whole)
        return len(self.lower) - 1

    def row(self, lower: float, upper: float) -> _Row:
        row = _Row(lower, upper)
        self.rows.append(row)
        return row

    def solve(
        self,
        solver: str,
        *,
        time_limit: float,
        gap: float,
        workers: int,
        start: Sequence[int],
        verbose: bool,
    ) -> tuple[str, list[float], float, float]:
        """The solver's status, the value of each variable, the objective
        and the solver's bound on it. ``start`` are the binary variables
        that are 1 in a plan to start from."""
        solve = self._with_oxmip if solver == "oxmip" else self._with_or_tools
        return solve(solver, time_limit, gap, workers, start, verbose)

    def _with_or_tools(
        self,
        solver: str,
        time_limit: float,
        gap: float,
        workers: int,
        start: Sequence[int],
        verbose: bool,
    ) -> tuple[str, list[float], float, float]:
        pywraplp = _pywraplp()
        model = pywraplp.Solver.CreateSolver(solver.upper())
        if model is None:
            raise ValueError(f"the {solver} solver is not available in OR-Tools")
        if verbose:
            model.EnableOutput()
        else:
            model.SuppressOutput()
        if time_limit > 0:
            model.SetTimeLimit(int(round(time_limit * 1000)))
        if workers > 0:
            model.SetNumThreads(workers)
        parameter = _GAP_PARAMETER.get(solver)
        if parameter is not None and gap >= 0:
            model.SetSolverSpecificParametersAsString(parameter.format(gap=gap))
        infinity = model.infinity()

        def bounded(value: float) -> float:
            return float(max(-infinity, min(infinity, value)))

        variables = [
            model.BoolVar("")
            if whole
            else model.NumVar(bounded(lower), bounded(upper), "")
            for lower, upper, whole in zip(self.lower, self.upper, self.whole)
        ]
        objective = model.Objective()
        objective.SetMaximization()
        for variable, cost in self.cost.items():
            objective.SetCoefficient(variables[variable], cost)
        for row in self.rows:
            if not row.terms:
                continue
            constraint = model.Constraint(bounded(row.lower), bounded(row.upper))
            for variable, coefficient in row.terms.items():
                constraint.SetCoefficient(variables[variable], coefficient)
        if start and solver in _HINTED:
            ones = set(start)
            binaries = [n for n, whole in enumerate(self.whole) if whole]
            model.SetHint(
                [variables[n] for n in binaries],
                [1.0 if n in ones else 0.0 for n in binaries],
            )
        code = model.Solve()
        status = {
            pywraplp.Solver.OPTIMAL: "optimal",
            pywraplp.Solver.FEASIBLE: "feasible",
            pywraplp.Solver.INFEASIBLE: "infeasible",
            pywraplp.Solver.UNBOUNDED: "unbounded",
            pywraplp.Solver.ABNORMAL: "abnormal",
            pywraplp.Solver.NOT_SOLVED: "not solved",
            pywraplp.Solver.MODEL_INVALID: "invalid",
        }.get(code, "unknown")
        if status not in ("optimal", "feasible"):
            return status, [0.0] * len(variables), 0.0, 0.0
        value = float(objective.Value())
        try:
            bound = float(objective.BestBound())
        except Exception:  # pragma: no cover - a solver without a bound
            bound = value
        return status, [v.solution_value() for v in variables], value, bound

    def _with_oxmip(
        self,
        solver: str,
        time_limit: float,
        gap: float,
        workers: int,
        start: Sequence[int],
        verbose: bool,
    ) -> tuple[str, list[float], float, float]:
        oxmip = _oxmip()
        grb = oxmip.GRB
        model = oxmip.Model("selection")
        model.Params.OutputFlag = 1 if verbose else 0
        if time_limit > 0:
            model.Params.TimeLimit = time_limit
        if gap >= 0:
            model.Params.MIPGap = gap
        if workers > 0:
            model.Params.Threads = workers
        variables = [
            model.addVar(
                lb=max(lower, -grb.INFINITY),
                ub=min(upper, grb.INFINITY),
                obj=self.cost.get(n, 0.0),
                vtype=grb.BINARY if whole else grb.CONTINUOUS,
            )
            for n, (lower, upper, whole) in enumerate(
                zip(self.lower, self.upper, self.whole)
            )
        ]
        model.ModelSense = grb.MAXIMIZE
        for row in self.rows:
            if not row.terms:
                continue
            expression = oxmip.LinExpr(
                list(row.terms.values()), [variables[n] for n in row.terms]
            )
            # A lower bound nothing can go under is left out.
            least = sum(
                coefficient * (self.lower[n] if coefficient > 0 else self.upper[n])
                for n, coefficient in row.terms.items()
            )
            if row.lower <= least:
                model.addLConstr(expression, grb.LESS_EQUAL, row.upper)
            else:
                model.addRange(expression, row.lower, row.upper)
        if start:
            ones = set(start)
            for n, whole in enumerate(self.whole):
                if whole:
                    variables[n].Start = 1.0 if n in ones else 0.0
        model.optimize()
        if model.SolCount < 1:
            status = "infeasible" if model.Status == grb.INFEASIBLE else "not solved"
            return status, [0.0] * len(variables), 0.0, 0.0
        status = "optimal" if model.Status == grb.OPTIMAL else "feasible"
        values = [float(x) for x in model.getAttr("X", variables)]
        return status, values, float(model.ObjVal), float(model.ObjBound)


class Stay(NamedTuple):
    """One stay the program selects."""

    task: int
    """The task's place in the network."""
    begins: int
    """The step its science begins in."""
    steps: int
    """The steps its science lasts."""
    lead: int
    """The steps before it its slew is given."""
    seconds: float
    """Science it collects."""


class Reservation(NamedTuple):
    """A run of observations the program places whole or not at all: a
    consecutive group."""

    name: str
    seconds: float
    """What the run takes, without the slews between its observations."""
    pointings: int
    """How many observations it has: each is given the usual slew."""
    worth: float
    """The value of the science of the whole run."""
    lead: float = 0.0
    """Seconds left free before its first observation, for the slew to it
    from whatever comes before."""


class Solution(NamedTuple):
    """What the solver returned for one selection program."""

    status: str
    """``optimal``, ``feasible``, or the solver's word for finding no plan."""
    objective: float
    """The value of the stays selected, in the program's own terms."""
    bound: float
    """The most the program could select, as far as the solver proved."""
    variables: int
    constraints: int
    seconds: float
    """Wall-clock time building and solving the program."""
    stays: list[Stay]
    reserved: dict[str, int] = {}
    """The step each reservation selected begins in, by its name."""
    downlink: float = 0.0
    """The share of ``objective`` given for data downlinked inside the
    horizon (``downlink_weight``); 0 where the program gives none."""

    @property
    def gap(self) -> float:
        """The share of the bound the selection is short of it."""
        if self.bound <= 0:
            return 0.0
        return max(0.0, 1.0 - self.objective / self.bound)


class SelectionProgram:
    """The time-indexed program over a :class:`TimeNetwork` built for a
    plan (see the module's description).

    Args:
        network: The network, built with ``planned=True``.
        slot_seconds: The length of a slot; rounded to whole steps.
        idle_weight: Value added for each second of science selected,
            whatever its task, so that time is filled.
        downlink_weight: What the program is given for the data the
            contacts of the horizon take off each recorder, so that a
            contact is not left with an empty recorder while science that
            fills it waits: the value of a unit of data downlinked, as a
            share of the median merit a unit of data carries among the
            tasks that fill the recorder at least half as fast as the
            fastest. 0 holds each recorder to its limit and values nothing
            else of it.
        slew_share: Which of the slews into a task, from each other task,
            a stay at it is given time for whatever comes before it: 0 the
            shortest, 0.5 the median, 1 the longest.
        reservations: Runs the program places whole, at most once each,
            from any slot. One that runs past the end of the horizon is
            worth the share of it inside.
        worth: What a second of each task is worth in the objective, in
            place of the planner's value of it.
    """

    def __init__(
        self,
        network: TimeNetwork,
        *,
        slot_seconds: float = 900.0,
        idle_weight: float = 0.0,
        slew_share: float = 0.25,
        reservations: Sequence[Reservation] = (),
        worth: _Array | None = None,
        downlink_weight: float = 0.0,
    ) -> None:
        self.network = network
        self.downlink_weight = downlink_weight
        self.worth: _Array = network.value if worth is None else worth
        self.reservations = tuple(reservations)
        self.slew_share = slew_share
        self.per_slot = max(1, int(round(slot_seconds / network.step)))
        """Steps in a slot."""
        self.slots = int(np.ceil(network.steps / self.per_slot))
        self.idle_weight = idle_weight
        step = network.step
        full = network.usable >= step - _EPSILON
        # Whole usable steps in a row from each step, by [step, task].
        run = np.zeros((network.steps + 1, network.count), dtype=np.int64)
        for t in range(network.steps - 1, -1, -1):
            run[t] = np.where(full[t], run[t + 1] + 1, 0)
        self.run: _Ints = run
        # The last busy step before each step, or -1.
        before = np.full(network.steps + 1, -1, dtype=np.int64)
        for t in range(network.steps):
            before[t + 1] = t if network.busy[t] else before[t]
        self._busy_before: _Ints = before
        self.lead: _Ints = self._usual_leads()
        """Steps of slew a stay at each task is given."""
        self.options: list[list[Stay]] = [
            self._stays_of(k) for k in range(network.count)
        ]
        """Every stay each task may have."""
        closing = self._closing_slots()
        for k, stays in enumerate(self.options):
            stays += self._stays_before(k, stays, closing)

    def _usual_leads(self) -> _Ints:
        network = self.network
        count = network.count
        leads = np.zeros(count, dtype=np.int64)
        for k in range(count):
            others = np.delete(network.slews[:count, k], k)
            if not len(others):
                others = network.slews[count:, k]
            usual = float(np.quantile(others, self.slew_share)) if len(others) else 0.0
            leads[k] = int(np.ceil(usual / network.step - _EPSILON))
        return leads

    def _lengths(self, k: int) -> list[float]:
        """The science a stay at the task may collect, before visibility:
        all it has left, one longest snapshot, and what is left over after
        whole longest snapshots."""
        network = self.network
        limit, cap = float(network.limits[k]), float(network.cap[k])
        least, most = float(network.shortest[k]), float(network.longest[k])
        if cap < limit - _EPSILON or network.occupancy[k] > least + _EPSILON:
            # One stay is one visit, or one sequence.
            return [cap]
        lengths = {limit}
        if 0 < most < limit - _EPSILON:
            lengths.add(most)
            rest = limit - np.floor(limit / most + _EPSILON) * most
            if rest >= least - _EPSILON and rest > _EPSILON:
                lengths.add(float(rest))
        return sorted(lengths, reverse=True)

    def _starts_of(self, k: int, lengths: Sequence[float]) -> list[int]:
        """The steps a stay at the task may begin in: the first of every
        slot, and in each stretch the task is visible for, the first step
        it can be reached in from the block before and the last step each
        length still fits from. A stay that fits its stretch one way only
        is then among them."""
        network = self.network
        step, steps, count = network.step, network.steps, network.count
        gain = float(network.yields[k])
        if network.occupancy[k] > network.shortest[k] + _EPSILON:
            lasts = {int(np.ceil(network.occupancy[k] / step - _EPSILON))}
        else:
            lasts = {int(np.ceil(s / gain / step - _EPSILON)) for s in lengths}
        starts = set(range(0, steps, self.per_slot))
        opens = 0
        while opens < steps:
            visible = int(self.run[opens, k])
            if not visible:
                opens += 1
                continue
            closes = opens + visible
            last_busy = int(self._busy_before[opens])
            origin = int(network.origin_at[min(last_busy + 1, steps - 1)])
            needed = float(network.slews[count + origin, k])
            first = max(opens, last_busy + 1 + int(np.ceil(needed / step - _EPSILON)))
            while first < closes and not network.enter[first, k]:
                first += 1
            if first < closes:
                starts.add(first)
            starts.update(closes - n for n in lasts if closes - n >= opens)
            opens = closes
        return sorted(starts)

    def _stays_of(self, k: int) -> list[Stay]:
        network = self.network
        step, steps, count = network.step, network.steps, network.count
        if network.limits[k] < network.shortest[k] - _EPSILON:
            return []
        gain = float(network.yields[k])
        least = float(network.shortest[k])
        sequence = network.occupancy[k] > least + _EPSILON
        lengths = self._lengths(k)
        usual = int(self.lead[k])
        stays: list[Stay] = []
        left, closes, divisible = float(network.limits[k]), 0, self._divisible(k)
        for a in self._starts_of(k, lengths):
            if not network.enter[a, k] or not self.run[a, k]:
                continue
            # The slew: the usual one, or what the block before leaves room
            # for where that is enough to come from the block.
            last_busy = int(self._busy_before[a])
            room = a - (last_busy + 1)
            origin = int(network.origin_at[min(last_busy + 1, steps - 1)])
            needed = float(network.slews[count + origin, k])
            if room < int(np.ceil(needed / step - _EPSILON)):
                continue
            lead = min(usual, room)
            if not network.startable[max(0, a - lead), k]:
                continue
            visible = int(self.run[a, k])
            taken: set[int] = set()
            for seconds in lengths:
                if sequence:
                    lasts = int(np.ceil(network.occupancy[k] / step - _EPSILON))
                else:
                    lasts = int(np.ceil(seconds / gain / step - _EPSILON))
                # What the task is visible for: in whole slots, and all of it.
                fitted = [(lasts, seconds)]
                if lasts > visible:
                    if sequence:
                        continue
                    slots = visible // self.per_slot * self.per_slot
                    fitted = [(slots, slots * step * gain), self._fitted(k, visible)]
                for lasts, collected in fitted:
                    collected = min(seconds, collected)
                    if lasts < 1 or lasts in taken or collected < least - _EPSILON:
                        continue
                    taken.add(lasts)
                    stays.append(Stay(k, a, lasts, lead, float(collected)))
            if a >= closes and divisible:
                # The first stay of a stretch the task is visible for: what
                # is left once the stretches before it are filled.
                closes = a + visible
                filled = self._fitted(k, visible)[1]
                lasts = int(np.ceil(left / gain / step - _EPSILON))
                if left > filled + _EPSILON:
                    left -= filled
                    divisible = left >= least - _EPSILON
                else:
                    divisible = False
                    if lasts not in taken:
                        stays.append(Stay(k, a, lasts, lead, float(left)))
        return stays

    def _closing_slots(self) -> list[tuple[int, int]]:
        """Where a task has a last step to begin in while it stays visible,
        a deadline: the first slot the latest stay it may begin by then
        takes, slew included, with the task. A stay of another task that
        ends before that slot leaves the program room for it."""
        network = self.network
        closing: set[tuple[int, int]] = set()
        for k, stays in enumerate(self.options):
            begins = sorted({stay.begins for stay in stays})
            last = network.enter[:-1, k] & ~network.enter[1:, k]
            for step in np.flatnonzero(last & (network.usable[1:, k] > 0)):
                at = bisect_right(begins, int(step)) - 1
                if at < 0 or not network.enter[begins[at] : step + 1, k].all():
                    continue
                closing.add(
                    (
                        min(
                            self._slots_of(stay).start
                            for stay in stays
                            if stay.begins == begins[at]
                        ),
                        k,
                    )
                )
        return sorted(closing)

    def _stays_before(
        self, k: int, stays: Sequence[Stay], closing: Sequence[tuple[int, int]]
    ) -> list[Stay]:
        """The stays of the task cut short to end where the slot of another
        task's deadline begins (see :meth:`_closing_slots`), for each of
        ``stays`` that would run into that slot. None for a task whose
        stays have one length."""
        if not self._divisible(k):
            return []
        slots = sorted({slot for slot, task in closing if task != k})
        longest: dict[int, Stay] = {}
        taken: set[tuple[int, int]] = set()
        for stay in stays:
            taken.add((stay.begins, stay.steps))
            if stay.steps > longest.setdefault(stay.begins, stay).steps:
                longest[stay.begins] = stay
        shorter: list[Stay] = []
        for a, stay in longest.items():
            first = bisect_right(slots, a // self.per_slot)
            for slot in slots[first:]:
                if slot * self.per_slot - a >= stay.steps:
                    break
                lasts, collected = self._fitted(k, slot * self.per_slot - a)
                if lasts < 1 or (a, lasts) in taken:
                    continue
                taken.add((a, lasts))
                shorter.append(Stay(k, a, lasts, stay.lead, float(collected)))
        return shorter

    def _fitted(self, k: int, steps: int) -> tuple[int, float]:
        """The longest stay at the task that fits ``steps`` steps, as the
        steps it lasts and the science it collects: the snapshots it is cut
        into, with the time between one snapshot and the next at the same
        target taken out. Zero of both where no snapshot fits."""
        network = self.network
        step, gain = network.step, float(network.yields[k])
        # A snapshot begins on a step, after the one before it has ended.
        between = max(1, int(np.ceil(network.slews[k, k] / step - _EPSILON)))
        longest = float(network.longest[k])
        pieces, seconds = 1, steps * step * gain
        while longest > 0 and seconds > pieces * longest + _EPSILON:
            seconds = max(pieces * longest, (steps - pieces * between) * step * gain)
            pieces += 1
        seconds = min(seconds, float(network.cap[k]))
        if seconds < network.shortest[k] - _EPSILON:
            return 0, 0.0
        asked = Visit(network.obsids[k], seconds, 0.0, network.visits[k])
        snapshots = network.snapshots(asked)
        seconds = float(sum(snapshots))
        lasts = int(np.ceil(seconds / gain / step - _EPSILON))
        return min(steps, lasts + (len(snapshots) - 1) * between), seconds

    def _divisible(self, k: int) -> bool:
        """Whether the task's exposure may be collected in stays of any
        length from its shortest snapshot: not one visit or one sequence to
        a stay."""
        network = self.network
        return bool(
            network.cap[k] >= network.limits[k] - _EPSILON
            and network.occupancy[k] <= network.shortest[k] + _EPSILON
        )

    def _slots_of(self, stay: Stay) -> range:
        """The slots a stay takes: those of its science, to the nearest
        slot, and those of its slew before them."""
        first = stay.begins // self.per_slot
        science = max(1, int(round(stay.steps / self.per_slot)))
        whole = max(science, int(round((stay.lead + stay.steps) / self.per_slot)))
        return range(
            max(0, first - (whole - science)), min(self.slots, first + science)
        )

    def _science_slots(self, stay: Stay) -> tuple[int, int]:
        """The slot a stay's science begins in, and how many it takes."""
        return (
            stay.begins // self.per_slot,
            max(1, int(round(stay.steps / self.per_slot))),
        )

    def _after(self, stay: Stay, task: int) -> int:
        """The slots after a stay's science that the slew from it to
        ``task`` takes."""
        slew = int(np.ceil(self.network.slews[stay.task, task] / self.network.step))
        science = self._science_slots(stay)[1]
        return max(0, int(round((stay.steps + slew) / self.per_slot)) - science)

    def short_slews(self, order: Sequence[Stay]) -> set[tuple[int, int]]:
        """The pairs of tasks whose stays follow one another in ``order``,
        in time, sooner than the slew between them."""
        short: set[tuple[int, int]] = set()
        ordered = sorted(order, key=lambda stay: stay.begins)
        for before, after in zip(ordered, ordered[1:]):
            first, science = self._science_slots(before)
            begins = self._science_slots(after)[0]
            if begins - (first + science) < self._after(before, after.task):
                short.add((before.task, after.task))
        return short

    def _downlink_price(self, store: Any, tasks: Sequence[int]) -> float:
        """What a unit of ``store`` downlinked inside the horizon is worth
        to the program: ``downlink_weight`` of the median merit a unit of
        data carries, among ``tasks`` that fill the store at least half as
        fast as the fastest of them."""
        if self.downlink_weight <= 0:
            return 0.0
        rate = np.clip(store.rate[0, list(tasks)], 0.0, None)
        fills = rate >= _FILLS * max(float(rate.max()), _EPSILON)
        if not fills.any() or float(rate.max()) <= _EPSILON:
            return 0.0
        carried = np.asarray(self.worth)[list(tasks)][fills] / rate[fills]
        return self.downlink_weight * float(np.median(carried))

    def _store_terms(self, stay: Stay) -> list[tuple[int, int, float]]:
        """What a stay adds to each hard store, as ``(store, segment,
        amount)``."""
        network = self.network
        terms: list[tuple[int, int, float]] = []
        k = stay.task
        during = np.arange(stay.begins, min(network.steps, stay.begins + stay.steps))
        if not len(during):
            return terms
        asked = Visit(network.obsids[k], stay.seconds, 0.0, network.visits[k])
        pieces = len(network.snapshots(asked))
        for n, store in enumerate(network.stores):
            if not store.hard:
                continue
            segments = store.segment[during]
            each = stay.seconds / len(during)
            for segment in np.unique(segments):
                amount = (
                    float(store.rate[segment, k])
                    * each
                    * float(np.count_nonzero(segments == segment))
                )
                if segment == segments[0]:
                    amount += float(store.each[k]) * pieces
                if abs(amount) > _EPSILON:
                    terms.append((n, int(segment), amount))
        return terms

    def solve(
        self,
        *,
        solver: str = "scip",
        time_limit: float = 60.0,
        gap: float = 0.05,
        workers: int = 0,
        hint: Sequence[tuple[int, int | None, float]] = (),
        pairs: Iterable[tuple[int, int]] = (),
        verbose: bool = False,
    ) -> Solution:
        """Build the program and solve it.

        ``hint`` is a plan to start the solver from: for each observation,
        its obsid, its visit and when its science begins. ``pairs`` are
        the tasks timed exactly: for ``(a, b)``, no stay at ``b`` begins
        sooner after a stay at ``a`` than the slew from ``a`` to ``b``.
        """
        started = time.perf_counter()
        if solver not in SOLVERS:
            raise ValueError(f"solver must be one of {', '.join(SOLVERS)}")
        network = self.network
        model = _Model()

        stays = [stay for options in self.options for stay in options]
        chosen = [model.binary() for _ in stays]
        horizon = max(1, network.steps)
        for stay, var in zip(stays, chosen):
            worth = float(self.worth[stay.task]) + self.idle_weight
            early = 1.0 - _EARLY * stay.begins / horizon
            model.cost[var] = worth * stay.seconds * early

        # One thing at a time.
        packing = [model.row(0.0, 1.0) for _ in range(self.slots)]
        for stay, var in zip(stays, chosen):
            for slot in self._slots_of(stay):
                packing[slot][var] = 1.0

        # Exposure, and one stay for each visit.
        by_task: dict[int, list[int]] = {}
        for n, stay in enumerate(stays):
            by_task.setdefault(stay.task, []).append(n)
        for k, members in by_task.items():
            limit = float(network.limits[k])
            row = model.row(0.0, limit + _EPSILON)
            for n in members:
                row[chosen[n]] = stays[n].seconds
            if network.visits[k] is not None:
                once = model.row(0.0, 1.0)
                for n in members:
                    once[chosen[n]] = 1.0

        # Time budgets, and what the visits of a request share.
        for members_of, budget in zip(network.pools, network.pool_limits):
            row = model.row(0.0, float(budget) + _EPSILON)
            for n, stay in enumerate(stays):
                if members_of[stay.task] > 0:
                    row[chosen[n]] = stay.seconds

        # Cadence: of the stays that begin within one cadence, one.
        for k, members in by_task.items():
            apart = int(np.ceil(network.cadence[k] / network.step - _EPSILON))
            if apart <= self.per_slot:
                continue
            begins = sorted({stays[n].begins for n in members})
            covered = -1
            for first in begins:
                within = [
                    n for n in members if first <= stays[n].begins < first + apart
                ]
                last = max(stays[n].begins for n in within)
                if last <= covered or last == first:
                    # Inside the window before it, or one start alone.
                    continue
                covered = last
                row = model.row(0.0, 1.0)
                for n in within:
                    row[chosen[n]] = 1.0

        # Recorders: every run of segments holds what it has room for.
        paid: dict[int, float] = {}
        final: list[tuple[int, float]] = []
        adds: dict[tuple[int, int], dict[int, float]] = {}
        for n, stay in enumerate(stays):
            for which, segment, amount in self._store_terms(stay):
                adds.setdefault((which, segment), {})[n] = amount
        for s, store in enumerate(network.stores):
            if not store.hard or not by_task:
                continue
            segments = store.room.shape[0]
            # The most one thing at a time can add in each segment: the
            # fastest task throughout, and its shortest snapshots.
            lasts = np.bincount(store.segment, minlength=segments) * network.step
            tasks = sorted(by_task)
            shortest = max(network.step, float(network.shortest[tasks].min()))
            fastest = np.clip(store.rate[:, tasks], 0.0, None).max(axis=1)
            dearest = max(0.0, float(store.each[tasks].max()))
            most = [
                float(fastest[g] * lasts[g] + dearest * (lasts[g] / shortest + 1))
                for g in range(segments)
            ]
            room = store.room
            running = np.cumsum(most)
            before = np.concatenate([[0.0], running])
            could = running[None, :] - before[:-1, None]
            upper = np.triu(np.ones((segments, segments), dtype=bool))
            binds = bool((upper & np.isfinite(room) & (could > room + _EPSILON)).any())
            price = self._downlink_price(store, tasks)
            if not binds and price <= 0:
                # Nothing the horizon can hold fills it.
                continue
            # What each segment's contact and fixed data change the room by.
            base = np.diag(room).copy()
            change = np.zeros(segments)
            for g in range(1, segments):
                change[g] = room[g - 1, g] - room[g - 1, g - 1]
            expected = base[:, None] + (
                np.cumsum(change)[None, :] - np.cumsum(change)[:, None]
            )
            additive = bool(
                np.isfinite(room[upper]).all()
                and np.allclose(room[upper], expected[upper], rtol=1e-9, atol=1e-6)
            )
            if additive:
                # A level that science raises and contacts lower: over[g] is
                # how far the fullest run of segments ending in g is above
                # its room, and is never above zero.
                over = [model.number(-math.inf, 0.0) for _ in range(segments)]
                for g in range(segments):
                    alone = model.row(-math.inf, float(base[g]))
                    alone[over[g]] = -1.0
                    for n, amount in adds.get((s, g), {}).items():
                        alone[chosen[n]] = amount
                    if g == 0:
                        continue
                    carried = model.row(-math.inf, float(change[g]))
                    carried[over[g]] = -1.0
                    carried[over[g - 1]] = 1.0
                    for n, amount in adds.get((s, g), {}).items():
                        carried[chosen[n]] = amount
                if price > 0:
                    # What the contacts take off inside the horizon: all
                    # the science adds, less what is left on at the end,
                    # which is the room left then (-over) but for a
                    # constant. Maximizing it holds each over[g] to the
                    # level itself.
                    model.cost[over[-1]] = -price
                    for g in range(segments):
                        for n, amount in adds.get((s, g), {}).items():
                            model.cost[chosen[n]] += price * amount
                            paid[n] = paid.get(n, 0.0) + price * amount
                    final.append((over[-1], price))
                continue
            if not binds:
                continue
            for i in range(segments):
                total: dict[int, float] = {}
                for j in range(i, segments):
                    for n, amount in adds.get((s, j), {}).items():
                        total[n] = total.get(n, 0.0) + amount
                    if (
                        not np.isfinite(room[i, j])
                        or could[i, j] <= room[i, j] + _EPSILON
                    ):
                        continue
                    row = model.row(-math.inf, float(room[i, j]))
                    for n, amount in total.items():
                        row[chosen[n]] = amount

        # Slews timed exactly: in no slot both a stay at the first task, or
        # the slew from it to the second, and the science of the second.
        for a, b in sorted(set(pairs)):
            sides: dict[int, tuple[list[int], list[int]]] = {}
            for n in by_task.get(a, []):
                first, science = self._science_slots(stays[n])
                for slot in range(first, first + science + self._after(stays[n], b)):
                    sides.setdefault(slot, ([], []))[0].append(n)
            for n in by_task.get(b, []):
                first, science = self._science_slots(stays[n])
                for slot in range(first, first + science):
                    sides.setdefault(slot, ([], []))[1].append(n)
            for slot, (leaving, arriving) in sides.items():
                if not leaving or not arriving or slot >= self.slots:
                    continue
                row = model.row(0.0, 1.0)
                for n in {*leaving, *arriving}:
                    row[chosen[n]] = 1.0

        # Reservations: each whole, from one slot, at most once.
        usual = int(np.median(self.lead)) if len(self.lead) else 0
        runs: list[tuple[str, int, Any]] = []
        for reservation in self.reservations:
            taken = int(np.ceil(reservation.seconds / network.step - _EPSILON))
            taken += reservation.pointings * usual
            taken += int(np.ceil(reservation.lead / network.step - _EPSILON))
            slots = max(1, int(np.ceil(taken / self.per_slot)))
            once = model.row(0.0, 1.0)
            for first in range(self.slots):
                inside = min(self.slots, first + slots) - first
                var = model.binary()
                early = 1.0 - _EARLY * first / max(1, self.slots)
                model.cost[var] = reservation.worth * inside / slots * early
                once[var] = 1.0
                for slot in range(first, first + inside):
                    packing[slot][var] = 1.0
                runs.append((reservation.name, first * self.per_slot, var))

        hinted = self._hinted(stays, hint) if hint else set()
        start = [chosen[n] for n in sorted(hinted)]
        status, values, value, bound = model.solve(
            solver,
            time_limit=time_limit,
            gap=gap,
            workers=workers,
            start=start,
            verbose=verbose,
        )
        solved = status in ("optimal", "feasible")
        selected = [
            stay for stay, var in zip(stays, chosen) if solved and values[var] > _CHOSEN
        ]
        downlink = 0.0
        if solved and final:
            downlink = sum(
                paid.get(n, 0.0)
                for n, var in enumerate(chosen)
                if values[var] > _CHOSEN
            ) - sum(price * values[var] for var, price in final)
        return Solution(
            status=status,
            objective=value,
            bound=bound,
            variables=len(model.lower),
            constraints=sum(1 for row in model.rows if row.terms),
            seconds=time.perf_counter() - started,
            stays=sorted(selected, key=lambda stay: stay.begins),
            reserved={
                name: begins
                for name, begins, var in runs
                if solved and values[var] > _CHOSEN
            },
            downlink=downlink,
        )

    def _hinted(
        self, stays: Sequence[Stay], hint: Sequence[tuple[int, int | None, float]]
    ) -> set[int]:
        """The stay nearest each observation of a plan, with no two in the
        same slot."""
        network = self.network
        index: dict[tuple[int, int | None], list[int]] = {}
        for n, stay in enumerate(stays):
            key = (network.obsids[stay.task], network.visits[stay.task])
            index.setdefault(key, []).append(n)
        used: set[int] = set()
        hinted: set[int] = set()
        left = network.limits.copy()
        pools = network.pool_limits.copy()
        seen: set[int] = set()
        for obsid, visit, begins in sorted(hint, key=lambda item: item[2]):
            at = (begins - network.start) / network.step
            options = index.get((obsid, visit)) or index.get((obsid, None)) or []
            for n in sorted(options, key=lambda n: abs(stays[n].begins - at)):
                stay = stays[n]
                k = stay.task
                once = network.visits[k] is not None or network.cadence[k] > 0
                slots = set(self._slots_of(stay))
                if (
                    slots & used
                    or stay.seconds > left[k] + _EPSILON
                    or (once and k in seen)
                    or (network.pools[:, k] * stay.seconds > pools + _EPSILON).any()
                ):
                    continue
                used |= slots
                left[k] -= stay.seconds
                pools -= network.pools[:, k] * stay.seconds
                seen.add(k)
                hinted.add(n)
                break
        return hinted

    # ── The order ────────────────────────────────────────────────────────

    def _begin_after(self, stay: Stay, arrives: int) -> int | None:
        """The first step at or after ``arrives`` the stay's science can
        begin in and last, or None."""
        network = self.network
        k = stay.task
        for t in range(max(0, arrives), network.steps - stay.steps + 1):
            if network.enter[t, k] and self.run[t, k] >= stay.steps:
                return t
        return None

    def timed(self, order: Sequence[Stay]) -> list[tuple[Stay, int, int]] | None:
        """Each stay of ``order`` with the step its slew starts in and the
        step its science begins in, packed from the start of the horizon;
        None where one of them cannot be observed in that order."""
        network = self.network
        count, step = network.count, network.step
        at, previous = 0, None
        placed: list[tuple[Stay, int, int]] = []
        for stay in order:
            origin = count + int(network.origin_at[min(at, network.steps - 1)])
            source = origin if previous is None else previous
            slew = int(np.ceil(network.slews[source, stay.task] / step - _EPSILON))
            begins = self._begin_after(stay, at + slew)
            if begins is None:
                return None
            placed.append((stay, begins - slew, begins))
            at, previous = begins + stay.steps, stay.task
        return placed

    def lengthened(self, order: Sequence[Stay]) -> list[Stay]:
        """``order``, a selection in the order of its times, with each stay
        as long as its place allows.

        The program offers a stay at set lengths and gives each one whole
        slots. A stay it selects can therefore end before the task stops
        being visible, before the slew to the next placed block has to
        start, or before the slew to the next stay of another task has to
        start, where the program put that stay. Here a stay runs on to the
        first of those times. Stays of one task that follow one another in
        one stretch the task is visible for become one stay from the first
        of them, since the slots the program gave them can overlap.

        A stay is given no more science than fits its time in snapshots
        (see :meth:`_fitted`), and no more than was selected for it plus
        what its task, and each time budget the task counts against, has
        left once the whole selection is counted. The last stay of a task
        may also collect what the stays of the task before it were selected
        for: the decoder gives it only the part of that they did not
        collect. A sequence, and a stay that is one visit, keep their
        lengths."""
        network = self.network
        step, steps = network.step, network.steps
        left = network.limits.astype(np.float64)
        pools = network.pool_limits.astype(np.float64)
        for stay in order:
            left[stay.task] -= stay.seconds
            pools -= network.pools[:, stay.task] * stay.seconds
        last = {stay.task: n for n, stay in enumerate(order)}
        earlier = np.zeros(network.count)
        longer: list[Stay] = []
        n = 0
        while n < len(order):
            first = order[n]
            k = first.task
            # The stays of the task up to the end of the stretch.
            reach = first.begins + int(self.run[first.begins, k])
            m = n + 1
            while (
                m < len(order)
                and order[m].task == k
                and order[m].begins < reach
                and self._divisible(k)
            ):
                m += 1
            selected = float(sum(stay.seconds for stay in order[n:m]))
            closes = steps
            if m < len(order):
                slew = network.slews[k, order[m].task]
                closes = order[m].begins - int(np.ceil(slew / step - _EPSILON))
            room = min(reach, closes) - first.begins
            counted = network.pools[:, k] > 0
            spare = max(0.0, min([float(left[k]), *pools[counted].tolist()]))
            carried = float(earlier[k]) if last[k] < m else 0.0
            seconds = min(self._fitted(k, room)[1], selected + spare + carried)
            earlier[k] += max(seconds, selected)
            if not self._divisible(k) or (
                m == n + 1 and seconds <= selected + _EPSILON
            ):
                longer += order[n:m]
            else:
                fresh = min(spare, max(0.0, seconds - selected))
                left[k] -= fresh
                pools -= network.pools[:, k] * fresh
                lasts = int(np.ceil(seconds / network.yields[k] / step - _EPSILON))
                longer.append(first._replace(steps=lasts, seconds=float(seconds)))
            n = m
        return longer

    def slew_seconds(self, order: Sequence[Stay]) -> float:
        """Seconds of slew between the stays of ``order``."""
        slews = self.network.slews
        return float(sum(slews[a.task, b.task] for a, b in zip(order, order[1:])))

    def reordered(self, order: Sequence[Stay], iterations: int = 100) -> list[Stay]:
        """``order`` with runs of stays reversed where that shortens the
        slews and every stay can still be observed: a 2-opt search."""
        tour = list(order)
        if len(tour) < _SHORTEST_TOUR or self.timed(tour) is None:
            return tour
        slews, step = self.network.slews, self.network.step
        for _ in range(iterations):
            improved = False
            for i in range(len(tour) - 2):
                for j in range(i + 2, min(i + _REVERSAL_REACH, len(tour))):
                    a, b, c = tour[i].task, tour[i + 1].task, tour[j].task
                    before = slews[a, b]
                    after = slews[a, c]
                    if j + 1 < len(tour):
                        d = tour[j + 1].task
                        before += slews[c, d]
                        after += slews[b, d]
                    if after >= before - step:
                        continue
                    candidate = [*tour[: i + 1], *reversed(tour[i + 1 : j + 1])]
                    candidate += tour[j + 1 :]
                    if self.timed(candidate) is not None:
                        tour, improved = candidate, True
            if not improved:
                break
        return tour


class MipScheduler(GroupChoices, TimeNetworkScheduler):
    """Select what to observe with a time-indexed mixed-integer program,
    order it to shorten the slews, and decode it with the planner's exact
    rules (see the module's description).

    Takes the arguments of :class:`~conops.schedulers.TimeNetworkScheduler`,
    whose paths through the network are not followed unless ``paths`` is
    given. Also:

    Args:
        solver: ``scip``, ``highs``, ``cbc``, ``gurobi`` or ``oxmip``.
        slot: The length of a slot of the program.
        solver_time_limit: Seconds the solver has for each program.
        mip_gap: The share of its bound the solver may stop within.
        workers: Threads the solver may use; 0 leaves it to the solver.
        idle_weight: Value added for each second of science selected,
            whatever its task.
        downlink_weight: What the program is given for data downlinked
            inside the horizon (see :class:`SelectionProgram`); 0 for none.
        slew_share: Which of the slews into a task, from each other task,
            a stay at it is given time for in the program, whatever comes
            before it: 0 the shortest, 0.5 the median, 1 the longest.
        refinements: The most times the program is solved again. Each time,
            the pairs of tasks its selection puts one after the other
            sooner than the slew between them are timed exactly; it stops
            where there is no such pair.
        reorder_iterations: The most rounds of the 2-opt search for an
            order with shorter slews; 0 keeps the program's order.
        settle_groups: Whether the program chooses when each consecutive
            group with no window of its own begins, or that it is left out
            of this plan. Otherwise the groups begin by
            :class:`~conops.schedulers.PriorityScheduler`'s rule.
        verbose: Whether the solver prints its log.
    """

    scheduler_name = "mip"

    def __init__(
        self,
        config: MissionConfig,
        targets: Sequence[Pointing],
        begin: datetime,
        end: datetime,
        *,
        solver: str = "scip",
        slot: timedelta = timedelta(minutes=15),
        solver_time_limit: float = 60.0,
        mip_gap: float = 0.05,
        workers: int = 0,
        idle_weight: float = 0.0,
        downlink_weight: float = 0.0,
        slew_share: float = 0.25,
        refinements: int = 2,
        reorder_iterations: int = 100,
        settle_groups: bool = True,
        verbose: bool = False,
        paths: int = 0,
        **options: object,
    ) -> None:
        super().__init__(config, targets, begin, end, paths=paths, **options)  # type: ignore[arg-type]
        if solver not in SOLVERS:
            raise ValueError(f"solver must be one of {', '.join(SOLVERS)}")
        if slot.total_seconds() <= 0:
            raise ValueError("slot must be positive")
        if solver_time_limit <= 0:
            raise ValueError("solver_time_limit must be positive")
        if not 0 <= mip_gap < 1:
            raise ValueError("mip_gap must be at least 0 and less than 1")
        if not 0 <= slew_share <= 1:
            raise ValueError("slew_share must be between 0 and 1")
        if min(workers, idle_weight, refinements, reorder_iterations) < 0:
            raise ValueError(
                "workers, idle_weight, refinements and reorder_iterations must "
                "not be negative"
            )
        if downlink_weight < 0:
            raise ValueError("downlink_weight must not be negative")
        if solver == "oxmip":
            _oxmip()
        else:
            _pywraplp()
        self.solver = solver
        self.slot = slot
        self.solver_time_limit = solver_time_limit
        self.mip_gap = mip_gap
        self.workers = workers
        self.idle_weight = idle_weight
        self.downlink_weight = downlink_weight
        self.slew_share = slew_share
        self.refinements = refinements
        self.reorder_iterations = reorder_iterations
        self.settle_groups = settle_groups
        self.verbose = verbose
        self._choices: dict[str, float | None] = {}
        self.group_starts: dict[str, float | None] = {}
        """For each consecutive group the program settled in the plan last
        built: the time it is not begun before, or None where it is left
        out. Empty where the groups begin by the rule."""
        self.group_solution: Solution | None = None
        """What the solver returned for the program that settled the
        groups."""
        self.solutions: list[Solution] = []
        """What the solver returned for each program of the plan last
        built, in the order they were solved."""
        self.decoded_scores: list[float | None] = []
        """For each program, the objective of the best plan decoded from
        it, before local search; None where it selected nothing."""
        self.start_scores: list[float] = []
        """For each program, the objective of the plan found without it."""
        self.kept: list[bool] = []
        """For each program, whether the plan decoded from it replaced the
        plan found without it."""

    @property
    def solver_statuses(self) -> list[str]:
        """The solver's status for each program of the plan last built."""
        return [solution.status for solution in self.solutions]

    @property
    def mip_plan_kept(self) -> bool:
        """Whether a plan decoded from a program is part of the plan last
        built."""
        return any(self.kept)

    def schedule(self) -> Plan:
        self._choices = {}
        self.group_starts = {}
        self.group_solution = None
        proposed = self._proposed_group_starts() if self.settle_groups else {}
        if proposed:
            # The plan with the groups where the program put them, kept
            # unless the rule's priority-first plan collects more.
            rule = self._priority_incumbent()
            before = copy(self)
            self._choices = dict(proposed)
            plan = self._schedule_once()
            # Scored as plans of the run: science that can wait counts for
            # little where the run goes on after the horizon.
            if rule is None or self._score(self.timeline) >= self._score(rule.timeline):
                self.group_starts = dict(proposed)
                return plan
            solution = self.group_solution
            self.__dict__.update(before.__dict__)
            self.group_solution = solution
            self.log = DITLLog()
            self.dumps = []
            self.unplaced = []
            self.skipped_activities = []
            self._skipped_activity_ids = set()
            self._momentum_rejected = set()
            self._slew_caps = {}
        return self._schedule_once()

    def _schedule_once(self) -> Plan:
        self.solutions = []
        self.decoded_scores = []
        self.start_scores = []
        self.kept = []
        return super().schedule()

    def _proposed_group_starts(self) -> dict[str, float | None]:
        """When the selection program begins each consecutive group this
        plan may begin, among everything else the plan could hold; empty
        where there is no such group.

        The program is of the horizon with those groups left out, and each
        group as a reservation it may place from any slot. The plan is then
        built with each group not begun before the time chosen, by the
        planner's own rules, and the science around the groups selected by
        a program of what is left."""
        groups = self._groups_to_settle()
        if not groups:
            return {}
        trial = cast("MipScheduler", self._independent_trial())
        trial.dumps = []
        trial._choices = dict.fromkeys((group.name for group in groups), LEFT_OUT)
        try:
            trial._reserve_fixed()
            trial._fixed = [trial._copy_block(block) for block in trial.timeline]
            trial._initialize_decoder()
        except ActivitySchedulingError:
            return {}
        network = TimeNetwork.of(
            trial,
            requests=list(trial._by_obsid.values()),
            remaining=trial._initial_remaining,
            blocks=trial._fixed,
            planned=True,
        )
        if network is None:
            return {}
        reservations = []
        goes_on, least = trial._run_goes_on(), trial._least_merit()
        for group in groups:
            members = [m for m in self._group_members(group) if not m.done]
            worth = trial._group_value(members)
            if goes_on:
                # A group with no window can as well run after this plan.
                seconds = sum(_left_to_collect(member) for member in members)
                if seconds > 0:
                    worth = self._deferred(worth / seconds, least) * seconds
            reservations.append(
                Reservation(
                    group.name,
                    trial._run_seconds(members),
                    len(members),
                    worth,
                    trial._longest_slew_steps(),
                )
            )
        solution = self.group_solution = trial._selections(
            network, reservations=reservations
        )[-1][1]
        if solution.status not in ("optimal", "feasible"):
            return {}
        # Not begun before the slew the reservation leaves time for: as by
        # the rule, what the program put before the group can then end
        # where the group's time begins.
        slew = trial._longest_slew_steps()
        return {
            group.name: (
                network.start + solution.reserved[group.name] * network.step + slew
                if group.name in solution.reserved
                else LEFT_OUT
            )
            for group in groups
        }

    def _with_network_plan(
        self, start: _Decoded, ceiling: TimeNetwork | None
    ) -> _Decoded:
        """The better of the plan found without the program and the best
        plan decoded from it."""
        chosen = super()._with_network_plan(start, ceiling)
        network = TimeNetwork.of(
            self,
            requests=list(self._by_obsid.values()),
            remaining=self._initial_remaining,
            blocks=self._fixed,
            planned=True,
        )
        if network is None:
            return chosen
        hint = [
            (int(block.entry.obsid), block.entry.visit, float(block.ready))
            for block in chosen.final.timeline
            if not block.is_fixed and int(block.entry.obsid) in self._by_obsid
        ]
        self.start_scores.append(self._objective(chosen.final))
        self.decoded_scores.append(None)
        self.kept.append(False)
        candidates: list[
            tuple[Sequence[Stay], Sequence[tuple[Stay, int, int]] | None]
        ] = []
        for program, solution in self._selections(network, hint=hint):
            self.solutions.append(solution)
            stays = solution.stays
            if not stays:
                continue
            # Where the program put each stay, and packed from the start.
            held = [(stay, stay.begins - stay.lead, stay.begins) for stay in stays]
            candidates += [(stays, held), (stays, None)]
            if self.reorder_iterations:
                shorter = program.reordered(stays, self.reorder_iterations)
                if shorter != stays:
                    candidates += [(shorter, program.timed(shorter)), (shorter, None)]
        best: _Decoded | None = None
        for order, placed in candidates:
            decoded = self._decode(self._sequence(network, order, placed))
            if best is None or self._objective(decoded.final) > self._objective(
                best.final
            ):
                best = decoded
        if best is None:
            return chosen
        self.decoded_scores[-1] = self._objective(best.final)
        placed_plan = self._normalized_placements(best)
        self.kept[-1] = self._objective(placed_plan.final) > self._objective(
            chosen.final
        )
        return placed_plan if self.kept[-1] else chosen

    def _worths(self, network: TimeNetwork) -> _Array | None:
        """What a second of each task is worth to the program where the run
        goes on after the horizon: science that could as well be collected
        later, with no window or deadline that closes in the horizon, is
        worth little more than the least merit of any target still wanting
        time, which is what the time would collect otherwise (see
        :meth:`~conops.schedulers.group_choices.GroupChoices._score`). None
        where the plan ends with the run: the planner's values."""
        if not self._run_goes_on():
            return None
        least = self._least_merit()
        worth = network.value.copy()
        for k in range(network.count):
            target = self._targets_by_obsid.get(int(network.obsids[k]))
            if target is None or self._visit_expires(target, network.visits[k]):
                continue
            worth[k] = self._deferred(float(worth[k]), least)
        return worth

    @staticmethod
    def _deferred(value: float, least: float) -> float:
        """The worth of a second of science that can wait: the least merit
        wanting time, and a small share of what it has above that, so that
        of two that can wait the program still prefers the better."""
        return min(value, least) + _ORDER * max(0.0, value - least)

    def _selections(
        self,
        network: TimeNetwork,
        *,
        reservations: Sequence[Reservation] = (),
        hint: Sequence[tuple[int, int | None, float]] = (),
    ) -> list[tuple[SelectionProgram, Solution]]:
        """The program of ``network`` solved, then solved again with the
        slews its selection leaves too little time for timed exactly, until
        there is none or it has been solved ``1 + refinements`` times."""
        program = SelectionProgram(
            network,
            slot_seconds=self.slot.total_seconds(),
            idle_weight=self.idle_weight,
            slew_share=self.slew_share,
            reservations=reservations,
            worth=self._worths(network),
            downlink_weight=self.downlink_weight,
        )
        solved: list[tuple[SelectionProgram, Solution]] = []
        pairs: set[tuple[int, int]] = set()
        for _ in range(1 + self.refinements):
            solution = program.solve(
                solver=self.solver,
                time_limit=self.solver_time_limit,
                gap=self.mip_gap,
                workers=self.workers,
                hint=hint,
                pairs=pairs,
                verbose=self.verbose,
            )
            solved.append((program, solution))
            short = program.short_slews(solution.stays) - pairs
            if not short:
                break
            pairs |= short
            hint = [
                (
                    network.obsids[stay.task],
                    network.visits[stay.task],
                    network.start + stay.begins * network.step,
                )
                for stay in solution.stays
            ]
        return solved

    @staticmethod
    def _sequence(
        network: TimeNetwork,
        order: Sequence[Stay],
        placed: Sequence[tuple[Stay, int, int]] | None,
    ) -> list[_Snapshot]:
        """The snapshots of ``order`` for the decoder: each stay released
        when its slew starts in ``placed``, or as soon as the one before it
        ends where ``placed`` is None."""
        sequence: list[_Snapshot] = []
        for n, stay in enumerate(order):
            release = None
            if placed is not None:
                release = network.start + max(0, placed[n][1]) * network.step
            obsid, visit = network.obsids[stay.task], network.visits[stay.task]
            asked = Visit(obsid, stay.seconds, release or 0.0, visit)
            for piece, seconds in enumerate(network.snapshots(asked)):
                sequence.append(
                    _Snapshot(
                        obsid=obsid,
                        seconds=seconds,
                        release=release if piece == 0 else None,
                        visit=visit,
                    )
                )
        return sequence
