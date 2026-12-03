"""A ceiling on the merit-weighted science any plan can collect.

:func:`merit_upper_bound` solves a linear relaxation of planning over the
whole horizon. No plan the schedulers build collects more merit-weighted
science (each target's merit times the seconds of science collected from it)
than the ceiling, so for a plan that collects ``v``, ``1 - v / ceiling`` is
the most a better plan could add, as a share of the ceiling.

**The relaxation.** The horizon is cut into bins. A variable for each target,
each of its visibility windows and each bin holds the seconds of science
collected from the target in that window and bin, up to their overlap.

* No bin collects more science than its length less the fixed blocks in it:
  one observation at a time.
* No target collects more than its remaining exposure, nor more than its
  time budget allows.
* A snapshot's collection lies in one visibility window and lasts at most
  ``ss_max``. Each window a target is observed in is therefore arrived at at
  least once, and each snapshot has its setup and cleanup. The number of
  arrivals is at least the seconds collected in the window over the most the
  window can collect, the smaller of its length and the target's remaining
  exposure; the number of snapshots at least the seconds over the smaller of
  that and ``ss_max``. Snapshots of one target back to back are one arrival:
  they need no slew between them.
* A slew from one target to another takes at least the angle between their
  directions, less the angle between the instruments' boresights, at the
  fastest slew rate, plus the shortest settle. Arrivals are assigned to the
  targets they come from: each target is departed as often as it is arrived
  at. Arrivals from the start of the horizon or a fixed block are free, and
  as many departures, and one more at the end, go to them. Slews into a
  member of an observation group, which can follow without one, are free, as
  are slews into or out of a moving target or a visit sequence, whose
  attitude is not its catalogue position. A hold, a dump or a charging
  attitude between two targets does not shorten the passage from one to the
  other: rotations obey the triangle inequality and every slew settles.
  Science, setup, cleanup and slews together fit in the horizon's free time.
* Over each run of consecutive bins, science, setup, cleanup and each
  target's shortest slew in, charged in proportion to its science in each
  window, fit in the run's free time, with an allowance for the snapshots
  that cross the run's edges and for the arrivals after a fixed block or the
  start of the horizon, whose slew can be shorter.

**What it leaves out.** Each of these only forbids plans, so leaving it out
keeps the ceiling above every plan: the minimum snapshot, the step grid,
earliest starts and deadlines, visit windows, cadence, consecutive groups,
the recorder, the battery, momentum and its dumps, and a slew's acceleration
and avoidance paths. A target is credited at its ``merit``. The ceiling is
for plans built against the same fixed blocks, passes included where the
schedulers include them, and the same visibility.

**How tight it is.** The relaxation knows the least each slew takes, but not
the order the observations must be in. Where a plan's slews are longer than
the shortest the targets' geometry allows, as with many targets of similar
merit spread over the sky, the gap can be the relaxation's rather than a better
plan that exists, and the ceiling cannot tell which.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import numpy.typing as npt

from ..config import MissionConfig
from ..config.acs import scheduled_slew_time
from ..targets import PlanEntry, Pointing
from .priority_scheduler import PriorityScheduler, _Request

if TYPE_CHECKING:
    from ortools.math_opt.python.model import Model
    from ortools.math_opt.python.variables import LinearSum, LinearTypes, Variable

_Array = npt.NDArray[np.float64]

BIN_SECONDS = 300.0
"""Length of a bin of the relaxation, by default."""


class UpperBound(NamedTuple):
    """The ceiling :func:`merit_upper_bound` finds, with the science and the
    overheads of the relaxation's solution."""

    merit_weighted_seconds: float
    """No plan collects more merit times seconds of science than this."""
    science_seconds: float
    """Seconds of science in the relaxation's solution."""
    overhead_seconds: float
    """Seconds of slews, setup and cleanup the relaxation's solution is
    charged over the whole horizon."""

    def gap(self, merit_weighted_seconds: float) -> float:
        """The most a better plan could add to a plan that collects
        ``merit_weighted_seconds``, as a share of the ceiling."""
        if self.merit_weighted_seconds <= 0:
            return 0.0
        return max(0.0, 1.0 - merit_weighted_seconds / self.merit_weighted_seconds)


def merit_upper_bound(
    config: MissionConfig,
    targets: Sequence[Pointing],
    begin: datetime,
    end: datetime,
    *,
    step_size: int | None = None,
    include_passes: bool = True,
    locked: Sequence[PlanEntry] = (),
    bin_seconds: float = BIN_SECONDS,
) -> UpperBound:
    """Return a ceiling on the merit-weighted science any plan of ``targets``
    over ``[begin, end)`` can collect (see the module's description).

    ``step_size``, ``include_passes`` and ``locked`` are as for the
    schedulers, and must match the plan the ceiling is compared with. Needs
    OR-Tools (``pip install "coast-sim[cpsat]"``).
    """
    if bin_seconds <= 0:
        raise ValueError("bin_seconds must be positive")
    _require_mathopt()
    from ortools.math_opt.python.expressions import fast_sum
    from ortools.math_opt.python.model import Model
    from ortools.math_opt.python.parameters import SolverType
    from ortools.math_opt.python.result import TerminationReason
    from ortools.math_opt.python.solve import solve
    from ortools.math_opt.python.variables import as_flat_linear_expression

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
    requests = [
        request
        for request in planner._requests()
        if _limit(request) > 0 and request.windows
    ]
    start, stop = planner.ctx.ustart, planner.ctx.uend
    if not requests or stop <= start:
        return UpperBound(0.0, 0.0, 0.0)

    count = int(np.ceil((stop - start) / bin_seconds))
    edges = np.minimum(start + bin_seconds * np.arange(count + 1), stop)
    free = np.diff(edges)
    fixed = [
        (float(block.entry.begin), float(block.end))
        for block in planner.timeline
        if block.is_fixed
    ]
    for block_begin, block_end in fixed:
        free -= _overlap(edges, block_begin, block_end)
    free = np.clip(free, 0.0, None)
    # Where an arrival can come by a shorter slew than from a target: the
    # start of the horizon and the end of each fixed block in it.
    unslewed = [start, *(e for _, e in fixed if start < e < stop)]

    slews = _shortest_slews(config, requests)
    shortest_in = np.array(
        [
            float(np.min(np.delete(slews[:, k], k))) if len(requests) > 1 else 0.0
            for k in range(len(requests))
        ]
    )
    handling = np.array(
        [
            float(planner.ctx.timing_for(int(r.target.obsid)).setup_seconds)
            + float(planner.ctx.timing_for(int(r.target.obsid)).cleanup_seconds)
            for r in requests
        ]
    )

    model = Model(name="merit_upper_bound")
    objective: list[LinearTypes] = []
    science: list[Variable] = []
    handled: list[LinearTypes] = []
    in_bin: list[list[Variable]] = [[] for _ in range(count)]
    charged: list[list[LinearTypes]] = [[] for _ in range(count)]
    arrivals: list[Variable] = []
    pooled: dict[tuple[str, str], list[Variable]] = {}
    budgets = {
        pool: budget for request in requests for pool, budget in _budgets(request)
    }
    for k, request in enumerate(requests):
        target = request.target
        most = _limit(request)
        own: list[Variable] = []
        needed: list[LinearTypes] = []
        for window_begin, window_end in request.windows:
            window_begin, window_end = max(window_begin, start), min(window_end, stop)
            if window_end <= window_begin:
                continue
            # The most one window, and so one arrival, can collect.
            per_arrival = min(window_end - window_begin, most)
            per_snapshot = min(per_arrival, float(target.ss_max))
            slew_share = shortest_in[k] / per_arrival
            handling_share = handling[k] / per_snapshot
            overlap = _overlap(edges, window_begin, window_end)
            for index in np.flatnonzero(overlap > 0):
                x = model.add_variable(lb=0.0, ub=float(overlap[index]))
                own.append(x)
                in_bin[index].append(x)
                charged[index].append((1.0 + slew_share + handling_share) * x)
                objective.append(float(target.merit) * x)
                needed.append(x / per_arrival)
                handled.append(handling_share * x)
        arrived = model.add_variable(lb=0.0)
        arrivals.append(arrived)
        if not own:
            continue
        science.extend(own)
        model.add_linear_constraint(fast_sum(own) <= most)
        model.add_linear_constraint(arrived >= fast_sum(needed))
        for pool in _pools_of(request):
            pooled.setdefault(pool, []).extend(own)

    # The targets of a category or group with a time budget share it.
    for (kind, name), members in pooled.items():
        spent = (
            planner._category_seconds if kind == "category" else planner._group_seconds
        )
        left = budgets[kind, name] - spent.get(name, 0.0)
        model.add_linear_constraint(fast_sum(members) <= max(0.0, left))

    for b in range(count):
        if in_bin[b]:
            model.add_linear_constraint(fast_sum(in_bin[b]) <= float(free[b]))
    _add_runs(model, edges, free, charged, unslewed, shortest_in + handling)
    slewing = _add_slew_assignment(model, arrivals, slews, len(unslewed))
    # The last snapshot's cleanup may run past the horizon's end.
    model.add_linear_constraint(
        fast_sum(science) + fast_sum(handled) + slewing
        <= float(free.sum()) + float(handling.max())
    )
    model.maximize(fast_sum(objective))
    result = solve(model, SolverType.GLOP)
    if result.termination.reason != TerminationReason.OPTIMAL:
        raise RuntimeError(
            f"the relaxation was not solved: {result.termination.reason.name}"
        )
    values = result.variable_values()
    collected = float(sum(values[x] for x in science))
    overhead = as_flat_linear_expression(fast_sum([*handled, slewing])).evaluate(values)
    return UpperBound(float(result.objective_value()), collected, overhead)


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


def _pools_of(request: _Request) -> list[tuple[str, str]]:
    return [pool for pool, _ in _budgets(request)]


def _overlap(edges: _Array, begin: float, end: float) -> _Array:
    """Seconds of each bin inside ``[begin, end)``."""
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


def _add_runs(
    model: Model,
    edges: _Array,
    free: _Array,
    charged: Sequence[Sequence[LinearTypes]],
    unslewed: Sequence[float],
    overhead: _Array,
) -> None:
    """Fit science and its overheads in each run of consecutive bins: runs of
    1, 2, 4 ... bins, each half overlapping the one before.

    One snapshot can begin before a run, its slew and setup outside it, and
    one end after it, its cleanup outside it; each arrival after a fixed
    block or the start of the horizon can need less than its shortest slew
    from a target. Each is allowed the largest overhead of any target.
    """
    from ortools.math_opt.python.expressions import fast_sum

    count = len(free)
    largest = float(overhead.max())
    length = 1
    while True:
        stride = max(1, length // 2)
        for first in range(0, count, stride):
            last = min(count, first + length)
            terms = [term for b in range(first, last) for term in charged[b]]
            if terms:
                inside = sum(1 for t in unslewed if edges[first] <= t < edges[last])
                allowance = (2 + inside) * largest
                model.add_linear_constraint(
                    fast_sum(terms) <= float(free[first:last].sum()) + allowance
                )
            if last == count:
                break
        if length >= count:
            return
        length *= 2


def _add_slew_assignment(
    model: Model,
    arrivals: Sequence[Variable],
    slews: _Array,
    unslewed: int,
) -> LinearSum:
    """Assign each arrival to the target it comes from, and return the slew
    time this takes. Each target is departed as often as it is arrived at;
    ``unslewed`` arrivals come from the start or a fixed block, and as many
    departures, and one more at the end, go to them."""
    from ortools.math_opt.python.expressions import fast_sum

    count = len(arrivals)
    pairs = {
        (i, j): model.add_variable(lb=0.0)
        for i in range(count)
        for j in range(count)
        if i != j
    }
    entering = [model.add_variable(lb=0.0) for _ in range(count)]
    leaving = [model.add_variable(lb=0.0) for _ in range(count)]
    for k in range(count):
        model.add_linear_constraint(
            fast_sum([pairs[i, k] for i in range(count) if i != k]) + entering[k]
            == arrivals[k]
        )
        model.add_linear_constraint(
            fast_sum([pairs[k, j] for j in range(count) if j != k]) + leaving[k]
            == arrivals[k]
        )
    model.add_linear_constraint(fast_sum(entering) <= unslewed)
    model.add_linear_constraint(fast_sum(leaving) <= unslewed + 1)
    return fast_sum(
        [float(slews[i, j]) * x for (i, j), x in pairs.items() if slews[i, j] > 0]
    )


def _require_mathopt() -> None:
    """Raise an ImportError that says how to install OR-Tools if it is missing."""
    try:
        from ortools.math_opt.python import mathopt  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "merit_upper_bound needs OR-Tools (the ortools package); install it "
            'with pip install "coast-sim[cpsat]"'
        ) from exc
