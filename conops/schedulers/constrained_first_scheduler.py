"""A planner that places what has least freedom first, by merit.

:class:`ConstrainedFirstScheduler` is for programs that mix requests bound
to a time (visits with windows of their own, deadlines, Targets of
Opportunity) with consecutive groups that run unbroken for days and with
requests that can go anywhere. It builds the plan in three steps, on one
timeline:

1. the time-bound requests, each in its window;
2. the consecutive groups, each in the earliest stretch long enough for its
   whole run that holds none of the science placed in step 1;
3. everything else, in the time that is left.

Within a step the request with the highest merit goes first, and between
requests of equal merit the one with the least room to move.

A request is valued at its merit alone, so the plan is built for the most
merit-weighted science: merit times the seconds of science collected. The
urgency, completion-deficit, contiguity and cadence weights of the mission
configuration take no part in the order or the value. Windows, deadlines,
budgets, cadence spacing, group rules and every physical constraint hold as
they do for :class:`~conops.schedulers.PriorityScheduler`, whose placement
checks this planner uses unchanged.

The order is by step before merit: a time-bound request is placed before a
request with more merit that is free to go elsewhere, and can take time that
request would have used where the plan is full.
"""

from __future__ import annotations

from collections.abc import Mapping

from ..targets import Plan, PlanEntry
from .priority_scheduler import (
    PriorityScheduler,
    _collection_seconds,
    _Request,
)

TIME_BOUND, UNBROKEN, FREE = 0, 1, 2
"""The steps of the plan, in the order they are placed."""


class ConstrainedFirstScheduler(PriorityScheduler):
    """Plan time-bound requests first, then consecutive groups, then the
    rest, each by merit, for the most merit-weighted science (see the
    module's description)."""

    merit_weighted_seconds: float = 0.0
    """Merit times science seconds over the plan last built."""

    def schedule(self) -> Plan:
        plan = super().schedule()
        self.merit_weighted_seconds = sum(
            float(self._targets_by_obsid[int(block.entry.obsid)].merit)
            * _collection_seconds(block)
            for block in self.timeline
            if not block.is_fixed and int(block.entry.obsid) in self._targets_by_obsid
        )
        return plan

    def _plan_once(self) -> Plan:
        """Build the plan with the activities and dumps reserved so far.

        An activity is skipped where a consecutive group leaves its
        instrument unused for long enough, which is known only once the
        group is placed: the plan is then laid out again without it.
        """
        while True:
            self._reserve_fixed()
            self._place_requests(self._with_allocated_time(self._requests()))
            if not self._skip_unused_activities():
                return self._finish(self.timeline)

    def _place_consecutive_groups(self) -> None:
        """Nothing: the groups are placed with the other requests, after
        the time-bound ones, and not before all other science."""

    def _in_this_pass(self, grouped: bool) -> bool:
        return True

    def _value(
        self,
        request: _Request,
        shares: Mapping[str, float],
        entry: PlanEntry | None = None,
    ) -> float:
        """A snapshot's value: its request's merit, whenever it is placed."""
        return float(request.merit.base)

    def _selection_key(
        self, request: _Request, shares: Mapping[str, float]
    ) -> tuple[float, ...]:
        """Step first, then merit, then the least room to move."""
        return (
            -float(self._step_of(request)),
            self._ranking_value(request, shares),
            -self._room(request),
        )

    @staticmethod
    def _step_of(request: _Request) -> int:
        """The step a request is placed in."""
        if request.timed or request.target.deadline is not None:
            return TIME_BOUND
        if request.group is not None and request.group.consecutive:
            return UNBROKEN
        return FREE

    def _room(self, request: _Request) -> float:
        """Seconds a time-bound request has to begin in: its shortest window
        still to visit, or the time to its deadline. Infinite otherwise."""
        target = request.target
        if request.timed:
            return min(
                (
                    float(target.visit_windows[visit].deadline)
                    - float(target.visit_windows[visit].start)
                    for visit in request.visit_candidates
                    if visit not in request.skipped
                ),
                default=float("inf"),
            )
        if target.deadline is None:
            return float("inf")
        opens = max(
            self.ctx.ustart,
            float(target.earliest_start)
            if target.earliest_start is not None
            else self.ctx.ustart,
        )
        return float(target.deadline) - opens
