"""When each consecutive group begins, as a choice the planner is given.

:class:`~conops.schedulers.PriorityScheduler` begins a consecutive group
with no window of its own by a rule: the group waits for any visit window it
would close. :class:`GroupChoices` lets a planner that inherits it decide
instead: for each group named in ``_choices``, the time it is not begun
before, or :data:`LEFT_OUT`. It also scores a plan as one of a run that goes
on after it (see :meth:`GroupChoices._score`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from ..config.observation_groups import ObservationGroup
from ..targets import Pointing
from .priority_scheduler import (
    PriorityScheduler,
    _Block,
    _collection_seconds,
    _Request,
)

LEFT_OUT = None
"""A group's choice: not placed in this plan."""


def _left_to_collect(target: Pointing) -> float:
    """Seconds of science the target still has to collect: of its exposure,
    or of one snapshot where it gives no exposure."""
    wanted = target.exptime if target.exptime is not None else target.ss_max
    return max(0.0, float(wanted or 0.0) - float(target.collected_seconds))


if TYPE_CHECKING:
    _Base = PriorityScheduler
else:
    _Base = object


class GroupChoices(_Base):
    """Places each consecutive group named in ``_choices`` from the time
    chosen for it, or not at all; any other group by the rule. Inherited
    ahead of the planner whose placement it changes."""

    _choices: dict[str, float | None]

    if TYPE_CHECKING:

        def _merit_seconds(self, timeline: Sequence[_Block]) -> float: ...

    def _groups_to_settle(self) -> list[ObservationGroup]:
        """The consecutive groups this plan may still begin or leave out,
        the most valuable first. A group with a window of its own, or one
        already begun, runs when it must."""
        present = {int(target.obsid): target for target in self.targets}
        groups = []
        for group in self.config.observation_groups.consecutive:
            members = [present[m] for m in group.members if m in present]
            if (
                group.has_window
                or not members
                or all(target.done for target in members)
                or self._begun_before_horizon(group)
            ):
                continue
            groups.append((self._group_value(members), group.name, group))
        return [group for _, _, group in sorted(groups, reverse=True)]

    def _group_members(self, group: ObservationGroup) -> list[Pointing]:
        """The targets of ``group`` this plan has."""
        present = {int(target.obsid): target for target in self.targets}
        return [present[m] for m in group.members if m in present]

    def _requests(self) -> list[_Request]:
        left_out = {name for name, start in self._choices.items() if start is LEFT_OUT}
        return [
            request
            for request in super()._requests()
            if request.group is None or request.group.name not in left_out
        ]

    def _group_start_wait(self, request: _Request, block: _Block) -> float | None:
        """A group with a chosen start waits for that time and for no
        window; any other waits by the rule."""
        group = request.group
        if group is None or group.name not in self._choices:
            return super()._group_start_wait(request, block)
        start = self._choices[group.name]
        members = set(group.members)
        if (
            start is LEFT_OUT
            or self._begun_before_horizon(group)
            or any(
                not placed.is_fixed and int(placed.entry.obsid) in members
                for placed in self.timeline
            )
        ):
            return None
        begins = float(block.entry.collection_begin or block.ready)
        return start if begins < start else None

    def _group_value(self, members: list[Pointing]) -> float:
        """Merit-weighted science the members still have to collect."""
        return sum(
            float(target.merit) * _left_to_collect(target)
            for target in members
            if not target.done
        )

    def _run_seconds(self, members: list[Pointing]) -> float:
        """Seconds the members' whole run takes, as the plan counts it."""
        total = 0.0
        for target in members:
            if target.done:
                continue
            timing = self.ctx.timing_for(int(target.obsid))
            overhead = 0.0
            if target.sequence is not None:
                overhead = target.sequence_overhead_seconds(
                    self.config.spacecraft_bus.attitude_control, timing
                )
            total += (
                _left_to_collect(target)
                + float(overhead)
                + float(timing.setup_seconds)
                + float(timing.cleanup_seconds)
            )
        return total

    def _score(self, timeline: Sequence[_Block]) -> float:
        """What the plan is chosen by.

        Where the plan ends with the run, its merit-weighted science: what
        is not in the plan is not collected. Where the run goes on after
        the horizon, science that could as well be collected later counts
        only at the least merit of any target still wanting time, which is
        what the time would collect otherwise. Science that expires counts
        in full: a visit in its own window, or a target with a deadline,
        that closes within the horizon. A plan is then not preferred for
        putting a group or a long observation where a visit's only window
        was, since the visit is lost and the other is only moved.
        """
        if not self._run_goes_on():
            return self._merit_seconds(timeline)
        present = {int(target.obsid): target for target in self.targets}
        least = self._least_merit()
        score = 0.0
        for block in timeline:
            target = present.get(int(block.entry.obsid))
            if block.is_fixed or target is None:
                continue
            merit = float(target.merit)
            if not self._expires(target, block):
                merit = min(merit, least)
            score += merit * _collection_seconds(block)
        return score

    def _least_merit(self) -> float:
        """The least merit of any target still wanting time."""
        return min(
            (float(target.merit) for target in self.targets if not target.done),
            default=0.0,
        )

    def _run_goes_on(self) -> bool:
        """Whether the run goes on after this plan's horizon."""
        return bool(self.ctx.simulation_end.timestamp() - self.ctx.uend > 0)

    def _expires(self, target: Pointing, block: _Block) -> bool:
        """Whether the science of ``block`` could not be collected after
        this plan's horizon instead."""
        return self._visit_expires(target, block.entry.visit)

    def _visit_expires(self, target: Pointing, visit: int | None) -> bool:
        """Whether science of ``target``, of its visit ``visit`` where it
        is one, could not be collected after this plan's horizon instead."""
        if target.visit_windows and visit is not None:
            if not 0 <= visit < len(target.visit_windows):
                # A later visit of a series this plan begins: its window
                # follows from the first visit and is short.
                return True
            return float(target.visit_windows[visit].deadline) <= self.ctx.uend
        if target.deadline is not None:
            return float(target.deadline) <= self.ctx.uend
        return False
