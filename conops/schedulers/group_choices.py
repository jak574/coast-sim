"""When each consecutive group begins, as a choice the planner is given.

:class:`~conops.schedulers.PriorityScheduler` begins a consecutive group
with no window of its own by a rule: the group waits for any visit window it
would close. :class:`GroupChoices` lets a planner that inherits it decide
instead: for each group named in ``_choices``, the time it is not begun
before, or :data:`LEFT_OUT`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..config.observation_groups import ObservationGroup
from ..targets import Pointing
from .priority_scheduler import PriorityScheduler, _Block, _Request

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
