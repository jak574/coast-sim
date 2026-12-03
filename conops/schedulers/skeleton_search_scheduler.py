"""A planner that decides a plan's few large choices by building the plan.

A plan of a few days holds a small number of decisions that settle most of
its value: whether each consecutive group runs in it, and from when. A
group of days closes every visit window that falls inside its run, so each
start gives up different visits. :class:`~conops.schedulers.PriorityScheduler`
settles this by a rule, the group waits for any window it would close, which
does not compare what the group and the visits are worth: a group can wait
past the end of the plan for a visit worth a twentieth of it.

:class:`SkeletonSearchScheduler` settles it by trial. For each group not
yet begun it lists the alternatives: left out of this plan, placed by the
rule, begun at the start of the horizon, or begun once each window it would
otherwise close has passed. For each alternative it builds the whole plan,
with every placement check of ``PriorityScheduler``, and scores it. Groups
are settled one at a time, the most valuable first, each with the others as
last settled. The plan returned is the best one built; the rule's own plan
is always among them, so the result scores no lower than it.

**The score** is merit-weighted science: merit times the seconds of science
the plan collects. Where the run goes on after the horizon, as each plan of
a rolling run does, a group the horizon ends inside is also credited with
the science its run goes on to collect in the time the run has left, less
what that time would otherwise collect at the rate of the plan the rule
builds. A group whose visits begin with long calibration is then not left
out of every plan because its science comes after the horizon, and is not
begun for the sake of science the time would have collected anyway. A plan
that ends where the run ends has no such credit. The credit is used to
choose between plans only;
:attr:`SkeletonSearchScheduler.merit_weighted_seconds` is the science the
plan itself collects.

Each alternative costs one construction of the plan, so the number tried
for a group is limited by ``max_starts``.
"""

from __future__ import annotations

from copy import copy
from typing import Any, NamedTuple

from ..config.observation_groups import ObservationGroup
from ..ditl.ditl_log import DITLLog
from ..targets import Plan, Pointing
from .priority_scheduler import (
    PriorityScheduler,
    _Block,
    _collection_seconds,
    _Request,
)

LEFT_OUT = None
"""A group's choice: not placed in this plan."""


class Trial(NamedTuple):
    """One plan built while choosing."""

    choices: dict[str, float | None]
    """For each group settled otherwise than by the rule: the time it may
    begin from, or ``LEFT_OUT``."""
    score: float
    """Merit-weighted science seconds, with the credit for the groups the
    horizon ends inside where the run goes on after it."""
    merit_weighted_seconds: float


class SkeletonSearchScheduler(PriorityScheduler):
    """Choose when each consecutive group runs, or that it does not, by
    building and scoring the plan for each alternative (see the module's
    description).

    Args:
        max_starts: The most begin times tried for a group, besides leaving
            it out and placing it by the rule.
    """

    def __init__(self, *args: Any, max_starts: int = 6, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if max_starts < 1:
            raise ValueError("max_starts must be at least 1")
        self.max_starts = int(max_starts)
        self.trials: list[Trial] = []
        """Every plan built for the plan last returned, in the order built."""
        self.choices: dict[str, float | None] = {}
        """The choices of the plan last returned."""
        self.merit_weighted_seconds: float = 0.0
        """Merit times science seconds over the plan last returned."""
        self._choices: dict[str, float | None] = {}
        self._usual_rate = 0.0
        """Merit-weighted science per second of the plan the rule builds:
        what time after the horizon is taken to collect otherwise."""

    # ── The search ────────────────────────────────────────────────────────

    def schedule(self) -> Plan:
        self.trials = []
        self._usual_rate = 0.0
        best = self._try({})
        self._usual_rate = best.merit_weighted_seconds / max(
            1.0, self.end.timestamp() - self.begin.timestamp()
        )
        for group in self._groups_to_settle():
            for choice in self._alternatives(group):
                trial = self._try({**best.choices, group.name: choice})
                if trial.score > best.score:
                    best = trial
        # Built again on this scheduler, so that it holds the plan's state.
        self._choices = dict(best.choices)
        self.choices = dict(best.choices)
        plan = super().schedule()
        self.merit_weighted_seconds = self._merit_seconds(self.timeline)
        chosen = ", ".join(
            f"{name} " + ("left out" if start is LEFT_OUT else f"from {start:.0f}")
            for name, start in sorted(self.choices.items())
        )
        self._log(
            self.ctx.ustart,
            f"Chosen from {len(self.trials)} plans built: "
            + (chosen or "every group placed by the rule"),
        )
        return plan

    def _try(self, choices: dict[str, float | None]) -> Trial:
        """Build the plan for ``choices`` on a copy, and score it."""
        trial = copy(self)
        trial.log = DITLLog()
        trial.dumps = []
        trial.unplaced = []
        trial.skipped_activities = []
        trial._skipped_activity_ids = set()
        trial._momentum_rejected = set()
        trial._slew_caps = {}
        trial._kept = []
        trial._kept_visits = {}
        trial._kept_visit_windows = {}
        trial._resume_from = None
        trial._choices = dict(choices)
        PriorityScheduler.schedule(trial)
        result = Trial(
            dict(choices),
            trial._score(trial.timeline),
            trial._merit_seconds(trial.timeline),
        )
        self.trials.append(result)
        return result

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

    def _alternatives(self, group: ObservationGroup) -> list[float | None]:
        """What to try for a group besides the rule: leaving it out, and
        beginning it at the start of the horizon or once a window it would
        otherwise close has passed."""
        begin, end = self.begin.timestamp(), self.end.timestamp()
        if self.start_state is not None:
            begin = max(begin, float(self.start_state.time))
        members = set(group.members)
        passed = {begin}
        for target in self.targets:
            if int(target.obsid) in members or target.done:
                continue
            visit = float(target.per_visit_seconds or target.ss_max or 0.0)
            if target.visit_windows:
                passed.update(
                    float(window.deadline) + visit
                    for index, window in enumerate(target.visit_windows)
                    if not target.visit_complete(index)
                )
            elif target.deadline is not None:
                passed.add(float(target.deadline) + visit)
        starts = sorted(time for time in passed if begin <= time < end)
        if len(starts) > self.max_starts:
            # Spread over the horizon, the start of it always among them.
            step = (len(starts) - 1) / (self.max_starts - 1 or 1)
            starts = [starts[round(k * step)] for k in range(self.max_starts)]
        return [LEFT_OUT, *dict.fromkeys(starts)]

    # ── Placing by the choices ────────────────────────────────────────────

    def _requests(self) -> list[_Request]:
        requests = super()._requests()
        left_out = {name for name, start in self._choices.items() if start is LEFT_OUT}
        if not left_out:
            return requests
        return [
            request
            for request in requests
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

    # ── The score ─────────────────────────────────────────────────────────

    def _merit_seconds(self, timeline: list[_Block]) -> float:
        merits = {int(target.obsid): float(target.merit) for target in self.targets}
        return sum(
            merits.get(int(block.entry.obsid), 0.0) * _collection_seconds(block)
            for block in timeline
            if not block.is_fixed
        )

    def _group_value(self, members: list[Pointing]) -> float:
        """Merit-weighted science the members still have to collect."""
        return sum(
            float(target.merit)
            * max(0.0, float(target.exptime or 0.0) - float(target.collected_seconds))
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
                max(0.0, float(target.exptime or 0.0) - float(target.collected_seconds))
                + float(overhead)
                + float(timing.setup_seconds)
                + float(timing.cleanup_seconds)
            )
        return total

    def _score(self, timeline: list[_Block]) -> float:
        """Merit-weighted science, with the credit for each group the
        horizon ends inside where the run goes on after it."""
        score = self._merit_seconds(timeline)
        after = self.ctx.simulation_end.timestamp() - self.ctx.uend
        if after <= 0:
            return score
        present = {int(target.obsid): target for target in self.targets}
        merits = {obsid: float(target.merit) for obsid, target in present.items()}
        for group in self.config.observation_groups.consecutive:
            members = [present[m] for m in group.members if m in present]
            ids = {int(target.obsid) for target in members}
            blocks = [
                block
                for block in timeline
                if not block.is_fixed and int(block.entry.obsid) in ids
            ]
            if not blocks or self._begun_before_horizon(group):
                continue
            collected = sum(
                merits[int(block.entry.obsid)] * _collection_seconds(block)
                for block in blocks
            )
            value = self._group_value(members)
            began = min(float(block.entry.begin) for block in blocks)
            left = self._run_seconds(members) - (self.ctx.uend - began)
            if left <= 0 or collected >= value:
                continue
            goes_on = min(left, after)
            score += (value - collected) * goes_on / left - self._usual_rate * goes_on
        return score
