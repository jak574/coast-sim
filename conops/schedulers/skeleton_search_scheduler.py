"""A planner that decides a plan's few large choices by building the plan.

A plan of a few days holds a small number of decisions that settle most of
its value. :class:`~conops.schedulers.PriorityScheduler` settles each by a
rule; :class:`SkeletonSearchScheduler` settles them by trial. For each
alternative it builds the whole plan, with every placement check of
``PriorityScheduler``, scores it, and keeps the best. The rule's own plan is
the first one built, so the plan returned scores no lower than it.

**The choices**

*When each consecutive group runs, or that it does not.* A group of days
closes every visit window that falls inside its run, so each start gives up
different visits. By the rule the group waits for any window it would close,
whatever the group and the visit are worth. The alternatives tried for a
group not yet begun are: left out of this plan, begun at the start of the
horizon, begun once a window it would close has passed, and begun once a
window the plan as it stands does not meet has passed.

*The order the plan is filled in* (see
:meth:`SkeletonSearchScheduler._selection_key`). By merit, as the rule does:
the request of most merit at the earliest time it fits. By rate: the request
that collects most for the time it uses up from the first idle time, its
wait included. By time: of the requests that can begin at the first idle
time, the one of most merit, as a dispatch queue chooses; a request that
would leave no time for a visit with a window waits for that visit where
the plan can then hold both. In this order a consecutive group is chosen
with the other requests and begins where the observation before it ends;
by merit and by rate it is reserved first, at the time the rule or the
choice gives it. Only by merit are the targets of a group that prefers
contiguity placed one after another. By slack: as by time, but a visit that
could begin now gives way to a request with no window where it, and every
other visit whose window opens soon, can still begin in its window after
that request; the time a visit's window leaves is then used and not idled.

*Which targets are left out for collecting too little for the time they
take* (see :meth:`SkeletonSearchScheduler._settle_floor`).

*Which science is held until a visit window it covers has passed* (see
:meth:`SkeletonSearchScheduler._settle_holds`).

The choices are settled in turn, each with the others as last settled, and
the round repeated while it improves the plan. A plan already built is not
built again, and no more than ``max_trials`` are built.

**The score** is merit-weighted science: merit times the seconds of science
the plan collects. Where the run goes on after the horizon, as each plan of
a rolling run does, science that could as well be collected later counts
only at the least merit of any target still wanting time, and science that
expires within the horizon, a visit in its own window or a target with a
deadline, counts in full (see :meth:`SkeletonSearchScheduler._score`). A
group or a long observation is then not put where a visit's only window
was: over a run the visit is lost and the other only moved. The score is
used to choose between plans only;
:attr:`SkeletonSearchScheduler.merit_weighted_seconds` is the science the
plan itself collects.

**The cost** is one construction of the plan for each alternative: with the
defaults, about ten times what ``PriorityScheduler`` takes for the same plan.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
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

MERIT, RATE, TIME, SLACK = "merit", "rate", "time", "slack"
FILLS = (MERIT, RATE, TIME, SLACK)
_FORWARD = (TIME, SLACK)
"""The orders a plan can be filled in (see
:meth:`SkeletonSearchScheduler._selection_key`)."""

_NEVER = 1e18
"""A time later than any plan."""

_SOON = 1800.0
"""Seconds beyond its slew and setup within which a request counts as able
to begin at the first idle time, when the plan is filled in order of time."""

_SHORT_WINDOW = 86400.0
"""A visit window no longer than this, in seconds, has slack a request with
no window may use (see
:meth:`SkeletonSearchScheduler._can_follow_a_filler`)."""

_NEAR = 6 * 3600.0
"""How far ahead of the first idle time, in seconds, a visit window opens
for a filler to have to leave time for it."""

_SAME_START = 1800.0
"""Begin times for a group closer than this, in seconds, are tried as one."""

_SHORTEST_GAP = 600.0
"""The shortest idle stretch, in seconds, the fill in order of time looks
at."""


def _left_to_collect(target: Pointing) -> float:
    """Seconds of science the target still has to collect: of its exposure,
    or of one snapshot where it gives no exposure."""
    wanted = target.exptime if target.exptime is not None else target.ss_max
    return max(0.0, float(wanted or 0.0) - float(target.collected_seconds))


def _in_consecutive_group(request: _Request) -> bool:
    return request.group is not None and request.group.consecutive


class Trial(NamedTuple):
    """One plan built while choosing."""

    choices: dict[str, float | None]
    """For each group settled otherwise than by the rule: the time it may
    begin from, or ``LEFT_OUT``."""
    score: float
    """What the plan is chosen by (see
    :meth:`SkeletonSearchScheduler._score`)."""
    merit_weighted_seconds: float
    left_out: frozenset[int] = frozenset()
    """Targets left out of the plan for collecting too little for the time
    they take, by obsid."""
    held: tuple[tuple[int, float], ...] = ()
    """Targets held until visit windows they would otherwise cover have
    passed: obsid and the time held until."""
    fill: str = "merit"
    """The order the plan was filled in: one of ``FILLS``."""


class SkeletonSearchScheduler(PriorityScheduler):
    """Settle a plan's large choices by building and scoring the plan for
    each alternative (see the module's description).

    Args:
        max_starts: The most begin times tried for a group from the windows
            it would close, and again from the windows the plan does not
            meet, besides leaving it out and placing it by the rule.
        floor_levels: How many floors on the science a target collects for
            the time it takes are tried; 0 leaves no target out.
        max_holds: The most unmet visit windows for which holding the
            science that covers them is tried; 0 holds nothing.
        max_rounds: The most times the choices are settled in turn.
        max_trials: The most plans built.
    """

    def __init__(
        self,
        *args: Any,
        max_starts: int = 6,
        floor_levels: int = 4,
        max_holds: int = 6,
        max_rounds: int = 3,
        max_trials: int = 20,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if max_starts < 1:
            raise ValueError("max_starts must be at least 1")
        if floor_levels < 0:
            raise ValueError("floor_levels must not be negative")
        self.max_starts = int(max_starts)
        if max_holds < 0:
            raise ValueError("max_holds must not be negative")
        self.floor_levels = int(floor_levels)
        if max_rounds < 1:
            raise ValueError("max_rounds must be at least 1")
        self.max_holds = int(max_holds)
        if max_trials < 1:
            raise ValueError("max_trials must be at least 1")
        self.max_rounds = int(max_rounds)
        self.max_trials = int(max_trials)
        self.trials: list[Trial] = []
        """Every plan built for the plan last returned, in the order built."""
        self.choices: dict[str, float | None] = {}
        """The choices of the plan last returned."""
        self.merit_weighted_seconds: float = 0.0
        """Merit times science seconds over the plan last returned."""
        self.left_out: frozenset[int] = frozenset()
        """Targets left out of the plan last returned for collecting too
        little for the time they take, by obsid."""
        self._choices: dict[str, float | None] = {}
        self._left_out: frozenset[int] = frozenset()
        self.held_until: dict[int, float] = {}
        """Targets held in the plan last returned until visit windows they
        would otherwise cover have passed: the time held until, by obsid."""
        self._hold_until: dict[int, float] = {}
        self.fill = MERIT
        """The order the plan last returned was filled in: one of ``FILLS``."""
        self._fill = MERIT
        self._overhead = 0.0
        """Seconds an observation usually occupies besides its science, in
        the plan the rule builds."""
        self._overheads: dict[int, float] = {}
        self._attempts = 0
        self._safe_stamp: tuple[float, ...] | None = None
        self._safe: set[int] = set()
        self._filling: list[_Request] = []
        self._gap_room: dict[float, float] = {}
        """For idle stretches a request chosen for them did not fit in, by
        their start: the shortest snapshot that did not fit."""
        self._built: list[_Block] = []
        self._unmet: list[tuple[float, float, float]] = []
        """The visit windows the plan last built by :meth:`_try` does not
        meet (see :meth:`_unmet_windows`)."""
        self._tried: dict[
            tuple[Any, ...],
            tuple[Trial, list[_Block], list[tuple[float, float, float]]],
        ] = {}
        """The timeline of the plan last built by :meth:`_try`."""

    # ── The search ────────────────────────────────────────────────────────

    def schedule(self) -> Plan:
        self.trials = []
        self._tried = {}
        best = self._try({})
        self._overheads = {
            int(block.entry.obsid): float(block.end)
            - float(block.entry.begin)
            - _collection_seconds(block)
            for block in self._built
            if not block.is_fixed
        }
        overheads = sorted(self._overheads.values())
        self._overhead = overheads[len(overheads) // 2] if overheads else 0.0
        for fill in FILLS[1:]:
            trial = self._try({}, fill=fill)
            if trial.score > best.score:
                best = trial
        for _ in range(self.max_rounds):
            before = best
            best = self._search(best)
            # The choices made for one fill, with each of the others.
            for fill in FILLS:
                trial = self._try(best.choices, best.left_out, best.held, fill)
                if trial.score > best.score:
                    best = trial
            if best is before or best.fill == before.fill:
                break
        # With plans still to build, the search is made again from the plan
        # filled each other way: the best choices for one fill are seldom
        # those for another.
        for fill in FILLS:
            if fill != best.fill and len(self.trials) < self.max_trials:
                other = self._search(self._try({}, fill=fill))
                if other.score > best.score:
                    best = other
        # Built again on this scheduler, so that it holds the plan's state.
        self._choices = dict(best.choices)
        self._left_out = best.left_out
        self._hold_until = dict(best.held)
        self._fill = best.fill
        self.fill = best.fill
        self.choices = dict(best.choices)
        self.left_out = best.left_out
        self.held_until = dict(best.held)
        plan = super().schedule()
        self.merit_weighted_seconds = self._merit_seconds(self.timeline)
        chosen = ", ".join(
            f"{name} " + ("left out" if start is LEFT_OUT else f"from {start:.0f}")
            for name, start in sorted(self.choices.items())
        )
        self._log(
            self.ctx.ustart,
            f"Chosen from {len(self.trials)} plans built: "
            + (chosen or "every group placed by the rule")
            + (f"; filled in order of {self.fill}" if self.fill != MERIT else "")
            + (
                f"; {len(self.left_out)} targets left out for collecting "
                "too little for the time they take"
                if self.left_out
                else ""
            )
            + (
                f"; {len(self.held_until)} targets held until visit windows "
                "they would cover have passed"
                if self.held_until
                else ""
            ),
        )
        return plan

    def _search(self, best: Trial) -> Trial:
        """Settle the groups, the floor and the holds in turn from ``best``,
        with its way of filling, until a round of them improves nothing or
        ``max_rounds`` are done."""
        for _ in range(self.max_rounds):
            before = best
            for group in self._groups_to_settle():
                self._try(best.choices, best.left_out, best.held, best.fill)
                for choice in self._alternatives(group, self._unmet):
                    trial = self._try(
                        {**best.choices, group.name: choice},
                        best.left_out,
                        best.held,
                        best.fill,
                    )
                    if trial.score > best.score:
                        best = trial
            if self.floor_levels:
                best = self._settle_floor(best)
            if self.max_holds:
                best = self._settle_holds(best)
            if best is before:
                break
        return best

    def _settle_floor(self, best: Trial) -> Trial:
        """Try leaving out the targets that collect least for the time they
        take, at several floors, and keep the best plan built.

        The plan is filled in order of merit, which takes no account of the
        time an observation occupies: a two-minute exposure that needs most
        of an hour of slewing and settling is placed before a three-hour one
        of slightly less merit. A target's rate is its merit times the part
        of the time it occupies that is science, so no more than its merit.
        Each floor is a fraction, up to a half, of the highest merit in the
        plan; targets with a rate below it are left out, and the time goes
        to the next by merit.
        """
        self._try(best.choices, fill=best.fill)
        rates = self._rates(self._built)
        top = max((float(target.merit) for target in self.targets), default=0.0)
        tried: set[frozenset[int]] = {frozenset()}
        for level in range(1, self.floor_levels + 1):
            floor = top * level / (2 * (self.floor_levels + 1))
            low = frozenset(obsid for obsid, rate in rates.items() if rate < floor)
            if low in tried:
                continue
            tried.add(low)
            trial = self._try(best.choices, low, best.held, best.fill)
            if trial.score > best.score:
                best = trial
        return best

    def _settle_holds(self, best: Trial) -> Trial:
        """Try holding the science that covers visit windows the plan does
        not meet until those windows have passed, and keep the best plan
        built.

        A request free to go anywhere is placed at the earliest time it
        fits, which can be on the windows of visits with a little less
        merit: those are then lost, though the request could have run after
        them. Windows that overlap are taken together, the most valuable
        first, and at most ``max_holds`` of them are tried.
        """
        self._try(best.choices, best.left_out, best.held, best.fill)
        grouped = {
            int(member)
            for group in self.config.observation_groups.consecutive
            for member in group.members
        }
        unmet, built = self._unmet[: self.max_holds], self._built
        for begins, soon, ends in unmet:
            covering = {
                int(block.entry.obsid)
                for block in built
                if not block.is_fixed
                and int(block.entry.obsid) not in grouped
                and float(block.entry.begin) < ends
                and float(block.end) > begins
            }
            if not covering:
                continue
            for until in dict.fromkeys((soon, ends)):
                held = {**dict(best.held), **dict.fromkeys(covering, until)}
                trial = self._try(
                    best.choices,
                    best.left_out,
                    tuple(sorted(held.items())),
                    best.fill,
                )
                if trial.score > best.score:
                    best = trial
        return best

    def _unmet_windows(
        self, timeline: list[_Block], left_out: frozenset[int]
    ) -> list[tuple[float, float, float]]:
        """Stretches of the horizon in which visits with windows of their
        own go unmet in ``timeline``: each window's start, the end of a
        visit begun at its start, and the end of a visit begun at its
        deadline. Overlapping ones are joined; the most merit-weighted
        science first."""
        begin, end = self.begin.timestamp(), self.end.timestamp()
        met = {
            (int(block.entry.obsid), block.entry.visit)
            for block in timeline
            if not block.is_fixed
        }
        spans = []
        for target in self.targets:
            obsid = int(target.obsid)
            if target.done or obsid in left_out:
                continue
            visit = float(target.per_visit_seconds or 0.0)
            takes = visit + self._overheads.get(obsid, self._overhead)
            for index, window in enumerate(target.visit_windows or ()):
                opens = float(window.start)
                closes = float(window.deadline) + visit
                if (
                    target.visit_complete(index)
                    or (obsid, index) in met
                    or opens < begin
                    or closes > end
                ):
                    continue
                spans.append(
                    [opens, opens + takes, closes, float(target.merit) * visit]
                )
        joined: list[list[float]] = []
        for span in sorted(spans):
            if joined and span[0] <= joined[-1][2]:
                joined[-1][1] = max(joined[-1][1], span[1])
                joined[-1][2] = max(joined[-1][2], span[2])
                joined[-1][3] += span[3]
            else:
                joined.append(span)
        joined.sort(key=lambda span: -span[3])
        return [(opens, soon, closes) for opens, soon, closes, _ in joined]

    def _rates(self, timeline: list[_Block]) -> dict[int, float]:
        """Merit-weighted science per second occupied, for each target that
        is not in a consecutive group: as placed in ``timeline``, or for a
        target not placed, as one snapshot of it with the overhead usual in
        that timeline."""
        grouped = {
            int(member)
            for group in self.config.observation_groups.consecutive
            for member in group.members
        }
        science: dict[int, float] = {}
        occupied: dict[int, float] = {}
        overheads = []
        for block in timeline:
            obsid = int(block.entry.obsid)
            if block.is_fixed or obsid in grouped:
                continue
            collected = _collection_seconds(block)
            took = float(block.end) - float(block.entry.begin)
            science[obsid] = science.get(obsid, 0.0) + collected
            occupied[obsid] = occupied.get(obsid, 0.0) + took
            overheads.append(took - collected)
        usual = sorted(overheads)[len(overheads) // 2] if overheads else 0.0
        rates = {}
        for target in self.targets:
            obsid = int(target.obsid)
            if obsid in grouped or target.done:
                continue
            if occupied.get(obsid):
                rate = science[obsid] / occupied[obsid]
            else:
                left = _left_to_collect(target)
                snapshot = min(left, float(target.ss_max or left))
                rate = snapshot / max(1.0, snapshot + usual)
            rates[obsid] = float(target.merit) * rate
        return rates

    def _try(
        self,
        choices: dict[str, float | None],
        left_out: frozenset[int] = frozenset(),
        held: tuple[tuple[int, float], ...] = (),
        fill: str = MERIT,
    ) -> Trial:
        """Build the plan for ``choices`` on a copy, and score it. A plan
        built before is not built again."""
        key = (tuple(sorted(choices.items(), key=str)), left_out, held, fill)
        if key in self._tried:
            known, self._built, self._unmet = self._tried[key]
            return known
        if len(self.trials) >= self.max_trials:
            # No more plans are built: one that scores nothing is not chosen.
            return Trial(dict(choices), float("-inf"), 0.0, left_out, held, fill)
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
        trial._left_out = left_out
        trial._hold_until = dict(held)
        trial._fill = fill
        trial._unmet = []
        PriorityScheduler.schedule(trial)
        self._built = list(trial.timeline)
        self._unmet = trial._unmet
        # The next plan built takes over the slews and rolls this one worked
        # out, as the passes of one plan do.
        self.ctx = trial.ctx
        result = Trial(
            dict(choices),
            trial._score(trial.timeline),
            trial._merit_seconds(trial.timeline),
            left_out,
            held,
            fill,
        )
        self.trials.append(result)
        self._tried[key] = (result, self._built, self._unmet)
        return result

    def _plan_once(self) -> Plan:
        if self._fill in _FORWARD:
            # The groups are chosen with the other requests, so an activity
            # a group leaves unused is known only once the plan is laid out:
            # it is then laid out again without that activity.
            while True:
                self._reserve_fixed()
                self._place_requests(self._with_allocated_time(self._requests()))
                if not self._skip_unused_activities():
                    break
            plan = self._finish(self.timeline)
        else:
            plan = super()._plan_once()
        # Noted here, while the later visits of a series this plan begins
        # still have the windows the plan gave them.
        self._unmet = self._unmet_windows(self.timeline, self._left_out)
        return plan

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

    def _alternatives(
        self,
        group: ObservationGroup,
        unmet: Sequence[tuple[float, float, float]] = (),
    ) -> list[float | None]:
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
        starts = self._apart(time for time in passed if begin <= time < end)
        if len(starts) > self.max_starts:
            # Spread over the horizon, the start of it always among them.
            step = (len(starts) - 1) / (self.max_starts - 1 or 1)
            starts = [starts[round(k * step)] for k in range(self.max_starts)]
        # The windows the plan as it stands does not meet, among them the
        # later visits of a series the plan begins: always tried.
        unmet_ends = self._apart(
            time
            for _, soon, closes in unmet
            for time in (soon + _SOON, closes)
            if begin <= time < end
        )
        return [LEFT_OUT, *dict.fromkeys([*starts, *unmet_ends[: self.max_starts]])]

    @staticmethod
    def _apart(times: Iterable[float]) -> list[float]:
        """``times`` in order, without those within ``_SAME_START`` of the
        one before."""
        kept: list[float] = []
        for time in sorted(times):
            if not kept or time - kept[-1] >= _SAME_START:
                kept.append(time)
        return kept

    # ── Placing by the choices ────────────────────────────────────────────

    def _requests(self) -> list[_Request]:
        requests = super()._requests()
        left_out = {name for name, start in self._choices.items() if start is LEFT_OUT}
        return [
            request
            for request in requests
            if int(request.target.obsid) not in self._left_out
            and (request.group is None or request.group.name not in left_out)
        ]

    def _place_snapshot(
        self, request: _Request, not_before: float | None = None
    ) -> _Block | None:
        until = self._hold_until.get(int(request.target.obsid))
        if until is not None:
            not_before = until if not_before is None else max(not_before, until)
        if self._fill == MERIT or _in_consecutive_group(request):
            return super()._place_snapshot(request, not_before)
        gaps = self._idle()
        expected = self._earliest(request, gaps)
        self._attempts += 1
        block = super()._place_snapshot(request, not_before)
        if gaps:
            first, ends = gaps[0]
            # A visit that fits in no way is skipped for the request's next
            # window, which may still fit here.
            failed_visit = block is None and request.timed
            if not failed_visit and (
                block is None or not first <= float(block.entry.begin) < ends
            ):
                # The first idle stretch was not used: by a request expected
                # to fit there, so nothing as long does; or by one expected
                # later, the soonest of all, so nothing does.
                room = request.minimum_snapshot if expected < ends else 0.0
                self._gap_room[first] = min(self._gap_room.get(first, room), room)
        return block

    # ── Filling in order of time ──────────────────────────────────────────

    def _place_consecutive_groups(self) -> None:
        """In order of time a group is chosen with the other requests, when
        the plan reaches the time it may begin, and so begins where the
        observation before it ends."""
        if self._fill not in _FORWARD:
            super()._place_consecutive_groups()

    def _in_this_pass(self, grouped: bool) -> bool:
        return True if self._fill in _FORWARD else super()._in_this_pass(grouped)

    def _group_to_follow(self, request: _Request) -> ObservationGroup | None:
        """By merit, as the rule. Otherwise only a consecutive group is
        followed: a group that prefers contiguity would be placed whole
        once one of its targets was, whatever else could go at that time."""
        group = super()._group_to_follow(request)
        if self._fill != MERIT and group is not None and not group.consecutive:
            return None
        return group

    def _place_requests(self, requests: Any) -> None:
        self._filling = list(requests)
        self._gap_room = {}
        self._safe_stamp, self._safe = None, set()
        super()._place_requests(requests)

    def _selection_key(self, request: _Request, shares: Any) -> tuple[float, ...]:
        """The request to place next, by the fill.

        By merit, the rule's own choice. By rate, the request that collects
        most for the time it uses up: its value times its science, over the
        time from the first idle time until its snapshot would end, the wait
        included. By time, of the requests that can begin at the first idle
        time, the one the rule would choose, and where none can, the one
        that can begin soonest; a request can begin there if it could be
        collecting within ``_SOON`` of the time its slew and setup take.
        By slack, as by time, but a visit with a short window gives way to
        a request with no window that every nearby visit can still follow
        (see :meth:`_safe_fillers`).
        """
        key = super()._selection_key(request, shares)
        if self._fill == MERIT:
            return key
        grouped = _in_consecutive_group(request)
        gaps = [] if grouped and self._fill == RATE else self._idle()
        if not gaps:
            return (1.0, key[0], 0.0)
        begins = self._earliest(request, gaps)
        if self._fill == RATE:
            if begins >= _NEVER:
                return (0.0, key[0], 0.0)
            science = self._snapshot_seconds(request)
            uses = begins + science + self._overhead_of(request) - gaps[0][0]
            return (key[0] * science / max(1.0, uses), key[0], 0.0)
        if begins - gaps[0][0] > self._overhead_of(request) + _SOON:
            return (0.0, -begins, key[0])
        if self._fill == SLACK:
            safe = self._safe_fillers(gaps)
            if safe:
                # The fillers every waiting visit can follow go first, then
                # the visits, then what would shut a visit out.
                if id(request) in safe:
                    return (1.0, key[0], 0.0)
                return (0.5 if request.timed else 0.25, key[0], 0.0)
        return (1.0, key[0], 0.0)

    def _safe_fillers(self, gaps: list[tuple[float, float]]) -> set[int]:
        """The requests with no window that can begin at the first idle
        time and be followed by every visit that could begin there too,
        each still in its window with ``_SOON`` to spare: by identity.
        Empty where no visit with a window shorter than ``_SHORT_WINDOW``
        can begin there, or one of them can follow no such request. A
        request counts only if it collects at least half as much for the
        time it takes as each visit it goes before."""
        stamp = (len(self.timeline), self._attempts, gaps[0][0])
        if self._safe_stamp == stamp:
            return self._safe
        self._safe_stamp, self._safe = stamp, set()
        cursor = gaps[0][0]
        visits: list[tuple[float, float, float, float]] = []
        waiting = False
        for request in self._filling:
            if not request.timed or not request.wants_more:
                continue
            lead = self._overhead_of(request)
            windows = self._openings(request)
            # Every visit whose window opens within the time a filler could
            # take must still be met, whether or not it can begin now.
            near = [
                (opens, closes)
                for opens, closes in windows
                if closes >= cursor and opens <= cursor + _NEAR
            ]
            if not near:
                continue
            if any(closes - opens > _SHORT_WINDOW for opens, closes in near):
                return self._safe
            if self._earliest(request, gaps[:1]) - cursor <= lead + _SOON:
                waiting = True
            science = self._snapshot_seconds(request)
            rate = float(request.merit.base) * science / max(1.0, science + lead)
            visits.extend((closes, lead + science, lead, rate) for _, closes in near)
        if not waiting:
            return self._safe
        if not visits:
            return self._safe
        # The visits go in order of their deadlines after the filler: each
        # must begin by its own with those before it done.
        visits.sort()
        for other in self._filling:
            if other.timed or not other.wants_more or _in_consecutive_group(other):
                continue
            science = self._snapshot_seconds(other)
            takes = science + self._overhead_of(other)
            if float(other.merit.base) * science / max(1.0, takes) < (
                max(rate for *_, rate in visits) / 2
            ):
                continue
            free = cursor + takes
            for closes, whole, lead, _ in visits:
                if free + lead + _SOON > closes:
                    break
                free += whole
            else:
                begins = self._earliest(other, gaps[:1])
                if begins - cursor <= self._overhead_of(other) + _SOON:
                    self._safe.add(id(other))
        return self._safe

    def _overhead_of(self, request: _Request) -> float:
        """Seconds a snapshot of the request occupies besides its science:
        as in the plan the rule builds, or the usual there."""
        return self._overheads.get(int(request.target.obsid), self._overhead)

    def _idle(self) -> list[tuple[float, float]]:
        """Idle stretches of the plan as it stands that a request may still
        fit in, in order."""
        begin = self.ctx.ustart
        if self.start_state is not None:
            begin = max(begin, float(self.start_state.time))
        gaps = []
        for block in sorted(self.timeline, key=lambda b: float(b.entry.begin)):
            opens = float(block.entry.begin)
            if opens - begin >= _SHORTEST_GAP:
                gaps.append((begin, opens))
            begin = max(begin, float(block.end))
        if self.ctx.uend - begin >= _SHORTEST_GAP:
            gaps.append((begin, self.ctx.uend))
        return [gap for gap in gaps if self._gap_room.get(gap[0], 1.0) > 0.0]

    def _snapshot_seconds(self, request: _Request) -> float:
        target = request.target
        if request.timed:
            return float(target.per_visit_seconds or request.remaining)
        return min(request.remaining, float(target.ss_max or request.remaining))

    def _openings(self, request: _Request) -> list[tuple[float, float]]:
        """The spans a snapshot of the request may begin in."""
        target = request.target
        if not request.timed:
            return [
                (
                    float(target.earliest_start or -_NEVER),
                    float(target.deadline if target.deadline is not None else _NEVER),
                )
            ]
        met = {
            block.entry.visit
            for block in self.timeline
            if not block.is_fixed and int(block.entry.obsid) == int(target.obsid)
        }
        return [
            (
                float(target.visit_windows[visit].start),
                float(target.visit_windows[visit].deadline),
            )
            for visit in request.visit_candidates
            if visit not in request.skipped and visit not in met
        ]

    def _earliest(self, request: _Request, gaps: list[tuple[float, float]]) -> float:
        """When a snapshot of the request could begin, at the earliest, in
        the idle stretches ``gaps``: an estimate from its visibility, its
        windows and its cadence, without its slew. It is put after any visit
        with a window that it would leave no time for (see
        :meth:`_after_visit_it_would_shut_out`)."""
        least = request.minimum_snapshot
        takes = self._snapshot_seconds(request) + self._overhead_of(request)
        release = self._cadence_release(request) or -_NEVER
        openings = self._openings(request)
        waits = True
        group = request.group
        if group is not None and group.consecutive:
            begun = self._begun_before_horizon(group) or any(
                not block.is_fixed and int(block.entry.obsid) in set(group.members)
                for block in self.timeline
            )
            if not begun:
                # The whole run follows the group's first observation.
                present = {int(target.obsid): target for target in self.targets}
                takes = self._run_seconds(
                    [present[m] for m in group.members if m in present]
                )
                chosen = self._choices.get(group.name)
                if chosen is not None:
                    # A chosen start is waited for, and no window is.
                    release, waits = max(release, chosen), False
            else:
                waits = False
        for first, ends in gaps:
            if least >= self._gap_room.get(first, _NEVER):
                continue
            for opens, closes in openings:
                begin = max(first, release, opens)
                while begin <= closes and begin + least <= ends:
                    window = next(
                        (
                            w
                            for w in request.windows
                            if w[1] >= begin + least
                            and w[0] <= min(closes, ends - least)
                        ),
                        None,
                    )
                    if window is None:
                        break
                    begin = max(begin, float(window[0]))
                    after = (
                        self._after_visit_it_would_shut_out(
                            request, begin, takes, closes
                        )
                        if waits
                        else None
                    )
                    if after is None:
                        return begin
                    begin = after
        return _NEVER

    def _after_visit_it_would_shut_out(
        self, request: _Request, begin: float, takes: float, closes: float
    ) -> float | None:
        """When a snapshot begun at ``begin`` should wait until, for a visit
        with a window that it would leave no time to begin: the end of that
        visit begun as early as it can be, where the snapshot can still
        begin then, by ``closes``, so that the plan holds both; or the end
        of that visit begun at its deadline, where the visit is worth more.
        None if the snapshot shuts out no such visit."""
        worth = request.steady_value * self._snapshot_seconds(request)
        for other in self._filling:
            if other is request or not other.timed or not other.wants_more:
                continue
            visit = float(other.target.per_visit_seconds or 0.0)
            other_takes = visit + self._overhead_of(other)
            for opens, shuts in self._openings(other):
                if not (begin < shuts + visit and begin + takes > shuts):
                    continue
                soonest = max(begin, opens)
                if not any(
                    max(soonest, float(w[0])) <= shuts
                    and float(w[1]) >= max(soonest, float(w[0])) + visit
                    for w in other.windows
                ):
                    # The visit cannot begin in its window: nothing waits
                    # for it.
                    continue
                first = soonest + other_takes
                if first <= closes:
                    return first
                if other.steady_value * visit > worth:
                    return shuts + visit
        return None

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

    def _score(self, timeline: list[_Block]) -> float:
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
        after = self.ctx.simulation_end.timestamp() - self.ctx.uend
        if after <= 0:
            return self._merit_seconds(timeline)
        present = {int(target.obsid): target for target in self.targets}
        least = min(
            (float(target.merit) for target in self.targets if not target.done),
            default=0.0,
        )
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

    def _expires(self, target: Pointing, block: _Block) -> bool:
        """Whether the science of ``block`` could not be collected after
        this plan's horizon instead."""
        visit = block.entry.visit
        if target.visit_windows and visit is not None:
            if not 0 <= visit < len(target.visit_windows):
                # A later visit of a series this plan begins: its window
                # follows from the first visit and is short.
                return True
            return float(target.visit_windows[visit].deadline) <= self.ctx.uend
        if target.deadline is not None:
            return float(target.deadline) <= self.ctx.uend
        return False
