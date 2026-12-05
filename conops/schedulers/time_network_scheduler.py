"""A planner that plans on a time-expanded network of the horizon, and says
how far its plan is from the most any plan could collect.

:class:`TimeNetworkScheduler` builds the network of
:mod:`conops.schedulers.bound`: the spacecraft at a target at each step, with
a transition for staying and one for each slew, at the least time that slew
can take. It uses the network for two things.

**The ceiling.** The network gives a ceiling on the merit-weighted science
(merit times the seconds of science collected) of every plan in the horizon,
by pricing each target's exposure and finding the best path at those prices.
After :meth:`~TimeNetworkScheduler.schedule`,
:attr:`~TimeNetworkScheduler.upper_bound_seconds` holds it,
:attr:`~TimeNetworkScheduler.merit_weighted_seconds` what the plan collects,
and :attr:`~TimeNetworkScheduler.gap` the share of the ceiling between them:
the most a better plan could add.

**The plan.** The best path through the network chooses targets by what the
slew to each costs from where the spacecraft is, as well as by merit, which a
plan built in order of merit does not. For the plan the scheduler builds the
network a second time, of the requests as the decoder has them and around
the blocks already placed, with each slew timed by the planner's slew model
(settle, cleanup and setup included) and each stay a whole number of steps.
It follows the best path from the start of the horizon, holding each target
to its exposure, its budgets, its visit windows and its cadence, and decodes
the stays it makes with the exact placement rules of
:class:`~conops.schedulers.LocalSearchScheduler`: every snapshot is checked
as that scheduler checks it, and one that does not fit is left out. A path
is followed for each share of the prices in :data:`PATHS`, at the prices of
the ceiling and at prices searched again on this network. The best decoded
plan is kept if it scores higher than the priority-first plan by the
scheduler's own objective, and local search then improves the plan kept, for
``time_limit`` seconds.

The plan is therefore never worse than
:class:`~conops.schedulers.PriorityScheduler`'s, and executes as planned.

No solver is called: the best path is found by dynamic programming and the
prices by a subgradient search, with NumPy alone.

**A visit series.** The later visits of a series have windows only once its
first visit is placed, so a pass that begins a series is planned around a
first visit that is held. Two first visits are tried: the one the
priority-first plan places, and the one the network chooses. For the second,
the network has every visit of the series, the later ones wherever some
first visit would put them, and a path fixes them as it takes the first, so
the first visit is chosen for what the whole series and the science around
it collect. The pass is planned around each, and the better plan is kept.

**Groups.** Where a group prefers its targets observed one after another,
a path that has just observed one of them counts the others for more, by the
merit model's contiguity weight, when it chooses what is next.

**Roll.** The network a plan is found on has a target only at the times it
can be observed at the roll the planner would use: the roll it asks for is
within the limit from the power-optimal roll, and the attitude at that roll
breaks no science constraint.

**The recorder and the battery.** The network holds each recorder's level
between contacts: a path a plan is decoded from does not begin a stay the
recorder has no room for, and is charged the price of the recorder's limits,
so it takes science that generates less where the recorder is the limit. The
battery's deficit is a priced limit too, so a path prefers attitudes that
light the panels where the battery is short; the charges themselves are
reserved by the planner where its forecast needs them.

**Momentum dumps.** A dump is reserved between observations, where the
forecast of the stored momentum along the plan reaches its level (see
:meth:`~conops.schedulers.PriorityScheduler.schedule`). The plan before the
dump is kept, and the pass that follows plans from the dump on, with the
dump a placed block of its network.

**Limits.** The network holds visibility, slews, placed blocks, earliest
starts and deadlines, visit windows, whole snapshots, sequences, cadence,
each target's exposure and time budgets, the recorder and the battery (see
:mod:`conops.schedulers.bound`). The network does not place charges or
dumps. The ceiling leaves out the rules that depend on the roll, and the
preference of a group, which forbids nothing. The ceiling
is on merit-weighted science, not on the scheduler's objective where
urgency, completion deficit or allocation bonuses change it.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import numpy as np

from ..config import MissionConfig
from ..targets import Plan, Pointing
from .bound import PRICE_ITERATIONS, TimeNetwork, UpperBound
from .local_search_scheduler import LocalSearchScheduler, _Decoded, _Snapshot
from .priority_scheduler import _Block, _collection_seconds

PATHS: tuple[float, ...] = (1.0, 0.7, 0.0)
"""The share of the prices counted against each target's merit for each path
tried, in the order they are tried. Each is tried at two sets of prices."""


PLAN_PRICE_ITERATIONS = 150
"""Price updates on the network a plan is found on, at most, starting from
the prices of the ceiling."""


class TimeNetworkScheduler(LocalSearchScheduler):
    """Plan along the best path through a time-expanded network of the
    horizon, and report the ceiling on what any plan could collect (see the
    module's description).

    Takes the arguments of :class:`~conops.schedulers.LocalSearchScheduler`,
    whose search improves the plan for ``time_limit`` seconds. Also:

    Args:
        price_iterations: Price updates of the ceiling's search, at most.
        paths: How many of the price shares in :data:`PATHS` to follow paths
            for.
    """

    scheduler_name = "time_network"

    def __init__(
        self,
        config: MissionConfig,
        targets: Sequence[Pointing],
        begin: datetime,
        end: datetime,
        *,
        price_iterations: int = PRICE_ITERATIONS,
        paths: int = len(PATHS),
        **options: object,
    ) -> None:
        super().__init__(config, targets, begin, end, **options)  # type: ignore[arg-type]
        if price_iterations < 1:
            raise ValueError("price_iterations must be at least 1")
        if not 0 <= paths <= len(PATHS):
            raise ValueError(f"paths must be between 0 and {len(PATHS)}")
        self.price_iterations = price_iterations
        self.paths = paths
        self.bound: UpperBound | None = None
        """The ceiling found for the plan last built, with its prices."""
        self.merit_weighted_seconds = 0.0
        """Merit times science seconds over the plan last built."""
        self.network_score: float | None = None
        """The objective of the best plan decoded from the network, before
        local search; None where none was decoded."""
        self.network_plan_kept = False
        """Whether that plan, and not the priority-first plan, is the one
        local search improved."""
        self._priced: dict[tuple[object, ...], float] = {}
        self._held_series: set[int] = set()

    @property
    def upper_bound_seconds(self) -> float | None:
        """The ceiling on merit-weighted science seconds in the horizon, for
        the plan last built."""
        return None if self.bound is None else self.bound.merit_weighted_seconds

    @property
    def gap(self) -> float | None:
        """The most a better plan could add to the plan last built, as a
        share of the ceiling."""
        if self.bound is None:
            return None
        return self.bound.gap(self.merit_weighted_seconds)

    def schedule(self) -> Plan:
        self.bound = None
        self.network_score = None
        self.network_plan_kept = False
        self._priced = {}
        self._held_series = set()
        plan = super().schedule()
        self.merit_weighted_seconds = self._merit_seconds(self.timeline)
        return plan

    def _merit_seconds(self, timeline: Sequence[_Block]) -> float:
        return sum(
            float(self._targets_by_obsid[int(block.entry.obsid)].merit)
            * _collection_seconds(block)
            for block in timeline
            if not block.is_fixed and int(block.entry.obsid) in self._targets_by_obsid
        )

    def _plan_once(self) -> Plan:
        ceiling: TimeNetwork | None = None
        if self.bound is None:
            # Before any science is placed: the ceiling is of everything the
            # plan has to place, around its fixed blocks.
            self._reserve_fixed()
            ceiling = TimeNetwork.of(self)
        start = self._repair_window(self._start_from_priority_plan())
        ours = self._networks_first_visits()
        if self._hold_opened_series():
            # With the first visits held, every plan decoded can hold the
            # later visits too: plan again around them.
            start = self._repair_window(self._start_from_priority_plan())
        chosen = self._with_network_plan(start, ceiling)
        if ours:
            chosen = self._with_first_visits(ours, chosen)
        best = self._best = self._search(chosen)
        return self._finish_best(best)

    def _unbegun_series(self) -> set[int]:
        """The targets whose visit series no plan or run has begun, and of
        which this plan keeps no visit."""
        return {
            int(target.obsid)
            for target in self.targets
            if getattr(target, "visit_series", None) is not None
            and target.series_anchor is None
            and int(target.obsid) not in self._kept_visit_windows
        }

    def _networks_first_visits(self) -> list[_Block]:
        """The first visit of each visit series not yet begun, where the
        best path through the network takes it and the decoder can place
        it there; none where the path takes no such visit.

        The network here has every visit of such a series, and the path
        fixes the later ones as it takes the first, so the first visit is
        chosen for what the whole series and everything around it collect.
        """
        series = self._unbegun_series()
        if not series or not self.paths:
            return []
        network = TimeNetwork.of(
            self,
            requests=list(self._by_obsid.values()),
            remaining=self._initial_remaining,
            blocks=self._fixed,
            planned=True,
            whole_series=True,
        )
        if network is None:
            return []
        # Of the paths at each share of the ceiling's prices, the one that
        # collects most.
        prices = network.prices_of(self._priced)
        merit = {obsid: float(t.merit) for obsid, t in self._targets_by_obsid.items()}
        visits, most = [], -1.0
        for share in PATHS[: self.paths]:
            path = network.rollout(prices, price_share=share)
            worth = sum(merit.get(v.obsid, 0.0) * v.seconds for v in path)
            if worth > most:
                visits, most = path, worth
        firsts = [n for n, v in enumerate(visits) if v.obsid in series and v.visit == 0]
        if not firsts:
            return []
        # Decoded with what the path takes before it, which decides the slew
        # it is reached by. The later visits have no windows yet.
        sequence = [
            _Snapshot(
                obsid=visit.obsid,
                seconds=seconds,
                release=visit.release if piece == 0 else None,
                visit=visit.visit,
            )
            for visit in visits[: firsts[-1] + 1]
            if not (visit.obsid in series and visit.visit)
            for piece, seconds in enumerate(network.snapshots(visit))
        ]
        # The priority-first plan has narrowed each first window to where it
        # has that visit: the decoder places this one in the window as it
        # was before, which the next priority-first plan restores.
        narrowed = {}
        for obsid in series:
            target = self._targets_by_obsid[obsid]
            before = target._window_before_plan
            if before is not None:
                request = self._by_obsid[obsid]
                narrowed[obsid] = (target.visit_windows, request.visit_candidates)
                target.visit_windows = [before]
                request.visit_candidates = [0]
        try:
            decoded = self._decode(sequence)
        finally:
            for obsid, (windows, candidates) in narrowed.items():
                self._targets_by_obsid[obsid].visit_windows = windows
                self._by_obsid[obsid].visit_candidates = candidates
        return [
            block
            for block in decoded.final.timeline
            if not block.is_fixed
            and block.entry.visit == 0
            and int(block.entry.obsid) in series
        ]

    def _with_first_visits(self, ours: list[_Block], chosen: _Decoded) -> _Decoded:
        """The better of ``chosen`` and the plan found with the first
        visits ``ours``, the network's, held in place of the priority-first
        plan's. The planner is left as the better plan's pass left it."""
        theirs = [block for block in self._kept if id(block) in self._held_series]
        rest = [block for block in self._kept if id(block) not in self._held_series]

        def same(a: _Block, b: _Block) -> bool:
            return int(a.entry.obsid) == int(b.entry.obsid) and (
                abs(float(a.ready) - float(b.ready)) < self.ctx.step_size
            )

        if len(ours) == len(theirs) and all(
            any(same(a, b) for b in theirs) for a in ours
        ):
            return chosen

        def planned_with(first: list[_Block]) -> _Decoded:
            self._kept = [*rest, *first]
            self._held_series = {id(block) for block in first}
            again = self._repair_window(self._start_from_priority_plan())
            return self._with_network_plan(again, None)

        other = planned_with(ours)
        if self._objective(other.final) > self._objective(chosen.final):
            return other
        return planned_with(theirs)

    def _hold_opened_series(self) -> bool:
        """Hold, for the rest of this plan, the first visit of each visit
        series the priority-first plan has just begun, where that plan has
        it. Returns whether it held any.

        The later visits of a series have their windows from when its first
        visit begins, so they can be planned only around a first visit that
        does not move. The priority-first plan places them after its first
        visit and then leaves that visit where it is; the decoder has no
        such rule, and a plan it decodes holds only the first visit. Held
        as a block every pass keeps, the first visit is fixed for the
        decoder too, and the later visits are requests like any other."""
        kept = {id(block) for block in self._kept}
        first = [
            block
            for block in self._greedy_timeline
            if not block.is_fixed
            and block.entry.visit == 0
            and id(block) not in kept
            and self._begins_series(int(block.entry.obsid))
        ]
        if not first:
            return False
        self._kept = [*self._kept, *first]
        self._held_series = {id(block) for block in first}
        return True

    def _begins_series(self, obsid: int) -> bool:
        """Whether the plan being built has given the target's visit series
        the windows of its later visits."""
        target = self._targets_by_obsid.get(obsid)
        return (
            target is not None
            and getattr(target, "visit_series", None) is not None
            and target.series_anchor is None
            and len(target.visit_windows) > 1
        )

    def _reserve_fixed(self) -> None:
        super()._reserve_fixed()
        # A first visit held from the priority-first plan has the slew that
        # plan reached it by; what precedes it now may be something else.
        changed = False
        for index, block in enumerate(self.timeline):
            if id(block) not in self._held_series:
                continue
            pred = self._pred_at(index)
            slew = self._connect(pred, block, self._earliest_start(pred))
            if slew is not None:
                self._apply_slew(block, slew)
                changed = True
        if changed:
            self._energy = self._charged_energy(self.timeline)

    def _with_network_plan(
        self, start: _Decoded, ceiling: TimeNetwork | None
    ) -> _Decoded:
        """The better of ``start`` and the best plan decoded from the
        network.

        The first pass of a plan finds the ceiling and its prices, on the
        network ``ceiling``. Every pass then builds the network its plan is
        found on: of the requests as the decoder has them, around the blocks
        the pass keeps, with slews as the planner's slew model times them.
        A pass after a dump was reserved keeps the plan before the dump, so
        its network is of what is left, and its paths are found at the
        prices of the first."""
        if self.bound is None:
            placed = self._merit_seconds(start.final.timeline)
            if ceiling is None:
                self.bound = UpperBound(placed, np.zeros(0), 0)
            else:
                self.bound = ceiling.bound(
                    iterations=self.price_iterations, lower=placed
                )
                self._priced = ceiling.priced(self.bound.prices)
        if not self.paths:
            return start
        network = TimeNetwork.of(
            self,
            requests=list(self._by_obsid.values()),
            remaining=self._initial_remaining,
            blocks=self._fixed,
            planned=True,
        )
        if network is None:
            return start
        # Paths are found at the ceiling's prices and at prices that hold
        # this network's paths to its limits, found from the ceiling's.
        # Which set gives the better path differs from plan to plan.
        given = network.prices_of(self._priced)
        searched = network.bound(iterations=PLAN_PRICE_ITERATIONS, prices=given).prices
        best: _Decoded | None = None
        tried: set[tuple[tuple[int, int | None, float, float], ...]] = set()
        for share in PATHS[: self.paths]:
            for prices in (searched, given):
                visits = network.rollout(prices, price_share=share)
                key = tuple((v.obsid, v.visit, v.seconds, v.release) for v in visits)
                if key in tried:
                    continue
                tried.add(key)
                sequence = [
                    _Snapshot(
                        obsid=visit.obsid,
                        seconds=seconds,
                        release=visit.release if piece == 0 else None,
                        visit=visit.visit,
                    )
                    for visit in visits
                    for piece, seconds in enumerate(network.snapshots(visit))
                ]
                decoded = self._decode(sequence)
                if best is None or self._objective(decoded.final) > self._objective(
                    best.final
                ):
                    best = decoded
        if best is None:
            return start
        self.network_score = self._objective(best.final)
        # Released where the decoder placed them, as the search expects.
        placed_plan = self._normalized_placements(best)
        self.network_plan_kept = self._objective(placed_plan.final) > self._objective(
            start.final
        )
        return placed_plan if self.network_plan_kept else start
