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
plan built in order of merit does not. The scheduler follows that path from
the start of the horizon, holding each target to its exposure, and decodes
the stays it makes with the exact placement rules of
:class:`~conops.schedulers.LocalSearchScheduler`: every snapshot is checked
as that scheduler checks it, and one that does not fit is left out. A few
paths are tried, with the prices counted in full, in part and not at all.
The best decoded plan is kept if it scores higher than the priority-first
plan by the scheduler's own objective, and local search then improves the
plan kept, for ``time_limit`` seconds.

The plan is therefore never worse than
:class:`~conops.schedulers.PriorityScheduler`'s, and executes as planned.

No solver is called: the best path is found by dynamic programming and the
prices by a subgradient search, with NumPy alone.

**Limits.** The network knows visibility, slews, fixed blocks and each
target's exposure and time budgets. Visit windows, cadence, consecutive
groups, deadlines, the recorder, the battery and momentum are the decoder's:
it enforces them, but the path is chosen without them, so on a problem they
decide the network's plan can score below the priority-first plan, which is
then the plan kept. The ceiling leaves them out too, and is looser there.
The ceiling is on merit-weighted science, not on the scheduler's objective
where urgency, completion deficit or allocation bonuses change it.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from ..config import MissionConfig
from ..targets import Plan, Pointing
from .bound import PRICE_ITERATIONS, TimeNetwork, UpperBound
from .local_search_scheduler import LocalSearchScheduler, _Decoded, _Snapshot
from .priority_scheduler import _Block, _collection_seconds

PATHS: tuple[float, ...] = (0.9, 0.5, 0.0)
"""The share of the prices counted against each target's merit for each path
tried, in the order they are tried."""

SLEW_FACTOR = 1.05
SLEW_EXTRA_SECONDS = 60.0
"""A plan's paths are found with every slew this much longer than the least
it can take: the planner's exact slews are a little longer, and start on a
step."""


class TimeNetworkScheduler(LocalSearchScheduler):
    """Plan along the best path through a time-expanded network of the
    horizon, and report the ceiling on what any plan could collect (see the
    module's description).

    Takes the arguments of :class:`~conops.schedulers.LocalSearchScheduler`,
    whose search improves the plan for ``time_limit`` seconds. Also:

    Args:
        price_iterations: Price updates of the ceiling's search, at most.
        paths: How many paths to decode, of :data:`PATHS`.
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
        self._network: TimeNetwork | None = None
        self._network_sequence: list[_Snapshot] | None = None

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
        self._network = None
        self._network_sequence = None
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
        first_pass = self._network is None and self.bound is None
        if first_pass:
            # Before anything is placed: the network is of the whole problem.
            self._reserve_fixed()
            self._network = TimeNetwork.of(self)
        start = self._repair_window(self._start_from_priority_plan())
        chosen = self._with_network_plan(start, first_pass)
        best = self._best = self._search(chosen)
        return self._finish_best(best)

    def _with_network_plan(self, start: _Decoded, first_pass: bool) -> _Decoded:
        """The better of ``start`` and the best plan decoded from the
        network. The first pass of a plan finds the ceiling and the paths; a
        pass after a dump was reserved decodes the path kept again."""
        network = self._network
        if network is None:
            return start
        if first_pass:
            lower = self._merit_seconds(start.final.timeline)
            self.bound = network.bound(iterations=self.price_iterations, lower=lower)
            lengthened = network.with_slews(SLEW_FACTOR, SLEW_EXTRA_SECONDS)
            sequences = [
                [
                    _Snapshot(
                        obsid=visit.obsid,
                        seconds=seconds,
                        release=visit.release if piece == 0 else None,
                    )
                    for visit in lengthened.rollout(
                        self.bound.prices, price_share=share
                    )
                    for piece, seconds in enumerate(network.snapshots(visit))
                ]
                for share in PATHS[: self.paths]
            ]
        else:
            sequences = [self._network_sequence] if self._network_sequence else []
        best: _Decoded | None = None
        for sequence in sequences:
            decoded = self._decode(sequence)
            if best is None or self._objective(decoded.final) > self._objective(
                best.final
            ):
                best = decoded
        if best is None:
            return start
        self._network_sequence = list(best.sequence)
        self.network_score = self._objective(best.final)
        # Released where the decoder placed them, as the search expects.
        placed = self._normalized_placements(best)
        self.network_plan_kept = self._objective(placed.final) > self._objective(
            start.final
        )
        return placed if self.network_plan_kept else start
