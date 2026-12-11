"""A planner that builds its plan with CP-SAT interval models of the horizon.

:class:`CpSatOnlyScheduler` builds the time-expanded network of the horizon
(:class:`~conops.schedulers.bound.TimeNetwork`) for what it says of each
task: when it is visible, when a stay may begin and a slew may start, and
the slew between each pair. :class:`~conops.schedulers.interval_program.IntervalProgram`
builds an order of stays over the whole horizon with a greedy rule and then
improves it with OR-Tools CP-SAT a neighborhood at a time: a run of
consecutive stays is taken out, and an interval model (an optional interval
for each stay that could go there, a circuit that orders the stays kept with
the slew between each pair, and the limits on exposure, visits, budgets,
cadence and the recorders) chooses what goes between the stays on either
side. Every stay of the horizon is a candidate for every neighborhood its
visibility reaches. The planner decodes the final order with its exact
placement rules, once at the model's times and once packed from the start of
the horizon. The better decoded plan is the plan.

Against :class:`~conops.schedulers.CpSatScheduler` it leaves out:

* the chunks: a neighborhood is a run of stays of one order of the whole
  horizon, not a span of time planned on its own, so a stay of any task
  can move into any neighborhood;
* the priority-first plan the chunks start from and are compared with, and
  the local search that follows them;
* a candidate for each snapshot: a candidate here is a whole stay, of any
  length the task allows, which the decoder cuts into snapshots;
* the battery and share terms of the chunk model: the recorders are in
  this model, and the decoder checks them, the battery and momentum.

It is not :class:`~conops.schedulers.MipOnlyScheduler` with another solver:
the model has no slots, and its slews are those between the stays it orders.

What it gives up:

* there is no plan to fall back on, so the result is as good as the final
  order decodes;
* :attr:`~CpSatOnlyScheduler.solver_gap` and
  :attr:`~CpSatOnlyScheduler.optimality_gap` are against a bound that
  counts only the horizon's time, each task's exposure and visibility and
  the time budgets. It holds for the whole horizon and is far looser than
  a mixed-integer solver's bound on a time-indexed model, so the gaps
  overstate how far the plan is from the best;
* consecutive groups begin by :class:`~conops.schedulers.PriorityScheduler`'s
  rule.

Needs OR-Tools: ``coast-sim[cpsat]``.
"""

from collections.abc import Sequence
from datetime import datetime

from ..config import MissionConfig
from ..targets import Pointing
from .bound import TimeNetwork
from .interval_program import IntervalProgram, _cp_model
from .local_search_scheduler import _Decoded
from .mip_only_scheduler import MipOnlyScheduler, _sequence
from .mip_scheduler import Solution

__all__ = ["CpSatOnlyScheduler"]


class CpSatOnlyScheduler(MipOnlyScheduler):
    """Plan with one CP-SAT interval model of the horizon and nothing else
    (see the module's description).

    Args:
        solver_time_limit: Seconds the search has in all.
        mip_gap: The share of the bound the search may stop within.
        workers: CP-SAT's search workers; 0 leaves the number to CP-SAT,
            which then uses every core. With more than one, two runs can
            end at different orders.
        idle_weight: Value added for each second of science kept, whatever
            its task.
        window: How many consecutive stays of the order one CP-SAT
            model replaces.
        max_candidates: The most stays one model holds: those taken out,
            then the stays not in the order that gain the most value for
            the time they take there. The circuit has an arc for each pair
            of stays one of which may follow the other, so a model grows
            with the square of this number.
        verbose: Whether CP-SAT prints its log.

    It is a subclass of :class:`~conops.schedulers.MipOnlyScheduler` for
    that class's decoding and its report of the solver's gaps. The settings
    of the local search are accepted and not used.
    """

    scheduler_name = "cp_sat_only"

    def __init__(
        self,
        config: MissionConfig,
        targets: Sequence[Pointing],
        begin: datetime,
        end: datetime,
        *,
        solver_time_limit: float = 60.0,
        mip_gap: float = 0.05,
        workers: int = 0,
        idle_weight: float = 0.0,
        window: int = 10,
        max_candidates: int = 60,
        verbose: bool = False,
        **options: object,
    ) -> None:
        # The planner beneath MipOnlyScheduler: none of that class's own
        # settings (its solver, slot and the rest) apply to this model.
        super(MipOnlyScheduler, self).__init__(
            config,
            targets,
            begin,
            end,
            **options,  # type: ignore[arg-type]
        )
        if solver_time_limit <= 0:
            raise ValueError("solver_time_limit must be positive")
        if not 0 <= mip_gap < 1:
            raise ValueError("mip_gap must be at least 0 and less than 1")
        if workers < 0 or idle_weight < 0:
            raise ValueError("workers and idle_weight must not be negative")
        if window < 1 or max_candidates < 1:
            raise ValueError("window and max_candidates must be positive")
        _cp_model()
        self.solver = "cp_sat"
        self.solver_time_limit = solver_time_limit
        self.mip_gap = mip_gap
        self.workers = workers
        self.idle_weight = idle_weight
        self.window = window
        self.neighborhoods = (0, 0)
        """How many neighborhoods CP-SAT was given for the plan last
        built, and how many of them improved the order."""
        self.first_value = 0.0
        """The value, in the model's terms, of the order the search of the
        plan last built started from."""
        self.max_candidates = max_candidates
        self.verbose = verbose
        self.settle_groups = False
        self._choices = {}
        self.group_starts: dict[str, float | None] = {}
        self.group_solution: Solution | None = None
        self.merit_weighted_seconds = 0.0
        """Merit times the seconds of science of the plan last built."""
        self.solutions: list[Solution] = []
        """What CP-SAT returned for the model of the plan last built."""
        self.decoded_scores: list[float] = []
        """The objective of each plan decoded from CP-SAT's order."""

    def _decoded_from_program(self) -> _Decoded | None:
        """The better plan decoded from CP-SAT's order; None where there is
        no science to plan or CP-SAT kept none."""
        network = TimeNetwork.of(
            self,
            requests=list(self._by_obsid.values()),
            remaining=self._initial_remaining,
            blocks=self._fixed,
            planned=True,
        )
        if network is None:
            return None
        program = IntervalProgram(
            network,
            idle_weight=self.idle_weight,
            window=self.window,
            max_candidates=self.max_candidates,
        )
        solution = program.solve(
            time_limit=self.solver_time_limit,
            gap=self.mip_gap,
            workers=self.workers,
            seed=self.seed,
            verbose=self.verbose,
        )
        self.solutions.append(solution)
        self.neighborhoods = (program.rounds, program.improvements)
        self.first_value = program.first_value
        if not solution.stays:
            return None
        best: _Decoded | None = None
        for placed in (program.placed, None):
            decoded = self._decode(_sequence(network, solution.stays, placed))
            score = self._objective(decoded.final)
            self.decoded_scores.append(score)
            if best is None or score > self._objective(best.final):
                best = decoded
        return best
