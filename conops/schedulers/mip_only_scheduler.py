"""A planner that builds its plan from a mixed-integer program alone.

:class:`MipOnlyScheduler` builds the time-expanded network of the horizon
(:class:`~conops.schedulers.bound.TimeNetwork`), solves the time-indexed
selection program over it
(:class:`~conops.schedulers.mip_scheduler.SelectionProgram`) and decodes what
the solver selected with the planner's exact placement rules: as the program
timed it, and with each stay lengthened to the time its place allows
(``SelectionProgram.lengthened``). The decoded plan that scores highest is
the plan.

A consecutive group with no window of its own is first given a start by a
program of the horizon that holds the group as one run it may place from any
slot, among everything else the plan could hold (``settle_groups``). The
group is then not begun before that time, or is left out of this plan.

It does not build a priority-first plan, does not search for prices or a
ceiling, follows no paths through the network and runs no local search, all
of which :class:`~conops.schedulers.MipScheduler` does around the same
program. It is a subclass of
:class:`~conops.schedulers.LocalSearchScheduler` for that class's decoder
only: the rules by which a snapshot is placed, slewed to and checked.

What it gives up against :class:`~conops.schedulers.MipScheduler`:

* there is no plan to fall back on, so the result is as good as the
  program's selection decodes, and an unsolved program gives a plan of the
  fixed activities alone;
* no ceiling is reported: :attr:`~MipOnlyScheduler.solver_gap` and
  :attr:`~MipOnlyScheduler.optimality_gap` are against the optimum of the
  program;
* science that could wait for a later plan is valued as any other.
"""

from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import cast

from ..config import MissionConfig
from ..targets import Plan, Pointing
from .bound import TimeNetwork, Visit
from .group_choices import LEFT_OUT, GroupChoices
from .local_search_scheduler import LocalSearchScheduler, _Decoded, _Snapshot
from .mip_scheduler import (
    SOLVERS,
    Reservation,
    SelectionProgram,
    Solution,
    Stay,
    _oxmip,
    _pywraplp,
)
from .priority_scheduler import ActivitySchedulingError, _Block, _collection_seconds

__all__ = ["MipOnlyScheduler"]

_Placed = Sequence[tuple[Stay, int, int]]


class MipOnlyScheduler(GroupChoices, LocalSearchScheduler):
    """Plan with a time-indexed mixed-integer program and nothing else (see
    the module's description).

    Args:
        solver: ``scip``, ``highs``, ``cbc``, ``gurobi`` or ``oxmip``.
        slot: The length of a slot of the program.
        solver_time_limit: Seconds the solver has for each program.
        mip_gap: The share of its bound the solver may stop within.
        workers: Threads the solver may use; 0 leaves it to the solver.
        idle_weight: Value added for each second of science selected,
            whatever its task.
        downlink_weight: What the program is given for the data the
            contacts of the horizon take off each recorder, as a share of
            the median merit a unit of data carries among the tasks that
            fill it (see
            :class:`~conops.schedulers.mip_scheduler.SelectionProgram`).
            With it the program keeps science that adds little data for
            when a recorder is full, and does not leave a contact with an
            empty one. 0 holds each recorder to its limit and values
            nothing else of it.
        slew_share: Which of the slews into a task, from each other task,
            a stay at it is given time for in the program, whatever comes
            before it: 0 the shortest, 0.5 the median, 1 the longest. The
            default is the median, where
            :class:`~conops.schedulers.MipScheduler` takes the lower
            quartile: with less than the slews the plan then needs, the
            program selects more than can be placed, the decoder leaves
            out what does not fit, and no search follows to fill the time.
        refinements: The most times the program is solved again, each time
            with the pairs of tasks its selection put one after the other
            sooner than the slew between them timed exactly. 0 solves it
            once.
        reorder_iterations: The most rounds of the 2-opt search for an
            order of the selection with shorter slews; 0 keeps the
            program's order.
        settle_groups: Whether a program chooses when each consecutive
            group with no window of its own begins, or that it is left out
            of this plan. Otherwise the groups begin by
            :class:`~conops.schedulers.PriorityScheduler`'s rule, which
            holds a group back from any visit window it would close.
        verbose: Whether the solver prints its log.

    The settings of the local search (``time_limit``, ``max_iterations``
    and the rest) are accepted and not used: no search is run.
    """

    scheduler_name = "mip_only"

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
        slew_share: float = 0.5,
        refinements: int = 0,
        reorder_iterations: int = 100,
        settle_groups: bool = True,
        verbose: bool = False,
        **options: object,
    ) -> None:
        super().__init__(config, targets, begin, end, **options)  # type: ignore[arg-type]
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
        self._choices = {}
        self.group_starts: dict[str, float | None] = {}
        """When the program began each consecutive group it was given to
        place in the plan last built, by the group's name; None for one it
        left out."""
        self.group_solution: Solution | None = None
        """What the solver returned for the program that placed them."""
        self.merit_weighted_seconds = 0.0
        """Merit times the seconds of science of the plan last built."""
        self.solutions: list[Solution] = []
        """What the solver returned for each program of the plan last
        built, in the order they were solved."""
        self.decoded_scores: list[float] = []
        """The objective of each plan decoded from the programs' selections."""

    @property
    def solver_statuses(self) -> list[str]:
        """The solver's status for each program of the plan last built."""
        return [solution.status for solution in self.solutions]

    @property
    def solver_gap(self) -> float | None:
        """The gap the solver reported for the last program of the plan last
        built: the share of its bound its own selection is short of it. None
        where no program was solved."""
        return self.solutions[-1].gap if self.solutions else None

    @property
    def optimality_gap(self) -> float | None:
        """How far the plan last built is below the solver's bound on the
        last program, as a share of the bound: the plan's value in the
        program's terms against the most the solver proved the program
        could select. None where no program was solved.

        This is the gap to the optimum of the program. The program holds
        each start to a slot and allows one slew time before each stay
        (``slew_share``), and the plan is what the exact rules then place of
        its selection, so the plan is usually a little below the selection
        and can be above it."""
        if not self.solutions:
            return None
        bound = self.solutions[-1].bound
        if bound <= 0:
            return 0.0
        science = sum(
            _collection_seconds(block)
            for block in self.timeline
            if not block.is_fixed and int(block.entry.obsid) in self._targets_by_obsid
        )
        # The program's own figure for the downlink it was given value for.
        value = self.score + self.idle_weight * science + self.solutions[-1].downlink
        return max(0.0, 1.0 - value / bound)

    def _merit_seconds(self, timeline: Sequence[_Block]) -> float:
        return sum(
            float(self._targets_by_obsid[int(block.entry.obsid)].merit)
            * _collection_seconds(block)
            for block in timeline
            if not block.is_fixed and int(block.entry.obsid) in self._targets_by_obsid
        )

    def schedule(self) -> Plan:
        """Build the plan from the program, within the wheels' momentum
        where the configuration tracks it."""
        self.search_iterations.clear()
        self.search_limits.clear()
        self.solutions = []
        self.decoded_scores = []
        self._choices = {}
        self.group_solution = None
        self.group_starts = self._proposed_group_starts() if self.settle_groups else {}
        self._choices = dict(self.group_starts)
        try:
            plan = self._plan_within_momentum(self._plan_once)
            self.merit_weighted_seconds = self._merit_seconds(self.timeline)
            return plan
        finally:
            for target in self.targets:
                self._close_planned_series(target)

    def _proposed_group_starts(self) -> dict[str, float | None]:
        """When the selection program begins each consecutive group this
        plan may begin, among everything else the plan could hold; empty
        where there is no such group or the program is not solved.

        The program is of the horizon with those groups left out, and each
        group as a run it may place whole from any slot, worth the merit of
        the science its members have left."""
        groups = self._groups_to_settle()
        if not groups:
            return {}
        trial = cast("MipOnlyScheduler", self._independent_trial())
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
        slew = trial._longest_slew_steps()
        reservations = []
        for group in groups:
            members = [m for m in self._group_members(group) if not m.done]
            reservations.append(
                Reservation(
                    group.name,
                    trial._run_seconds(members),
                    len(members),
                    trial._group_value(members),
                    slew,
                )
            )
        solution = self.group_solution = self._settled(network, reservations)
        if solution.status not in ("optimal", "feasible"):
            return {}
        # Not begun before the slew the run leaves time for, so that what
        # the program put before the group can end where its time begins.
        return {
            group.name: (
                network.start + solution.reserved[group.name] * network.step + slew
                if group.name in solution.reserved
                else LEFT_OUT
            )
            for group in groups
        }

    def _settled(
        self, network: TimeNetwork, reservations: Sequence[Reservation]
    ) -> Solution:
        """What the solver returns for the horizon with each consecutive
        group as a run it may place whole."""
        return SelectionProgram(
            network,
            slot_seconds=self.slot.total_seconds(),
            idle_weight=self.idle_weight,
            slew_share=self.slew_share,
            reservations=reservations,
            downlink_weight=self.downlink_weight,
        ).solve(
            solver=self.solver,
            time_limit=self.solver_time_limit,
            gap=self.mip_gap,
            workers=self.workers,
            verbose=self.verbose,
        )

    def _plan_once(self) -> Plan:
        self._reserve_fixed()
        # Copies, because placing science reconnects the fixed blocks' slews.
        self._fixed = [self._copy_block(block) for block in self.timeline]
        self._initialize_decoder()
        self._greedy_timeline = list(self.timeline)
        self.initial_score = self.start_score = 0.0
        self._kept_priority_plan = False
        best = self._decoded_in_order()
        if best is None:
            # Nothing selected: the fixed activities alone.
            self.score = 0.0
            self._set_unplaced(self._initial_remaining)
            return self._finish(self.timeline)
        best = self._best = self._normalized_placements(best)
        self.score = self._objective(best.final)
        self._set_unplaced(best.final.remaining)
        return self._finish(best.final.timeline)

    def _decoded_in_order(self) -> _Decoded | None:
        """The plan decoded from the program (see
        :meth:`_decoded_from_program`), solved again without each request
        that follows others (``Pointing.observe_after``) and that the
        decoder left out. The program does not know the order: it can give
        such a request time that the decoder then leaves empty, because the
        requests it follows are not observed before it."""
        requests = self._by_obsid
        best = self._decoded_from_program()
        while best is not None:
            left_out = {
                obsid
                for obsid in self._follows
                if obsid in self._by_obsid
                and 0.0 < self._initial_remaining[obsid] <= best.final.remaining[obsid]
            }
            if not left_out:
                break
            self._by_obsid = {
                obsid: request
                for obsid, request in self._by_obsid.items()
                if obsid not in left_out
            }
            best = self._decoded_from_program()
        self._by_obsid = requests
        return self._decoded_before_sources(best)

    def _decoded_before_sources(self, best: _Decoded | None) -> _Decoded | None:
        """``best``, or the plan decoded from its sequence with each request
        that waits (``Pointing.wait_after``) and was left out moved before
        the first snapshot of what it waits after, where that scores higher.
        The program does not know the wait: it can order a request less than
        its wait after another, where the decoder then leaves it out."""
        if best is None:
            return None
        left_out = {
            obsid
            for obsid in self._waits
            if obsid in self._by_obsid
            and 0.0 < self._initial_remaining[obsid] <= best.final.remaining[obsid]
        }
        if not left_out:
            return best
        categories = self.config.observation_categories
        sequence = list(best.sequence)
        for obsid in sorted(left_out):
            keys = {wait.key for wait in self._waits[obsid]}
            first = next(
                (
                    k
                    for k, snapshot in enumerate(sequence)
                    if ("request", snapshot.obsid) in keys
                    or ("category", categories.get_category(snapshot.obsid).name)
                    in keys
                ),
                None,
            )
            if first is None:
                continue
            # Released from the times the program gave them after the source.
            own = [
                s.model_copy(update={"release": None})
                for s in sequence[first:]
                if s.obsid == obsid
            ]
            rest = [s for s in sequence[first:] if s.obsid != obsid]
            sequence = [*sequence[:first], *own, *rest]
        trial = self._decode(sequence)
        if self._objective(trial.final) > self._objective(best.final):
            self.decoded_scores.append(self._objective(trial.final))
            return trial
        return best

    def _decoded_from_program(self) -> _Decoded | None:
        """The best plan decoded from the program's selections; None where
        there is no science to plan or the solver selected none."""
        network = TimeNetwork.of(
            self,
            requests=list(self._by_obsid.values()),
            remaining=self._initial_remaining,
            blocks=self._fixed,
            planned=True,
        )
        if network is None:
            return None
        program = SelectionProgram(
            network,
            slot_seconds=self.slot.total_seconds(),
            idle_weight=self.idle_weight,
            slew_share=self.slew_share,
            downlink_weight=self.downlink_weight,
        )
        candidates: list[tuple[Sequence[Stay], _Placed | None]] = []
        pairs: set[tuple[int, int]] = set()
        hint: list[tuple[int, int | None, float]] = []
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
            self.solutions.append(solution)
            stays = solution.stays
            if stays:
                # Where the program put each stay, and packed from the start.
                held = [(stay, stay.begins - stay.lead, stay.begins) for stay in stays]
                candidates += [(stays, held), (stays, None)]
                # The same stays, each as long as its place allows.
                longer = program.lengthened(stays)
                if longer != stays:
                    held = [
                        (stay, stay.begins - stay.lead, stay.begins) for stay in longer
                    ]
                    candidates += [(longer, held), (longer, None)]
                if self.reorder_iterations:
                    shorter = program.reordered(stays, self.reorder_iterations)
                    if shorter != stays:
                        candidates += [
                            (shorter, program.timed(shorter)),
                            (shorter, None),
                        ]
            short = program.short_slews(stays) - pairs
            if not short:
                break
            pairs |= short
            hint = [
                (
                    int(network.obsids[stay.task]),
                    network.visits[stay.task],
                    float(network.start + stay.begins * network.step),
                )
                for stay in stays
            ]
        best: _Decoded | None = None
        kept: Sequence[Stay] = ()
        for order, placed in candidates:
            decoded = self._decode(_sequence(network, order, placed))
            score = self._objective(decoded.final)
            self.decoded_scores.append(score)
            if best is None or score > self._objective(best.final):
                best, kept = decoded, order
        return self._exchanged_for_sun_change(network, best, kept)

    def _exchanged_for_sun_change(
        self, network: TimeNetwork, best: _Decoded | None, order: Sequence[Stay]
    ) -> _Decoded | None:
        """``best``, or the plan decoded from its order with neighboring
        stays exchanged where the decoder scores that higher.

        The program does not know the price of a slew's Sun-vector change
        (``sun_vector_change_weight``), which the decoder's score includes,
        so with the weight set each pair of neighbors is tried the other
        way round, once, from the first to the last.
        """
        if best is None or not self._sun_change_weight:
            return best
        order = list(order)
        for n in range(len(order) - 1):
            trial = [*order[:n], order[n + 1], order[n], *order[n + 2 :]]
            decoded = self._decode(_sequence(network, trial, None))
            score = self._objective(decoded.final)
            if score > self._objective(best.final):
                self.decoded_scores.append(score)
                best, order = decoded, trial
        return best


def _sequence(
    network: TimeNetwork, order: Sequence[Stay], placed: _Placed | None
) -> list[_Snapshot]:
    """The snapshots of ``order`` for the decoder: each stay released when
    its slew starts in ``placed``, or as soon as the one before it ends
    where ``placed`` is None."""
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
