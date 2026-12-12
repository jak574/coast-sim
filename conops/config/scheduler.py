"""Configuration for how a simulation schedules its observations."""

from __future__ import annotations

from datetime import timedelta
from enum import Enum
from typing import Annotated, Literal

from pydantic import Field, model_validator

from ._base import ConfigModel


class SchedulerMode(str, Enum):
    """How a simulation decides what to observe."""

    DISPATCH = "dispatch"
    """QueueDITL picks each next target as the simulation runs."""
    PLANNED = "planned"
    """A scheduler builds one plan for the whole run, which DITL executes."""
    ROLLING = "rolling"
    """RollingHorizonDITL rebuilds the plan as the simulation runs."""


class SchedulerKind(str, Enum):
    """Which scheduler builds plans in planned and rolling modes."""

    PRIORITY = "priority"
    """PriorityScheduler: priority order, earliest fit."""
    LOCAL_SEARCH = "local_search"
    """LocalSearchScheduler: priority-first, then improved by local search."""
    CP_SAT = "cp_sat"
    """CpSatScheduler: OR-Tools CP-SAT, chunk by chunk (needs coast-sim[cpsat])."""
    CONSTRAINED_FIRST = "constrained_first"
    """ConstrainedFirstScheduler: time-bound requests first, then unbroken
    groups, then the rest, each by merit."""
    PRICE_BASED = "price_based"
    """PriceBasedScheduler: prices the horizon's time, then places requests
    by what they pay for it."""
    TIME_NETWORK = "time_network"
    """TimeNetworkScheduler: plans along the best path through a
    time-expanded network of the horizon, then local search, and reports a
    ceiling on what any plan could collect."""
    SKELETON_SEARCH = "skeleton_search"
    """SkeletonSearchScheduler: settles when each consecutive group runs,
    the order of filling, and what is left out or held, by building and
    scoring the plan for each alternative."""
    MIP = "mip"
    """MipScheduler: selects what to observe, and when each consecutive
    group begins, with a time-indexed mixed-integer program, decodes it
    with the planner's rules, then local search (needs coast-sim[cpsat])."""
    MIP_ONLY = "mip_only"
    """MipOnlyScheduler: the same time-indexed mixed-integer program, solved
    and decoded with the planner's rules, with no priority-first plan,
    ceiling or local search around it."""
    CP_SAT_ONLY = "cp_sat_only"
    """CpSatOnlyScheduler: one OR-Tools CP-SAT interval model of the whole
    horizon, decoded with the planner's rules, with no chunks, priority-first
    plan or local search (needs coast-sim[cpsat])."""


_SEARCH_FIELDS = (
    "seed",
    "time_limit",
    "max_iterations",
    "earliness_weight",
    "neighborhood",
    "history_length",
)
"""Settings of the local search, which the CP-SAT scheduler also runs."""
_SOLVER_FIELDS = (
    "solver_time_limit",
    "solver_deterministic_time",
    "chunk_seconds",
    "workers",
    "max_candidates",
    "local_search_first",
)
"""Settings of the CP-SAT scheduler only."""
_SHARED_SOLVER_FIELDS = ("solver_time_limit", "workers")
"""Settings of the CP-SAT scheduler the MIP scheduler also takes."""
_MIP_FIELDS = (
    "mip_solver",
    "mip_gap",
    "slot_seconds",
    "slew_share",
    "downlink_weight",
)
"""Settings of the MIP schedulers only."""
_MIP_KINDS = (SchedulerKind.MIP, SchedulerKind.MIP_ONLY)
"""The schedulers that solve the time-indexed program."""
_ONE_MODEL_KINDS = (*_MIP_KINDS, SchedulerKind.CP_SAT_ONLY)
"""The schedulers that solve one model of the horizon within
``solver_time_limit``, with ``workers`` and to ``mip_gap``."""
_INTERVAL_FIELDS = ("window", "ceiling", "cp_sat_backend")
"""Settings of the CP-SAT-only scheduler only."""


class ReplanSettings(ConfigModel):
    """When a rolling-horizon simulation replans."""

    horizon_seconds: float = Field(
        default=86400.0,
        gt=0,
        description="How far ahead the plan written at each replan reaches",
    )
    context_seconds: float | None = Field(
        default=None,
        gt=0,
        description=(
            "How far ahead each replan plans, when that is further than "
            "horizon_seconds: the scheduler plans this far, and only the "
            "activities that begin within horizon_seconds are written to the "
            "plan. None plans horizon_seconds and writes all of it"
        ),
    )
    replan_interval_seconds: float = Field(
        default=43200.0, gt=0, description="Time between scheduled replans"
    )
    commit_lead_time_seconds: float = Field(
        default=0.0,
        ge=0,
        description="Time between building a plan and it taking effect",
    )
    rapid_replans: bool = Field(
        default=True,
        description="Whether a ToO with a close deadline triggers an immediate replan",
    )
    allow_interrupts: bool = Field(
        default=True,
        description="Whether a rapid replan may cut short the observation in progress",
    )

    @model_validator(mode="after")
    def _context_reaches_horizon(self) -> ReplanSettings:
        if (
            self.context_seconds is not None
            and self.context_seconds < self.horizon_seconds
        ):
            raise ValueError(
                "context_seconds must be at least horizon_seconds: a plan "
                "cannot be written further ahead than it is planned"
            )
        return self


class AllocationSettings(ConfigModel):
    """A long-range allocator for dispatch and rolling simulations.

    See :class:`~conops.schedulers.LongRangeAllocator`.
    """

    bin_seconds: float = Field(
        default=86400.0, gt=0, description="Length of each allocation bin"
    )
    efficiency: float = Field(
        default=0.75,
        gt=0,
        le=1,
        description="Fraction of each bin expected to hold science",
    )
    reserve: float = Field(
        default=0.1,
        ge=0,
        lt=1,
        description="Fraction of that capacity held back for unplanned work, such as ToOs",
    )
    solver: Literal["milp", "oxmip", "greedy"] = Field(
        default="milp",
        description=(
            "milp solves the allocation optimally with HiGHS and needs OR-Tools "
            "(coast-sim[cpsat]); oxmip solves the same program with the oxmip "
            "solver and needs the oxmip Python package; greedy is a quick heuristic"
        ),
    )
    time_limit_seconds: float = Field(
        default=10.0,
        gt=0,
        description="Seconds the MILP solver may search per allocation",
    )
    bonus: float = Field(
        default=0.5,
        ge=0,
        description=(
            "Fraction of a request's value its allocated time gains, in the bin "
            "it is allocated to; how strongly scheduling follows the allocation"
        ),
    )


class SchedulerConfig(ConfigModel):
    """How a simulation schedules its observations.

    Used by :func:`conops.ditl.create_ditl` to build the matching simulation.
    The default, ``dispatch``, is queue scheduling with
    :class:`~conops.ditl.QueueDITL`, which uses only ``allocation``.
    ``replanning`` applies to ``rolling`` mode only, and ``allocation`` to
    ``dispatch`` and ``rolling`` modes.

    In ``planned`` and ``rolling`` modes, ``kind`` picks the scheduler that
    builds plans. Its settings left unset take the scheduler's defaults.
    Search settings apply to the local-search and CP-SAT schedulers, and
    solver settings to the CP-SAT scheduler only; setting one for a
    scheduler that does not use it is an error.
    """

    mode: SchedulerMode = Field(
        default=SchedulerMode.DISPATCH,
        description="dispatch, planned or rolling",
    )
    kind: SchedulerKind = Field(
        default=SchedulerKind.PRIORITY,
        description="Scheduler that builds plans in planned and rolling modes",
    )
    include_passes: bool = Field(
        default=True, description="Whether plans reserve ground-station passes"
    )
    # "unlimited" rather than null, which the YAML writer leaves out like
    # every other unset setting, so a saved configuration would come back
    # with the default.
    successor_retries: Annotated[int, Field(ge=0)] | Literal["unlimited"] = Field(
        default=3,
        description=(
            "Later starts to try in a gap once a snapshot fits but the activity "
            "after it cannot be reached; unlimited tries every start"
        ),
    )
    seed: int | None = Field(
        default=None,
        description=(
            "Random seed for local search and CP-SAT; defaults to random_seed. "
            "The priority scheduler breaks ties with random_seed"
        ),
    )
    time_limit: float | None = Field(
        default=None,
        ge=0,
        description="Seconds of local search per plan",
    )
    max_iterations: int | None = Field(
        default=None,
        ge=0,
        description="Local-search changes to try at most, for reproducible plans",
    )
    earliness_weight: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "Optional fraction of a deadline request's value lost by starting "
            "at its deadline; defaults to no discount"
        ),
    )
    neighborhood: int | None = Field(
        default=None, ge=1, description="Positions apart a local-search move can be"
    )
    history_length: int | None = Field(
        default=None, ge=1, description="Late-acceptance history length"
    )
    solver_time_limit: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Seconds CP-SAT may search per chunk, or the MIP solver per program"
        ),
    )
    solver_deterministic_time: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Units of CP-SAT's deterministic time the search may take, shared "
            "across the chunks, so it ends at the same point every run; with "
            "workers 1 and a seed, runs repeat exactly. The wall-clock limit "
            "still applies"
        ),
    )
    chunk_seconds: float | None = Field(
        default=None, gt=0, description="Length of each chunk CP-SAT solves"
    )
    workers: int | None = Field(
        default=None, ge=1, description="CP-SAT search workers, or MIP solver threads"
    )
    max_candidates: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Candidate snapshots per CP-SAT chunk, or stays in the CP-SAT-only model"
        ),
    )
    window: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Consecutive stays one CP-SAT model of the CP-SAT-only scheduler replaces"
        ),
    )
    cp_sat_backend: Literal["auto", "gpu", "ortools", "oxmip"] | None = Field(
        default=None,
        description=(
            "CP-SAT-only backend. Auto uses the oxmip GPU interval search when "
            "available and OR-Tools otherwise. Select oxmip for CPU constraint search."
        ),
    )
    ceiling: bool | None = Field(
        default=None,
        description=(
            "Whether the CP-SAT-only scheduler finds the ceiling on any plan "
            "before it plans"
        ),
    )
    local_search_first: bool | None = Field(
        default=None,
        description=(
            "Whether the CP-SAT scheduler runs its local search before its "
            "chunks, which then start from the searched plan, not after them"
        ),
    )
    mip_solver: Literal["scip", "highs", "cbc", "gurobi", "oxmip"] | None = Field(
        default=None,
        description=(
            "Solver of the MIP scheduler: scip, highs or cbc, which come with "
            "OR-Tools, gurobi where OR-Tools finds a licensed installation, or "
            "oxmip, through its own Python package; defaults to scip"
        ),
    )
    mip_gap: float | None = Field(
        default=None,
        ge=0,
        lt=1,
        description=(
            "Share of its bound the MIP solver may stop within; HiGHS stops "
            "at its own gap"
        ),
    )
    slot_seconds: float | None = Field(
        default=None,
        gt=0,
        description="Length of a slot of the MIP scheduler's program",
    )
    slew_share: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "Which of the slews into a task, from each other task, the MIP "
            "scheduler's program allows for before it, as a quantile: 0 is "
            "the shortest and 1 the longest; defaults to the scheduler's own"
        ),
    )
    downlink_weight: float | None = Field(
        default=None,
        ge=0,
        description=(
            "What the MIP scheduler's program is given for data downlinked "
            "inside its horizon, as a share of the median merit a unit of "
            "data carries among the tasks that fill the recorder, so that "
            "no contact is left with an empty recorder while such science "
            "waits; 0 or unset holds the recorder to its limit only"
        ),
    )
    replanning: ReplanSettings = Field(
        default_factory=ReplanSettings,
        description="Replanning schedule for rolling mode",
    )
    allocation: AllocationSettings | None = Field(
        default=None,
        description=(
            "Long-range allocation for dispatch and rolling modes; unset for none"
        ),
    )

    @model_validator(mode="after")
    def _settings_fit_the_scheduler(self) -> SchedulerConfig:
        unused: list[str] = []
        if self.kind in (
            SchedulerKind.PRIORITY,
            SchedulerKind.CONSTRAINED_FIRST,
            SchedulerKind.PRICE_BASED,
            SchedulerKind.SKELETON_SEARCH,
        ):
            unused += [f for f in _SEARCH_FIELDS if getattr(self, f) is not None]
        if self.kind is not SchedulerKind.CP_SAT:
            unused += [
                f
                for f in _SOLVER_FIELDS
                if getattr(self, f) is not None
                and not (self.kind in _ONE_MODEL_KINDS and f in _SHARED_SOLVER_FIELDS)
                and not (
                    self.kind is SchedulerKind.CP_SAT_ONLY and f == "max_candidates"
                )
            ]
        if self.kind not in _MIP_KINDS:
            unused += [
                f
                for f in _MIP_FIELDS
                if getattr(self, f) is not None
                and not (self.kind is SchedulerKind.CP_SAT_ONLY and f == "mip_gap")
            ]
        if self.kind is not SchedulerKind.CP_SAT_ONLY:
            unused += [f for f in _INTERVAL_FIELDS if getattr(self, f) is not None]
        if unused:
            raise ValueError(
                f"{', '.join(unused)} do not apply to the {self.kind.value} scheduler"
            )
        if self.allocation is not None and self.mode is SchedulerMode.PLANNED:
            raise ValueError(
                "allocation applies to dispatch and rolling modes; a planned "
                "run already plans the whole run at once"
            )
        return self

    def scheduler_options(self) -> dict[str, object]:
        """Return the scheduler's settings as keyword arguments for its class.

        ``include_passes`` is left out: :class:`~conops.ditl.RollingHorizonDITL`
        takes it as an argument of its own.
        """
        options: dict[str, object] = {
            name: getattr(self, name)
            for name in (*_SEARCH_FIELDS, *_SOLVER_FIELDS, *_INTERVAL_FIELDS)
            if getattr(self, name) is not None and name != "chunk_seconds"
        }
        # The schedulers take None for trying every start.
        options["successor_retries"] = (
            None if self.successor_retries == "unlimited" else self.successor_retries
        )
        if self.chunk_seconds is not None:
            options["chunk"] = timedelta(seconds=self.chunk_seconds)
        if self.mip_solver is not None:
            options["solver"] = self.mip_solver
        if self.mip_gap is not None:
            options["mip_gap"] = self.mip_gap
        if self.slot_seconds is not None:
            options["slot"] = timedelta(seconds=self.slot_seconds)
        if self.slew_share is not None:
            options["slew_share"] = self.slew_share
        if self.downlink_weight is not None:
            options["downlink_weight"] = self.downlink_weight
        return options
