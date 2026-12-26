"""Scheduled activities: fixed-time blocks with no science.

A maintenance window, a calibration that needs the spacecraft still, or a
block set aside for an engineering test is a :class:`ScheduledActivity`: it
has a start and a duration, the spacecraft holds the attitude it has in
``ACTIVITY`` mode for its length, and no science is observed meanwhile. The
schedulers reserve activities as fixed blocks, as they reserve ground passes,
and both simulations execute them: dispatch ends the observation under way at
the activity's start, starts none whose slew or collection would run into it,
and starts none until it ends; the planned simulation commands the plan's
activity entries.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from ..common import ACSMode, ObsType, unixtime_from
from ..config import ActivityAttitude, MissionConfig
from .plan_entry import PlanEntry

ACTIVITY_OBSID = 998000
"""Obsids given to activities without one, in order."""
CHARGE_OBSID = 999000
"""The first obsid of the charging holds a planner reserves. Science obsids
lie below the synthetic ones."""
DESATURATION_OBSID = 997000
"""Obsids given to the thruster dumps dispatch calls for, in order."""
SAFE_HOLD_OBSID = 996000
"""Obsids given to the holds a planner reserves at a safe attitude after an
entry whose own attitude cannot be held until the next one, in order."""
DUMP_WAIT_OBSID = 995000
"""Obsids given to the holds a planner reserves before a thruster dump that
has to wait for its firing attitude, in the order of the dumps. They lie
below the dumps' own, so the two never meet however many dumps there are."""
SLEW_DUMP_OBSID = 994000
"""Obsids given to the thruster dumps a planner takes before a slew to
another request (``thruster_dump.before_every_slew``), in the order of the
plan's entries."""


class ActivityExclusion(BaseModel):
    """Times a scheduled activity keeps clear of, measured from the start of
    a named request or of the requests of an observation category."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    request: str | None = Field(
        default=None, description="The name of the request the times belong to"
    )
    category: str | None = Field(
        default=None,
        description="The observation category whose requests the times belong to",
    )
    before_seconds: float = Field(
        default=0.0,
        ge=0.0,
        allow_inf_nan=False,
        description=(
            "No part of the activity falls within this many seconds before "
            "the start of such a request. The start dispatch counts is the "
            "request's earliest_start; a request without one has no start "
            "that is known ahead, and dispatch does not keep the activity "
            "from it"
        ),
    )
    inside: bool = Field(
        default=False,
        description=(
            "Whether a parallel activity is kept from being taken beside "
            "such a request's observation, in the slew into it included"
        ),
    )

    @model_validator(mode="after")
    def _names_one_owner_and_one_time(self) -> ActivityExclusion:
        if (self.request is None) == (self.category is None):
            raise ValueError("give request or category, not both")
        if not self.before_seconds and not self.inside:
            raise ValueError("give before_seconds or inside")
        return self

    def applies_to(self, name: str, category: str) -> bool:
        """Whether a request with this name, in this category, is meant."""
        return (
            self.request == name
            if self.request is not None
            else (self.category == category)
        )


class ActivitySlew(BaseModel):
    """The slews a scheduled activity is taken in: the slews into the
    observations of a named request or of an observation category, or the
    slews that leave them."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    request: str | None = Field(
        default=None, description="The name of the request the slews belong to"
    )
    category: str | None = Field(
        default=None,
        description="The observation category whose requests the slews belong to",
    )
    side: Literal["into", "leaving"] = Field(
        description=(
            "'into': the slew that brings the spacecraft to an observation "
            "of such a request. 'leaving': the slew into the next "
            "observation made after an observation of such a request"
        )
    )

    @model_validator(mode="after")
    def _names_one_owner(self) -> ActivitySlew:
        if (self.request is None) == (self.category is None):
            raise ValueError("give request or category, not both")
        return self

    def applies_to(self, name: str, category: str) -> bool:
        """Whether a request with this name, in this category, is meant."""
        return (
            self.request == name
            if self.request is not None
            else (self.category == category)
        )


class ScheduledActivity(BaseModel):
    """A fixed-time block during which no science is observed."""

    model_config = ConfigDict(frozen=True)

    name: str
    begin: float = Field(
        default=0.0,
        description=(
            "When the activity starts, in Unix seconds. Required unless "
            "during_slew is given; with during_slew, slews that begin "
            "before it are not used"
        ),
    )
    duration_seconds: float = Field(gt=0.0)
    attitude: ActivityAttitude = Field(
        default_factory=ActivityAttitude,
        description="Inherited, fixed or power-positive body attitude for the full hold",
    )
    instrument_modes: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "The instruments the activity uses and the mode each is in, by "
            "name, such as a calibration lamp's; instruments not named idle"
        ),
    )
    data_gb: float = Field(
        default=0.0,
        ge=0.0,
        description="Data the activity puts on the recorder, in Gb, such as its frames",
    )
    obsid: int | None = Field(
        default=None,
        description="Identifies the activity's plan entries; assigned if None",
    )
    desaturation: bool = Field(
        default=False,
        description=(
            "Whether the activity is a thruster momentum dump: the wheels are "
            "unloaded when it ends"
        ),
    )
    safe_hold: bool = Field(
        default=False,
        description="Recoverable SAFE-mode hold, without latching fault safe mode",
    )
    fixed: bool = Field(
        default=False,
        description=(
            "Whether dispatch begins the activity at its start even while a "
            "slew is under way, as a maintenance window must. False: a slew "
            "under way at the start delays the activity to its end, and the "
            "activity keeps its length"
        ),
    )
    slide_seconds: float = Field(
        default=0.0,
        ge=0.0,
        allow_inf_nan=False,
        description=(
            "How long after its start the activity may begin, to let an "
            "observation under way finish: dispatch waits for one up to the "
            "latest start, then begins and ends what is under way, and the "
            "planners let science before the activity run into the window. "
            "The activity keeps its length. 0: it begins at its start"
        ),
    )
    repeat_interval_seconds: tuple[float, float] | None = Field(
        default=None,
        description=(
            "Repeats the activity: the shortest and longest time from the "
            "start of one repeat to the start of the next. Dispatch gives "
            "each repeat a start that many seconds (the shortest) after the "
            "one before it began, and lets it slide to the longest; the "
            "first is held at begin, with slide_seconds. Repeats are made "
            "while they would start before the run ends. A planner gives "
            "each repeat a window from which every start is in range of "
            "every start in the window before it; a rolling run counts the "
            "next window from a repeat that has begun. None: the activity "
            "is held once"
        ),
    )
    exclusions: tuple[ActivityExclusion, ...] = Field(
        default=(),
        description=(
            "Times the activity keeps clear of, measured from the start of "
            "named requests or of the requests of a category. Dispatch moves "
            "the activity's start, within the time it may slide, to where no "
            "part of the activity falls in them, and takes no part of a "
            "parallel activity in them. The planners do the same, and also "
            "keep the activity clear of the time each observation of such a "
            "request begins to collect in the plan"
        ),
    )

    for_instrument: str | None = Field(
        default=None,
        description=(
            "The instrument the activity serves, such as the one a "
            "calibration is for. With skip_if_unused_seconds, the activity is "
            "skipped where that instrument is not observing around it"
        ),
    )
    skip_if_unused_seconds: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Skip the activity where its start falls in a stretch of at least "
            "this many seconds in which for_instrument observes nothing. The "
            "stretch counted is the one known when the activity is decided: "
            "from the instrument's last observation to the end of a "
            "consecutive group under way that does not use it. None: the "
            "activity is always held"
        ),
    )

    parallel_lead_seconds: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Lets the activity be taken beside an observation instead of as "
            "a block of its own, from this many seconds before its start: "
            "while another instrument observes, for_instrument is in a "
            "non-observing mode and the spacecraft is settled, for_instrument "
            "is put in the activity's mode and the time counts toward the "
            "activity. The mode must be one of for_instrument's internal "
            "modes, such as a calibration behind a closed shutter. Whatever "
            "is not done when the block begins (at the activity's start, or "
            "later where it slides) is held as the block, shortened by what "
            "was done; an activity done in full holds no block. "
            "None: the activity is always a block of its own"
        ),
    )
    parallel_only: bool = Field(
        default=False,
        description=(
            "For a parallel activity: it is taken only beside observations "
            "and never held as a block, so no observation is ended or passed "
            "over for it. It may be taken from parallel_lead_seconds before "
            "its start until the block would have ended at the latest (its "
            "start plus slide_seconds plus its duration); what is not taken "
            "by then is left undone"
        ),
    )
    parallel_during: tuple[Literal["slew", "settle", "setup", "dump"], ...] = Field(
        default=(),
        description=(
            "For a parallel activity: the times without a collecting "
            "observation in which it may also be taken. 'slew': while the "
            "spacecraft turns toward an observation. 'settle': the settling "
            "wait that ends that slew, before the observation's setup and "
            "collection. 'setup': the observation's setup time "
            "(ObservationTiming.setup_seconds), from the end of the settling "
            "wait until collection begins. 'dump': while a thruster dump "
            "activity fires. for_instrument is put in the activity's mode "
            "for the time taken, in place of its mode for the slew, the "
            "setup step or the dump. Empty: only beside a collecting "
            "observation"
        ),
    )
    during_slew: ActivitySlew | None = Field(
        default=None,
        description=(
            "Ties the activity to slews in place of a time: it is taken "
            "once in each slew into an observation of the request or "
            "category named, or in each slew that leaves one, with "
            "for_instrument in the activity's mode for the time taken, "
            "which must be one of its internal modes. It is never held as a "
            "block. parallel_during may name 'settle' to let it run on "
            "through the settling wait that ends the slew. What is not "
            "taken by then is left undone for that slew. None: the "
            "activity has a start of its own"
        ),
    )
    settled_seconds: float = Field(
        default=0.0,
        ge=0.0,
        allow_inf_nan=False,
        description=(
            "For a parallel activity: how long the spacecraft must have been "
            "at rest since the last slew that moved the Sun's direction in "
            "the body frame by at least settled_sun_vector_change_deg, "
            "before the activity is taken beside an observation. 0: once the "
            "host observation is collecting, after its own settle"
        ),
    )
    settled_sun_vector_change_deg: float = Field(
        default=0.0,
        ge=0.0,
        allow_inf_nan=False,
        description=(
            "The smallest change of the body-frame Sun direction a slew "
            "makes for settled_seconds to be counted from it; 0: every slew. "
            "The change is recorded on a slew only with the ACS's thermal "
            "settling table"
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _begin_or_slew(cls, data: object) -> object:
        if (
            isinstance(data, dict)
            and "begin" not in data
            and data.get("during_slew") is None
        ):
            raise ValueError("give begin, or during_slew for an activity tied to slews")
        return data

    @field_validator("begin", mode="before")
    @classmethod
    def _begin_as_unix(cls, value: float | int | str | datetime) -> float:
        if isinstance(value, datetime):
            return value.timestamp()
        return unixtime_from(value)

    @field_serializer("begin", when_used="json")
    def _serialize_begin(self, v: float) -> str:
        return datetime.fromtimestamp(v, tz=timezone.utc).isoformat()

    @model_validator(mode="after")
    def _fixed_does_not_slide(self) -> ScheduledActivity:
        if self.desaturation and self.attitude.kind == "power_positive":
            raise ValueError("a firing attitude must be inherited or fixed")
        if self.safe_hold and self.desaturation:
            raise ValueError("a safe hold cannot also be a desaturation")
        if self.fixed and self.slide_seconds > 0.0:
            raise ValueError("a fixed activity begins at its start and cannot slide")
        if self.repeat_interval_seconds is not None:
            shortest, longest = self.repeat_interval_seconds
            if not 0.0 < shortest <= longest < float("inf"):
                raise ValueError(
                    "repeat_interval_seconds is a shortest and a longest "
                    "interval, both positive, the shortest first"
                )
            if self.fixed and longest > shortest:
                raise ValueError(
                    "a fixed activity repeats at one interval: give the "
                    "shortest and the longest the same"
                )
            if self.desaturation or self.safe_hold:
                raise ValueError("a thruster dump or a safe hold does not repeat")
        if self.exclusions and self.fixed:
            raise ValueError("a fixed activity cannot be moved clear of exclusions")
        if self.skip_if_unused_seconds is not None and self.for_instrument is None:
            raise ValueError("skip_if_unused_seconds needs for_instrument")
        if self.for_instrument is not None and not (self.skippable or self.parallel):
            raise ValueError(
                "for_instrument is given with skip_if_unused_seconds or "
                "parallel_lead_seconds"
            )
        if self.during_slew is not None:
            for setting in (
                "parallel_lead_seconds",
                "parallel_only",
                "fixed",
                "slide_seconds",
                "repeat_interval_seconds",
                "exclusions",
                "skip_if_unused_seconds",
                "settled_seconds",
            ):
                if getattr(self, setting):
                    raise ValueError(
                        f"an activity tied to slews (during_slew) takes no {setting}"
                    )
            if set(self.parallel_during) - {"slew", "settle"}:
                raise ValueError(
                    "an activity tied to slews (during_slew) is taken in the "
                    "slew and, with parallel_during, in its settling wait"
                )
        if self.parallel:
            if self.for_instrument is None:
                raise ValueError("a parallel activity names for_instrument")
            if self.for_instrument not in self.instrument_modes:
                raise ValueError(
                    "a parallel activity names the mode for_instrument is in"
                )
            if self.desaturation or self.safe_hold:
                raise ValueError(
                    "a thruster dump or a safe hold cannot be taken in parallel"
                )
            if self.attitude.kind != "inherited":
                raise ValueError(
                    "a parallel activity holds the attitude it finds (inherited)"
                )
            if self.settled_seconds and {"slew", "settle"} & set(self.parallel_during):
                raise ValueError(
                    "an activity that waits for settled_seconds cannot be taken "
                    "during a slew or its settling wait"
                )
        elif self.settled_seconds or self.settled_sun_vector_change_deg:
            raise ValueError(
                "settled_seconds and settled_sun_vector_change_deg apply to a "
                "parallel activity"
            )
        elif self.parallel_only:
            raise ValueError("parallel_only needs parallel_lead_seconds")
        elif self.parallel_during:
            raise ValueError("parallel_during needs parallel_lead_seconds")
        if self.skip_if_unused_seconds is not None and (
            self.desaturation or self.safe_hold
        ):
            raise ValueError("a thruster dump or a safe hold cannot be skipped")
        return self

    @property
    def parallel(self) -> bool:
        """Whether the activity may be taken beside an observation, or is
        taken in slews (``during_slew``)."""
        return self.parallel_lead_seconds is not None or self.during_slew is not None

    @property
    def parallel_from(self) -> float:
        """The earliest the activity may be taken beside an observation."""
        return self.begin - (self.parallel_lead_seconds or 0.0)

    @property
    def parallel_mode(self) -> dict[str, str]:
        """The mode a parallel activity puts its instrument in, by name."""
        if self.for_instrument is None:
            return {}
        return {self.for_instrument: self.instrument_modes[self.for_instrument]}

    @property
    def parallel_until(self) -> float:
        """When a parallel-only activity can no longer be taken: the end of
        the block it would have held from its latest start."""
        return self.latest_start + self.duration_seconds

    @property
    def skippable(self) -> bool:
        """Whether the activity may be skipped while its instrument is unused."""
        return self.skip_if_unused_seconds is not None

    def skipped_in(self, unused_from: float, unused_to: float) -> bool:
        """Whether the activity is skipped, its instrument being known to
        observe nothing from ``unused_from`` to ``unused_to``: its start is
        inside that stretch and the stretch is long enough."""
        if self.skip_if_unused_seconds is None:
            return False
        return (
            unused_from <= self.begin <= unused_to
            and unused_to - unused_from >= self.skip_if_unused_seconds
        )

    def clear_of(self, starts: Sequence[tuple[float, float]]) -> ScheduledActivity:
        """The activity with its start moved, within the time it may slide,
        to the earliest time from which no part of it falls within
        ``before`` seconds before any ``start``, given as ``(start,
        before)`` pairs; it may then slide as far as it stays clear, and
        no later than it could before. Where no such time is left in the
        time it may slide, it begins at the first one after, without sliding."""
        length = self.duration_seconds
        closed = sorted((s - before - length, s) for s, before in starts if before > 0)
        begin = self.begin
        for low, high in closed:
            if low < begin < high:
                begin = high
        if begin > self.latest_start:
            return self.model_copy(update={"begin": begin, "slide_seconds": 0.0})
        latest = min([self.latest_start, *(low for low, _ in closed if low >= begin)])
        return self.model_copy(update={"begin": begin, "slide_seconds": latest - begin})

    @staticmethod
    def kept_from(
        starts: Sequence[tuple[float, float]], begin: float, end: float
    ) -> bool:
        """Whether a part of an activity taken from ``begin`` to ``end``
        would fall within ``before`` seconds before any ``start``."""
        return any(s - before < end and begin < s for s, before in starts)

    @property
    def hold_mode(self) -> ACSMode:
        return (
            ACSMode.SAFE
            if self.safe_hold
            else ACSMode.DESAT
            if self.desaturation
            else ACSMode.ACTIVITY
        )

    @property
    def end(self) -> float:
        return self.begin + self.duration_seconds

    @property
    def latest_start(self) -> float:
        """The latest the activity may begin: its start plus its slide."""
        return self.begin + self.slide_seconds

    @property
    def slides(self) -> bool:
        return self.slide_seconds > 0.0

    def hold_start_for_run(self, run_begin: float) -> float:
        """Start assumed by an independent run without prior execution state.

        A still-open slide window can start a whole hold within this run.
        After the window closes, resume from the latest permitted start;
        a fixed activity has only its nominal start.
        """
        return max(self.begin, min(run_begin, self.latest_start))

    def plan_entry(
        self,
        config: MissionConfig | None,
        attitude: tuple[float, float, float],
        *,
        begin: float | None = None,
    ) -> PlanEntry:
        """The plan entry for this activity holding ``attitude``.

        ``begin`` is when the entry starts, where a slew to the attitude
        comes first; the hold runs from the activity's own start.
        """
        assert self.obsid is not None, "assign_obsids first"
        if config is not None:
            # An activity uses what it names and nothing else, and does not
            # point, so no guider is required of it.
            config.payload.check_instrument_modes(self.instrument_modes)
            config.payload.check_concurrency(self.instrument_modes, pointing=False)
        entry = PlanEntry(config=config)
        entry.name = self.name
        entry.instrument_modes = dict(self.instrument_modes)
        entry.fixed_data_gb = float(self.data_gb)
        entry.desaturation = self.desaturation
        entry.safe_hold = self.safe_hold
        entry.activity_hold_begin = self.begin
        entry.activity_hold_end = self.end
        entry.obsid = self.obsid
        entry.obstype = ObsType.ACTIVITY
        entry.ra, entry.dec, entry.roll = attitude
        entry.begin = self.begin if begin is None else begin
        entry.end = self.end
        entry.ss_min = 0
        entry.ss_max = self.duration_seconds
        entry.exptime = self.duration_seconds
        return entry


def uses_instrument(item: object, instrument: str) -> bool:
    """Whether a request or a plan entry observes with ``instrument``: it
    names the instrument, or a step of its observation sequence does."""
    if getattr(item, "instrument_name", None) == instrument:
        return True
    sequence = getattr(item, "sequence", None)
    steps = getattr(sequence, "steps", None)
    return isinstance(steps, list) and any(
        getattr(step, "instrument_name", None) == instrument for step in steps
    )


def visit_seconds(target: object) -> float:
    """How long the science a request still has to collect takes, at the
    least: the science and calibration of a sequence visit, else the
    exposure it has left."""
    sequence = getattr(target, "sequence", None)
    if sequence is not None:
        return float(sequence.science_seconds) + float(sequence.calibration_seconds)
    left = getattr(target, "exptime", None)
    return float(left) if isinstance(left, (int, float)) else 0.0


def assign_obsids(
    activities: Sequence[ScheduledActivity],
) -> list[ScheduledActivity]:
    """The activities in time order, each with an obsid, given from
    :data:`ACTIVITY_OBSID` on where one has none."""
    assigned = []
    for n, activity in enumerate(sorted(activities, key=lambda a: a.begin)):
        if activity.obsid is None:
            activity = activity.model_copy(update={"obsid": ACTIVITY_OBSID + n})
        assigned.append(activity)
    return assigned


def exclusion_starts(
    activity: ScheduledActivity,
    targets: Iterable[object],
    category_of: Callable[[object], str],
) -> list[tuple[float, float]]:
    """The request starts ``activity`` keeps clear of, each with the seconds
    before it that are kept clear (``ScheduledActivity.exclusions``): the
    ``earliest_start`` of each of ``targets`` that an exclusion with
    ``before_seconds`` names, by its name or by the category
    ``category_of`` gives it."""
    starts: list[tuple[float, float]] = []
    for target in targets:
        start = getattr(target, "earliest_start", None)
        if not isinstance(start, (int, float)) or isinstance(start, bool):
            continue
        name, category = str(getattr(target, "name", "")), category_of(target)
        starts.extend(
            (float(start), exclusion.before_seconds)
            for exclusion in activity.exclusions
            if exclusion.before_seconds and exclusion.applies_to(name, category)
        )
    return starts


def exclusion_waits(
    activities: Iterable[ScheduledActivity],
    targets: Iterable[object],
    category_of: Callable[[object], str],
) -> dict[int, tuple[tuple[str, float], ...]]:
    """The time each of ``targets`` leaves after the activities that keep
    clear of it (``ActivityExclusion.before_seconds``), by the target's
    obsid: the name of each such activity with the seconds kept clear."""
    waits: dict[int, tuple[tuple[str, float], ...]] = {}
    for activity in activities:
        for exclusion in activity.exclusions:
            if not exclusion.before_seconds:
                continue
            for target in targets:
                obsid = int(getattr(target, "obsid"))
                wait = (activity.name, exclusion.before_seconds)
                if wait not in waits.get(obsid, ()) and exclusion.applies_to(
                    str(getattr(target, "name", "")), category_of(target)
                ):
                    waits[obsid] = (*waits.get(obsid, ()), wait)
    return waits


def with_repeats(
    activities: Sequence[ScheduledActivity],
    *,
    run_begin: float,
    run_end: float,
    clear: Callable[[ScheduledActivity], ScheduledActivity] | None = None,
    started: Mapping[int, float] | None = None,
) -> tuple[list[ScheduledActivity], dict[int, float], dict[int, float]]:
    """``activities``, which have obsids, as a planner reserves them: each
    repeating activity (``repeat_interval_seconds``) replaced by its repeats
    up to ``run_end``, and each activity moved by ``clear``, which keeps it
    clear of its exclusions.

    A plan is built before any repeat has begun, so each repeat is given a
    window from which every start is within the shortest and the longest
    interval of every start in the window of the repeat before it. The
    window of a repeat opens the shortest interval after the window before
    it closes, and is half as long as the difference of the two intervals,
    or shorter where the window before it is longer than that. The first
    repeat keeps its start, and may slide and be taken beside observations
    ahead of its start over no more than the difference of the two
    intervals. Where ``started`` has when a repeat began, by obsid, the
    next repeat's window is the shortest to the longest interval after it,
    as in dispatch.

    Returns the activities, none of which repeats, with the earliest a
    part of each repeat may be taken beside an observation and the latest
    its first part may begin, both by obsid. The repeats after the first
    have the obsids that follow the highest activity obsid given, in the
    order of the repeats, so they are the same in every plan of a run.
    """
    began = started or {}
    placed: list[ScheduledActivity] = []
    earliest: dict[int, float] = {}
    begin_by: dict[int, float] = {}
    series = [a for a in activities if a.repeat_interval_seconds is not None]
    top = max(
        (
            a.obsid
            for a in activities
            if a.obsid is not None and ACTIVITY_OBSID <= a.obsid < CHARGE_OBSID
        ),
        default=ACTIVITY_OBSID - 1,
    )

    def moved(activity: ScheduledActivity) -> ScheduledActivity:
        return activity if clear is None else clear(activity)

    for activity in activities:
        if activity.repeat_interval_seconds is None:
            placed.append(moved(activity))
            continue
        assert activity.obsid is not None, "assign_obsids first"
        shortest, longest = activity.repeat_interval_seconds
        slack = longest - shortest
        number = next(n for n, other in enumerate(series) if other is activity)
        obsid = activity.obsid
        begin = activity.begin
        latest = begin + min(activity.slide_seconds, slack)
        floor = max(activity.parallel_from, latest - slack)
        index = 0
        while True:
            one = moved(
                activity.model_copy(
                    update={
                        "begin": begin,
                        "slide_seconds": latest - begin,
                        "obsid": obsid,
                        "repeat_interval_seconds": None,
                    }
                )
            )
            if one.begin > latest:
                # No time in the window is clear of the exclusions.
                floor = latest = one.begin
            if (
                index == 0
                or obsid in began
                or latest + activity.duration_seconds > run_begin
            ):
                placed.append(one)
                earliest[obsid] = floor
                begin_by[obsid] = latest
            if obsid in began:
                begin = floor = began[obsid] + shortest
                latest = began[obsid] + longest
            else:
                begin = latest + shortest
                latest = min(begin + slack / 2.0, floor + longest)
                floor = begin
            if begin >= run_end:
                break
            index += 1
            obsid = top + 1 + (index - 1) * len(series) + number
    return sorted(placed, key=lambda a: a.begin), earliest, begin_by


def periodic_activities(
    name: str,
    first: float | datetime,
    interval_seconds: float,
    duration_seconds: float,
    *,
    count: int | None = None,
    until: float | datetime | None = None,
    instrument_modes: dict[str, str] | None = None,
    data_gb: float = 0.0,
    fixed: bool = False,
    slide_seconds: float = 0.0,
    attitude: ActivityAttitude | None = None,
    safe_hold: bool = False,
    for_instrument: str | None = None,
    skip_if_unused_seconds: float | None = None,
    parallel_lead_seconds: float | None = None,
    parallel_only: bool = False,
    parallel_during: Sequence[Literal["slew", "settle", "setup", "dump"]] = (),
    settled_seconds: float = 0.0,
    settled_sun_vector_change_deg: float = 0.0,
) -> list[ScheduledActivity]:
    """Activities named ``name`` every ``interval_seconds`` from ``first``,
    each ``duration_seconds`` long, ``count`` of them or as many as begin by
    ``until``; the instrument modes, data, ``fixed``, ``slide_seconds`` and
    the skip rule (``for_instrument``, ``skip_if_unused_seconds``) and the
    parallel rule (``parallel_lead_seconds``, ``parallel_only``,
    ``parallel_during`` and the settled condition) apply to each. A campaign's twice-daily calibration is one call."""
    if interval_seconds <= 0.0:
        raise ValueError("interval_seconds must be positive")
    if (count is None) == (until is None):
        raise ValueError("give count or until, not both")
    start = first.timestamp() if isinstance(first, datetime) else float(first)
    stop = until.timestamp() if isinstance(until, datetime) else until
    activities: list[ScheduledActivity] = []
    k = 0
    while (count is None or k < count) and (
        stop is None or start + k * interval_seconds <= stop
    ):
        activities.append(
            ScheduledActivity(
                name=name,
                begin=start + k * interval_seconds,
                duration_seconds=duration_seconds,
                instrument_modes=dict(instrument_modes or {}),
                data_gb=data_gb,
                fixed=fixed,
                slide_seconds=slide_seconds,
                attitude=attitude or ActivityAttitude(),
                safe_hold=safe_hold,
                for_instrument=for_instrument,
                skip_if_unused_seconds=skip_if_unused_seconds,
                parallel_lead_seconds=parallel_lead_seconds,
                parallel_only=parallel_only,
                parallel_during=tuple(parallel_during),
                settled_seconds=settled_seconds,
                settled_sun_vector_change_deg=settled_sun_vector_change_deg,
            )
        )
        k += 1
    return activities
