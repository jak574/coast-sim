"""A Target of Opportunity: a request with a trigger."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from ..common import unixtime_from
from ..config.data_generator import ScienceData
from .entries import AnyEntry, with_kind
from .plan_entry import PlanEntry
from .pointing import Pointing

PLAIN_SNAPSHOT_MIN_S = 300
"""The least a plain ToO's snapshot collects, as the dispatch queue gives a
pointing built from flat fields."""
UNBOUNDED_SNAPSHOT_S = 86400
"""The snapshot bound of a pointing given none: a day."""

_REQUEST_FIELDS = (
    "obsid",
    "ra",
    "dec",
    "merit",
    "exptime",
    "name",
    "science_data",
    "instrument_modes",
)


class SunAngleTrigger(BaseModel):
    """A condition on the run that submits a Target of Opportunity when it
    first holds: the angle between the spacecraft boresight and the Sun,
    which the telemetry records as ``sun_angle_deg``, is within a range,
    at or after an optional earliest time and no later than an optional
    latest time."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    min_sun_angle_deg: float = Field(
        ge=0.0,
        le=180.0,
        description="The least boresight-to-Sun angle that releases the ToO, in degrees",
    )
    max_sun_angle_deg: float = Field(
        ge=0.0,
        le=180.0,
        description=(
            "The greatest boresight-to-Sun angle that releases the ToO, in degrees"
        ),
    )
    not_before: float | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "The earliest time the ToO may be released, in Unix seconds, a "
            "datetime or an ISO string; None for any time in the run"
        ),
    )

    not_after: float | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "The latest time the ToO may be released, in Unix seconds, a "
            "datetime or an ISO string: a ToO whose trigger has not held by "
            "then is never submitted. None for any time in the run"
        ),
    )

    @field_validator("not_before", "not_after", mode="before")
    @classmethod
    def _coerce_time(cls, v: float | int | str | datetime | None) -> float | None:
        return None if v is None else unixtime_from(v)

    @field_serializer("not_before", "not_after", when_used="json")
    def _serialize_time(self, v: float | None) -> str | None:
        if v is None:
            return None
        return datetime.fromtimestamp(v, tz=timezone.utc).isoformat()

    @model_validator(mode="after")
    def _ordered(self) -> SunAngleTrigger:
        if self.max_sun_angle_deg < self.min_sun_angle_deg:
            raise ValueError(
                "max_sun_angle_deg must not be less than min_sun_angle_deg"
            )
        if (
            self.not_before is not None
            and self.not_after is not None
            and self.not_after <= self.not_before
        ):
            raise ValueError("not_after must be later than not_before")
        return self

    def holds(self, utime: float, sun_angle_deg: float) -> bool:
        """Whether the condition holds at ``utime`` with the boresight
        ``sun_angle_deg`` from the Sun."""
        if self.not_before is not None and utime < self.not_before:
            return False
        if self.expired(utime):
            return False
        return self.min_sun_angle_deg <= sun_angle_deg <= self.max_sun_angle_deg

    def expired(self, utime: float) -> bool:
        """Whether ``utime`` is after the latest time the condition can hold."""
        return self.not_after is not None and utime > self.not_after


class TOORequest(BaseModel):
    """A Target of Opportunity: any request, with the time it is submitted,
    the latest time its collection may begin, and whether it may cut short
    the observation in progress. The request is a :class:`Pointing` or a
    :class:`MovingPointing`, with everything a request can have: a sequence,
    an instrument, its own timing, a roll offset, a track or a body.

    The request's own ``deadline`` is taken as the ToO's when none is given
    here, and the ToO's deadline is written onto the request when the run
    takes it up. The flat fields a ToO was once given (``obsid``, ``ra``,
    ``dec``, ``merit``, ``exptime``, ``name``, ``science_data``,
    ``instrument_modes``) still build a plain pointing, bound to a ``config``
    when one is given with them.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    request: AnyEntry
    submit_time: float = Field(
        default=0.0,
        description=(
            "When the ToO becomes active, in Unix seconds; zero for active "
            "from the start of the simulation"
        ),
    )
    deadline: float | None = Field(
        default=None,
        description="The latest time, in Unix seconds, its collection may begin",
    )
    interrupt: bool = Field(
        default=True,
        description=(
            "Whether the ToO may cut short the observation in progress; if False "
            "it waits for that observation to end"
        ),
    )
    trigger: SunAngleTrigger | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "A condition on the run that submits the ToO: at the first step "
            "at which it holds, submit_time is set to that step's time. Not "
            "with a submit_time. None for a ToO submitted at submit_time"
        ),
    )
    deadline_after_trigger_seconds: float | None = Field(
        default=None,
        ge=0.0,
        exclude_if=lambda v: v is None,
        description=(
            "With a trigger, the deadline as seconds after the time the "
            "trigger submits the ToO, in place of deadline"
        ),
    )
    earliest_start_after_trigger_seconds: float | None = Field(
        default=None,
        ge=0.0,
        exclude_if=lambda v: v is None,
        description=(
            "With a trigger, the request's earliest start as seconds after "
            "the time the trigger submits the ToO, for a visit that follows "
            "the trigger by a set time. Refused for a request with "
            "visit_windows"
        ),
    )
    executed: bool = Field(default=False, exclude=True)
    """Run state: whether the ToO has been taken up. Not written to a file."""
    trigger_expired: bool = Field(default=False, exclude=True)
    """Run state: whether the trigger's latest time passed in a run without
    the trigger having submitted the ToO. Not written to a file."""
    released: bool = Field(
        default=False,
        exclude_if=lambda v: v is False,
        description=(
            "Run state: whether the trigger has submitted the ToO. Once it "
            "has, submit_time is the time it did, and both are written to a "
            "file, so that the ToO loads again as one submitted at that time"
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _request_from_flat_fields(cls, data: object) -> object:
        """Build the request from the flat fields when none is given."""
        if not isinstance(data, dict):
            return data
        data = dict(data)
        if "request" not in data:
            fields = {name: data.pop(name) for name in _REQUEST_FIELDS if name in data}
            exptime = fields.pop("exptime", None)
            config = data.pop("config", None)
            # A plain pointing observed in one snapshot, as the dispatch queue
            # builds one from the same fields; bound to the configuration when
            # one is given, so its body attitude is the run's.
            request = Pointing(
                config=config,
                ss_min=PLAIN_SNAPSHOT_MIN_S,
                ss_max=UNBOUNDED_SNAPSHOT_S,
                **fields,
            )
            if exptime is not None:
                request.exptime = exptime
            data["request"] = request
        elif isinstance(data["request"], dict):
            data["request"] = with_kind(data["request"], "pointing")
        return data

    @field_validator("submit_time", mode="before")
    @classmethod
    def _coerce_submit_time(cls, v: float | int | str | datetime | None) -> float:
        return 0.0 if v is None else unixtime_from(v)

    @field_validator("deadline", mode="before")
    @classmethod
    def _coerce_deadline(cls, v: float | int | str | datetime | None) -> float | None:
        return None if v is None else unixtime_from(v)

    @field_serializer("submit_time", "deadline", when_used="json")
    def _serialize_time(self, v: float | None) -> str | None:
        if v is None:
            return None
        return datetime.fromtimestamp(v, tz=timezone.utc).isoformat()

    @model_validator(mode="after")
    def _deadline_from_request(self) -> TOORequest:
        request = self.request
        if self.deadline is None and getattr(request, "deadline", None) is not None:
            self.deadline = float(request.deadline)  # type: ignore[attr-defined]
        return self

    @model_validator(mode="after")
    def _trigger_sets_the_submit_time(self) -> TOORequest:
        if self.trigger is None:
            if self.deadline_after_trigger_seconds is not None:
                raise ValueError("deadline_after_trigger_seconds needs a trigger")
            if self.earliest_start_after_trigger_seconds is not None:
                raise ValueError("earliest_start_after_trigger_seconds needs a trigger")
            return self
        if self.earliest_start_after_trigger_seconds is not None and getattr(
            self.request, "visit_windows", None
        ):
            raise ValueError(
                "earliest_start_after_trigger_seconds cannot be set for a "
                "request with visit_windows, which bound each visit's start"
            )
        if self.released:
            # Its trigger set the submit time and the deadline in a run.
            return self
        if self.submit_time:
            raise ValueError(
                "a ToO with a trigger is submitted when the trigger holds; give "
                "the trigger's not_before in place of submit_time"
            )
        if (
            self.deadline_after_trigger_seconds is not None
            and self.deadline is not None
        ):
            raise ValueError(
                "give deadline or deadline_after_trigger_seconds, not both"
            )
        return self

    @property
    def pending_trigger(self) -> bool:
        """Whether the ToO has a trigger that has not submitted it yet."""
        return self.trigger is not None and not self.released

    def release(self, utime: float) -> None:
        """Submit the ToO at ``utime``, when its trigger first holds: its
        ``submit_time`` is ``utime``, and a deadline and an earliest start
        given relative to the trigger count from it."""
        self.released = True
        self.submit_time = utime
        if self.earliest_start_after_trigger_seconds is not None:
            start = utime + self.earliest_start_after_trigger_seconds
            self.request.earliest_start = start  # type: ignore[attr-defined]
        if self.deadline_after_trigger_seconds is not None:
            self.deadline = utime + self.deadline_after_trigger_seconds

    # The request's fields, as the dispatch and rolling runs read them, and
    # set on the request when a caller changes a ToO before a run.
    @property
    def obsid(self) -> int:
        return int(self.request.obsid)

    @obsid.setter
    def obsid(self, value: object) -> None:
        self.request.obsid = int(value)  # type: ignore[call-overload]

    @property
    def ra(self) -> float:
        return float(self.request.ra)

    @ra.setter
    def ra(self, value: object) -> None:
        self.request.ra = float(value)  # type: ignore[arg-type]

    @property
    def dec(self) -> float:
        return float(self.request.dec)

    @dec.setter
    def dec(self, value: object) -> None:
        self.request.dec = float(value)  # type: ignore[arg-type]

    @property
    def merit(self) -> float:
        return float(getattr(self.request, "merit", 0.0))

    @merit.setter
    def merit(self, value: object) -> None:
        if isinstance(self.request, Pointing):
            self.request.merit = float(value)  # type: ignore[arg-type]

    @property
    def exptime(self) -> int:
        exptime = self.request.exptime
        return int(exptime) if exptime is not None else 0

    @exptime.setter
    def exptime(self, value: object) -> None:
        self.request.exptime = int(value)  # type: ignore[call-overload]

    @property
    def name(self) -> str:
        return str(self.request.name)

    @name.setter
    def name(self, value: object) -> None:
        self.request.name = str(value)

    @property
    def science_data(self) -> Mapping[str, ScienceData]:
        return self.request.science_data

    @property
    def instrument_modes(self) -> Mapping[str, str]:
        return self.request.instrument_modes

    def target_for(self, config: object) -> PlanEntry:
        """A copy of the request bound to ``config``, its constraint and its
        ephemeris, for a run to take up, with the ToO's deadline."""
        # Rebuilt from its own fields: a fresh object with its own state,
        # where a deep copy would carry the bound ephemeris along.
        target = type(self.request).model_validate(self.request.model_dump())
        target.config = config  # type: ignore[assignment]
        # Bound as a program binds a request, so its visibility can be computed.
        constraint = getattr(config, "constraint", None)
        if constraint is not None:
            target.constraint = constraint
            target.ephem = getattr(constraint, "ephem", None)
        bus = getattr(config, "spacecraft_bus", None)
        if bus is not None:
            target.acs_config = getattr(bus, "attitude_control", None)
        if isinstance(target, Pointing):
            target.deadline = self.deadline
        return target
