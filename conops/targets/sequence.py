"""Observation sequences: ordered steps observed as one visit.

Some observations are not one exposure held for a time but a fixed series of
steps at one target: an acquisition, then the science, then a calibration,
each for its own duration and perhaps with its own instrument or roll, with
calibration steps that take time but collect no science. An
:class:`ObservationSequence` on a :class:`~conops.targets.Pointing` describes
the steps; a visit runs them all in order at the target's pointing, with a
real slew where a step rolls and no setup between steps unless a step asks
for one, and nothing is inserted inside a visit. A step does not point
elsewhere: an observation of another target is a request of its own.
"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..config.acs import AttitudeControlSystem
from ..config.observation_timing import ObservationTiming

BORESIGHT: tuple[float, float, float] = (1.0, 0.0, 0.0)
"""The body axis a roll at one pointing turns about."""


class SequenceStep(BaseModel):
    """One step of a sequence."""

    model_config = ConfigDict(frozen=True)

    name: str
    duration_seconds: float = Field(gt=0.0)
    instrument_name: str | None = Field(
        default=None, description="Instrument observing the step; None: the target's"
    )
    instrument_modes: dict[str, str] | None = Field(
        default=None,
        description=(
            "The instruments the step uses and the mode each is in, by name; "
            "None: the target's"
        ),
    )
    science: bool = Field(
        default=True,
        description=(
            "Whether the step collects science. A calibration step takes its "
            "time, which is counted separately, and collects none."
        ),
    )
    roll_offset_deg: float | None = Field(
        default=None,
        description=(
            "An offset in roll for this step, in degrees, on top of the "
            "target's own roll; None: the target's roll"
        ),
    )
    setup: bool = Field(
        default=False,
        description=(
            "Whether the payload's setup budget is paid before this step. The "
            "first step of a visit always pays it; later steps by default do not."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _no_pointing_of_its_own(cls, data: object) -> object:
        """Reject a step that names coordinates. Every step of a sequence
        observes the target the sequence is on, so a step has no pointing
        to set; files written when it had one may hold empty values, which
        are dropped."""
        if not isinstance(data, dict):
            return data
        given = [key for key in ("ra", "dec") if data.get(key) is not None]
        if given:
            raise ValueError(
                f"a sequence step has no {' or '.join(given)} of its own: every "
                "step observes the sequence's target. Observe another pointing "
                "as a target of its own"
            )
        return {key: value for key, value in data.items() if key not in ("ra", "dec")}


class ObservationSequence(BaseModel):
    """An ordered list of steps observed as one visit."""

    model_config = ConfigDict(frozen=True)

    steps: list[SequenceStep] = Field(min_length=1)

    @property
    def science_seconds(self) -> float:
        """Seconds of science a visit collects."""
        return sum(step.duration_seconds for step in self.steps if step.science)

    @property
    def calibration_seconds(self) -> float:
        """Seconds of calibration a visit takes."""
        return sum(step.duration_seconds for step in self.steps if not step.science)

    def step_timing(self, base: ObservationTiming, index: int) -> ObservationTiming:
        """The timing budgets step ``index`` pays: setup for the first step and
        for a step that asks for it, cleanup and handoff for the last step."""
        first = index == 0
        last = index == len(self.steps) - 1
        pays_setup = first or self.steps[index].setup
        return ObservationTiming(
            setup_steps=list(base.setup_steps) if pays_setup else [],
            cleanup_steps=list(base.cleanup_steps) if last else [],
            setup_seconds=base.setup_seconds if pays_setup else 0.0,
            cleanup_seconds=base.cleanup_seconds if last else 0.0,
            handoff_seconds=base.handoff_seconds if last else 0.0,
        )

    def step_starts(
        self,
        acs: AttitudeControlSystem,
        timing: ObservationTiming,
    ) -> list[float]:
        """When each step begins, in seconds from the first step's start:
        after the steps before it, the slews between steps that roll, and
        the setup of steps that ask for it. Every step is at the target's
        pointing, so a roll between steps is a slew about the boresight,
        timed as the ACS flies it."""
        starts: list[float] = []
        cursor = 0.0
        previous_roll = self.steps[0].roll_offset_deg or 0.0
        for index, step in enumerate(self.steps):
            if index > 0:
                roll = step.roll_offset_deg or 0.0
                cursor += float(
                    acs.slew_time(_roll_delta_deg(previous_roll, roll), BORESIGHT)
                )
                previous_roll = roll
                if step.setup:
                    cursor += timing.setup_seconds
            starts.append(cursor)
            cursor += step.duration_seconds
        return starts

    def overhead_seconds(
        self,
        acs: AttitudeControlSystem,
        timing: ObservationTiming,
    ) -> float:
        """Seconds a visit takes beyond its science and the visit's own setup
        and cleanup: calibration steps, the slews between steps and the setup
        of steps that ask for it (see :meth:`step_starts`)."""
        starts = self.step_starts(acs, timing)
        return starts[-1] + self.steps[-1].duration_seconds - self.science_seconds


def sequence_steps(sequence: ObservationSequence | None) -> Sequence[SequenceStep]:
    return sequence.steps if sequence is not None else ()


def _roll_delta_deg(one: float, two: float) -> float:
    """The smaller angle between two rolls in degrees."""
    delta = abs(two - one) % 360.0
    return min(delta, 360.0 - delta)
