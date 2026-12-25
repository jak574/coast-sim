"""Shared analytic rest-to-rest kinematics for planning and execution."""

from bisect import bisect_right
from functools import cached_property
from math import isfinite, radians, sqrt
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, model_validator

from .vector import _quat_mul, quat_slerp, quaternion_rotate_vector

if TYPE_CHECKING:
    from ..config import AttitudeControlSystem

# A blend shorter than this, in seconds, is not flown.
_MIN_BLEND_SECONDS = 1e-9
# The parts a blend is divided into for integration along it.
_BLEND_PARTS = 16


class RestToRestMotion(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    angle: float
    acceleration: float
    rate: float

    @model_validator(mode="after")
    def _validate_state(self) -> "RestToRestMotion":
        if not isfinite(self.angle) or self.angle < 0:
            raise ValueError("Motion angle must be finite and nonnegative")
        if not all(
            isfinite(value) and value > 0 for value in (self.acceleration, self.rate)
        ):
            raise ValueError("Motion limits must be finite and positive")
        return self

    @cached_property
    def ramp(self) -> float:
        return min(self.rate / self.acceleration, sqrt(self.angle / self.acceleration))

    @cached_property
    def duration(self) -> float:
        return (
            self.angle / (self.acceleration * self.ramp) + self.ramp
            if self.angle
            else 0.0
        )

    def at(self, elapsed: float) -> tuple[float, float]:
        """Angular distance and speed (degrees and degrees/second)."""
        if elapsed <= 0:
            return 0.0, 0.0
        if elapsed >= self.duration:
            return self.angle, 0.0
        remaining = self.duration - elapsed
        peak = self.acceleration * self.ramp
        if elapsed < self.ramp:
            distance = 0.5 * self.acceleration * elapsed**2
        elif remaining < self.ramp:
            distance = self.angle - 0.5 * self.acceleration * remaining**2
        else:
            distance = peak * (elapsed - 0.5 * self.ramp)
        speed = min(self.acceleration * elapsed, peak, self.acceleration * remaining)
        return min(self.angle, max(0.0, distance)), max(0.0, speed)


class RateProfile(NamedTuple):
    """The angle turned about one axis whose rate is linear between knots:
    ``times`` in seconds from the start of the motion, ``rates`` in degrees
    per second at those times, and ``angle`` in degrees turned in all. The
    rate is zero before the first knot and after the last."""

    times: tuple[float, ...]
    rates: tuple[float, ...]
    angle: float

    def at(self, elapsed: float) -> tuple[float, float]:
        """Angle turned and rate (degrees and degrees/second)."""
        if elapsed <= self.times[0]:
            return 0.0, 0.0
        if elapsed >= self.times[-1]:
            return self.angle, 0.0
        turned = 0.0
        index = bisect_right(self.times, elapsed) - 1
        for k in range(index):
            turned += (
                0.5
                * (self.rates[k] + self.rates[k + 1])
                * (self.times[k + 1] - self.times[k])
            )
        span = self.times[index + 1] - self.times[index]
        since = elapsed - self.times[index]
        slope = (self.rates[index + 1] - self.rates[index]) / span
        rate = self.rates[index] + slope * since
        turned += since * (self.rates[index] + 0.5 * slope * since)
        return min(self.angle, max(0.0, turned)), max(0.0, rate)


class WaypointBlend(NamedTuple):
    """Two rotations flown without a stop at the waypoint between them.

    The first rotation is about an axis fixed in the body and the second
    about an axis fixed in inertial space. Over the blend, the seconds from
    ``begin`` to ``end``, the rate of the first falls linearly to zero while
    the rate of the second rises linearly from zero, so both turn at once.
    Before the blend only the first turns, and after it only the second.
    """

    first: RateProfile
    second: RateProfile
    begin: float
    end: float

    @property
    def duration(self) -> float:
        """Seconds from the start of the first rotation to rest at the end
        of the second."""
        return self.second.times[-1]

    @property
    def knots(self) -> tuple[float, ...]:
        """The times, in seconds from the start, at which the angular
        acceleration changes, with the blend divided into equal parts so
        that the body rate, whose second axis moves in the body during the
        blend, is close to linear between any two of them."""
        part = (self.end - self.begin) / _BLEND_PARTS
        inside = (self.begin + k * part for k in range(1, _BLEND_PARTS))
        return tuple(sorted({*self.first.times, *self.second.times, *inside}))

    def state(
        self,
        start: npt.NDArray[np.float64],
        waypoint: npt.NDArray[np.float64],
        end: npt.NDArray[np.float64],
        first_axis: tuple[float, float, float],
        second_axis: tuple[float, float, float],
        elapsed: float,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """The attitude quaternion and the body angular velocity, in degrees
        per second, ``elapsed`` seconds into the slew from ``start`` through
        ``waypoint`` to ``end``, whose rotations are about the body axes
        ``first_axis`` and, at the waypoint, ``second_axis``.

        The attitude is the first rotation as far as it has turned, followed
        by the second as far as it has turned, about its inertial axis. A
        direction along that inertial axis therefore has the body
        coordinates the first rotation alone gives it.
        """
        first_angle, first_rate = self.first.at(elapsed)
        second_angle, second_rate = self.second.at(elapsed)
        quaternion = quat_slerp(start, waypoint, first_angle / self.first.angle)
        rate = first_rate * np.asarray(first_axis, dtype=np.float64)
        if second_angle > 0.0 or second_rate > 0.0:
            inverse = waypoint * np.array([1.0, -1.0, -1.0, -1.0])
            partial = quat_slerp(waypoint, end, second_angle / self.second.angle)
            quaternion = _quat_mul(quaternion, _quat_mul(inverse, partial))
            quaternion /= float(np.linalg.norm(quaternion))
            inertial_axis = quaternion_rotate_vector(
                inverse, np.asarray(second_axis, dtype=np.float64)
            )
            rate = rate + second_rate * quaternion_rotate_vector(
                quaternion, inertial_axis
            )
        return quaternion, rate


def waypoint_blend(
    limits: "AttitudeControlSystem",
    first: tuple[float, tuple[float, float, float]],
    second: tuple[float, tuple[float, float, float]],
) -> WaypointBlend | None:
    """The blend that joins two rotations, each an angle in degrees and a
    body axis, under ``limits``; None where no blend within the limits is
    shorter than stopping at the waypoint.

    Over the blend the angular velocity changes from that of the first
    rotation to that of the second at a constant rate of change, and the
    blend is as long as the acceleration limit needs for that change. The
    axis of the second rotation moves in the body while the first is still
    turning, which adds to the angular acceleration; the blend is lengthened
    by a bound on that addition. Where a rotation is too short for the blend
    at its full rate, both rates at the blend are reduced together.
    """
    (angle_1, axis_1), (angle_2, axis_2) = first, second
    if min(angle_1, angle_2) <= 0.0:
        return None
    accel_1 = limits.effective_slew_acceleration(axis_1)
    accel_2 = limits.effective_slew_acceleration(axis_2)
    rate_1 = limits.effective_max_slew_rate(axis_1)
    rate_2 = limits.effective_max_slew_rate(axis_2)
    # The second axis moves during the blend, so its rate there is held to
    # the limit of the slowest body axis, and the acceleration it adds is
    # measured against the limit of the weakest.
    blend_rate_2 = min(rate_2, *(limits.max_slew_rate_body or (rate_2,)))
    weakest = min(limits.slew_acceleration_body or (limits.slew_acceleration,))
    if not all(
        isfinite(value) and value > 0.0
        for value in (accel_1, accel_2, rate_1, blend_rate_2, weakest)
    ):
        return None
    peak_1 = min(rate_1, sqrt(accel_1 * angle_1))
    peak_2 = min(blend_rate_2, sqrt(accel_2 * angle_2))
    unit_1 = np.asarray(axis_1, dtype=np.float64)
    unit_2 = np.asarray(axis_2, dtype=np.float64)
    change = peak_2 * unit_2 - peak_1 * unit_1
    body = limits.slew_acceleration_body
    seconds = float(
        np.linalg.norm(change) / limits.slew_acceleration
        if body is None
        else np.linalg.norm(change / np.asarray(body, dtype=np.float64))
    )
    moving_axis = (
        radians(0.75 * peak_1 * peak_2)
        * float(np.linalg.norm(np.cross(unit_1, unit_2)))
        / weakest
    )
    if moving_axis >= 1.0:
        return None
    seconds /= 1.0 - moving_axis
    # Each rotation has to hold its ramp to or from rest and its half of
    # the blend. Both scale with the square of the fraction of the rates.
    fraction = min(
        1.0,
        sqrt(angle_1 / (0.5 * peak_1 * seconds + 0.5 * peak_1**2 / accel_1)),
        sqrt(angle_2 / (0.5 * peak_2 * seconds + 0.5 * peak_2**2 / accel_2)),
    )
    seconds *= fraction
    if seconds < _MIN_BLEND_SECONDS:
        return None
    out = _rest_and_blend(angle_1, accel_1, rate_1, fraction * peak_1, seconds)
    back = _rest_and_blend(angle_2, accel_2, rate_2, fraction * peak_2, seconds)
    begin = out[0][-1] - seconds
    duration = begin + back[0][-1]
    blend = WaypointBlend(
        first=RateProfile(out[0], out[1], angle_1),
        # The second rotation is the first one's profile run backward.
        second=RateProfile(
            tuple(duration - t for t in reversed(back[0])),
            tuple(reversed(back[1])),
            angle_2,
        ),
        begin=begin,
        end=begin + seconds,
    )
    stopping = (
        RestToRestMotion(angle=angle_1, acceleration=accel_1, rate=rate_1).duration
        + RestToRestMotion(angle=angle_2, acceleration=accel_2, rate=rate_2).duration
    )
    return blend if blend.duration < stopping else None


def _rest_and_blend(
    angle: float, acceleration: float, rate: float, blend_rate: float, seconds: float
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Knot times and rates of a rotation through ``angle`` that starts at
    rest, ramps to a peak rate, cruises, ramps down to ``blend_rate`` and
    falls linearly to zero over the ``seconds`` of the blend."""
    ramps = angle - 0.5 * blend_rate * seconds
    peak = max(
        blend_rate,
        min(rate, sqrt(max(0.0, acceleration * ramps + 0.5 * blend_rate**2))),
    )
    cruise = max(0.0, (ramps - (peak**2 - 0.5 * blend_rate**2) / acceleration) / peak)
    times = [0.0, peak / acceleration]
    times.append(times[-1] + cruise)
    times.append(times[-1] + (peak - blend_rate) / acceleration)
    times.append(times[-1] + seconds)
    return tuple(times), (0.0, peak, peak, blend_rate, 0.0)
