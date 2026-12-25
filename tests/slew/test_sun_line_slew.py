"""The Sun-line slew law (``SlewAlgorithm.SUN_LINE_TWO_LEG``): a first leg
that moves the Sun's direction in the body frame to its final value, a stop,
and a second leg about the line to the Sun."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from rust_ephem import TLEEphemeris

from conops.common.enums import SlewAlgorithm
from conops.common.ephemeris import sun_direction
from conops.common.vector import (
    _quaternion_delta,
    attitude_to_quat,
    quat_slerp,
    quaternion_attitude_delta,
    quaternion_rotate_vector,
    scbodyvector,
)
from conops.config import (
    AttitudeControlSystem,
    Constraint,
    MissionConfig,
    SpacecraftFrame,
    ThermalSettlingStep,
)
from conops.simulation.attitude import AttitudeTrajectory
from conops.simulation.idle_safety import IdleSafetyPlanner
from conops.simulation.slew import Slew, legs_seconds, sun_line_legs

TLE = "examples/example.tle"
BEGIN = datetime(2025, 11, 1, tzinfo=timezone.utc)
UTIME = BEGIN.timestamp()
SUN = np.array([0.0, 0.0, 1.0])
"""The Sun at the celestial pole: a pointing's Sun angle is 90 deg less its
declination, and a change of right ascension is a rotation about the Sun
line."""


def _sun_angle(quat: np.ndarray, sun: np.ndarray, boresight=(1.0, 0.0, 0.0)) -> float:
    body = quaternion_rotate_vector(quat, sun / np.linalg.norm(sun))
    return float(np.degrees(np.arccos(np.clip(body @ np.asarray(boresight), -1, 1))))


def _random_attitude(rng: np.random.Generator) -> tuple[float, float, float]:
    return (
        float(rng.uniform(0, 360)),
        float(np.degrees(np.arcsin(rng.uniform(-1, 1)))),
        float(rng.uniform(0, 360)),
    )


class TestLegs:
    def test_pitch_then_yaw(self) -> None:
        """From Sun angle 70 deg to 50 deg at another right ascension: the
        first leg is the 20 deg change of Sun angle, the second the
        rotation about the Sun line."""
        start, end = (10.0, 20.0, 0.0), (130.0, 40.0, 0.0)
        first, second = sun_line_legs(
            attitude_to_quat(*start), attitude_to_quat(*end), SUN
        )
        assert first.distance_deg == pytest.approx(20.0)
        assert _sun_angle(first.end_quat, SUN) == pytest.approx(50.0)
        assert second.distance_deg == pytest.approx(120.0)
        sun_body = quaternion_rotate_vector(first.end_quat, SUN)
        assert abs(float(np.dot(second.axis_body, sun_body))) == pytest.approx(1.0)
        direct, _ = quaternion_attitude_delta(*start, *end)
        assert first.distance_deg + second.distance_deg > direct

    def test_rotation_about_the_sun_line_is_the_direct_slew(self) -> None:
        start, end = attitude_to_quat(10.0, 20.0, 0.0), attitude_to_quat(130, 20, 0)
        (leg,) = sun_line_legs(start, end, SUN)
        assert leg.distance_deg == pytest.approx(120.0)
        assert (leg.distance_deg, leg.axis_body) == _quaternion_delta(start, end)

    def test_change_of_sun_angle_alone_is_the_direct_slew(self) -> None:
        start, end = attitude_to_quat(10.0, 20.0, 0.0), attitude_to_quat(10, 55, 0)
        (leg,) = sun_line_legs(start, end, SUN)
        assert leg.distance_deg == pytest.approx(35.0)

    def test_no_slew(self) -> None:
        quat = attitude_to_quat(10.0, 20.0, 30.0)
        (leg,) = sun_line_legs(quat, quat, SUN)
        assert leg.distance_deg == 0.0

    def test_roll_at_equal_sun_angle_keeps_the_sun_angle(self) -> None:
        """Two attitudes with the Sun 40 deg from the boresight on opposite
        sides of it: the shortest rotation between the Sun's two directions
        in the body frame carries the Sun over the boresight, and the first
        leg is a roll about the boresight, which keeps the Sun angle."""
        start = attitude_to_quat(0.0, 50.0, 0.0)
        end = attitude_to_quat(60.0, 50.0, 180.0)
        first, second = sun_line_legs(start, end, SUN)
        assert first.distance_deg == pytest.approx(180.0)
        assert abs(first.axis_body[0]) == pytest.approx(1.0)
        for t in np.linspace(0.0, 1.0, 21):
            quat = quat_slerp(first.start_quat, first.end_quat, float(t))
            assert _sun_angle(quat, SUN) == pytest.approx(40.0)
        assert second.distance_deg == pytest.approx(60.0)

    def test_random_slews(self) -> None:
        """Every slew ends at its end attitude with legs of at most a half
        turn. Along the first leg the Sun angle changes in one direction
        only, and the second leg leaves the Sun's direction in the body
        frame where it is."""
        rng = np.random.default_rng(7)
        two_legs = tilted = 0
        for _ in range(400):
            sun = rng.normal(size=3)
            sun /= np.linalg.norm(sun)
            start = attitude_to_quat(*_random_attitude(rng))
            end = attitude_to_quat(*_random_attitude(rng))
            legs = sun_line_legs(start, end, sun)
            assert np.array_equal(legs[0].start_quat, start)
            assert np.array_equal(legs[-1].end_quat, end)
            if len(legs) == 1:
                continue
            two_legs += 1
            first, second = legs
            assert np.array_equal(first.end_quat, second.start_quat)
            assert first.distance_deg <= 180.0 + 1e-9
            assert second.distance_deg <= 180.0 + 1e-9
            final = quaternion_rotate_vector(end, sun)
            assert quaternion_rotate_vector(first.end_quat, sun) == pytest.approx(
                final, abs=1e-9
            )
            angles = [
                _sun_angle(quat_slerp(first.start_quat, first.end_quat, float(t)), sun)
                for t in np.linspace(0.0, 1.0, 41)
            ]
            steps = np.diff(angles)
            assert np.all(steps >= -1e-7) or np.all(steps <= 1e-7)
            initial = quaternion_rotate_vector(start, sun)
            shortest = np.degrees(np.arccos(np.clip(initial @ final, -1.0, 1.0)))
            tilted += first.distance_deg > shortest + 1e-6
            for t in np.linspace(0.0, 1.0, 5):
                quat = quat_slerp(second.start_quat, second.end_quat, float(t))
                assert quaternion_rotate_vector(quat, sun) == pytest.approx(
                    final, abs=1e-9
                )
        assert two_legs > 300
        # The shortest rotation is not enough for many pairs.
        assert tilted > 50

    def test_boresight_axis_of_the_frame(self) -> None:
        """The Sun angle that changes in one direction only is that of the
        boresight given."""
        rng = np.random.default_rng(11)
        boresight = (0.0, 0.0, 1.0)
        differs = 0
        for _ in range(100):
            sun = rng.normal(size=3)
            start = attitude_to_quat(*_random_attitude(rng))
            end = attitude_to_quat(*_random_attitude(rng))
            legs = sun_line_legs(start, end, sun, boresight)
            first = legs[0]
            angles = [
                _sun_angle(
                    quat_slerp(first.start_quat, first.end_quat, float(t)),
                    sun,
                    boresight,
                )
                for t in np.linspace(0.0, 1.0, 41)
            ]
            steps = np.diff(angles)
            assert np.all(steps >= -1e-7) or np.all(steps <= 1e-7)
            other = sun_line_legs(start, end, sun)
            differs += other[0].distance_deg != pytest.approx(first.distance_deg)
        assert differs > 10


@pytest.fixture(scope="module")
def ephem() -> TLEEphemeris:
    return TLEEphemeris(
        tle=TLE, begin=BEGIN, end=BEGIN + timedelta(hours=2), step_size=60
    )


def _config(
    ephem: TLEEphemeris,
    algorithm: SlewAlgorithm = SlewAlgorithm.SUN_LINE_TWO_LEG,
    **acs: object,
) -> MissionConfig:
    config = MissionConfig()
    config.spacecraft_bus.attitude_control = AttitudeControlSystem(
        max_slew_rate=1.0,
        slew_acceleration=0.5,
        settle_time=120.0,
        slew_algorithm=algorithm,
        **acs,
    )
    config.constraint = Constraint()
    config.constraint.ephem = ephem
    return config


def _slew(
    config: MissionConfig,
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    utime: float = UTIME,
) -> Slew:
    slew = Slew(config=config)
    slew.slewrequest = slew.slewstart = utime
    slew.startra, slew.startdec, slew.startroll = start
    slew.endra, slew.enddec, slew.endroll = end
    slew.calc_slewtime()
    return slew


START, END = (10.0, 20.0, 30.0), (80.0, -10.0, 120.0)


class TestSlew:
    def test_time_is_the_two_legs_and_one_settle(self, ephem: TLEEphemeris) -> None:
        config = _config(ephem)
        acs = config.spacecraft_bus.attitude_control
        slew = _slew(config, START, END)
        legs = sun_line_legs(
            attitude_to_quat(*START),
            attitude_to_quat(*END),
            sun_direction(ephem, UTIME),
        )
        assert len(legs) == 2
        motion = sum(acs.motion_time(leg.distance_deg) for leg in legs)
        assert slew.slewdist == pytest.approx(sum(leg.distance_deg for leg in legs))
        assert slew.slewtime == int(np.ceil(motion + 120.0))
        assert slew.slewtime == int(np.ceil(legs_seconds(acs, legs)))
        assert slew.settle_seconds == 120.0
        direct = _slew(_config(ephem, SlewAlgorithm.QUATERNION), START, END)
        assert slew.slewtime > direct.slewtime
        assert slew.slewtime <= Slew.duration_upper_bound(acs)
        assert len(slew.slewpath[0]) == len(slew.slewpath[1]) == 101

    def test_attitude_follows_the_legs_and_stops_between_them(
        self, ephem: TLEEphemeris
    ) -> None:
        config = _config(ephem)
        acs = config.spacecraft_bus.attitude_control
        slew = _slew(config, START, END)
        first, second = slew._slew_segments
        sun = sun_direction(ephem, UTIME)
        final = scbodyvector(*np.radians(END), sun)
        final /= np.linalg.norm(final)

        def sun_body(utime: float) -> np.ndarray:
            body = scbodyvector(*np.radians(slew.attitude(utime)), sun)
            return body / np.linalg.norm(body)

        first_end = UTIME + acs.motion_time(first.distance_deg)
        # The Sun's direction in the body frame reaches its final value at
        # the waypoint and stays there along the second leg.
        assert sun_body(UTIME) @ final < np.cos(np.radians(5.0))
        angles = [
            np.degrees(np.arccos(sun_body(t)[0]))
            for t in np.linspace(UTIME, first_end, 30)
        ]
        steps = np.diff(angles)
        assert np.all(steps >= -1e-7) or np.all(steps <= 1e-7)
        for utime in np.linspace(first_end, UTIME + slew.slewtime, 20):
            assert sun_body(float(utime)) == pytest.approx(final, abs=1e-7)
        assert slew.attitude(UTIME) == pytest.approx(START)
        assert slew.attitude(UTIME + slew.slewtime) == pytest.approx(END)

        # The executed trajectory is at rest at the waypoint.
        trajectory = AttitudeTrajectory.from_slew(slew, acs)
        assert len(trajectory.legs) == 2
        assert trajectory.legs[0].end == pytest.approx(first_end)
        assert trajectory.legs[1].start == pytest.approx(first_end)
        assert trajectory.legs[1].end == pytest.approx(
            first_end + acs.motion_time(second.distance_deg)
        )
        assert trajectory.end == UTIME + slew.slewtime

    def test_one_leg_slew_is_the_quaternion_slew(self, ephem: TLEEphemeris) -> None:
        sun = (float(ephem.sun_ra_deg[0]), float(ephem.sun_dec_deg[0]))
        # A rotation about the Sun line, and a zero slew.
        for end in ((*sun, 90.0), (*sun, 0.0)):
            slew = _slew(_config(ephem), (*sun, 0.0), end)
            direct = _slew(_config(ephem, SlewAlgorithm.QUATERNION), (*sun, 0.0), end)
            assert len(slew._slew_segments) == 1
            assert slew.slewdist == direct.slewdist
            assert slew.slewtime == direct.slewtime

    def test_settle_from_a_thermal_settling_table(self, ephem: TLEEphemeris) -> None:
        table = [
            ThermalSettlingStep(max_sun_vector_change_deg=10.0, settle_seconds=20.0),
            ThermalSettlingStep(max_sun_vector_change_deg=180.0, settle_seconds=600.0),
        ]
        config = _config(ephem, thermal_settling=table)
        acs = config.spacecraft_bus.attitude_control
        slew = _slew(config, START, END)
        assert slew.sun_vector_change_deg > 10.0
        assert slew.settle_seconds == 600.0
        assert slew.slewtime == int(
            np.ceil(legs_seconds(acs, slew._slew_segments, slew.sun_vector_change_deg))
        )

    def test_settle_from_a_table_in_slew_angles(self, ephem: TLEEphemeris) -> None:
        # A table written in slew angles is read at the sum of the two legs.
        table = [
            ThermalSettlingStep(max_slew_angle_deg=100.0, settle_seconds=20.0),
            ThermalSettlingStep(max_slew_angle_deg=180.0, settle_seconds=600.0),
        ]
        config = _config(ephem, thermal_settling=table)
        acs = config.spacecraft_bus.attitude_control
        slew = _slew(config, START, END)
        assert slew.slewdist > 100.0
        assert slew.settle_seconds == 600.0
        assert slew.slewtime == int(
            np.ceil(legs_seconds(acs, slew._slew_segments, slew.sun_vector_change_deg))
        )

    def test_path_takes_the_sun_at_the_start_of_the_slew(
        self, ephem: TLEEphemeris
    ) -> None:
        config = _config(ephem)
        slew = _slew(config, START, END, UTIME + 3600.0)
        legs = sun_line_legs(
            attitude_to_quat(*START),
            attitude_to_quat(*END),
            sun_direction(ephem, UTIME + 3600.0),
        )
        assert slew._slew_segments[0].distance_deg == legs[0].distance_deg
        # Retimed within the path's validity, the legs are kept.
        before = slew.slewtime
        assert slew.retime(UTIME + 3610.0) == before

    def test_boresight_of_a_declared_frame(self, ephem: TLEEphemeris) -> None:
        config = _config(ephem)
        config.spacecraft_bus.frame = SpacecraftFrame(
            boresight=(0.0, 0.0, 1.0), sun_side=(0.0, -1.0, 0.0)
        )
        slew = _slew(config, START, END)
        legs = sun_line_legs(
            attitude_to_quat(*START),
            attitude_to_quat(*END),
            sun_direction(ephem, UTIME),
            (0.0, 0.0, 1.0),
        )
        assert [s.distance_deg for s in slew._slew_segments] == [
            leg.distance_deg for leg in legs
        ]

    def test_duration_bound_allows_two_half_turns(self, ephem: TLEEphemeris) -> None:
        acs = _config(ephem).spacecraft_bus.attitude_control
        single = _config(ephem, SlewAlgorithm.QUATERNION)
        direct = single.spacecraft_bus.attitude_control
        assert Slew.duration_upper_bound(acs) == int(
            np.ceil(2 * acs.motion_time(180.0) + 120.0) + 1
        )
        assert Slew.duration_upper_bound(acs) > Slew.duration_upper_bound(direct)
        rng = np.random.default_rng(5)
        config = _config(ephem)
        for _ in range(50):
            slew = _slew(config, _random_attitude(rng), _random_attitude(rng))
            assert slew.slewtime <= Slew.duration_upper_bound(acs)

    def test_idle_safety_reserve_allows_two_half_turns(
        self, ephem: TLEEphemeris
    ) -> None:
        end = (BEGIN + timedelta(hours=2)).timestamp()
        two = IdleSafetyPlanner(_config(ephem), end)
        one = IdleSafetyPlanner(_config(ephem, SlewAlgorithm.QUATERNION), end)
        acs = _config(ephem).spacecraft_bus.attitude_control
        assert two.reserve - one.reserve == pytest.approx(
            acs.motion_time(180.0), abs=1.0
        )
