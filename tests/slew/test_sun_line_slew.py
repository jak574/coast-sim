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
    _quat_mul,
    _quaternion_delta,
    attitude_to_quat,
    quat_slerp,
    quat_to_attitude,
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
from conops.simulation.attitude import AttitudeTrajectory, slew_angular_velocity
from conops.simulation.idle_safety import IdleSafetyPlanner
from conops.simulation.slew import (
    Slew,
    legs_motion_seconds,
    legs_seconds,
    sun_line_legs,
)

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


def _slow(ephem: TLEEphemeris, stop: bool = False, **acs: object) -> MissionConfig:
    """A configuration with an acceleration low enough for the ramps to
    take tens of seconds, whose slews pass the waypoint unless ``stop``."""
    config = _config(ephem)
    settings = {"slew_acceleration": 0.02, "stop_at_slew_waypoint": stop} | acs
    for name, value in settings.items():
        setattr(config.spacecraft_bus.attitude_control, name, value)
    return config


def _limit_ratio(vector: np.ndarray, scalar: float, body: object) -> float:
    """The size of ``vector`` as a fraction of the limit in its direction."""
    limits = np.full(3, scalar) if body is None else np.asarray(body, dtype=float)
    return float(np.linalg.norm(vector / limits))


PER_AXIS = {
    "max_slew_rate_body": (1.0, 0.5, 0.3),
    "slew_acceleration_body": (0.05, 0.02, 0.01),
}


class TestWaypointPassedWithoutStopping:
    def test_only_the_two_leg_algorithm_accepts_the_setting(self) -> None:
        with pytest.raises(ValueError, match="stop_at_slew_waypoint=False needs"):
            AttitudeControlSystem(stop_at_slew_waypoint=False)
        acs = AttitudeControlSystem(
            slew_algorithm=SlewAlgorithm.SUN_LINE_TWO_LEG, stop_at_slew_waypoint=False
        )
        with pytest.raises(ValueError, match="stop_at_slew_waypoint=False needs"):
            acs.slew_algorithm = SlewAlgorithm.QUATERNION

    @pytest.mark.parametrize("limits", [{}, PER_AXIS], ids=["scalar", "per_axis"])
    def test_time_is_between_the_kinematic_bound_and_the_stopping_time(
        self, ephem: TLEEphemeris, limits: dict
    ) -> None:
        config = _slow(ephem, **limits)
        stopping = _slow(ephem, stop=True, **limits)
        acs = config.spacecraft_bus.attitude_control
        # No rotation between two attitudes is faster than the bang-bang
        # profile over the direct angle at the fastest axis's limits.
        fastest = AttitudeControlSystem(
            max_slew_rate=max(acs.max_slew_rate_body or (acs.max_slew_rate,)),
            slew_acceleration=max(
                acs.slew_acceleration_body or (acs.slew_acceleration,)
            ),
        )
        rng = np.random.default_rng(11)
        shorter = 0
        for _ in range(300):
            start, end = _random_attitude(rng), _random_attitude(rng)
            slew = _slew(config, start, end)
            stopped = _slew(stopping, start, end)
            if len(slew._slew_segments) != 2:
                continue
            motion = legs_motion_seconds(acs, slew._slew_segments)
            stop_motion = legs_motion_seconds(
                stopping.spacecraft_bus.attitude_control, stopped._slew_segments
            )
            direct, _ = quaternion_attitude_delta(*start, *end)
            assert fastest.motion_time(direct) <= motion + 1e-9
            assert motion <= stop_motion
            assert slew.slewtime == int(np.ceil(motion + 120.0))
            assert slew.slewtime == int(np.ceil(legs_seconds(acs, slew._slew_segments)))
            assert slew.slewtime <= stopped.slewtime <= Slew.duration_upper_bound(acs)
            assert slew.slewdist == pytest.approx(stopped.slewdist)
            shorter += slew.slewtime < stopped.slewtime
        assert shorter > 200

    def test_saving_is_half_of_each_ramp_at_the_waypoint(
        self, ephem: TLEEphemeris
    ) -> None:
        """Two long legs at 1 deg/s and 0.05 deg/s2: each ramp at the
        waypoint takes 20 s, and the slew is shorter by half of each."""
        config = _slow(ephem, slew_acceleration=0.05)
        slew = _slew(config, START, END)
        stopped = _slew(_slow(ephem, stop=True, slew_acceleration=0.05), START, END)
        assert min(leg.distance_deg for leg in slew._slew_segments) > 40.0
        assert stopped.slewtime - slew.slewtime == 20

    def test_slew_of_one_leg_is_the_slew_that_stops(self, ephem: TLEEphemeris) -> None:
        config = _slow(ephem)
        sun = sun_direction(ephem, UTIME)
        sun /= np.linalg.norm(sun)
        start = attitude_to_quat(*START)
        # A rotation about the Sun line, which has no first leg.
        turn = np.r_[np.cos(np.radians(25.0)), np.sin(np.radians(25.0)) * sun]
        end = quat_to_attitude(_quat_mul(start, turn))
        slew = _slew(config, START, end)
        stopped = _slew(_slow(ephem, stop=True), START, end)
        assert len(slew._slew_segments) == 1
        assert slew.slewdist == pytest.approx(50.0)
        assert slew.slewtime == stopped.slewtime
        for utime in np.linspace(UTIME, UTIME + slew.slewtime, 15):
            assert slew.attitude(float(utime)) == stopped.attitude(float(utime))

    @pytest.mark.parametrize("limits", [{}, PER_AXIS], ids=["scalar", "per_axis"])
    def test_path_is_continuous_within_the_limits_and_ends_at_the_target(
        self, ephem: TLEEphemeris, limits: dict
    ) -> None:
        config = _slow(ephem, **limits)
        acs = config.spacecraft_bus.attitude_control
        rng = np.random.default_rng(12)
        blended = 0
        for index in range(200):
            start = _random_attitude(rng)
            end = _random_attitude(rng)
            if index % 3 == 0:
                # Legs too short to reach the full rate.
                end = (start[0] + 4.0, float(np.clip(start[1] + 3.0, -85, 85)), 0.0)
            slew = _slew(config, start, end)
            trajectory = AttitudeTrajectory.from_slew(slew, acs)
            if slew.waypoint_blend(acs) is None:
                continue
            blended += 1
            (leg,) = trajectory.legs
            times = np.linspace(leg.start, leg.end, 121)
            states = [trajectory.state(float(t)) for t in times]
            step = float(times[1] - times[0])
            for before, after in zip(states, states[1:]):
                rate = np.asarray(after.angular_velocity_body)
                change = rate - np.asarray(before.angular_velocity_body)
                assert (
                    _limit_ratio(rate, acs.max_slew_rate, acs.max_slew_rate_body)
                    <= 1 + 1e-9
                )
                # The mean acceleration over a step is within the limit.
                assert (
                    _limit_ratio(
                        change / step, acs.slew_acceleration, acs.slew_acceleration_body
                    )
                    <= 1 + 1e-6
                )
                # The attitude moves by no more than the rate allows.
                moved, _ = _quaternion_delta(before.quaternion, after.quaternion)
                fastest = max(acs.max_slew_rate_body or (acs.max_slew_rate,))
                assert moved <= fastest * step * (1 + 1e-6)
            assert _quaternion_delta(states[0].quaternion, attitude_to_quat(*start))[
                0
            ] == pytest.approx(0.0, abs=1e-9)
            for state in (states[-1], trajectory.state(float(slew.slewend))):
                assert state.angular_velocity_body == (0.0, 0.0, 0.0)
                assert _quaternion_delta(state.quaternion, attitude_to_quat(*end))[
                    0
                ] == pytest.approx(0.0, abs=1e-9)
            # The slew gives the attitude the executor flies.
            for t in times[::10]:
                assert _quaternion_delta(
                    attitude_to_quat(*slew.attitude(float(t))),
                    trajectory.state(float(t)).quaternion,
                )[0] == pytest.approx(0.0, abs=1e-7)
            assert _quaternion_delta(
                attitude_to_quat(*slew.attitude(UTIME + slew.slewtime)),
                attitude_to_quat(*end),
            )[0] == pytest.approx(0.0, abs=1e-7)
        assert blended > 150

    def test_sun_angle_changes_one_way_and_the_second_leg_keeps_the_sun(
        self, ephem: TLEEphemeris
    ) -> None:
        config = _slow(ephem)
        acs = config.spacecraft_bus.attitude_control
        sun = sun_direction(ephem, UTIME)
        sun /= np.linalg.norm(sun)
        rng = np.random.default_rng(13)
        for _ in range(60):
            start, end = _random_attitude(rng), _random_attitude(rng)
            slew = _slew(config, start, end)
            blend = slew.waypoint_blend(acs)
            if blend is None:
                continue
            first, second = slew._slew_segments
            final = quaternion_rotate_vector(attitude_to_quat(*end), sun)

            def sun_body(elapsed: float) -> np.ndarray:
                attitude = slew.attitude(UTIME + elapsed)
                return quaternion_rotate_vector(attitude_to_quat(*attitude), sun)

            # Both legs turn during the blend.
            middle = 0.5 * (blend.begin + blend.end)
            assert blend.first.at(middle)[1] > 0.0 < blend.second.at(middle)[1]
            # The angle between the boresight and the Sun changes in one
            # direction from the start of the slew to the end of the blend.
            angles = [
                np.degrees(np.arccos(np.clip(sun_body(float(t))[0], -1, 1)))
                for t in np.linspace(0.0, blend.end, 60)
            ]
            steps = np.diff(angles)
            assert np.all(steps >= -1e-6) or np.all(steps <= 1e-6)
            # Within the blend the Sun's direction is on the first leg's
            # path, where the first leg alone would put it.
            for elapsed in np.linspace(blend.begin, blend.end, 7):
                alone = quat_slerp(
                    first.start_quat,
                    first.end_quat,
                    blend.first.at(float(elapsed))[0] / first.distance_deg,
                )
                assert sun_body(float(elapsed)) == pytest.approx(
                    quaternion_rotate_vector(alone, sun), abs=1e-7
                )
            # After the blend the Sun's direction is the one at the target.
            for elapsed in np.linspace(blend.end, blend.duration, 10):
                assert sun_body(float(elapsed)) == pytest.approx(final, abs=1e-7)

    def test_body_rate_for_the_momentum_estimate_follows_the_blend(
        self, ephem: TLEEphemeris
    ) -> None:
        config = _slow(ephem)
        acs = config.spacecraft_bus.attitude_control
        slew = _slew(config, START, END)
        stopped = _slew(_slow(ephem, stop=True), START, END)
        blend = slew.waypoint_blend(acs)
        assert blend is not None
        middle = UTIME + 0.5 * (blend.begin + blend.end)
        rate = slew_angular_velocity(slew)(middle)
        first, second = slew._slew_segments
        # Neither leg's axis alone carries the rate inside the blend.
        assert np.linalg.norm(np.cross(rate, first.axis_body)) > 1e-4
        assert np.linalg.norm(np.cross(rate, second.axis_body)) > 1e-4
        # The slew that stops is at rest at its waypoint.
        waypoint = UTIME + acs.motion_time(first.distance_deg)
        assert np.linalg.norm(slew_angular_velocity(stopped)(waypoint)) < 1e-12
        # The momentum integration is given the times at which the
        # angular acceleration changes.
        trajectory = AttitudeTrajectory.from_slew(slew, acs)
        for elapsed in (blend.begin, blend.end, blend.duration):
            assert UTIME + elapsed in trajectory.boundaries
        assert trajectory.next_rest_time(middle) == trajectory.legs[0].end
