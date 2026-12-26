"""The Sun-line slew law (``SlewAlgorithm.SUN_LINE_TWO_LEG``) in dispatch
and in the planners: the slews flown, the estimate at target selection, the
planners' shared slew model and the CP-SAT slew table."""

from datetime import timedelta

import numpy as np
import pytest

from conops import create_ditl
from conops.common import separation
from conops.common.enums import SlewAlgorithm
from conops.common.ephemeris import sun_direction
from conops.common.vector import (
    attitude_to_quat,
    quaternion_attitude_delta,
    scbodyvector,
)
from conops.config import MissionConfig
from conops.config.acs import scheduled_slew_time
from conops.ditl.queue_ditl import QueueDITL
from conops.schedulers import PriorityScheduler
from conops.schedulers.context import SchedulingContext
from conops.simulation.slew import Slew, legs_seconds, sun_line_legs
from conops.targets import MovingPointing, Pointing, track_from_table

from .momentum_scenario import BEGIN as MOMENTUM_BEGIN
from .momentum_scenario import momentum_config
from .planning_scenario import BEGIN, HOUR, T0, patch_targets, planner, replay
from .planning_scenario import make_config as _config

HOURS = 4
END = BEGIN + timedelta(hours=HOURS)
STEP = 60


def separation_deg(a: tuple[float, float], b: tuple[float, float]) -> float:
    """The angle between two sky positions given as RA and Dec in degrees."""
    return float(np.degrees(separation(np.radians(a), np.radians(b))))


def _two_leg(**kw: object) -> MissionConfig:
    config = _config(HOURS, **kw)
    acs = config.spacecraft_bus.attitude_control
    acs.slew_algorithm = SlewAlgorithm.SUN_LINE_TWO_LEG
    return config


def _targets(config: MissionConfig) -> list[Pointing]:
    """Two targets at different Sun angles and far apart about the Sun."""
    assert config.constraint.ephem is not None
    sun_ra = float(config.constraint.ephem.sun_ra_deg[0])
    pointings = []
    for obsid, (ra, dec) in enumerate(
        (((sun_ra + 90.0) % 360.0, 0.0), ((sun_ra + 150.0) % 360.0, 20.0)), start=1
    ):
        target = Pointing(
            ra=ra, dec=dec, obsid=obsid, exptime=1200, name=f"T{obsid}", merit=50
        )
        target.config = config
        target.constraint = config.constraint
        target.ephem = config.constraint.ephem
        target.acs_config = config.spacecraft_bus.attitude_control
        pointings.append(target)
    return pointings


def _fresh_slew(
    config: MissionConfig,
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    utime: float,
) -> Slew:
    slew = Slew(config=config)
    slew.slewrequest = slew.slewstart = utime
    slew.startra, slew.startdec, slew.startroll = start
    slew.endra, slew.enddec, slew.endroll = end
    slew.calc_slewtime()
    return slew


class TestDispatch:
    def test_slews_fly_two_legs_and_telemetry_follows_them(self) -> None:
        config = _two_leg(open_sky=True)
        ditl = create_ditl(config, _targets(config), BEGIN, END)
        assert isinstance(ditl, QueueDITL)
        ditl.step_size = STEP
        assert ditl.calc()
        entry = next(e for e in ditl.plan if e.obsid in (1, 2))
        # The attitude the run starts from is its first telemetry sample.
        first = ditl.telemetry.housekeeping[0]
        assert first.timestamp.timestamp() == entry.begin
        start = (first.ra, first.dec, first.roll)
        end = entry.spacecraft_attitude or (entry.ra, entry.dec, entry.roll)
        slew = _fresh_slew(config, start, end, entry.begin)
        assert len(slew._slew_segments) == 2
        assert entry.slewtime == slew.slewtime
        assert entry.slewdist == pytest.approx(slew.slewdist)
        direct = _config(HOURS, open_sky=True)
        assert entry.slewtime > _fresh_slew(direct, start, end, entry.begin).slewtime

        # Each telemetry sample taken during the slew is on the two-leg
        # path. After the first leg, the Sun's direction in the body frame
        # is the one at the target.
        acs = config.spacecraft_bus.attitude_control
        first_leg_end = entry.begin + acs.motion_time(
            slew._slew_segments[0].distance_deg
        )
        sun = sun_direction(ditl.ephem, entry.begin)
        final = scbodyvector(*np.radians(end), sun)
        final /= np.linalg.norm(final)
        during = [
            h
            for h in ditl.telemetry.housekeeping
            if entry.begin < h.timestamp.timestamp() < entry.begin + slew.slewtime
        ]
        assert len(during) >= 3
        on_second_leg = 0
        for sample in during:
            utime = sample.timestamp.timestamp()
            assert (sample.ra, sample.dec, sample.roll) == pytest.approx(
                slew.attitude(utime), abs=1e-6
            )
            if utime >= first_leg_end:
                on_second_leg += 1
                body = scbodyvector(
                    *np.radians((sample.ra, sample.dec, sample.roll)), sun
                )
                assert body / np.linalg.norm(body) == pytest.approx(final, abs=1e-6)
        assert on_second_leg >= 1

    def test_selection_estimate_is_the_time_of_the_slew_flown(self) -> None:
        config = _two_leg(open_sky=True)
        ditl = create_ditl(config, _targets(config), BEGIN, END)
        assert isinstance(ditl, QueueDITL)
        ditl.step_size = STEP
        start = (ditl.acs.ra, ditl.acs.dec, ditl.acs.roll)
        for target in _targets(config):
            estimate = ditl._estimate_ppt_slew(target, T0)
            assert estimate.instrument_roll is not None
            end = (target.ra, target.dec, estimate.instrument_roll)
            slew = _fresh_slew(config, start, end, ditl._ppt_slew_execution_time(T0))
            assert len(slew._slew_segments) == 2
            assert estimate.slewtime == slew.slewtime
            assert estimate.slewdist == pytest.approx(slew.slewdist)

    def test_moving_target_is_pointed_where_the_two_leg_slew_ends(self) -> None:
        config = _two_leg(open_sky=True)
        direct = _config(HOURS, open_sky=True)
        sun_ra = float(config.constraint.ephem.sun_ra_deg[0])
        # A target that crosses 30 degrees of sky in an hour.
        track = track_from_table(
            [T0, T0 + HOUR],
            [(sun_ra + 150.0) % 360.0, (sun_ra + 180.0) % 360.0],
            [20.0, 20.0],
        )
        mover = MovingPointing(
            config=config, obsid=7, name="mover", exptime=1200, track=track
        )
        ditl = create_ditl(config, [mover], BEGIN, END)
        assert isinstance(ditl, QueueDITL)
        ditl.step_size = STEP
        start = (ditl.acs.ra, ditl.acs.dec, ditl.acs.roll)
        execution_time = ditl._ppt_slew_execution_time(T0)
        rate = mover.track_rate_deg_per_s(execution_time)

        estimate = ditl._estimate_ppt_slew(mover, T0)
        assert estimate.instrument_roll is not None
        end = (mover.ra, mover.dec, estimate.instrument_roll)
        flown = _fresh_slew(config, start, end, execution_time)
        assert len(flown._slew_segments) == 2
        # The second leg adds enough time for the target to move visibly.
        single = _fresh_slew(direct, start, end, execution_time)
        assert (flown.slewtime - single.slewtime) * rate > 0.1
        arrival = mover.position_at(execution_time + flown.slewtime)
        assert separation_deg((mover.ra, mover.dec), arrival) < 2.0 * rate

        # The slew dispatch then builds ends at the same position.
        slew = Slew(config=config)
        ditl._complete_ppt_slew(slew, mover, T0, execution_time)
        slew.calc_slewtime()
        assert len(slew._slew_segments) == 2
        arrival = mover.position_at(slew.slewstart + slew.slewtime)
        assert separation_deg((slew.endra, slew.enddec), arrival) < 2.0 * rate


class TestPlanners:
    def test_context_predicts_once_per_step_and_matches_a_fresh_slew(self) -> None:
        config = _two_leg()
        ctx = SchedulingContext(config, BEGIN, END)
        start, finish = (10.0, 20.0, 30.0), (200.0, -10.0, 120.0)
        step = float(config.constraint.ephem.step_size)
        for utime in (T0 + 600.0, T0 + 600.0 + step * 0.25, T0 + HOUR):
            slew = ctx.slew(start, finish, utime)
            fresh = _fresh_slew(config, start, finish, utime)
            assert len(slew._slew_segments) == 2
            assert slew.slewtime == fresh.slewtime
            assert slew.slewend == fresh.slewend
            assert slew.attitude(utime + 100.0) == pytest.approx(
                fresh.attitude(utime + 100.0)
            )
            assert ctx.slew_seconds(start, finish, utime) == fresh.slewtime
            assert (
                ctx.slew_seconds_matrix([start], [(finish, utime, 0)])[0, 0]
                == fresh.slewtime
            )

    @pytest.mark.parametrize("kind", ["priority", "cpsat"])
    def test_plan_executes_as_planned(self, kind: str) -> None:
        planner_class, options = planner(kind)
        config = _two_leg()
        plan = planner_class(
            config, patch_targets(config, 4), BEGIN, END, step_size=STEP, **options
        ).schedule()
        science = [e for e in plan if 100 <= e.obsid < 104]
        assert len(science) >= 2
        acs = config.spacecraft_bus.attitude_control
        sun = sun_direction(config.constraint.ephem, T0)
        longer = 0
        for before, after in zip(science, science[1:]):
            out = before.spacecraft_attitude or (before.ra, before.dec, before.roll)
            into = after.spacecraft_attitude or (after.ra, after.dec, after.roll)
            legs = sun_line_legs(attitude_to_quat(*out), attitude_to_quat(*into), sun)
            # The Sun moves little within the run, so its direction at the
            # start of the run gives the slew's time to within a second.
            assert after.slewtime == pytest.approx(
                scheduled_slew_time(legs_seconds(acs, legs)), abs=1
            )
            longer += len(legs) == 2
        assert longer >= 1
        replay(config, plan, end=END)

    def test_cpsat_slew_table_times_the_two_legs(self) -> None:
        pytest.importorskip("ortools")
        from conops.schedulers import CpSatScheduler
        from conops.schedulers.cpsat_scheduler import _Task

        config = _two_leg()
        acs = config.spacecraft_bus.attitude_control
        scheduler = CpSatScheduler(
            config, patch_targets(config, 1), BEGIN, END, step_size=STEP
        )
        start, end = (10.0, 20.0, 30.0), (200.0, -10.0, 120.0)
        tasks = [
            _Task(None, (start, start), (0, 0)),
            _Task((1, 0.0), (end, end), (0, HOUR), collection=(300, 300)),
        ]
        slews = scheduler._slews(tasks, T0)
        fresh = _fresh_slew(config, start, end, T0)
        assert len(fresh._slew_segments) == 2
        assert slews[0, 1] == fresh.slewtime
        assert slews[0, 1] > scheduled_slew_time(
            acs.slew_time(*quaternion_attitude_delta(*start, *end))
        )
        assert slews[0, 0] == slews[1, 1] == 0


def _passing(stop: bool = False, **kw: object) -> MissionConfig:
    """Two-leg slews that pass the waypoint unless ``stop``, with an
    acceleration low enough for the ramps to take tens of seconds."""
    config = _two_leg(**kw)
    acs = config.spacecraft_bus.attitude_control
    acs.slew_acceleration = 0.02
    acs.stop_at_slew_waypoint = stop
    return config


class TestWaypointPassedWithoutStopping:
    def test_dispatch_flies_the_blended_slew_it_estimated(self) -> None:
        config = _passing(open_sky=True)
        ditl = create_ditl(config, _targets(config), BEGIN, END)
        assert isinstance(ditl, QueueDITL)
        ditl.step_size = STEP
        start = (ditl.acs.ra, ditl.acs.dec, ditl.acs.roll)
        for target in _targets(config):
            estimate = ditl._estimate_ppt_slew(target, T0)
            assert estimate.instrument_roll is not None
            end = (target.ra, target.dec, estimate.instrument_roll)
            utime = ditl._ppt_slew_execution_time(T0)
            slew = _fresh_slew(config, start, end, utime)
            stopped = _fresh_slew(_passing(stop=True, open_sky=True), start, end, utime)
            assert len(slew._slew_segments) == 2
            assert estimate.slewtime == slew.slewtime < stopped.slewtime

        assert ditl.calc()
        entry = next(e for e in ditl.plan if e.obsid in (1, 2))
        first = ditl.telemetry.housekeeping[0]
        assert first.timestamp.timestamp() == entry.begin
        begin = (first.ra, first.dec, first.roll)
        end = entry.spacecraft_attitude or (entry.ra, entry.dec, entry.roll)
        slew = _fresh_slew(config, begin, end, entry.begin)
        acs = config.spacecraft_bus.attitude_control
        blend = slew.waypoint_blend(acs)
        assert blend is not None
        assert entry.slewtime == slew.slewtime
        during = [
            h
            for h in ditl.telemetry.housekeeping
            if entry.begin < h.timestamp.timestamp() < entry.begin + slew.slewtime
        ]
        assert len(during) >= 3
        for sample in during:
            assert (sample.ra, sample.dec, sample.roll) == pytest.approx(
                slew.attitude(sample.timestamp.timestamp()), abs=1e-6
            )

    def test_context_and_cpsat_slew_table_time_the_blended_slew(self) -> None:
        pytest.importorskip("ortools")
        from conops.schedulers import CpSatScheduler
        from conops.schedulers.cpsat_scheduler import _Task

        config = _passing()
        ctx = SchedulingContext(config, BEGIN, END)
        start, end = (10.0, 20.0, 30.0), (200.0, -10.0, 120.0)
        fresh = _fresh_slew(config, start, end, T0)
        stopped = _fresh_slew(_passing(stop=True), start, end, T0)
        assert fresh.waypoint_blend(config.spacecraft_bus.attitude_control) is not None
        assert fresh.slewtime < stopped.slewtime
        assert ctx.slew(start, end, T0).slewtime == fresh.slewtime
        assert ctx.slew_seconds(start, end, T0) == fresh.slewtime
        scheduler = CpSatScheduler(
            config, patch_targets(config, 1), BEGIN, END, step_size=STEP
        )
        tasks = [
            _Task(None, (start, start), (0, 0)),
            _Task((1, 0.0), (end, end), (0, HOUR), collection=(300, 300)),
        ]
        assert scheduler._slews(tasks, T0)[0, 1] == fresh.slewtime

    @pytest.mark.parametrize("kind", ["priority", "cpsat"])
    def test_plan_executes_as_planned(self, kind: str) -> None:
        planner_class, options = planner(kind)
        config = _passing()
        plan = planner_class(
            config, patch_targets(config, 4), BEGIN, END, step_size=STEP, **options
        ).schedule()
        science = [e for e in plan if 100 <= e.obsid < 104]
        assert len(science) >= 2
        acs = config.spacecraft_bus.attitude_control
        stopping = _passing(stop=True).spacecraft_bus.attitude_control
        sun = sun_direction(config.constraint.ephem, T0)
        shorter = 0
        for before, after in zip(science, science[1:]):
            out = before.spacecraft_attitude or (before.ra, before.dec, before.roll)
            into = after.spacecraft_attitude or (after.ra, after.dec, after.roll)
            legs = sun_line_legs(attitude_to_quat(*out), attitude_to_quat(*into), sun)
            assert after.slewtime == pytest.approx(
                scheduled_slew_time(legs_seconds(acs, legs)), abs=1
            )
            shorter += legs_seconds(acs, legs) < legs_seconds(stopping, legs) - 2
        assert shorter >= 1
        replay(config, plan, end=END)

    def test_momentum_is_tracked_along_the_blended_slews(self) -> None:
        """With the wheels' momentum tracked, each slew's body rate is
        checked against the capacity along the blended profile, in
        dispatch and in a plan that is then executed."""
        capacity = 30.0
        hours = timedelta(hours=3)

        def config(stop: bool = False) -> MissionConfig:
            config = momentum_config(capacity_n_m_s=capacity)
            acs = config.spacecraft_bus.attitude_control
            acs.slew_algorithm = SlewAlgorithm.SUN_LINE_TWO_LEG
            acs.slew_acceleration = 0.02
            acs.stop_at_slew_waypoint = stop
            return config

        def targets(config: MissionConfig) -> list[Pointing]:
            sun_ra = float(config.constraint.ephem.sun_ra_deg[0])
            offsets = [(90.0, 0.0), (150.0, 20.0), (110.0, -30.0), (170.0, -10.0)]
            pointings = []
            for index, (ra, dec) in enumerate(offsets):
                target = Pointing(
                    config=config,
                    obsid=100 + index,
                    name=f"T{index}",
                    ra=(sun_ra + ra) % 360.0,
                    dec=dec,
                    merit=90.0 - index,
                    ss_min=600,
                    ss_max=1200,
                )
                target.exptime = 1200
                pointings.append(target)
            return pointings

        slewtimes = {}
        for stop in (True, False):
            run_config = config(stop)
            ditl = create_ditl(
                run_config, targets(run_config), MOMENTUM_BEGIN, MOMENTUM_BEGIN + hours
            )
            ditl.step_size = STEP
            assert ditl.calc()
            slewtimes[stop] = [e.slewtime for e in ditl.plan if e.obsid >= 100]
            loads = [
                h.actuator_momentum_norm_n_m_s for h in ditl.telemetry.housekeeping
            ]
            assert 0.0 < max(loads) <= capacity
        assert len(slewtimes[False]) >= 3
        assert all(
            passing < stopped
            for passing, stopped in zip(slewtimes[False], slewtimes[True])
        )

        plan_config = config()
        plan = PriorityScheduler(
            plan_config,
            targets(plan_config),
            MOMENTUM_BEGIN,
            MOMENTUM_BEGIN + hours,
            step_size=STEP,
        ).schedule()
        assert len([e for e in plan if e.obsid >= 100]) >= 3
        replay(plan_config, plan, begin=MOMENTUM_BEGIN, end=MOMENTUM_BEGIN + hours)
