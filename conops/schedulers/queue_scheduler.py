"""Offline queue scheduler.

:class:`QueueScheduler` builds a plan by running a dispatch policy (normally a
:class:`~conops.targets.TargetQueue`) forward over the horizon without
simulating the spacecraft: each selection starts where the previous one ended,
from its attitude. It is as fast as the queue, and its plans follow the queue's
merit ordering. With a :class:`~conops.targets.TargetQueue` each slew is timed
by the model :class:`~conops.ditl.DITL` flies it with; the rest of the timing
comes from the queue's own estimates.
"""

from datetime import datetime
from functools import partial

from ..common.ephemeris import sun_vector_change_deg
from ..config import MissionConfig
from ..targets import Plan, Pointing, TargetQueue, TargetSlewEstimate
from .context import SchedulingContext
from .protocols import DispatchPolicy

Attitude = tuple[float, float, float]


class QueueScheduler:
    """Build a plan by asking a dispatch policy for one target after another.

    Steps:

    1. Starting at ``begin`` from attitude (0, 0, 0), ask the queue for the
       best target given the current time and attitude.
    2. Append the returned entry to the plan, mark it done, and advance the
       clock by its duration and the attitude to its pointing.
    3. Stop at ``end``, when the queue has nothing to offer, or when it returns
       an entry with no duration.

    A :class:`~conops.targets.TargetQueue` with a mission configuration is
    given the slew each candidate would fly from the current attitude at the
    current time, as :class:`~conops.simulation.Slew` times it, settle
    included, in place of the queue's own direct-rotation estimate.

    Args:
        queue: Dispatch policy that selects each target.
        begin: Start of the planning horizon.
        end: End of the planning horizon.
    """

    def __init__(self, queue: DispatchPolicy, begin: datetime, end: datetime) -> None:
        self.queue = queue
        self.begin = begin
        self.end = end
        self.ustart = begin.timestamp()
        self.plan = Plan()

    # ── Public API ────────────────────────────────────────────────────────

    def schedule(self) -> Plan:
        """Build and return the plan."""
        self.ustart = self.begin.timestamp()
        uend = self.end.timestamp()
        self.plan = Plan(metadata={"scheduler": "queue"})

        utime = self.ustart
        attitude: Attitude = (0.0, 0.0, 0.0)
        ctx = self._context()
        if ctx is not None:
            assert isinstance(self.queue, TargetQueue)
            self.queue.estimate_every_slew = True
            self.queue.slew_seconds_between = lambda origin, target, at: (
                self._seconds_between(ctx, origin, target, at)
            )
        while utime < uend:
            if ctx is None:
                item = self.queue.get(*attitude[:2], utime, roll=attitude[2])
            else:
                item = self.queue.get(
                    *attitude[:2],
                    utime,
                    slew_estimator=partial(self._estimate, ctx, attitude, utime=utime),
                    roll=attitude[2],
                )
            if item is None:
                break
            duration: float = item.end - item.begin
            # Sanity check: avoid infinite loops on zero/negative-duration items
            if duration <= 0:
                break
            utime += duration
            attitude = self._attitude(item)
            item.done = True
            self.plan.extend([item])

        return self.plan

    # ── Helpers ───────────────────────────────────────────────────────────

    def _context(self) -> SchedulingContext | None:
        """The slew model of the queue's mission configuration; None for a
        policy that is not a :class:`~conops.targets.TargetQueue` with a
        configuration and an ephemeris, which keeps its own estimates."""
        queue = self.queue
        if not isinstance(queue, TargetQueue):
            return None
        config = queue.config
        if not isinstance(config, MissionConfig) or config.constraint.ephem is None:
            return None
        return SchedulingContext(config, self.begin, self.end)

    def _estimate(
        self, ctx: SchedulingContext, start: Attitude, target: Pointing, utime: float
    ) -> TargetSlewEstimate:
        """The slew from ``start`` to ``target`` begun at ``utime``, at the
        roll the target is observed at then."""
        roll = ctx.instrument_roll(target, utime)
        end = target.target_body_attitude(roll)
        slew = ctx.slew(start, end, utime, obsid=int(target.obsid))
        weighted = getattr(self.queue, "sun_vector_change_weight", 0.0) != 0.0
        return TargetSlewEstimate(
            slewtime=float(slew.slewtime),
            slewdist=float(slew.slewdist),
            sun_vector_change_deg=(
                sun_vector_change_deg(ctx.ephem, utime, start, end) if weighted else 0.0
            ),
            slewpath=slew.slewpath,
            instrument_roll=roll,
            spacecraft_attitude=end if target.uses_mounted_attitude() else None,
        )

    def _seconds_between(
        self, ctx: SchedulingContext, origin: Pointing, target: Pointing, utime: float
    ) -> float | None:
        """Seconds of the slew from the attitude ``origin`` is observed at
        to ``target``, begun near ``utime``; None where either target moves."""
        if origin.moves or target.moves:
            return None
        roll = origin.roll
        if roll < 0.0:
            # No roll has been chosen for it yet.
            roll = ctx.instrument_roll(origin, utime)
        start = origin.target_body_attitude(roll)
        end = target.target_body_attitude(ctx.instrument_roll(target, utime))
        return float(ctx.slew(start, end, utime, obsid=int(target.obsid)).slewtime)

    @staticmethod
    def _attitude(item: Pointing) -> Attitude:
        """Return the attitude the slew after ``item`` leaves from."""
        if isinstance(item.spacecraft_attitude, tuple):
            return item.spacecraft_attitude
        return (item.ra, item.dec, item.roll)


class DumbQueueScheduler(QueueScheduler):
    """Deprecated name for :class:`~conops.schedulers.QueueScheduler`.

    Unlike :class:`QueueScheduler`, ``begin`` and ``end`` may be set after
    construction, and a starting ``plan`` may be given; it is replaced when
    :meth:`schedule` runs.
    """

    def __init__(
        self,
        queue: DispatchPolicy,
        begin: datetime | None = None,
        end: datetime | None = None,
        plan: Plan | None = None,
    ) -> None:
        self.queue = queue
        self.begin = begin  # type: ignore[assignment]
        self.end = end  # type: ignore[assignment]
        self.ustart = begin.timestamp() if begin is not None else None  # type: ignore[assignment]
        self.plan = plan if plan is not None else Plan()

    def schedule(self) -> Plan:
        assert self.begin is not None and self.end is not None, (
            "Begin and end times must be set for scheduling."
        )
        return super().schedule()
