"""Offline queue scheduler.

:class:`QueueScheduler` builds a plan by running a dispatch policy (normally a
:class:`~conops.targets.TargetQueue`) forward over the horizon without
simulating the spacecraft: each selection starts where the previous one ended,
from its attitude. It is as fast as the queue, and its plans follow the queue's
merit ordering. With a :class:`~conops.targets.TargetQueue` each slew is timed
by the model :class:`~conops.ditl.DITL` flies it with; the rest of the timing
comes from the queue's own estimates.
"""

import math
from datetime import datetime
from functools import partial

from ..common.ephemeris import sun_vector_change_deg
from ..config import MissionConfig
from ..ditl.ditl_log import DITLLog
from ..targets import Plan, Pointing, TargetQueue, TargetSlewEstimate
from ..targets.plan_entry import snapshot_min_seconds
from .context import SchedulingContext
from .protocols import DispatchPolicy

Attitude = tuple[float, float, float]


class QueueScheduler:
    """Build a plan by asking a dispatch policy for one target after another.

    Steps:

    1. Starting at ``begin`` from attitude (0, 0, 0), ask the queue for the
       best target given the current time and attitude.
    2. Append the returned entry to the plan, charge its collection to the
       target's exposure, and advance the clock by its duration and the
       attitude to its pointing. A selection of a
       :class:`~conops.targets.TargetQueue` ends by ``end``, cleanup
       included, and one whose minimum snapshot does not fit before ``end``
       is passed over. A target is done when it has less exposure
       left than its minimum snapshot; until then the queue can select it
       again.
    3. When a :class:`~conops.targets.TargetQueue` selects nothing, wait
       until the next dispatch step and ask again, as long as a target with
       exposure left can still be selected later.
    4. Stop at ``end``, when the queue has nothing to offer and nothing to
       wait for, or when it returns an entry with no duration.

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
            if self.queue.log is None:
                # The queue prints each search it makes when it has no log.
                self.queue.log = DITLLog()
            self.queue.estimate_every_slew = True
            self.queue.plan_end = uend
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
                step = self._idle_step(utime)
                if step is None:
                    break
                # The next dispatch step, counted from the start of the plan.
                utime = (
                    self.ustart + (math.floor((utime - self.ustart) / step) + 1) * step
                )
                continue
            if isinstance(self.queue, TargetQueue) and isinstance(item, Pointing):
                self._hold_to_opening(self.queue, item, utime, uend)
            duration: float = item.end - item.begin
            # Sanity check: avoid infinite loops on zero/negative-duration items
            if duration <= 0:
                break
            utime += duration
            attitude = self._attitude(item)
            entry = self._observed(item)
            self.plan.extend([entry])
            if isinstance(self.queue, TargetQueue) and isinstance(entry, Pointing):
                self._note_ended(self.queue, entry)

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
    def _observed(item: Pointing) -> Pointing:
        """Charge the selection's collection to its target and return the
        plan entry for it.

        A :class:`~conops.targets.Pointing` with exposure left for another
        snapshot stays in the queue, and the entry is a copy of it as
        selected. Any other selection is marked done and is itself the entry.
        """
        if not isinstance(item, Pointing):
            item.done = True
            return item
        entry = item.model_copy()
        _, collected_by = item.collection_interval_between(item.begin, item.end)
        seconds = item.collection_seconds_between(item.begin, item.end)
        item.record_collection(collected_by, seconds)
        request = item
        while request.visit_parent is not None:
            request = request.visit_parent
        request.done = (
            seconds <= 0
            or request.exptime is None
            or request.exptime < snapshot_min_seconds(request)
        )
        return entry

    def _idle_step(self, utime: float) -> float | None:
        """Seconds to wait before asking a :class:`~conops.targets.TargetQueue`
        again when it selects nothing at ``utime``: its dispatch step, while
        a target with exposure left can still be selected later, such as one
        whose window has not opened or whose wait has not passed. None for
        any other policy, and when no target is left to wait for."""
        queue = self.queue
        if not isinstance(queue, TargetQueue):
            return None
        step = queue._dispatch_step()
        if step <= 0.0 or not any(
            not queue._finished(target) and queue._observable_later(target, utime)
            for target in queue.targets
        ):
            return None
        return step

    @staticmethod
    def _hold_to_opening(
        queue: TargetQueue, item: Pointing, utime: float, uend: float
    ) -> None:
        """Begin the collection of a selection that collects at its opening
        (``Pointing.collect_at_opening``) at the opening, where its slew and
        setup end before it, as dispatch does. The collection keeps its
        length where nothing had shortened it and the target stays visible
        until the later end; otherwise it ends when it did."""
        opening = queue.collection_opening(item, utime)
        begin, end = item.collection_begin, item.collection_end
        if opening is None or begin is None or end is None or begin >= opening:
            return
        wait = opening - begin
        item.collection_begin = opening
        wanted = item.ss_max if item.exptime is None else min(item.exptime, item.ss_max)
        if (
            end - begin >= wanted
            and item.end + wait <= uend
            and item.visible(opening, item.end + wait)
        ):
            item.collection_end = end + wait
            item.end += wait

    @staticmethod
    def _note_ended(queue: TargetQueue, entry: Pointing) -> None:
        """Tell the queue when ``entry`` stopped collecting, for the requests
        that wait after its request or its category
        (``Pointing.wait_after``)."""
        _, end = entry.collection_interval_between(entry.begin, entry.end)
        queue.note_ended("request", int(entry.obsid), end)
        queue.note_ended("category", queue.merit_model.category(entry).name, end)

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
