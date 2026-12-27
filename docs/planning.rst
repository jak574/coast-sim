Offline Planning
================

Overview
--------

COASTSim runs a scheduler in one of three ways:

* **Dispatch** (closed loop): :class:`~conops.ditl.queue_ditl.QueueDITL` asks a
  target queue for the next target each time the spacecraft is free. This is the
  default way to simulate a queue-scheduled mission.
* **Planning** (open loop): a scheduler builds a whole
  :class:`~conops.targets.Plan` up front, and :class:`~conops.ditl.ditl.DITL`
  executes it.
* **Rolling-horizon replanning** (closed loop):
  :class:`~conops.ditl.rolling_ditl.RollingHorizonDITL` follows a plan and rebuilds
  it from the spacecraft's actual state as time passes, as a ground-planned mission
  does. See `Rolling-horizon replanning`_.

Over runs of days to months, a long-range allocator can decide on which day each
request is observed, and dispatch or rolling replanning follow it (see
`Long-range allocation`_).

A mission configuration's ``scheduler`` section selects the mode and scheduler, and
:func:`~conops.ditl.create_ditl` builds the matching simulation (see
:doc:`configuration`). The classes below can also be used directly.

:class:`~conops.schedulers.PriorityScheduler` is the planning engine. It reserves
ground contacts first, then takes requests in priority order and places each
snapshot in the earliest slot that still fits, without moving anything already
placed. It is fast and deterministic, and its plans are traceable to the priority
order. Because placements are never revisited, an early placement can block a
better packing. :class:`~conops.schedulers.LocalSearchScheduler` starts from its plan
and improves it (see `Improving plans by local search`_), and
:class:`~conops.schedulers.CpSatScheduler` optimizes it with a constraint solver (see
`Optimizing plans with CP-SAT`_). :class:`~conops.schedulers.ConstrainedFirstScheduler` places
requests in a different order, the least free first (see
`Placing time-bound requests first`_), and
:class:`~conops.schedulers.PriceBasedScheduler` prices the horizon's time and places
requests by what they pay for it (see `Placing requests by the price of time`_).

Building and executing a plan
-----------------------------

The example below builds a one-day plan for two targets with
``PriorityScheduler`` and executes it with ``DITL``.

.. code-block:: python

   from datetime import datetime, timedelta, timezone

   from rust_ephem import TLEEphemeris

   from conops import DITL, MissionConfig, PriorityScheduler
   from conops.targets import Pointing

   begin = datetime(2025, 11, 1, tzinfo=timezone.utc)
   end = begin + timedelta(days=1)
   config = MissionConfig.from_json_file("examples/example_config.json")
   config.constraint.ephem = TLEEphemeris(
       tle="examples/example.tle", begin=begin, end=end, step_size=60
   )

   targets = []
   for obsid, (ra, dec, merit) in enumerate([(105, 10, 90), (30, 40, 60)], 10000):
       target = Pointing(
           config=config, obsid=obsid, ra=ra, dec=dec, merit=merit,
           ss_min=300, ss_max=1200,
       )
       target.exptime = 2400  # split into snapshots of up to ss_max
       targets.append(target)

   scheduler = PriorityScheduler(config, targets, begin, end)
   plan = scheduler.schedule()
   print(f"{len(plan)} entries; unplaced: {[t.obsid for t in scheduler.unplaced]}")

   ditl = DITL(config=config, plan=plan, begin=begin, end=end)
   ditl.step_size = scheduler.ctx.step_size
   ditl.calc()
   assert ditl.validate_plan_matches_execution() == []

Execute the plan with the same configuration, ephemeris, horizon and step size that
it was built with. The plan can also be saved and loaded (see
:doc:`plan_serialization`) before execution.

The rest of this section describes the options a target can have in a plan.

Restricting science to sunlight
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Set ``config.constraint.science_in_eclipse=False`` to restrict observations to
sunlit windows. An observation category can override the setting with its own
``science_in_eclipse``. Dispatch, priority, local-search and CP-SAT plans share this
policy, and it also covers Targets of Opportunity in a rolling run and whole
sequence visits. Natural and injected eclipses both apply. A stored plan that
conflicts with the current policy must be rebuilt before execution. See the
science-in-eclipse policy in :doc:`configuration`.

Limiting when a target is observed
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A target's ``earliest_start`` and ``deadline`` limit when its science collection may
begin. Each can be given as Unix seconds, a datetime or an ISO-8601 string.

Keeping a run's inputs in one file
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The requests, the Targets of Opportunity, the scheduled activities and the
observation groups that a run schedules can be kept together in one file as a
:class:`~conops.targets.Program`. Give the program to ``create_ditl`` as
``program=``. :doc:`science_programs` explains how to write one, with a complete
example.

Targets observed at set times
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A target that is observed at set times is one request with ``visit_windows``. This
is a list of :class:`~conops.targets.VisitWindow` objects. Each window gives the
earliest and the latest time at which one visit's collection may begin. The windows
must be in time order and must not overlap.

A target with windows does not also set ``earliest_start`` or ``deadline``. Those
two fields bound the start of any snapshot, whereas a window bounds the start of one
whole visit.

The target is visited once per window, in order, and each visit is taken whole. For
a plain pointing, a visit is one snapshot of ``ss_max`` seconds, and the target's
``ss_min`` is set to match. For a target with a sequence, a visit is one visit of
its sequence. Unless the target's exposure is given, it is the science of all its
visits.

Two helpers build the list of windows:

* :func:`~conops.targets.visit_windows` builds windows that open at given times,
  each staying open for a slack.
* :func:`~conops.targets.cadence_windows` builds windows from a fixed first epoch,
  an interval and a count.

With these, a star visited at log-spaced times is one request, and so is a field
revisited every six hours.

Each scheduler treats the windows in its own way:

* The planners place each visit within its window and skip a window that no
  placement can meet.
* Local search and CP-SAT keep every visit in its window.
* Dispatch selects the target only while an unvisited window is open. Dispatch also
  looks ahead to timed requests (see `Timed requests in dispatch`_). For that
  look-ahead, a window that is still to open counts as a request opening.

A plan entry's ``visit`` says which window the entry observes in. The target records
the windows in which its visits have collected science, and each visit is credited
to its entry's window. A visit that runs past the start of the next window is
therefore still counted in its own window. Windows need only be spaced so that each
visit can begin within its own window.

A window can give its visit a pointing and a roll request of its own:

* ``ra`` and ``dec`` set where the visit points, for a visit that points somewhere
  other than the target's position, as the visits of a moving target do.
* ``roll_deg`` or ``roll_offset_deg`` replaces the target's roll request for that
  visit.

The visit is then observed at the window's pointing with the window's roll, and it
is visible when that pointing is visible. This holds in dispatch and in every
planner. The steps of a sequence visit are taken from the same pointing and roll. A
window that sets none of these fields observes the target's own request.

A visit can be cut short by a target of opportunity or by an emergency dump. While
its window is still open, the visit is taken again whole. The window counts as
visited only once a whole visit's science has been collected in it, although the
science collected before the cut still counts in the totals. If the window closes
before the visit can be taken again, the window is missed, dispatch logs the miss,
and the target goes on to its later windows.

One visit in any one of several windows
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A request that needs one visit and has several alternative times for it, such as an
observation that can be made in either of two windows days apart, sets
``any_visit_window=True`` together with its ``visit_windows``. The target then asks
for one visit in total, and unless its exposure is given, its exposure is the
science of that one visit.

Dispatch selects the target only while one of its windows is open, and it treats the
earliest window that has not yet closed as the target's window. The urgency term
rises toward that window's deadline, and the look-ahead for timed requests keeps
time for that window's latest start, or for its opening when the target sets
``protect_opening``. Once a whole visit has been collected in one window, the target
is done and its other windows are dropped. If a window closes without a visit, the
next window is used in the same way. A visit that is cut short does not count as the
visit, as for any target with windows, so it is taken again whole in the same window
while that window is open, or in a later window otherwise.

A consecutive observation group with no window of its own waits for each window of
such a target that would close while the group runs, as it does for the windows of
any target with visit windows. ``visit_table`` reports the windows of such a target
as ``missed`` only when no window has a whole visit.

``PriorityScheduler`` and the schedulers derived from it plan the windows as
alternative placements for the one visit, so planned and rolling runs of every
scheduler kind apply the setting. The priority-first placement tries the earliest
window that is still open and moves to the next window when no placement meets it.
The kinds that search or solve for a selection may place the visit in any open
window: the time network holds one task for each window, the tasks share the science
of one visit, and the decoder places the visit only in a window that is still open
and only while the plan holds no visit of the target. Once a plan holds the visit,
the target's other windows are dropped from that plan. In rolling replanning a whole
visit that has been collected, or that is committed and still to be collected,
leaves no window for the next plan. A visit that a Target of Opportunity cuts short
leaves its own window, while that window is open, and the later windows for a whole
visit.

The setting cannot be combined with ``visit_series``. The setting is a field of
:class:`~conops.targets.Pointing`, so the request is built as a ``Pointing`` and
given to ``create_ditl`` or to ``queue.add_request``; ``queue.add`` has no argument
for it.

.. code-block:: python

   from conops.targets import Pointing, VisitWindow

   # One two-hour visit, begun in either of two windows four days apart.
   Pointing(
       config=config, obsid=30000, name="either window", ra=40, dec=-10,
       merit=80, ss_max=2 * 3600,
       visit_windows=[
           VisitWindow(start="2026-03-02T00:00:00Z", deadline="2026-03-02T06:00:00Z"),
           VisitWindow(start="2026-03-06T00:00:00Z", deadline="2026-03-06T06:00:00Z"),
       ],
       any_visit_window=True,
   )

Moving targets
^^^^^^^^^^^^^^

A target that moves across the sky, such as a Solar System body, is a
:class:`~conops.targets.MovingPointing`. There are two ways to say where it is:

* Set ``track`` to the target's position at a series of times, as a list of
  :class:`~conops.targets.TrackPoint`. :func:`~conops.targets.track_from_table`
  builds the list from a table of times, right ascensions and declinations. The
  position is interpolated between the track's points.
* Set ``body`` to the name or NAIF id of a Solar System body. The track is then
  looked up over the ephemeris through rust_ephem, from JPL Horizons by default or
  from a SPICE kernel (``spice_kernel``, ``use_horizons=False``). The lookup happens
  when the target's visibility is first computed, and the looked-up track travels
  with the pointing from then on.

A program bound with ``refresh_tracks`` looks up each body's track again. Where the
lookup fails, the program keeps the track it was given, so a pasted track stands in
when the service is down or refuses the body. The tracks that were looked up are
saved with the program.

The target's visibility is computed along the track. Dispatch and the planners both
point the spacecraft at the position where the slew to the target ends. To find it,
the slew is timed first to the target's position at the start of the slew and then
to the target's position at that slew's end. A planned entry records that position,
and the executor takes up the track from there.

While the target is observed, the attitude follows the track at the track's rate, in
the same way that a ground contact's profile is followed, and it comes to rest when
the observation ends. The ACS reports ``SCIENCE`` throughout. The plan validator
expects the track's position at each sample, and the planners' battery ledger counts
the attitude along the track.

A plan entry records both the position at the slew's end and the track itself. A
plan replayed without the track observes the entry as a fixed pointing.

Asteroids are named by their NAIF/SPK IDs. The `extended NAIF numbering scheme
<https://naif.jpl.nasa.gov/pub/naif/toolkit_docs/FORTRAN/req/naif_ids.html>`_
assigns numbered asteroids IDs based on 20,000,000 plus the asteroid number, so
Hektor is ``body="20000624"``. The number ``624`` on its own is Hektor's permanent
asteroid number, but it is also a moon's NAIF ID. COASTSim preserves the identifier
through lookup and program serialization. The upstream ``rust_ephem`` adapter
translates asteroid NAIF IDs into the `Horizons designation-search syntax
<https://ssd-api.jpl.nasa.gov/doc/horizons.html>`_, so programs do not need to contain
that service-specific syntax.

The translation is included in ``rust_ephem`` 0.16.1, which is the oldest release
COASTSim installs with, so live small-body lookup needs no further setup. To retain a
track for offline execution, fetch it once using
``Program.bind(refresh_tracks=True)`` and save the program.

The priority planner reserves the tracking endpoint and braking time before
planning the next slew. Sequence steps without coordinates follow the target's
track; steps with explicit coordinates observe a fixed reference.
``SequentialScheduler`` (and its ``DumbScheduler`` alias) rejects moving targets;
use ``PriorityScheduler`` or ``QueueDITL`` for these observations.

The planner's visibility prefilter evaluates positions along the track, rather
than treating the request's initial coordinates as a fixed target. Body tracks
are loaded before this check; an existing supplied track is reused.

Visibility over part of the ephemeris
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Calling ``visibility()`` on a pointing without bounds computes visibility over the
whole ephemeris. Queue intake and the planners use it this way.

``Pointing.visibility_in(begin, end)`` returns the windows within one interval
without storing them on the request. It evaluates only the ephemeris samples inside
the interval, plus one sample on each side, so the result equals the whole-ephemeris
windows clipped to the interval. Bounds accept UTC datetimes, ISO strings or Unix
seconds.

For a moving target that names a ``body``, the live body lookup follows the
backend's whole-ephemeris ``get_body`` API, so the bounds limit only the constraint
evaluation. Saved tracks require no live lookup.

Timing budgets for one target
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A target's ``own_timing`` replaces its category's setup, cleanup and handoff budgets
for that target alone, calibration steps included. For example, a long dark exposure
after one deep field is a cleanup step in that target's own timing, with its own
mode and frames, while the other targets of the category keep the category's
budgets. The planners, dispatch and the executed plan all take the timing from the
target, and the plan records it on the entry.

Instrument modes
^^^^^^^^^^^^^^^^

A target's ``instrument_modes`` names the instruments its observation uses and the
mode each is in, by name, such as ``{"camera": "SCIENCE"}``. A sequence step can
name its own modes. Instruments that are not named idle for the observation. A
target that names no modes uses the instrument it names with ``instrument_name``,
or every instrument with modes, in ``SCIENCE``.

The modes set two things:

* They set what the payload draws while the target is observed, in both DITLs and
  in the battery ledger the planners keep. A request that uses one instrument of
  several therefore costs the battery less than one that uses them all.
* They set what the observation generates on the recorder. Each instrument used
  generates its mode's science data, or the instrument's own where the mode sets
  none. An instrument with modes that is not used generates nothing (see the
  instrument modes under :doc:`configuration`).

The modes a target names, both its own and each sequence step's, are checked against
the payload when the target is made. The check includes the payload's
``concurrency`` rules on what may observe at once (see :doc:`configuration`). A
target that names no modes is checked later, when it is added to the dispatch queue
or given to a scheduler, and it is checked as using every instrument with modes.

The plan records the modes on each entry. A Target of Opportunity names its modes
with the ``instrument_modes`` argument of ``submit_too``.

During the slew into an observation, an instrument with modes is in its mode called
``SLEWING`` if it defines one, and in ``IDLE`` otherwise. An observation category or
an observation group can name a different mode for some instruments with
``slew_instrument_modes``, such as ``{"camera": "READY"}`` for a detector that stays
ready through the slews between the observations of one campaign. The setting
applies to the slew into each observation of that category or group, the slews
between the steps of a sequence included. Where an observation's category and its
group both name a mode for the same instrument, the group's is used. Both DITLs
draw the payload's power in these modes during the slew, and the battery ledger the
planners keep counts the same power. The modes are checked against the payload when
the configuration is loaded.

Roll
^^^^

A target is observed at the power-optimal instrument roll unless it asks for
another. Where the science constraint depends on the roll, as a stray-light patch
written as a field-of-view polygon does (see :doc:`configuration`), the optimum is
the best power roll that keeps the constraint clear, when any roll does.

A target asks for another roll in one of two ways:

* ``roll_offset_deg`` is added to the power-optimal roll.
* ``roll_deg`` is the roll itself.

For a dispatch target, these are given as ``queue.add(..., roll_offset_deg=...)`` or
``roll_deg=``.

Dispatch and the planners observe the target at the requested roll where the
constraints allow it, and the plan entry's ``roll`` records it. The ACS's
``max_roll_from_optimum_deg`` bounds both kinds of request. An offset beyond it is a
configuration error. A target whose absolute roll is beyond it at some time is not
selected or placed at that time, but it may be later, as the optimal roll moves.

The same limit bounds the roll chosen for a target that asks for none. Where a
constraint excludes the power-optimal roll, the nearest-in-power roll that clears it
is taken only from rolls within ``max_roll_from_optimum_deg`` of the power-optimal
roll. Where no roll that close clears the constraint, the target is not observed at
that time. A requested offset is added to the roll chosen this way.

How a plan is built
-------------------

A plan is built in four steps. The steps are summarized in this list, and the
subsections after it give the detail.

1. **Locked entries** (the ``locked`` argument) keep their collection windows and are
   placed first. Only the slews into them are recomputed. Use this to pin
   placements and re-plan around them.
2. **Ground passes** are predicted from the configured ground stations, with the
   configuration's random seed, so ``DITL`` predicts the same passes when it executes
   the plan. Each pass is reserved on the first tracking profile the spacecraft can
   reach safely. Pass ``include_passes=False`` to plan science only.

   **Scheduled activities** (the ``activities`` argument, a list of
   :class:`~conops.targets.ScheduledActivity`) are reserved the same way. Each is a
   fixed block from its start for its duration, so no science is placed across it.
   See `Scheduled activities`_.
3. **Requests** are sorted by merit value at the start of the horizon. The merit
   value is the base merit plus the urgency, cadence and completion-deficit terms
   (see :doc:`configuration`). A request whose deadline is close gains urgency and
   so is placed ahead of flexible requests with higher base merit. Cadence and
   completion deficit follow the plan as it is built (see `Cadence and program
   shares in plans`_).

   Each request is split into snapshots of up to ``ss_max`` seconds and never
   shorter than ``ss_min``, until its ``exptime`` is used or it no longer fits.
   There is one exception to the ``ss_min`` limit. Once any of the request is
   placed, or the target has collected anything, its remainder is placed however
   short it is, in the same way that dispatch finishes such a target. A remainder
   that is shorter than the simulation step and no more than a tenth of the
   request's exposure is treated as rounding and ends the request.
   A remainder shorter than ``ss_min`` is placed after every request that can
   still take a full snapshot, whatever its merit, so it uses only time that no
   full snapshot used: such a remainder costs a slew for little science. A
   remainder that fits directly after the snapshot of its own target just placed
   is placed there at once, because the spacecraft is already at the target.
   Requests for a span of allocated time are not reordered this way.
4. **Each snapshot** goes in the earliest slot where every check ``DITL`` and the plan
   validator will apply passes:

   * the slew starts on a simulation step, after the previous entry ends;
   * the slew path clears the ``SLEWING`` attitude-constraint scopes;
   * the target is visible when the slew starts (ACS will not start it otherwise),
     or, with ``slew_before_visible`` set in the ACS configuration, when the slew
     arrives;
   * the held attitude clears the ``SCIENCE`` scopes for the whole observation,
     including setup, cleanup and handoff time; an observation that would run into
     a constraint is shortened, but never below ``ss_min``;
   * any wait at the previous attitude clears the ``IDLE`` scopes;
   * collection starts no earlier than the target's ``earliest_start`` and by its
     ``deadline``;
   * the next entry can still be reached on time, with its own slew and wait
     checked the same way. When the next entry is a scheduled activity, no slew is
     made to it, and the snapshot's attitude must be one that ``IDLE`` holds
     through the activity.

Requests left with at least ``ss_min`` of exposure unplanned are listed in
``scheduler.unplaced``. Every placement and rejection is logged to ``scheduler.log``.
The input targets are not modified.

Leaving an attitude that cannot be held
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An observation can run until its target sets. Where the limit that sets the target
is also a safety limit, such as an Earth-limb keep-out in the hardware-safety
scope, the attitude the observation leaves cannot be held in ``IDLE`` a step
later. Dispatch slews away from such an attitude as it flies. A plan has to say
so, or the run would idle into the keep-out and enter safe mode, and the planner
could place nothing later: the spacecraft could neither stay until a later slew
nor wait at the next target's attitude before that target is visible.

The planners do two things:

* A snapshot that nothing follows ends one longest slew before its attitude can
  no longer be held in ``IDLE``, where that is within one longest slew of its end.
  This leaves time to slew away, as dispatch ends an observation to keep its way
  out. A snapshot whose attitude can be held that long is not shortened.
* After an entry whose attitude cannot be held until the horizon ends, the plan
  reserves an entry named ``Safe attitude hold``: a slew to an attitude that can
  be held, and a hold of one step there. The spacecraft stays at that attitude
  afterwards, so the next entry is reached from it. The planner chooses, among
  the idle hold candidates dispatch uses, the pointing that can be held longest
  over the next three hours and is reached by a clear slew. Where that attitude
  cannot be held to the end of the horizon either, another hold follows it.

The priority-first scheduler tries a request again from such a hold where nothing
could follow the last entry, so a target that sets is observed again when it next
rises. Every planner ends its plan with such a hold where the last entry's
attitude cannot be held. No hold is added, and no snapshot shortened, where the
attitude can be held: a mission with no safety limit that sweeps across the sky
gets the plans it had.

Moving snapshots later to make room
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A request whose snapshots straddle a time its target is hidden gets its next
snapshot the moment the target rises. By default ACS starts a slew only once its
target is visible, so the only way to be on the target at that moment is to stay on
it while it is hidden. Anything else placed in that time would get to the target
late.

The scheduler therefore moves snapshots to use that time. If a new snapshot would
fit a gap, but the science snapshot after the gap could then not be reached in time,
the later snapshot is moved later to make room. Up to three more snapshots packed
behind it are moved with it, as long as the entry after them can still be reached.

Moving a snapshot can cut it short where its target's visibility ends. That is
allowed only if the new snapshot's value-weighted seconds exceed those lost.
Exposure cut short is left for the request to plan elsewhere.

The same move fills the time before a scheduled activity. The activity holds the
attitude of whatever precedes it, so science placed before it changes where the
science after it slews from. Under a long thermal settle, that later science can no
longer be reached in time. It is then moved later, and the activity holds the new
snapshot's attitude.

Some entries are limited in how they move:

* Ground passes and locked entries are never moved.
* A cadence target's visit never moves earlier than it was. It also moves no later
  than leaves its next visit a cadence after it, so the target's visits stay a
  cadence apart.
* A cadence visit that stays where it is keeps the start of its slew as well. A
  snapshot placed before the visit can make the slew into it longer. The slew is
  then found again, and it may start no earlier than it did. A snapshot that would
  need the slew to start earlier is not placed there.
* A visit in a window of its own moves only if it is the target's latest.
* A cadence visit placed at the opening of its visibility window is otherwise an
  anchor that nothing can precede, since a slew into it from another attitude would
  start before the target is visible.

Slewing before a target is visible
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Setting ``slew_before_visible`` in the ACS configuration lets a slew start early
enough to arrive as its target rises, rather than waiting for it to rise. That saves
a slew's time each time a target rises, and the snapshot after a gap no longer needs
to move to make room.

Scheduled activities
^^^^^^^^^^^^^^^^^^^^

A scheduled activity is a block of time in which no science is observed. A
maintenance window, a calibration that needs the spacecraft still and an engineering
block are all activities. Each is a :class:`~conops.targets.ScheduledActivity` with
a start and a duration. The spacecraft holds one attitude for the block in ``ACTIVITY`` (mode 8)
mode. The mode is ``DESAT`` for a thruster momentum dump (see `Thruster momentum
dumps`_) and ``SAFE`` for an engineering safe hold (see `Engineering safe holds and
power-positive attitudes`_).

Ordinary holds report ``ACTIVITY`` after ingress and return to the applicable ACS mode when they end or are interrupted. Slews, charging and SAFE recovery retain their own modes. Unless explicitly overridden, activity constraint scopes, mode-dependent power (including eclipse power) and housekeeping rates inherit the existing ``IDLE`` settings. Configure ``ACTIVITY`` constraint scopes or mode 8 power/rates to give activities different policies or loads.

The planners take the activities in their ``activities`` argument and reserve each
one as a fixed block, as they reserve ground passes. ``DITL`` commands the plan's
activity entries, and the plan validator checks that no science, contact or charge
ran during one. Dispatch takes the same list (see `Scheduled activities in
dispatch`_).

An activity's ``instrument_modes`` names what it uses, such as a calibration lamp's
instrument, and that draw is counted during the hold. An activity that names none
draws every instrument's idle power. Its ``data_gb`` is what the activity puts on
the recorder when it begins, such as its frames. That data is reported as generated
at that step, and the recorder ledger and the rolling replan's forecast count it as
well.

:func:`~conops.targets.activity.periodic_activities` builds a list of activities at
a fixed interval from a first start. It takes either a count of activities or a
time, in which case it builds as many as begin by that time. Each activity has the
same modes, data, ``fixed`` and slide.

Mandatory activities reserve their windows before optional ground contacts. A
contact can be acquired later, or omitted when it cannot fit. If an activity cannot
be reserved, the planners raise :class:`~conops.schedulers.ActivitySchedulingError`
instead of returning a plan that omits it. The error names the mandatory activity,
its start window and the failed reservation. An activity reserved at or beyond an
internal horizon's end is still deferred to a later plan.

Fault safe mode is never scheduled. It is entered through fault management alone.
An engineering safe hold uses ``SAFE`` only for its own length and does not latch it.

The attitude a scheduled activity holds
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Unless it asks for an attitude of its own (see `Requesting an attitude for an
activity`_), an activity holds the attitude of whatever precedes it in the plan. The
science before it ends at the block with no slew back, the block holds that
science's attitude, and the science after it slews from there. After tracking a
moving target, the handoff uses the final resting attitude after braking, so the
activity does not command a return to the body's arrival position.

That applies where the activity begins soon after the science before it ends: within
the time the longest slew takes. Where more idle time than that lies between them, the
planners hold the activity at a safe hold attitude instead, and slew to it from the
science before. The attitude is found once for each activity, as the first of the
safe-hold candidates listed below that can be held, idle and in the activity's mode,
wherever the activity may be held. This rule is for an activity that follows science.
An activity after another fixed block holds what that block holds, and a thruster dump
holds the attitude the spacecraft is at.

The reason is that several activities in a row, with idle time between them, would
otherwise hold one target's attitude for all the hours they span, and the block after
them would have to be reached from it. Science placed hours earlier would then decide
whether a later visit can be reached at all, and a plan of several days would have
long stretches in which no snapshot can be placed. With the rule, the attitude that
such a run of activities holds does not depend on the science placed before the idle
time.

This limits what can be placed before an activity. A snapshot whose attitude cannot
be held through the block must leave time for a safe ingress slew. A snapshot from
which the activity, or the block after the activity, cannot be reached is not placed
before it.

With nothing before it, the activity holds the attitude the plan starts from, or the
one that the fixed block before it leaves. That attitude may not be safe to hold
through the activity and the idle time after it. The planner then searches a
deterministic list of safe-hold candidates, which it shares with dispatch:

* the initial idle attitude;
* nearby directions;
* array pointing;
* Earth-opposite and Sun-opposite directions;
* a sky grid;
* roll alternatives, where roll affects safety.

A candidate must be safe for the whole hold and reachable by a path-validated slew,
with time for the following block. Before the first command, the initial pose must
also remain safe until ingress. The planner commands the ingress slew before the
first keep-out violation and validates the destination through the wait and the
whole hold. If no candidate fits, the planners raise ``ActivitySchedulingError``.

When an activity needs an ingress slew, its entry begins with that ingress, and
``activity_hold_begin`` marks the start of the full calibration after ingress. A
sliding hold (see `Sliding and fixed activities`_) retains its full duration after
arrival, and its settled time and changed predecessor are rechecked.

Planned entries mark ``activity_requires_stationary``. Validation then rejects
slewing during the full hold. It also rejects ``SAFE`` there, unless the activity is
an engineering safe hold. Entries without the mark, which come from
older plans and from flexible dispatch holds, are not checked this way and retain
their existing recovery semantics.

Requesting an attitude for an activity
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``ScheduledActivity.attitude`` can request an explicit body pose with
:class:`~conops.config.activity_attitude.ActivityAttitude`. Its default
``kind="inherited"`` keeps the inherited and safe-hold policy described above. A
``kind="fixed"`` pose supplies ``ra_deg``, ``dec_deg`` and ``roll_deg`` in the same
GCRS physical body-attitude convention as plan entries. This fixes the pose. The
separate ``fixed`` activity flag fixes the activity's start time (see `Sliding and
fixed activities`_).

Dispatch prepares the required ingress as the activity's start window approaches.
Its look-ahead includes the current observation's cleanup and handoff budget,
including when collection has not started yet. What dispatch does to the current
observation depends on how far it has got:

* Dispatch can cancel a pending collection before it begins.
* Once science has executed, only future collection is shortened, and the
  observation's full teardown is paid before ingress.
* Already collected science is never reclassified as cleanup to fit the hold.

An activity that holds the attitude it finds also waits for the observation's outstanding cleanup and handoff, including when collection has already ended.

The planners reserve the ingress before the full hold, and search a sliding window
for a feasible time at the requested pose. An unsafe required pose is reported
explicitly and is not replaced with another attitude. Replans retain the validated
pose and hold, and the next observation departs directly from it.

``periodic_activities`` accepts the same ``attitude`` argument, and ``Program`` JSON
preserves it.

Engineering safe holds and power-positive attitudes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A recoverable engineering safe hold sets ``safe_hold=True``. Its stationary part
uses ACS ``SAFE`` power, constraint scopes and instrument modes. It returns to
scheduling at its end without latching fault safe mode. ``periodic_activities``
accepts ``safe_hold`` too. To select a power-positive hold, use::

   attitude = ActivityAttitude(
       kind="power_positive", minimum_margin_w=100,
       prefer_ecliptic_poles=True,
   )
   hold = ScheduledActivity(
       name="Engineering safe hold", begin=start, duration_seconds=36000,
       safe_hold=True, attitude=attitude,
   )

The selector first tries the mean J2000 ecliptic poles for the declared spacecraft
boresight, with one-degree rolls. It then tries a deterministic coarse sky/roll
grid. A candidate must pass two tests:

* It must clear the hold mode's constraints at every ephemeris sample, including
  eclipse.
* It must generate more than the bus plus payload load and ``minimum_margin_w`` at
  every sunlit sample.

Eclipse still drains the battery. An entirely shadowed hold cannot establish a
sunlit power margin.

The selector has these limits:

* It is a sampled candidate search. It does not prove that no continuous solution
  exists.
* It currently supports fixed body-mounted arrays. Finite panel drives are
  explicitly rejected because their ingress drive-state forecast is not yet
  included.
* Thruster firing poses remain inherited or fixed. The power-positive policy does
  not define thruster geometry.

The planners also check ingress and surrounding reservations. Dispatch checks one
pose over the union of possible holds in a sliding window, and conservatively
rejects a window that needs different poses. Infeasibility raises
``ActivitySchedulingError``. The requested policy is not silently changed and the
hold is not omitted.

Skipping an activity whose instrument is not in use
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An activity can serve one instrument, as a lamp calibration serves a spectrograph.
Holding it while that instrument observes nothing for a day or more costs time and
gives nothing. Such an activity names the instrument and an interval::

    ScheduledActivity(
        name="Lamp calibration",
        begin=start,
        duration_seconds=3900,
        for_instrument="Spectrograph",
        skip_if_unused_seconds=36 * 3600,
    )

The activity is skipped where its start falls inside a stretch of at least
``skip_if_unused_seconds`` in which ``for_instrument`` observes nothing. A skipped
activity reserves no time, is not held and puts no data on the recorder. An
observation uses an instrument where it names it, or where a step of its sequence
does.

Only a stretch that is known when the activity is decided counts, so the rule never
depends on science that has not been placed:

* The stretch begins at the instrument's last observation, or at the start of the
  run where it has made none.
* It ends at the end of a consecutive group under way that does not use the
  instrument, because no other science is observed until that group has finished.
  Where no such group is under way it ends now.

Dispatch decides at every step, so an activity inside a group is skipped as soon as
the group has begun and the stretch is long enough, before the group's next visit is
selected. The planners decide once the consecutive groups are on the timeline: an
activity inside a group that does not use its instrument is skipped where the group,
from its first block to its last, is long enough, and the timeline is then laid out
again without it. A group that began before the plan extends the stretch back to the
instrument's last observation (``StartState.instrument_last_used``, which a rolling
run fills in).

In a rolling run an activity that a plan skipped is not offered to the later plans
once its start window has closed.

A thruster dump or a safe hold cannot be skipped. ``skipped_activities`` on the run
and on the scheduler lists the activities skipped, and the log says when the
instrument was unused.

Activities taken beside an observation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An activity that needs nothing of the sky, such as a lamp calibration behind a
closed shutter, need not hold the spacecraft. It can be taken while another
instrument observes::

    ScheduledActivity(
        name="Lamp calibration",
        begin=start,
        duration_seconds=3900,
        instrument_modes={"Spectrograph": "lamp"},
        for_instrument="Spectrograph",
        parallel_lead_seconds=12 * 3600,
        settled_seconds=40 * 60,
        settled_sun_vector_change_deg=3.0,
    )

The mode it puts ``for_instrument`` in must be one of that instrument's internal
modes (``InstrumentMode.internal``). From ``parallel_lead_seconds`` before its
start the activity is taken, a step at a time, beside an observation that is
collecting science, where ``for_instrument`` is in a non-observing mode in that
observation and the spacecraft has been at rest for ``settled_seconds`` since the
last slew that changed the Sun vector in the body frame by at least
``settled_sun_vector_change_deg``. The observation keeps its science. Each stretch
is recorded on the observation's plan entry (``PlanEntry.parallel_activities``),
the instrument's mode and power follow it, and its share of the activity's data
goes on the recorder. ``parallel_activities`` on the run lists the stretches.

What is not taken this way is held as a block, shortened by what was taken, and
no block is held for an activity taken whole.

Dispatch decides at every step. A planner knows the timing of every entry of its
plan before the run, so it derives the stretches from those timings once the plan
is finished: each stretch begins on a simulation step inside the time of the host
entry that the activity may use, as it would in dispatch, and is written on that
entry. The block is shortened by what the stretches before it take, and a block
taken whole in stretches is left out of the plan: a 20-minute activity with 12
minutes of stretches beside science before its start holds a block of 8 minutes.
Where stretches take part of a block, the planner builds the plan a second time
with the block at its shortened length, so that the time the block no longer
holds is planned like any other, and takes the same seconds in stretches before
the block of that plan. If the second plan has less room for the stretches than
the first, the planner builds the plan a third time with the whole block and
shortens the block's entry, which leaves the rest of the block's time unused. The run that flies the plan puts
the instrument in the activity's mode over each stretch, stores the stretch's
share of the data and counts its seconds, a simulation step at a time. A rolling
planned run passes what has been flown and what its committed entries still hold
to the next plan, so a replan inside a stretch does not take any of it twice.

The stretches are derived after the plan is built, for every planner kind, so the
placement of science does not count them. Each stretch is checked as it is derived
against the recorder's planning limit (``OnboardRecorder.planning_limit``) and the
battery's planning level (``Battery.planning_level``). Its data is added to the
plan's recorder forecast at the simulation steps it is stored on, and the power of
the activity's mode, in place of the mode its instrument would otherwise be in, is
added to the plan's battery forecast. That forecast is made from the entries the
plan carries, which include the thruster dumps taken before slews
(``thruster_dump.before_every_slew``) and the slews those dumps change. A stretch that would take the recorder to its
limit or the battery below its level is cut to the whole simulation steps that fit,
and is left out where its first step does not fit. Data that a stretch takes from a
block in the plan is counted once. In a rolling run the recorder volume and the battery charge
a new plan starts from include the stretches still to be flown beside the
committed entries.

Until the block begins, its time still limits the science before it: dispatch
starts no observation whose collection would run into it. An observation that is
taken whole or not at all, such as a sequence visit or one whose shortest
exposure is its full exposure, is therefore passed over where the block's time
falls inside it, although the activity could have been taken beside it. With
``parallel_only=True`` the activity is never held as a block::

    ScheduledActivity(
        name="Lamp calibration",
        begin=start,
        duration_seconds=3900,
        instrument_modes={"Spectrograph": "lamp"},
        for_instrument="Spectrograph",
        parallel_lead_seconds=12 * 3600,
        parallel_only=True,
    )

Dispatch then ends no observation for the activity and passes none over. The
activity is taken beside observations from ``parallel_lead_seconds`` before its
start until the time its block would have ended at the latest, which is its
start plus ``slide_seconds`` plus its duration. A stretch under way at that
time ends there, even inside a simulation step. The part not taken by then is
left undone and puts no data on the recorder; ``untaken_activities`` on a
dispatch run lists what was left of each such activity, and the log has an entry
for it. A planned or rolling run reserves no block
for a parallel-only activity and shortens no science for it: the plan carries the
stretches that fit on its entries, the last one ending at that time, and where no
entry can host the activity nothing is taken.

A parallel activity is taken only while an observation collects, so the time the
spacecraft spends slewing, waiting to settle, setting up an observation and firing
thrusters is not used for it. ``parallel_during`` names which of those times the
activity may also use::

    ScheduledActivity(
        name="Dark frames",
        begin=start,
        duration_seconds=1800,
        instrument_modes={"Spectrograph": "dark"},
        for_instrument="Spectrograph",
        parallel_lead_seconds=12 * 3600,
        parallel_during=("slew", "settle"),
    )

``"slew"`` is the time the spacecraft turns toward an observation, ``"settle"`` is
the settling wait that ends that slew (``PlanEntry.settle_seconds``), ``"setup"``
is the observation's setup time, from the end of the settling wait until
collection begins, and ``"dump"`` is the time a thruster dump activity fires.
Dispatch takes the activity in those times under the same conditions as beside an
observation: from ``parallel_lead_seconds`` before its start, and only where the
slew, the setup or the dump does not put ``for_instrument`` in an observing mode.
A stretch begins in the simulation step in which the slew or the dump begins, so
a slew shorter than a step is used as well.
For the time taken, ``for_instrument`` is in the activity's mode in place of the
mode it would have had (see ``slew_instrument_modes`` for the modes during a
slew), the payload draws that mode's power, and the activity's share of its data
goes on the recorder. A stretch taken in a slew, its settling wait or the setup is
recorded on the plan entry of the observation slewed to, and a stretch taken in a
dump on the dump's plan entry, in ``PlanEntry.parallel_activities``. An activity
that may be taken in both the slew and the settling wait continues from one into
the other. Only the slew into an observation counts; a slew to a charging
attitude, to a ground contact or to an activity's own attitude is not used. An
activity with ``settled_seconds`` cannot name ``"slew"`` or ``"settle"``, and for
``"setup"`` and ``"dump"`` the settled condition applies as it does beside an
observation.

The setup time is the observation's ``setup_seconds`` (see
:class:`~conops.config.ObservationTiming`), which may be given as
``setup_steps``, for example a guide-star acquisition before collection begins.
The modes that decide whether the activity is taken are those of the setup step
under way: the modes the step names, or the observation's own modes where the
step names none or the setup is not given as steps. An activity is therefore
taken in an acquisition step that names only the guiding instrument, and is not
taken in a step that puts ``for_instrument`` in an observing mode. A stretch ends
where such a step begins. Dispatch looks for a stretch at each simulation step,
so a stretch begins at the first simulation step inside the setup time, and an
activity that names both ``"settle"`` and ``"setup"`` has two stretches with up
to one simulation step between them. Cleanup steps are not among the times an
activity may name.

A thruster dump that is a step of an observation sequence (``momentum_dump``) is a
step of the observation, so a parallel activity is taken beside it without
``parallel_during``.

Planned and rolling runs apply ``parallel_during`` as well. The planner reads the
slew, the settling wait, the setup steps and the collection of each observation
entry, and the firing time of each thruster dump entry, from the finished plan,
and writes the stretches that fit in the named times on those entries under the
conditions above. The run that flies the plan counts each stretch once, also
where a rolling replan falls inside it. A stretch in a slew shorter than a
simulation step is not planned unless the slew begins on a step. The battery
ledger the planners keep does not count the power of a stretch.

Activities tied to a slew
^^^^^^^^^^^^^^^^^^^^^^^^^

A calibration can belong to a slew and have no time of its own, such as a set of
dark frames taken while the spacecraft turns away from each observation of one
category, or a calibration taken on the way to a named target. ``during_slew``
ties an activity to such slews, and the activity then needs no ``begin``::

    ScheduledActivity(
        name="Dark frames",
        duration_seconds=300,
        instrument_modes={"Spectrograph": "dark"},
        data_gb=0.5,
        for_instrument="Spectrograph",
        during_slew=ActivitySlew(category="Deep", side="leaving"),
    )

An :class:`~conops.targets.activity.ActivitySlew` names one request (``request``,
the request's name) or one observation category (``category``), and a ``side``.
With ``side="into"`` the activity is taken in each slew that brings the spacecraft
to an observation of that request or category. With ``side="leaving"`` it is taken
in the slew into the next observation that dispatch makes after an observation of
that request or category. Where a ground contact, a charging hold or the block of
another activity came between the two observations, the slew used is still the one
into the next observation. As with ``parallel_during``, a slew to a charging
attitude, to a ground contact or to an activity's own attitude is not used. A step
of a sequence visit counts as an observation of the visit's request, and a slew
between two observations of the same request is not used. The roll between two
steps of a visit and the return to a request whose observation was interrupted are
such slews.

A thruster dump can fly the slew that leaves an observation. This happens where
the observation's category takes no dump at its pointing
(``thruster_dumps_at_pointing``) and the next observation needs a dump first: the
dump slews to the next observation's attitude and fires there (see :doc:`momentum`,
Dispatch), and only the settling wait is left of the slew into that observation.
An activity with ``side="leaving"`` is then taken while that dump fires, for the
activity's full duration or until the firing ends or is interrupted. What is left of
the activity at that time is recorded in ``QueueDITL.untaken_activities`` and is not
taken in a later dump.

Dispatch takes the activity once in each matching slew, starting at the simulation
step at which the slew begins. For the time taken, ``for_instrument`` is in the
activity's mode, which must be one of its internal modes
(``InstrumentMode.internal``), the payload draws that mode's power, and the
activity's share of its data goes on the recorder. The stretch is recorded on the
plan entry of the observation slewed to (``PlanEntry.parallel_activities``) and in
``parallel_activities`` on the run. The activity is not taken in a slew whose own
modes (``slew_instrument_modes``) put ``for_instrument`` in an observing mode. No
block is held for the activity, and no observation is delayed, ended or passed
over for it.

The slew keeps its length whatever the activity's duration. Where the slew is
shorter than the activity, the activity is taken until the spacecraft stops moving
and the rest is left undone for that slew: the data stored is the share of
``data_gb`` for the time taken, ``untaken_activities`` on the run lists what was
left, and the log has an entry for it. An activity that sets
``parallel_during=("settle",)`` runs on through the settling wait that ends the
slew. Each matching slew starts the activity again at its full duration. Activities
tied to the same slew are taken one after the other, because dispatch takes one
parallel activity at a time.

Where ``begin`` is given, slews that begin before it are not used. An activity with
``during_slew`` cannot set ``parallel_lead_seconds``, ``parallel_only``, ``fixed``,
``slide_seconds``, ``repeat_interval_seconds``, ``exclusions``,
``skip_if_unused_seconds`` or ``settled_seconds``, and ``"settle"`` is the only
time ``parallel_during`` can add to the slew.

Planned and rolling runs apply ``during_slew`` to the order of observations the
finished plan has, so a planner that moves an observation changes which slews
host the activity. The planner writes each stretch on the entry whose slew it is
taken in, and skips the slew between two entries of one request, such as the
steps of a sequence visit. A rolling replan keeps the stretch on an entry it has
committed and tells the next plan which request was observed last, for the
activities tied to the slew that leaves an observation. A planner does not take
an activity in a thruster dump that flies the slew away from an observation,
which dispatch does where the dump fires at the next observation's attitude.

Sliding and fixed activities
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Two options control when an activity begins relative to its nominal start.

An activity that cannot move, such as a maintenance window, is ``fixed``. It begins
at its start. If a slew is under way then, the slew finishes inside the activity.

An activity with ``slide_seconds`` may begin up to that long after its start. The
activity keeps its length wherever it begins. Dispatch treats such an activity as
follows:

* An observation under way at the activity's start runs on, and the activity begins
  when the observation ends. This includes a target of opportunity's observation
  and an indivisible visit.
* If the observation is still under way at the activity's latest start, the activity
  begins then and ends the observation.
* An observation selected before the activity may run until the activity's latest
  start. A response whose slew would cross the activity's start is therefore
  observed before the activity.
* Nothing starts while the activity waits.

The planners let the science before a sliding activity run into its window, and hold
the activity from when that science ends, within the window. The block is first
reserved at its latest start. As the plan is built, the block settles to follow
whatever is placed before it, and the time after its settled end is open to what
follows. Where its window permits, a sliding hold starts early enough to finish
before the physical run ends.

An activity can come due while another activity is under way. Whether it is
``fixed`` or not, it begins when the other activity ends and keeps its length.
Dispatch begins it then. The planners reserve it after the activity already on the
timeline, and settle it back to its own start where that activity slid and ended
sooner.

Activities that repeat within a range of intervals
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``periodic_activities`` puts each activity of a series at a fixed time, so a
calibration that is delayed by an observation leaves a shorter interval to the next
one. Where the rule is an interval between one repeat and the next, such as a
calibration every 10 to 14 hours, the activity is given once with
``repeat_interval_seconds``, the shortest and the longest interval between the
starts of two repeats::

    ScheduledActivity(
        name="Lamp calibration",
        begin=start,
        duration_seconds=1200,
        instrument_modes={"Spectrograph": "lamp"},
        repeat_interval_seconds=(10 * 3600, 14 * 3600),
    )

Dispatch holds the first activity at ``begin``, with its own ``slide_seconds``.
When a repeat has begun, dispatch makes the next one: its start is the shortest
interval after the time this one began, and it may slide until the longest
interval after that time, in the way ``slide_seconds`` describes. A repeat
therefore waits for the observation under way to end and begins when the
longest interval is reached at the latest. Repeats are made while they would
start before the run ends. Each repeat has its own obsid, the next one free from
``ACTIVITY_OBSID``, and is added to ``activities`` on the run.

The time a repeat began is the start of its block's hold. For a parallel activity
it is the start of the first stretch taken beside an observation, and the next
repeat is not taken beside observations before the shortest interval after that
time, whatever ``parallel_lead_seconds`` is. A repeat of which no part was held,
because it was skipped (``skip_if_unused_seconds``) or left undone
(``parallel_only``), counts as begun at its start.

A ``fixed`` activity can repeat only with the shortest and longest interval
equal, and a thruster dump or a safe hold cannot repeat.

A planner builds its plan before any repeat has begun, so it cannot count a
repeat's window from the time the one before it began. It gives each repeat a
window chosen so that any start in it is between the shortest and the longest
interval after any start in the window of the repeat before it. The window of a
repeat opens the shortest interval after the window before it closes, and it is
half as long as the difference between the two intervals, or shorter where the
window before it is longer than that. With a range of 10 to 14 hours and a first
activity that does not slide, the second repeat may begin from 10 to 12 hours
after the first activity's start, and the third from 10 to 12 hours after the
second window closes. The first activity keeps its ``begin``. The time it may
slide, together with the time before ``begin`` in which it may be taken beside
observations, is limited to the difference between the two intervals. A part of
a later repeat is taken beside observations from the time its window opens, and
the first part of a repeat that is never a block (``parallel_only``) is taken no
later than the time its window closes. Each repeat has its own obsid, counted on
from the highest obsid of the activities given.

A rolling run gives the planner these windows at every replan. Once a repeat has
begun in the part of the plan that is flown or committed, as a block or as a
stretch beside an observation, the window of the next repeat is the shortest to
the longest interval after that time, as in dispatch. The obsid of a repeat is
the same in every plan of the run, so a repeat that was held is not planned
again.

Keeping an activity clear of requests
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An activity can be kept away from the start of particular requests, for example a
lamp calibration that must not run in the hours before a faint exposure. Each
:class:`~conops.targets.activity.ActivityExclusion` in ``exclusions`` names one
request (``request``, the request's name) or one observation category
(``category``) and gives the time to keep clear of::

    ScheduledActivity(
        name="Lamp calibration",
        begin=start,
        duration_seconds=1200,
        slide_seconds=8 * 3600,
        instrument_modes={"Spectrograph": "lamp"},
        for_instrument="Spectrograph",
        parallel_lead_seconds=3600,
        exclusions=[
            ActivityExclusion(category="Faint", before_seconds=2 * 3600),
            ActivityExclusion(request="Deep field", before_seconds=3 * 3600),
            ActivityExclusion(category="Mosaic", inside=True),
        ],
    )

With ``before_seconds``, no part of the activity falls within that many seconds
before the start of such a request. Dispatch does not know when it will start a
request, so the start it counts is the request's ``earliest_start``. A request
without an ``earliest_start`` has no start that is known ahead, and the activity
is not kept from it. Dispatch moves the block's start to the earliest time in
the range it may slide over from which the whole block is clear, and the block
may then slide only as far as it stays clear. Where no time in that range is
clear, the block begins at the first clear time after it and does not slide; the
log has an entry whenever a start is moved. The requests counted are those in
the queue when the run starts and, for a repeat, when the repeat is made.

A step of a parallel activity is not taken beside an observation, or in a slew
or a dump, where the step would fall within the same times. With ``inside=True``
a parallel activity is also not taken beside an observation of the named request
or category, or in the slew into it. ``inside`` has no effect on a block, which
waits for the observation under way whatever its category.

Where dispatch chooses the start of the request, the rule is given on the request
instead: ``wait_after`` holds the request until a stated time after the activity
last ended (see `A wait after an activity or another observation`_).

A ``fixed`` activity cannot have exclusions.

Planned and rolling runs move a block clear of each ``earliest_start`` in the
same way, before they place science. A plan also has the time at which each
observation begins to collect, so the planners apply ``before_seconds`` to those
times as well, for requests with and without an ``earliest_start``. The block is
reserved before science is placed, and an observation of a named request that
comes after the block begins to collect no sooner than ``before_seconds`` after
the block's latest end, which is the rule ``wait_after`` gives a request. The
stretches of a parallel activity are derived from the finished plan. No
simulation step of a stretch falls within ``before_seconds`` before the time an
observation of a named request begins to collect, or before its
``earliest_start``, and with ``inside=True`` no stretch is taken beside such an
observation or in the slew into it. Every observation of the request is counted,
so a request that is observed in several parts keeps the activity clear of the
start of each part. The wait after a block is recorded under the activity's
name, so it also applies after another activity that has the same name.

Scheduled activities in dispatch
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Dispatch takes the same list of activities as the planners. When an activity
begins, dispatch ends the observation under way and marks it interrupted so that it
is revisited. It holds the attitude it has until the activity ends, in ``IDLE``, or
in ``DESAT`` for a dump and ``SAFE`` for an engineering safe hold.
Dispatch also starts no observation whose slew or collection would run into the next
activity.

A slew may be under way when an activity is due, such as a slew into a charging
attitude. The activity is then delayed to the slew's end, and it runs its full
length from there. A ``fixed`` activity is not delayed (see `Sliding and fixed
activities`_).

Activities in partial runs
^^^^^^^^^^^^^^^^^^^^^^^^^^

A run can cover only part of the time that a list of activities spans. For a partial
dispatch run:

* An activity is expired when its latest start plus its duration is at or before the
  run's beginning, and it is not executed.
* Activities starting at or after the run's end do not block dispatch either.
* Activity obsids are assigned from the full input list and remain unchanged when
  the run's interval excludes earlier activities.

An activity can also be under way when a partial run begins. Dispatch and the
planners resume a fixed activity that began earlier, and hold only until its
original end. A sliding activity is handled without earlier execution state. If its
window is still open, it begins a whole hold at the run's start. If the window has
closed, the run assumes the latest permitted start and resumes the remaining hold.

These assumptions do not reconstruct earlier attitude, recorder contents or
momentum. The run's configured initial conditions still apply. A saved plan contains
the settled hold bounds when an exact earlier reservation is available.

Activities in rolling replans
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An activity that overlaps a planning horizon is reserved for the part of it inside
that horizon, including when it is already under way. Its plan entry ends at the
horizon and records the bounds of the full hold. The next plan reserves the remaining
duration, so science cannot use the rest of the hold, and the activity's data is
generated once, when it first begins. The attitude is checked through the full hold,
up to the physical simulation end and the ephemeris end, and not only through the part
inside the horizon.

A replan handles an activity according to its state:

* An uncommitted activity whose nominal start has passed is retained while its slide
  window remains open. The replan reserves a new full hold after the committed work,
  on an execution step, and does not treat the activity as resumed.
* A committed activity that has not finished has its remaining duration reserved,
  measured from when its hold began. A completed activity is not reserved again.
* An unstarted activity whose window has already closed is reported with
  ``ActivitySchedulingError``.

Hold metadata on activity entries
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An activity's plan entry can cover less than the full hold, for example in a partial
run. The entry therefore has both sets of bounds, and fields that relate them:

* ``activity_hold_begin`` and ``activity_hold_end`` bound the full hold.
* ``begin`` and ``end`` bound the portion in this run.
* ``activity_partial`` reports missing time at either boundary.
* ``activity_finishes`` says whether the interval reaches the full hold's end.

A resumed activity logs ``resumes`` and has no new ``fixed_data_gb``, because its
start data is not generated again. A hold cut short at the run end logs ``stops
before completion``. A partial dump unloads the wheels only if its remaining hold
reaches the full end. That rule applies in execution and in both the planner's and
the rolling replan's momentum forecasts. Older plans without hold metadata continue
to use their entry bounds as the full hold bounds.

Emergency recharge during an activity
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

This subsection applies to dispatch. A battery alert can be raised while an activity
block is under way, and dispatch must then decide whether the block can finish
before the spacecraft recharges.

The alert can wait for the block when a step-by-step forecast keeps the battery
above the physical discharge floor through the remaining hold, any eclipse wait, and
the actual slew to useful charging. The forecast includes the block's modes, panel
generation, saturation and executed finite-drive state. It does not mutate the live
drive or charging state. The alert threshold is distinct from this safety floor.

If the block cannot finish safely and a valid emergency charging manoeuvre can be
dispatched, dispatch closes the block's executed segment before that manoeuvre. The
segment's ``activity_interruption`` records the time, the reason
``emergency_recharge``, the unexecuted seconds and the disposition. What happens
after the battery alert clears depends on the kind of activity:

* An ordinary hold resumes its remaining duration.
* A dump restarts its full firing duration, so partial firing never resets the
  wheels.

Resumed segments have ``activity_resumed=True``, retain the original activity ID
and do not generate the once-only data again. ``activity_partial`` identifies the
fragments. The final fragment can also have ``activity_finishes=True``.

A block can also come due while emergency charging is already under way:

* The block waits, with its full duration retained.
* A critically low battery is checked before beginning a new block or generating its
  start data.
* Deferral and resumption may exceed the original start window. This is logged as a
  safety override.

A paused block waits through an eclipse that ends charging early, until recharge has
cleared the alert. It also waits through a ground contact already under way. If the
physical run ends first, interruption metadata retains the unfinished work, and no
zero-length execution entry is invented.

Charging and its actual ingress are exported as separate ``CHARGE`` entries, with
their actual instrument modes. Saved execution plans replay those fragments and
charges. Planned runs continue to execute only their recorded commands and do not
add unplanned charges.

Thruster momentum dumps
^^^^^^^^^^^^^^^^^^^^^^^

A thruster momentum dump is an activity that the schedulers add themselves. Dispatch
calls for one when the stored momentum reaches the planning level of the wheels'
capacity (see the stored momentum under :doc:`configuration`). The planners reserve
one where their forecast reaches that level (see `Planning within the wheels`_). The
dump's entry is marked ``desaturation``, and the wheels are unloaded when it ends.

Planning faster when many requests cannot fit
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Most planning time in a crowded horizon goes to requests that end up unplaced. A
snapshot fits a gap, but the entry after it cannot then be reached, so each later
start in the gap is tried in turn, each with a full search for the slew onward.

``successor_retries`` limits how many later starts are tried after that happens
before the gap is given up (3 by default). This plans much faster in a crowded
horizon, but can miss a fit late in a gap. Set the scheduler argument to None to try
every start. In a mission configuration's ``scheduler`` section the same setting is
written ``successor_retries: unlimited``, because a null value there means the
default. Rolling replans use the default unless the configuration or
``scheduler_options`` sets it.

What the gap search reuses
^^^^^^^^^^^^^^^^^^^^^^^^^^

A gap is searched for many requests, each from the attitude held before it, and each
request is tried from many starts a step apart. Much of that work repeats, and the
scheduling context (see `The scheduling context`_) keeps the results that repeat.

Held attitudes and visibility:

* The context keeps where a held attitude first violates a mode over a span, stored
  by the span.
* The context keeps each target's visibility windows. The scheduler keeps those of
  each candidate snapshot, by target, pointing and, where the roll enters them,
  roll. The constraints are therefore evaluated over the ephemeris once per target
  and not once per candidate, which matters most for a moving target.

Slews:

* With the quaternion slew algorithm, the context keeps the path of each slew
  between two attitudes. The path is predicted once and retimed for every start.
  With a thermal settling table, only the settle, which follows the Sun, is computed
  per start.
* A constraint-avoiding path is decided at the slew's start rounded to the ephemeris
  step. It is therefore predicted once per pair of attitudes and step, and retimed
  within the step.
* A Sun-line path (``SUN_LINE_TWO_LEG``) takes the Sun's direction at the ephemeris
  step in which the slew starts. It is predicted once per pair of attitudes and step
  in the same way.
* The samples along each arc that a constraint-avoiding path checks are evaluated in
  one call to ``rust_ephem``. The steps of a held attitude are evaluated the same
  way when the context scans a hold.
* A slew is built without validating the configuration it holds.

The battery ledger:

* It reads eclipse at its grid steps from the horizon, which it samples once.
* It remembers the bus's and payload's draw by mode, eclipse and instrument modes.
* It samples a slew's path at all of an addition's steps together, as the constraint
  check along a slew does.
* Where no panel is driven, it computes the panels' power at all of an addition's
  steps at once.

The local search decodes a trial plan for every change it tries, so these savings
decide how many changes a search of a given length tries. The CP-SAT scheduler
computes the slew table of a chunk's tasks for every pair at once. It decodes the
rest of the plan it started from once per chunk, and reuses the decoding in the next
chunk while chunks keep that plan.

Starting a rolling run from a plan
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A rolling run can start from a plan. Pass the plan as
``RollingHorizonDITL(start_plan=...)``, or as
``create_ditl(config, ..., start_plan=...)`` for a planned or rolling run. The
local-search or CP-SAT scheduler of each replan is then given the entries of that
plan that lie inside the horizon it plans, as a ``start_plan`` the scheduler
improves on. A dispatch run's executed plan is the natural plan to start from. Each
replan record says how many entries seeded it (``seed_entries``). A rolling run
whose scheduler takes no start plan, such as the priority-first scheduler, raises
``ValueError`` when given one, as a planned run does.

Local-search and CP-SAT replans also consider the previous rolling plan's
uncommitted suffix. It is decoded again against the actual handoff state,
remaining exposure, completed and committed windows, budgets and mandatory
activities. A feasible incumbent can therefore survive a replan whose fresh
search would lose it. The external dispatch seed remains a separate contender.

Passing ``additional_start_plans`` explicitly in ``scheduler_options`` overrides
this automatic incumbent, and an empty tuple disables it. Automatic seed injection
applies to optimizer classes, which leaves callable scheduler factories compatible.

Cadence and program shares in plans
-----------------------------------

The cadence and completion-deficit merit terms depend on what has already been
observed. :class:`~conops.ditl.QueueDITL` evaluates them against what it has
executed. A planning scheduler has not executed anything yet, so it evaluates them
against the plan it is building, added to the science already collected. Time budgets
are counted against the plan in the same way. The subsections below describe each
rule. When neither ``completion_deficit_weight`` nor ``cadence_weight`` is set, the
completion-deficit and cadence rules do not change how a plan is built.

Completion deficit
^^^^^^^^^^^^^^^^^^

The completion-deficit term applies when ``completion_deficit_weight`` is set and
programs have a ``time_share``. Each program's share then counts the science its
targets have collected (``collected_seconds``) plus what the plan has given them so
far. The scheduler re-ranks the requests after every snapshot, so a program that is
falling behind its share moves up.

A program's share at a given snapshot counts only the science that comes before that
snapshot:

* The values recorded on the plan's entries, and the exact decoding of a plan into a
  timeline, use the collection that precedes each snapshot's decision, taken in
  chronological order.
* Science locked later in the horizon does not count as already delivered. Its
  exposure still reserves its target and the category and group budgets immediately.
* Each local-search state includes the science delivered by the part of the
  plan before it.
* CP-SAT solves the horizon in chunks (see `Optimizing plans with CP-SAT`_). It uses
  the delivered shares as they stand at the start of each chunk, and it scores the
  proposals it decodes against the collection that actually precedes them.

Observation groups
^^^^^^^^^^^^^^^^^^

A target can belong to an observation group (``observation_groups``, see
:doc:`configuration`). The group changes how the target is planned in three ways:

* The group's window narrows the target's earliest start and deadline.
* The group's time budget caps the target's snapshots, alongside the budget of the
  target's category.
* Where the group prefers contiguity, the priority-first scheduler goes on with the
  group's other targets once it has placed one of them. The group's targets are
  therefore planned one after another, as dispatch observes them.

The local-search and CP-SAT planners start from that order and keep the window and
the budget.

Consecutive groups
^^^^^^^^^^^^^^^^^^

A group with ``consecutive`` set is observed as one run of requests:

* Its members are observed in the order of ``members``. A member does not begin
  until every member before it has no exposure left to collect.
* No science of a target outside the group is observed between the group's first
  observation and its last.
* Ground contacts, charging, thruster dumps and other scheduled activities may fall
  between two of the group's observations, and between two snapshots of one member.
  Time in which the next member is not visible, or cannot begin for another
  reason such as a thruster dump it needs first, is left idle.
* A member that is an observation sequence is still observed one whole visit at a
  time, with nothing inside the visit.

This differs from a single observation sequence, which is one indivisible visit: a
dump cannot be placed inside a sequence visit, but it can be placed between two
members of a consecutive group.

A consecutive group with ``momentum_dumps_inside`` set to false takes no thruster
dump called for at the momentum planning level between its first observation and
its last. The dump goes before the group or after it, in dispatch and in the
planners (see :doc:`momentum`, Dispatch and Planners). A member that would reach
the wheels' capacity without a dump still gets one before it. The setting is
rejected on a group that is not consecutive.

A member whose observation category has ``thruster_dumps_at_pointing`` set to
false takes no dump at its pointing, including a dump at the capacity that an
earlier dump can prevent. Dispatch and the planners then take that dump before
the slew to the pointing, where necessary before an earlier member of the group
at the same pointing (see :doc:`momentum`, Dispatch and Planners).

The group ends early at a member that can no longer be observed. The members after
it are then not observed, because they follow it in the order. Members that are not
among the run's targets are ignored when the order is applied.

A group with no window of its own does not begin where doing so would close a
time-bound request's window. A time-bound request is a target outside the group that
has visit windows still to visit, or a deadline. The group takes no other science
between its first observation and its last, so a request whose collection has to
begin during that time could not be observed. The group can begin later and the
request's window cannot be moved, so the group waits:

* The time the group takes is counted as the exposure its members still have to
  collect. This is a lower bound, because it leaves out slews and time a member is
  not visible.
* The group waits where a request's window closes before the group would end and
  the request cannot be observed before the group begins.
* A planner leaves the request room for a whole visit, or its shortest snapshot,
  from when its window opens, and then for the longest slew to the group. A visit
  that begins by the end of its window may still be collecting after it, so the
  group does not begin just after the window has closed.
* The wait ends when the request has been observed or its window has closed.
* Where time-bound windows keep closing within the time the group takes, the group
  does not begin. Give such a group a ``window_start``, a ``window_deadline`` or a
  ``start_deadline``: a group with a window of its own is not held, because its
  window says when it runs.
* A group that has begun is not interrupted; the rule applies to its first
  observation only.
* A group under way does not wait for a request it holds back. Dispatch keeps no
  time for such a request, so a member that is one whole visit is not passed over
  because the request's latest start falls inside it. The request is observed
  after the group if its window is still open.

A group's ``window_deadline`` is the deadline of every member, so a group that has to
begin by a given time and then run to its end cannot be written with it: the members
that would begin after the deadline are not observed. ``start_deadline`` is the
deadline for the group to begin. It is applied as a deadline of the first target in
``members`` until that target has collected science (in a plan, until a snapshot of
it has been placed). It does not bound the first member's later snapshots or any
other member. Dispatch keeps time for the first member's start as it does for any
request with a deadline, and once the first member has collected, no other science
is selected until the group has finished. ``start_deadline`` is accepted for a
consecutive group only, and it must not be before the group's ``window_start``.

A group that has not begun cannot be observed once its first member can no longer
begin collecting by ``start_deadline``, for example because the member is not
visible until after it. The long-range allocator allocates no time to the members
of such a group, and the time network of :mod:`conops.schedulers.bound`, which the
solver-based schedulers build their models from, has no task for them. A group
whose first member has collected science, or has science already scheduled when
the allocation or the plan is made, is not tested this way, so the first member's
remaining exposure and the other members keep their allocation and their tasks.
``SequentialScheduler`` takes the first member only where it would begin
collecting by ``start_deadline``, and takes no other member before the first
member has been observed. It does not otherwise order the members of a group.

Dispatch applies the rule when it selects a target:

* A member is not selected while a member before it is unfinished. The group's first
  member competes on its own merit with every other target, and is held back while
  a time-bound request's window would close before the group ends (see above).
  Dispatch counts every unvisited window that is still open or yet to open, since at
  the time of selection the request has not been observed.
* Once any member has collected science, no target outside the group is selected
  until the group has finished. This includes a Target of Opportunity, which is
  queued and observed after the group. An observation of a member is not interrupted
  for one.
* The group ends where its current member cannot be selected again: its deadline or
  its group's window has passed, its budget has no room for it, or it is not visible
  again before the ephemeris ends. Dispatch logs the targets it holds back and why.

The planners place consecutive groups in a pass of their own, before any other
science, whatever the members' merit:

* A group's blocks need time that holds no other science, so they are placed while
  the timeline has only passes, activities, dumps and committed entries on it. Use
  the group's ``window_start`` to keep a group from the start of a plan.
* The first block of a group with no window is placed no earlier than the time-bound
  requests allow (see above). A request counts as observable before the group where
  the group begins at least one visit, or one shortest snapshot, after the request's
  window opens. The planners place the time-bound requests afterwards, in the time
  the group left before it.
* Each snapshot of a member goes after the group's last block and before the next
  committed science of another target.
* The group's first block goes where the time before the next committed science of
  another target is at least the exposure the group still has to place, or where no
  such science follows. This is a lower bound on the time the group takes, so a group
  can still end at committed science that follows it.
* A member that cannot be finished ends the group in that plan. The members after it
  are logged as not placed.
* If a plan leaves out a member that still needs exposure, for example because it
  cannot be observed during the plan's horizon, the plan also leaves out every member
  after it. Placing them would observe them before the earlier member, which breaks
  the group's order. The log names the member they are waiting for. In a rolling run,
  the next plan that can place that member places it and then the members after it.
* The other requests are then planned around the group. No planner places science in
  the gaps between the group's blocks, and local search and CP-SAT do not move or
  remove the group's blocks.
* A group that has begun, in an earlier plan of a rolling run or before the run, is
  placed first in the same way, so each replan goes on with it. A rolling run does not
  cut a member's observation for a Target of Opportunity.

Thruster dumps are reserved as for any plan (see `Thruster momentum dumps`_): a dump
called for inside the group goes between two of its observations, and the pass that
places the group again keeps the members already placed before the dump.

An order between two requests
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A request can follow other requests without being observed next to them.
``observe_after`` on a :class:`~conops.targets.Pointing` lists the observation IDs
of the requests it follows, as for a calibration star that is observed only after
the long integration it calibrates. Dispatch does not select the request until every
request it names has been observed. Other targets are selected by merit in the
meantime, so other science can fall between the two, which a consecutive group does
not allow.

.. code-block:: python

   faint = Pointing(
       config=config, obsid=100, name="faint field", ra=40, dec=-10,
       merit=60, ss_max=4 * 3600,
   )
   standard = Pointing(
       config=config, obsid=101, name="calibration star", ra=75, dec=20,
       merit=60, ss_max=300, observe_after=[100],
   )

A named request counts as observed once it has used its exposure: none is left, or
less than its minimum snapshot, or less than one visit of its sequence. A request
that has collected part of its exposure has not been observed yet, and a request
with visit windows has been observed after the last of its visits.

The follower stays ineligible for as long as a request it names has not been
observed. If that request is never observed in the run, because its deadline passes
or it is never visible, the follower is not observed either. The same holds for an
observation ID that is not among the run's targets. A Target of Opportunity is among
the targets from the time it is submitted. Dispatch logs the targets it holds back
for this reason, with the request each one waits for.

While the follower is held, dispatch keeps no time for it in the look-ahead for
timed requests (see `Timed requests in dispatch`_), and a Target of Opportunity that
follows an unobserved request does not interrupt the observation under way. A
consecutive group with no window of its own, which otherwise waits for a request
whose window would close while the group runs, does not wait for a held follower. The
follower's own ``earliest_start``, ``deadline`` and visit windows apply as usual, so
a follower whose deadline passes while it waits is not observed.

The planning schedulers apply ``observe_after`` in a planned run and in rolling
replanning. A planner places a snapshot of the follower only after the snapshots
that use the exposure of every request it lists, counting the exposure those
requests had collected before the plan began, so in a rolling run a request that was
observed before a replan releases its followers in the new plan. A follower of a
request that the plan does not observe in full, or that is not among the planner's
targets, is left out of that plan and reported as unplaced. A planner ranks the
follower by its own merit and does not raise the rank of the requests it follows.
The MIP-only and CP-SAT-only planners (``mip_only`` and ``cp_sat_only``) solve a
model that does not contain the order, so they solve it again without a follower
that the first solution could not place after the requests it follows.

A member of a consecutive group that names a request outside its group can stop
dispatch from selecting any target: once the group is under way it holds back the
outside request, and the member waits for that request. The order inside a
consecutive group is given by the group's ``members``.

A wait after an activity or another observation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A request can be kept from starting soon after something that would affect its data,
such as a faint exposure that must not come within hours of a lamp calibration or of
a bright star on the same detector. ``wait_after`` on a
:class:`~conops.targets.Pointing` is a list of
:class:`~conops.targets.pointing.WaitAfter` entries. Each entry gives ``seconds`` and
names what the request waits after: a scheduled activity by its name (``activity``),
another request by its observation ID (``request``), or every request of an
observation category (``category``).

.. code-block:: python

   from conops.targets import Pointing, WaitAfter

   faint = Pointing(
       config=config, obsid=100, name="faint field", ra=40, dec=-10,
       merit=60, ss_max=4 * 3600,
       wait_after=[
           WaitAfter(activity="Lamp calibration", seconds=4 * 3600),
           WaitAfter(category="Standard stars", seconds=2 * 3600),
       ],
   )

Dispatch does not select the request until the stated seconds have passed since what
the entry names last ended. For an activity, the end counted is the end of a block's
hold or of a stretch taken beside an observation (``parallel_lead_seconds``), and
the repeats of an activity count because they have its name. For a request or a
category, the end counted is the time an observation of it stopped collecting,
whether it finished or was cut short, including a collection that begins and ends
between two dispatch steps. A request with several entries waits until
every one of them has passed. Other targets are selected by merit in the meantime,
and dispatch logs the targets it holds back for this reason, with the time the wait
ends and the entry that sets it. A Target of Opportunity with ``wait_after`` does not
interrupt the observation under way before its wait has passed.

The wait counts from ends that have already happened in the run, so an activity or a
request that comes later holds nothing back: the faint request above can be observed
shortly before a lamp block that is scheduled after it. ``exclusions`` on the
activity (see `Keeping an activity clear of requests`_) keeps a block away from a
request whose ``earliest_start`` is given.

The request's own ``earliest_start``, ``deadline`` and visit windows apply as usual.
Dispatch selects a request with ``collect_at_opening`` a slew and its setup before
its opening, and for such a request the wait has to have passed by the opening, which
is when it begins collecting. Dispatch keeps time for a request with
``protect_opening``, ``collect_at_opening`` or a deadline while it waits, as it does
without ``wait_after``. If the wait has not passed when the request would be
selected, the request stays held until it has: a request with ``collect_at_opening``
or ``protect_opening`` then begins after its opening, and a request whose deadline
or visit window passes during the wait is not observed in that window. Dispatch does
not shorten or move an observation or an activity block that has already been taken
to prevent this.

A parallel activity is taken one step at a time, so dispatch can leave steps of it
untaken for a request that waits after it. Dispatch takes no step of the activity
beside an observation of such a request, or in the slew into one. For a request with
``protect_opening`` or ``collect_at_opening``, dispatch also takes no step of the
activity that would end less than the wait before the request's opening. It takes
none after the opening either until the request has used its exposure or can no
longer be observed. The log has an entry the first time a step of an activity is
left untaken for a request's opening. What is left of a parallel activity at its
start is held as a block unless the activity is ``parallel_only``, and a block is
held at its time whatever waits after it, so a block inside that time delays the
request as described above.

The planning schedulers apply ``wait_after`` in a planned run and in rolling
replanning. A planner begins the request's collection no sooner than each wait after
the last end, earlier in the plan, of what the wait names: the end of an
observation's collection for a request or a category, and the end of the block for
an activity. In a rolling run the ends that were executed or committed before a
replan are passed to the new plan, including the stretches of a parallel activity
taken beside observations, so a wait that began before the replan or that runs past
the horizon of one plan holds in the next. A planner also does not place an
observation of a named request or category where it would end less than the wait
before an observation, later in the plan, of the request that waits. The wait
applies to the start of collection for every request, so a planned request can slew
and set up during the wait, which dispatch allows only with ``collect_at_opening``.
The stretches of a parallel activity are derived once the plan is finished, in a
planned run and at each replan of a rolling run. No stretch is taken beside an
observation of a request that waits after the activity, or in the slew into one, and
no step of a stretch ends less than the wait before an observation of such a request
begins collecting later in the plan. The solver models of the
MIP and CP-SAT planners do not contain the wait: the observations a model selects
are placed in its order under the wait, which can leave idle time before a request
that waits. Where that order leaves a waiting request out, the ``mip_only`` and
``cp_sat_only`` planners also try it before the first observation of what it waits
after, and keep the plan that scores higher.

Time budgets
^^^^^^^^^^^^

A category with ``time_budget_seconds`` collects no more than that many seconds over
the run. The budget already used includes what the category's targets had collected
before the plan. Each snapshot is capped to what the plan leaves of the budget, and
nothing more is placed once less than a minimum snapshot is left. A visit of a
sequence (see `Observation sequences`_) is placed only whole. Dispatch and the
long-range allocator honour the same cap.

Cadence
^^^^^^^

With ``cadence_weight`` set, a target in a category with ``cadence_seconds`` is
visited no sooner than that long after its last visit. The last visit can be one
already in the plan or one already collected (``last_collection_time``). Keeping
visits this far apart means every visit has the full cadence value.

Dispatch follows the same rule. It does not select such a target until a cadence
after its last visit, so the target is not revisited as soon as nothing outranks it.

An observation that was cut short is not a visit to wait a cadence after, in
dispatch or in the planners. A target whose last observation was cut is observed
again without the wait, and so is a visit that was cut in a visit window that is
still open.

The planners apply the spacing as follows:

* The priority-first scheduler and local search place each visit at the earliest fit
  once it is due.
* CP-SAT keeps the same spacing between a target's candidates. With an explicit
  positive ``earliness_weight``, CP-SAT also discounts a visit that waits after it
  falls due. A visit falls due a cadence after the visit before it. The discount
  grows with the time the visit waits and reaches ``earliness_weight`` of the visit's
  value when the visit is a whole cadence late, which is the most it can be. The
  default applies no value discount.

Committed observations in rolling replans
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When :class:`~conops.ditl.RollingHorizonDITL` replans, some observations are already
committed but not yet fully collected. These count too:

* Their exposure counts towards their program's share (``reserved_seconds``).
* Their collection end counts as the target's last visit (``reserved_visits``), so a
  new plan does not revisit a target straight after a committed visit.

For requests with visit windows, the index of the last window that is still committed
is handed to the new plan as well (``reserved_visit_windows``). Planners combine it
with the history of completed visits, so a later commanded visit is not placed a
second time merely because an earlier visit has already completed.

The index is recorded because the window cannot always be worked out from times. A
sequence's calibration or slews can run past the opening of the next window, and
subtracting the science duration from the visit's finish does not then identify the
window reliably. Recorded indices preserve the identity of such a sequence. Callers
that use a scheduler on its own and provide only ``reserved_visits`` retain the
time-based fallback.

Only whole committed visits reserve a window. A pending attempt that is cut short can
still be followed by a whole retry. Passing an explicit empty window map says that
none of the committed attempts will complete a window.

Windowed visits cut by a Target of Opportunity
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When a ToO cuts a windowed visit, planning reopens that window for a whole retry
while the window is still available. The partial science keeps its credit. Cleanup
and handoff still finish before the replacement. If a later replan is made before the
cut has been flown, it keeps that pending retry. A proposed cut that is rejected
leaves the request history unchanged.

An accepted cut appears in the ``interruptions`` of the request and of the cut entry
only when it has been executed. Its timestamp is the science cutoff, which can
precede the end of cleanup. When a planner plans a future interruption, it uses a
separate request history, so the spacecraft's actual collected science and completion
state stay accurate.

Planning within the recorder
----------------------------

Every scheduler keeps the onboard recorder below its planning limit. The limit is
``recorder.planning_limit``, a fraction of ``capacity_gb`` (see
:doc:`data_management`). By default it is the recorder's ``red_threshold``, which is
where the red alert fires, so a plan stops just short of the red. Set it lower to
keep margin, or to ``None`` to plan without regard to the recorder.

The recorder fills between ground contacts and empties during them, so its volume is
highest just before each contact and at the end of the horizon. The reserved contacts
cut the horizon into segments, and the plan is checked at every segment's peak. The
peaks are worked out as follows:

* A segment's peak is the sum of three amounts: what was left after the contact
  before it, the housekeeping data generated in the segment, and the science data of
  the snapshots placed in it. A snapshot's science data is each instrument's rate for
  the snapshot's collection time plus the instrument's fixed per-observation amount.
  Where the target sets its own rates, those are used.
* Each contact removes what its rate and length allow, and no more than is on the
  recorder. What a contact cannot remove stays on the recorder in the segments after it.
* Housekeeping is counted at the nominal rate throughout, and at the ``PASS`` rate
  during spacecraft tracking. The nominal rate is used elsewhere because the plan does
  not know when the spacecraft will be in other modes. Housekeeping is counted on the
  simulation's step grid, as the simulation generates it: each step counts whole, at
  the rate of the mode it starts in.
* When a pass requires a spacecraft slew, ACS flies that slew in ``PASS`` mode too.
  The slew adds the difference between the two rates for the steps it is under way.
  How long the slew is depends on where the spacecraft is before it. The schedulers
  therefore add this amount with the contact, as they add science, and recompute it
  whenever a snapshot placed before the contact changes the slew. CP-SAT counts each
  contact's slew as it is in the plan CP-SAT starts from, and a solution that
  lengthens a slew is checked when it is decoded.
* A contact downlinks for the part of its link that is inside the horizon. The
  simulation stores a step's data after the downlink, so what the step in which the
  link ends generates after the link stays on the recorder.

A snapshot is placed only where every peak from its segment onwards stays within the
limit. It is never shortened to fit. A snapshot that does not fit before a contact is
placed after one, or not at all, and the log says so. The schedulers differ in how
they decide which science waits:

* The priority-first scheduler places higher-merit requests first. When data runs
  short, it is therefore the lowest-merit science that waits, whatever its data rate.
* Local search then trades snapshots in and out on merit within the same limit.
* CP-SAT has the recorder in its model, so the solver trades high-data science
  against low-data science directly (see `Optimizing plans with CP-SAT`_).

:class:`~conops.ditl.RollingHorizonDITL` starts each plan from the recorder's actual
volume, so a contact that downlinked less than planned is made up for at the next
replan. A plan takes effect after the commit lead time (see `Rolling-horizon
replanning`_). It therefore starts from what the committed activities leave on the
recorder by then: what they go on to generate, less what a committed contact
downlinks.

The arithmetic is not particular to the recorder. Anything a spacecraft
accumulates between the events that remove it, and must keep within a limit
meanwhile, has the same shape. :class:`~conops.schedulers.ConsumableLedger` holds
that arithmetic (segments between removals, accrual, removals that take no more
than is there, and the check at every later peak),
:class:`~conops.schedulers.RecorderLedger` maps the recorder onto it, and
:class:`~conops.schedulers.BatteryLedger` the battery (see `Planning within the
battery`_). Stored momentum is the one exception. It is a vector whose build-up
depends on the attitude flown at every moment, so it is forecast along the plan
and is not booked by segment (see `Planning within the wheels`_).

Contact booking and antenna coverage
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Body-fixed tracking passes are booked by :class:`~conops.simulation.PassTimes`.
Omni and gimballed antennas use continuous network selection by default. Whole-pass
booking is available for them through ``contact_policy="scheduled"`` (see
:doc:`communications`).

A contact that requires no spacecraft tracking does not block science. Its usable
link spans downlink at the station's rate while housekeeping stays at the nominal
rate. A snapshot that does not fit before such a pass is tried after it within the
same timeline gap.

The schedulers and :class:`~conops.ditl.RollingHorizonDITL` take the coverage from
the configuration, or from the ``coverage=`` argument where the caller already has
it. A rolling run builds the coverage once and gives it to every plan.

The antenna can be re-pointed within contacts (see :doc:`communications`). Where it
is, a target whose category sets ``antenna_repoints: forbidden`` has its visibility
windows cut at each repoint. Every scheduler then places the target's snapshots
between repoints, as it places them between constraint violations. Dispatch starts
such an observation only when its minimum snapshot fits before the next repoint, and
ends the observation at that repoint.

A target whose category sets ``antenna_repoints: pauses`` is observed through the
repoints. Each repoint that overlaps the observation's collection
window pauses it from the repoint's start until the category's
``repoint_reacquisition_seconds`` after the antenna stops. When dispatch admits the
observation, or a planner places it, the paused time is added to the observation's
length, so the observation still collects the exposure asked of it where its deadline,
its visibility and whatever follows it leave room, and collects less where they do
not. The pauses
are written to the plan entry as ``collection_pauses``, a list of ``(begin, end)``
Unix times, and the entry's ``exposure`` leaves them out. No exposure is credited,
no science data is generated and the housekeeping record's ``collection_seconds`` is
zero while a pause lasts. The spacecraft stays in ``SCIENCE`` and the instruments
stay in the observation's modes. Each such repoint is logged as an ``ANTENNA`` event
that names the observation, and it is counted in the statistics with the reported
repoints. A step of an observation sequence keeps its duration: the paused time is
taken from what the step collects, and the visit goes on to its next step. A plan
entry that carries ``collection_pauses`` executes with the same pauses when the plan
is run by :class:`~conops.ditl.DITL`.

``PriorityScheduler`` and the schedulers derived from it place the pauses when they
fit a snapshot into a gap, so planned and rolling runs of every scheduler kind apply
the setting. The plan's exposure, budget and recorder accounts count the seconds a
snapshot collects and leave the pauses out. A rolling replan keeps an observation that
is under way with the pauses it was planned with, and reserves only the collection
that remains after them. The time network that ``time_network``, ``mip``,
``mip_only`` and ``cp_sat_only`` select from does not place pauses. For a request
with an earliest start it adds the pauses of a stay that begins there to the time
before the next slew, and the decoder then places each observation with the pauses it
has where it is put.
Where a target with a deadline follows a paused exposure, the selection program of
``mip`` and ``mip_only`` offers the exposure at a shorter length that ends before the
slot in which the slew to that target starts, so it can select both. ``mip_only``
then decodes the exposure lengthened to the step on which the program starts that
slew, with the pause counted.

The recorder in dispatch
^^^^^^^^^^^^^^^^^^^^^^^^

Dispatch (:class:`~conops.ditl.queue_ditl.QueueDITL`) keeps within the recorder
too. When it selects the next target, it works out how much the recorder can take
now. This room is the most data that keeps the volume under the planning limit at
every contact's start and at the run's end.

To find the room, dispatch projects the recorder volume over the rest of the run. Each
contact removes what its station's rate downlinks for its length, and never takes
the recorder below empty. A contact too short or too slow to empty the recorder
leaves the rest to the next contact, and the housekeeping generated between the two
has to fit as well.

Housekeeping is counted as the simulation generates it, for each whole step at the
rate of the mode the step starts in. Dispatch uses two rates:

* The waiting rate is the highest of the nominal, ``IDLE``, ``CHARGING`` and ``SAA``
  rates. The highest is used because the dispatcher can spend the time in any of
  those modes.
* The ``PASS`` rate is used for the slew into each contact, which ACS flies in
  ``PASS`` mode, where that rate is higher than the waiting rate. The slew is bounded
  as admission bounds it.

A candidate collects no more than the room holds. Two amounts are counted against the
room. The first is the candidate's science, at its own rates. The second is the
housekeeping that the candidate's own slew and its science mode generate beyond the
waiting rate, where the slew is the attitude-aware slew the candidate will fly. A
mode that generates less than the waiting rate is not credited with the saving, since
the spans are upper bounds.

A candidate that cannot collect its minimum snapshot within the room is passed over.
A snapshot shortened to fit stays shortened through admission, which asks for the
room again with the slew that is flown.

A Target of Opportunity can be admitted ahead of the observation under way, to start
once that observation's cleanup is over. It is admitted against the volume projected
to that time, which adds the science the observation still collects and the
housekeeping of the steps between.

Passes that require no spacecraft tracking have no ingress slew. Housekeeping stays
at the waiting rate, and each usable link span downlinks at its mean rate for its
length. Dispatch does not count on a contact that falls during the snapshot.

The log says how many candidates were passed over and how much room there was.

``config.targets.data_volume_weight`` adds a price on top of the limit, in merit
points per gigabit of science data. With the price, high-data science gives way to
low-data science before the recorder is full, and not only once it is full (see
:doc:`configuration`).

Planning within the wheels
--------------------------

Where the configuration tracks stored momentum (see the stored momentum under
:doc:`configuration`), every plan is forecast for it, and a planner whose spacecraft
has thrusters reserves momentum dumps where the forecast calls for them. The
priority-first, local-search and CP-SAT planners all plan within the wheels this way.

The momentum forecast
^^^^^^^^^^^^^^^^^^^^^

:class:`~conops.schedulers.momentum.MomentumForecast` integrates the configured
torque sources along the plan's timeline with the tracker the simulations use. It
covers the whole timeline:

* each slew, along its path;
* each observation, contact, charge and activity, at its attitude;
* the idle time between them, at the attitude held.

The forecast is sampled at the ephemeris step along a hold and at the configured
attitude step along a slew. Each thruster dump unloads the wheels as it ends.

A rolling-horizon run gives each replan the stored momentum it will have when its
horizon starts, with the committed entries and their dumps included, so the replan's
forecast starts where the wheels will be.

Where a dump is placed
^^^^^^^^^^^^^^^^^^^^^^

Where the forecast reaches the planning level of the capacity and the spacecraft has
thrusters, the planner reserves a dump. A dump is a fixed desaturation activity that
holds the attitude of whatever precedes it. The dump goes between observations, and
its place depends on where the level is reached:

* Where the level is reached between observations, in idle time, a slew or a
  contact, the dump goes at the crossing.
* Where the level is reached during an observation, the dump follows the
  observation, provided the wheels stay within the capacity through the dump's own
  length.
* Where the wheels would not stay within the capacity, the dump goes before the
  observation, which then starts from empty wheels. This requires that the
  observation alone fits within the capacity from empty.
* Where the observation does not fit from empty, the outcome depends on its kind. A
  visit is not cut, so a visit that does not fit is left out of the plan, with the
  reason logged. A plain observation that does not fit has the dump at the crossing,
  and the next pass places a shorter snapshot after it.

A dump can be configured to fire at a fixed attitude. Such a firing may wait until an
indivisible visit ends when its start has no fixed time or bounded slide window.
Fixed firing starts and the latest starts of bounded windows constrain whole-visit
admission, alongside calibration and maintenance deadlines.

Building the plan in passes
^^^^^^^^^^^^^^^^^^^^^^^^^^^

A dump changes the plan that follows it, so the planner builds the plan in passes.
Each pass forecasts the plan, reserves dumps and builds the plan again:

* A pass reserves a dump at the first crossing the forecast reaches. Where that dump
  overlaps nothing already on the timeline and has no fixed firing attitude, the pass
  goes on to the next crossing, found with the wheels unloaded at the dump before it,
  and reserves a dump there as well. A dump that overlaps an entry on the timeline, or
  that fires at a fixed attitude, is the last the pass reserves, because the work it
  displaces is placed again before later crossings are forecast. The plan is then
  built again once, from the first of these dumps.
* When the plan is built again, the planner keeps the science placed before the dump
  as it is and plans on from there with the dumps reserved so far. The next pass
  places from the first slew start that the pass before it let go, since nothing
  before that time has changed.
* The science after a dump moves a little when the plan is built with the dump. The
  next pass therefore checks the dumps against the plan as built, and replaces any
  dump that no longer answers its forecast.
* A dump found earlier than one already reserved replaces it and those after it.
* A plan reserves fifty dumps at most.

The passes share the spans of the timeline integrated so far. Each span is keyed on
its times, its attitude or slew, and the momentum it starts from. A pass therefore
integrates only from the dump it reserves onwards, and the plan before that dump is
read back.

Without thrusters the plan stands, and the log says where the forecast passes the
capacity. With thrusters, the log says where the forecast still reaches the capacity,
if it does.

Body momentum during slews
^^^^^^^^^^^^^^^^^^^^^^^^^^

``slew_momentum_enabled`` counts the momentum the body has while it slews. Where
it is set, the forecast checks what the wheels hold along each slew against the
capacity. A slew in which the wheels would reach the capacity is flown slower, at the
next of ``slew_rate_fractions``, and the plan is built again. At the slowest
fraction, a dump goes before the observation where its slew fits from empty wheels,
and the observation is left out where it does not (see :doc:`momentum`, Slews).

Observation sequences
---------------------

Some observations are a fixed series of steps instead of one pointing held for a
time. An example is a reference star, then the target, then the reference again,
each for its own duration and perhaps with its own instrument, with calibration steps
that take time but collect no science.

A :class:`~conops.targets.ObservationSequence` on a
:class:`~conops.targets.Pointing` lists the steps. Each step is a ``SequenceStep``
with:

* a name;
* a duration;
* an optional pointing and instrument;
* whether it collects science;
* whether it pays the setup budget;
* an optional ``roll_offset_deg`` on top of the target's own roll;
* whether it is a thruster momentum dump (``momentum_dump``).

A ``momentum_dump`` step places a dump at a fixed point inside a visit. The
spacecraft holds the step's pointing for the step's duration, and when the step
ends the wheels are left with the residual fraction that
``stored_momentum.thruster_dump`` configures (see :doc:`momentum`). The step must
have ``science`` set to false, and it is recorded as a calibration step whose plan
entry also has ``desaturation`` set. Dispatch, the planned executor and the
planners' momentum forecast all unload at the step's end, so a planner counts the
dump when it decides whether another one is needed. A step that is cut short
unloads nothing, and so does a step in a configuration without ``thruster_dump``.

``visits`` says how many times the sequence is wanted. A sequence target's snapshot
is one visit's science, no more and no less, and its exposure is its visits' science
unless given.

Sequences in dispatch
^^^^^^^^^^^^^^^^^^^^^

Dispatch observes a visit step by step:

* The target is selected as any other target is. The time it needs counts the visit's
  calibration, the slews between steps that point elsewhere, and any step setup.
* The first step is the observation admitted, and it pays the payload's setup.
* When a step's time is up, the next step starts at once. A real slew is flown where
  the next step points elsewhere. The step pays no setup unless it asks for it.
  Cleanup and handoff come after the last step only.
* A step at the pointing of the step before keeps the power-optimal roll found there,
  as the planners do. Its roll offset is therefore a roll-only slew, and the same
  offset leaves the attitude where it is.
* Nothing is inserted inside a visit. A Target of Opportunity waits for the visit to
  end.

A step that cannot be observed cuts the visit short. This happens when the step's
pointing is not visible throughout, when its attitude or slew is constrained, or
when a ground pass falls in it. Any other termination of a step cuts the visit short
too. The cut is recorded on the target, which is revisited for the rest from its
first step.

Each step is its own plan entry. The entry has the target's obsid and its ``step``
name, and a calibration step's entry has ``calibration`` set. The target is credited
the science steps' collection and, separately, the calibration time. Calibration
steps generate housekeeping data but no science data, including no fixed science
readout amount.

Sequences in the planners
^^^^^^^^^^^^^^^^^^^^^^^^^

The planners place a visit as one block of steps.

The priority-first scheduler builds the chain of steps from a candidate start:

* The first step's collection begins after the slew in and the setup that follows
  it.
* Each later step follows a slew where it points elsewhere, and the setup budget
  where it asks for it.
* Cleanup and handoff come after the last step.
* Every step must be visible and allowed throughout, and every slew between steps
  must be allowed. Otherwise the start is tried later.

The visit fits before the next activity or is not placed at all. The slew to that
activity leaves from the last step's attitude. A visit that would run past the end of
the horizon is not placed, and nothing of it is checked beyond the horizon, which can
end with the ephemeris.

The plan lists the steps as entries. Each entry is in its step's instrument modes and
has the target's own timing where the target has one. The recorder ledger counts the
science steps' data, and the battery ledger counts the slews and holds of every step.

Local search moves a visit as one block. CP-SAT models a visit as one task. The
task's length includes the calibration, the slews between steps (pointing elsewhere
or rolling at the same pointing) and any step setup. The task arrives at the first
step's attitude and leaves from the last step's.

A rolling run credits each executed step to its target, as science or calibration,
and ``DITL`` commands the steps as it commands any science entries. Each planned step
has the same ``visit_begin`` time, so rolling replans keep every remaining step
once the visit is committed. An urgent ToO waits for that visit to finish before it
can begin.

Timed requests in dispatch
--------------------------

Dispatch looks ahead to requests with a deadline, so that it does not start an
observation that makes one of them miss its deadline. A request with an
``earliest_start`` cannot be selected before it, and one with a ``deadline`` must
begin collecting by it.

Dispatch keeps time for each such request from its latest start. The latest start is
worked out as follows:

* It is the request's deadline less a dispatch step, a worst-case slew and the
  request's setup.
* It is no earlier than the request's opening, which is the first visibility from its
  earliest start.
* Where the request is not visible at its latest start, dispatch keeps time from the
  latest earlier time at which the request is visible for what it must collect, which
  is a whole visit or its minimum snapshot. Where there is no such time, dispatch
  keeps time from the request's first visibility after.

Dispatch then shortens or passes over candidates to keep that time:

* When a request ranked above a candidate must start before the candidate's snapshot
  would end, the snapshot ends there instead, so a long observation does not make the
  request miss its deadline. The request is then selected and slews from there.
* A request ranked below the candidate ends the snapshot the same way where the
  candidate still meets its own deadline after it. That is the case when the
  candidate has no deadline, or when the candidate's own latest start is at or after
  the request's start plus a slew, the request's overheads and what the request must
  collect. Two timed requests that both fit are therefore taken in order of their
  deadlines, whatever their merits, and a candidate that cannot wait keeps its place
  by merit.
* Once such a request's start has come, a candidate that can wait for the request is
  passed over for it while the request is selectable.
* A candidate whose minimum snapshot does not fit before the request's start is
  passed over, for a shorter candidate or, if none fits, for nothing.

These rules have the following consequences:

* A request with slack lets the observation before it run on until its slack is used.
* Dispatch keeps no time for a request with no deadline. Such a request competes by
  merit once it is open, and gives way to any timed request.
* An exposure need not be split into short snapshots to leave room for a timed
  request, and a timed request needs no slack beyond its slew and setup.

A request that must start at its opening, slack or not, says so with
``protect_opening`` (``queue.add(..., protect_opening=True)``). Dispatch then keeps
time for it from its opening, as it does for a request with no slack.

Dispatch selects a request when its window opens, so its collection begins one slew
and its setup after the opening. A request that has to be collecting when its window
opens says so with ``collect_at_opening``
(``queue.add(..., collect_at_opening=True)``). The opening is the request's
``earliest_start``, the start of its visit window, or its group's ``window_start``
where that is later. Dispatch then does the following:

* It keeps time for the request from its opening less the slew allowance and the
  request's setup. The slew allowance is the longest slew the ACS configuration
  allows plus one dispatch step, the same allowance used for a request with a
  deadline. From that time until the request's setup would have to begin, a
  candidate that gives way to the request under the rules above is selected only
  where its minimum snapshot ends in time for the request.
* An observation that gives way to the request ends on the last dispatch step from
  which the request can still be collecting at its opening. Dispatch estimates the
  slew from that observation's own attitude to the request with the estimator it
  ranks candidates with, and adds one dispatch step and the request's setup. Where
  the spacecraft has thrusters it also adds the length of one dump and two steps,
  because a dump called for at the momentum planning level begins when the
  observation ends (see :doc:`momentum`). The observation never ends earlier than
  the slew allowance and that dump require. It ends at that earliest time where
  dispatch has no estimate, which is the case for a moving target. Where a dump is
  fired at a fixed attitude it ends when the slew allowance requires, because the
  slew to the request would then start from the firing attitude.
* It selects the request on the last step from which the slew, estimated from the
  attitude the spacecraft then holds, and the setup finish by the opening. Between
  the end of the observation before and that step the spacecraft is idle for less
  than two steps where the estimate is used, and for the difference between the
  slew allowance and the slew that is flown where it is not.
* The request arrives up to one step before the opening and waits there. Its
  collection begins at the opening, and the plan entry's ``collection_begin`` is the
  opening.
* The request has to be visible from the time its setup begins and through its
  observation from the opening. It does not have to be visible when it is selected
  or while the spacecraft slews to it, and the slew is not delayed until it is. The
  slew is still checked against the attitude constraints that apply to slewing. A
  request that is not visible when its setup would begin is selected when it
  becomes visible, and collects when it is ready.
* A request whose lead has already passed when dispatch first considers it is selected
  at once and collects when it is ready.

A request with ``collect_at_opening`` can set its ``deadline`` equal to its opening.

The planning schedulers reserve the opening of a request with ``collect_at_opening``
before they place other science, in a planned run and at each replan of a rolling
run. The planner places one snapshot of the request so that its collection begins at
its ``earliest_start``, or as soon after it as the activities and contacts already
reserved allow, and every planner kind then plans the other science around that
snapshot. An observation placed before it ends on the last step from which the slew
from its own attitude and the request's setup still finish by the opening, so a
shorter slew to the request leaves more time for the observation before it. The rest
of the request's exposure is placed with the other science by merit. The opening is
reserved for a request whose ``earliest_start`` lies after the start of the plan and
that has not collected yet. For a request with visit windows the planner reserves one
visit in each window that opens after the start of the plan and has no visit yet, in
the order of the windows, and each of those visits begins collecting when its window
opens. A visit whose window was already open when the plan began, or that could not
be placed in this step, is placed with the other science, anywhere in its window.
Where the request is in an observation group whose ``window_start`` is later than
the request's own ``earliest_start`` or the start of its visit window, or the request
has no earliest start of its own, the opening the planner reserves is the group's
``window_start``, as in dispatch. A request in a consecutive group
is placed as it is without the setting, and a request without the setting is placed
by merit, which can put it after an observation of higher merit that covers its
opening. The ``mip_only`` planner selects each observation in whole slots
(``slot_seconds``) and then decodes it lengthened to the step on which the slew to
the request has to start.

Where dispatch may take a thruster dump before an observation
(``thruster_dump.before_observation`` or ``before_every_slew``, see :doc:`momentum`),
the time kept before the opening also covers one dump and the two steps on which the
dump begins and the request is selected again. The request is then selected that much
earlier. A dump with a fixed firing attitude (``thruster_dump.attitude``) is preceded
by a slew to that attitude, and the slew to the request then starts from it. For such
a dump the time kept also covers the slew to the firing attitude, and the step on
which the request is selected allows for that slew and for the slew from the firing
attitude to the request. Dispatch estimates neither slew when it selects the request,
so it takes each at the longest slew the ACS configuration allows. Where no dump is
taken, or a slew is shorter than the time allowed for it, the request reaches its
target early and waits there until the opening.
The planners place a request's collection at its opening already, so the setting
changes nothing in a planned or rolling run.

The ranking is by base merit, with any allocation bonus. A request's dynamic terms
are not known before it opens. Targets of opportunity join the queue when they are
submitted, so nothing is shortened ahead of them.

The log says when a snapshot was shortened and how many candidates were passed over.

Planning within the battery
---------------------------

Every scheduler keeps the battery above its planning level. The level is
``battery.planning_level``, a fraction of full (see :doc:`configuration`). By default
it is the depth-of-discharge floor, ``1 - max_depth_of_discharge``, so no plan takes
the battery past the discharge it is allowed. Set it higher to keep margin, or to
``None`` to plan without regard to the battery. ``DITL`` does not charge on its own
while executing a plan, so the plan includes its own charging.

The battery is the second consumable on :class:`~conops.schedulers.ConsumableLedger`.
The ledger holds it as the *deficit*: the energy below full, in watt-hours. Data on
the recorder only comes off during a contact, but energy comes back whenever the
panels are lit, whatever the spacecraft is doing.
:class:`~conops.schedulers.BatteryLedger` therefore orders a segment's additions in
time and walks them step by step, as the simulation drains and charges the battery.
Every span is counted at the attitude the spacecraft holds through it:

* A slew draws ``SLEWING`` power and generates along its path.
* A science snapshot draws ``SCIENCE`` power. It generates at its attitude and the
  power-optimal roll the scheduler gives it, which the simulation flies.
* A contact draws ``PASS`` power from the start of its slew, which ACS runs in
  ``PASS`` mode, and generates along its tracking profile. It then draws ``SLEWING``
  power until the spacecraft is at rest after it.
* A charge draws ``CHARGING`` power and generates at the charging attitude.
* Idle time draws the idle power and generates at the attitude the activity before it
  leaves the spacecraft in.
* A panel on a finite solar-array drive is modelled as the simulation models
  it. It tracks the Sun in the modes its control lists and holds its angle in the
  rest. Each activity is therefore counted at the drive angles the plan reaches it
  with, and a plan's charges take the charging attitude for those angles. A rolling
  replan starts from where the drive is. The committed activities are flown as ACS
  flies them, slews and the idle time between and after them included, until the plan
  takes over.
* The deficit never falls below zero. A surplus before a draw is lost, as a full
  battery wastes what its panels make.
* Generation is not counted past ``planning_recharge_level``, so a plan never assumes
  the battery above it. A deficit already below that floor is left where it is until
  something draws.
* The segments start at each sunrise, and the plan is checked at every segment's
  peak.

The scheduler first evaluates the whole horizon without new charging manoeuvres.
If passive generation and the available battery keep it above the planning level,
it adds no charge, including during long sunlit idle gaps. A battery that is full
now can still require a charge for a later deficit, because the decision uses future
loads as well as the initial state of charge.

Where charging is needed, the scheduler builds geometry-feasible candidates in
sunlit idle gaps. For each it checks the actual ingress, the reconnected successor's
slew, IDLE generation before and after charging, saturation at the recharge level,
eclipse, and finite array-drive behaviour. It removes candidates whose omission
preserves battery feasibility and safe connections, then searches for shorter
holds on the simulation grid. Each accepted shorter hold is checked against the
whole horizon. This search is bounded and does not claim a globally optimal set of
manoeuvres. Explicit or committed charging entries remain reserved.

A snapshot is placed only where the resulting forecast stays within the battery
limit through the end of the horizon. Where it does not, the scheduler can try the
snapshot later in the gap, leaving time to charge first. The snapshot is never
shortened to fit. A schedule that remains infeasible is still rejected. The finished
plan includes the retained charges as ``CHARGE`` entries, which ``DITL`` executes and
:meth:`~conops.ditl.DITL.validate_plan_matches_execution` checks.

The ledger is the simulation's own arithmetic at the attitudes the simulation flies,
so a plan it accepts keeps the battery above the level when executed. What that means
for a plan depends on the spacecraft:

* A spacecraft whose panels generate more than observing draws, such as one with a
  side-mounted array rolled towards the Sun, needs no discretionary charge when
  passive generation suffices.
* A spacecraft whose panels only generate when pointing at the Sun reserves the
  necessary charges in idle sunlit time. It leaves out science that would take the battery below
  its planning level in the eclipse after it. It is then the lowest-merit science that waits,
  as with the recorder.

The other schedulers use the same accounting. Local search decodes its sequences
through the same check. :class:`~conops.ditl.RollingHorizonDITL` starts each plan
from the battery the committed activities, charges included, leave by the time the
plan takes over. CP-SAT has the battery in its model (see `Optimizing plans with
CP-SAT`_).

The queue and sequential schedulers
-----------------------------------

:class:`~conops.schedulers.QueueScheduler` builds a plan by asking a target queue
(:class:`~conops.targets.TargetQueue`) for one target after another without
simulating the spacecraft, and :class:`~conops.schedulers.SequentialScheduler` takes
the first target in list order that fits at each time. Neither can be selected in the
``scheduler`` section of a configuration, so both are constructed directly.

Both time each slew with the slew model the planners use
(:class:`~conops.schedulers.context.SchedulingContext`), from the attitude of the
previous entry and at the time the slew begins. The planned time is therefore the
time of the slew that :class:`~conops.ditl.ditl.DITL` flies. It includes both legs of
a ``SUN_LINE_TWO_LEG`` slew, the blend at the waypoint when
``stop_at_slew_waypoint`` is False, a change of roll with no change of pointing, and
the settle. The first slew of a ``SequentialScheduler`` plan is still a fixed 180 s,
because that plan has no starting attitude, and a ``QueueScheduler`` plan starts from
the attitude (0, 0, 0).

Several of the queue's rules depend on what has been observed and when, which
dispatch reports to the queue during a run. ``QueueScheduler`` keeps the same record
while it builds the plan:

* It subtracts the collection of each entry from the target's exposure. A target with
  at least its minimum snapshot left is offered again, so a long request is planned as
  several snapshots, and a request with ``observe_after`` is planned once the requests
  it follows have used their exposure.
* It gives the queue the end of the plan (``TargetQueue.plan_end``). The queue ends
  each selection by then, cleanup included, so the exposure charged is the collection
  that is in the plan, and it passes over a target whose minimum snapshot does not
  fit before the end of the plan.
* It reports the end of each entry's collection to the queue, so a request with
  ``wait_after`` on a request or a category is held until the wait has passed. This
  scheduler places no scheduled activities, so a wait after an activity never applies.
* When the queue selects nothing, it moves to the next dispatch step and asks again
  for as long as a target with exposure left can still be selected. A request whose
  window opens later, or whose wait has not passed, is planned when it can be
  selected.
* A request with ``collect_at_opening`` is selected on the last step from which its
  slew and setup end by the opening, and the ``collection_begin`` of its entry is the
  opening. The queue counts its minimum snapshot from the opening, so the request is
  passed over when less than the minimum is left between the opening and the end of
  the plan. The observation before it ends when the slew from its own attitude to the
  request has to begin (see `Timed requests in dispatch`_).

Limitations
-----------

* Urgency is evaluated once, at the start of the horizon, when the plan is built.
  Deadlines are kept as constraints. Local search and CP-SAT also prefer earlier
  deadline science between equal-valued plans, and discount a late start only with an
  explicit positive ``earliness_weight``.
* Cadence is a minimum spacing. A visit before its cadence is due is never planned,
  and dispatch does not select one either. Spreading many visits through the day
  also leaves the scheduler more, smaller gaps to search, which lengthens planning.
* The priority-first scheduler is greedy. Apart from moving a snapshot later to make
  room before it, placements are never revisited. If a flexible, high-merit request
  is placed first, it can take the only slot a lower-merit request with a short
  window could use, and that request goes unplaced. Urgency avoids this when it
  raises the short-window request above the flexible one, so it is placed first.
  Local search can also recover it (see below).

Improving plans by local search
-------------------------------

Placing requests in priority order leaves gaps: a high-priority snapshot placed
early can strand time around it that nothing else fits into.
:class:`~conops.schedulers.LocalSearchScheduler` builds the priority-first plan and
then improves it.

The search works on the *order* of the plan's science snapshots. A decoder turns an
order into a timeline by placing each snapshot at the earliest time it fits after the
one before, with every check described above, so every plan it considers executes as
planned. Each snapshot starts out tied to the time and length the priority-first plan
gave it, so the starting point is that plan. The search then tries:

* **inserting** a snapshot of a request that still has exposure to place;
* **replacing** a snapshot with one of another request that still has exposure to
  place, which frees time that only a different target can use, such as the time the
  spacecraft would otherwise spend waiting on a hidden target until it rises;
* **releasing** a snapshot from its earlier time and length, letting it move earlier
  and run to its full ``ss_max``;
* **removing** a snapshot;
* **swapping** two nearby snapshots, or **moving** one a few positions.

A change is kept when it is no worse than the current plan, or no worse than the plan
of ``history_length`` evaluated changes ago. This rule is late-acceptance hill
climbing, and it lets the search cross plateaus. A proposal that changes nothing
consumes the original attempt budget without advancing or skipping a history slot.
The best plan found is returned, and it is never worse than the priority-first plan.

The objective is science time weighted by dynamic merit. It is scored as follows:

* Each snapshot's urgency uses its own visit deadline and visibility window at its
  planned slew start.
* Each snapshot's completion deficit uses the program shares delivered before it.
* The value a request has at the start of the horizon is an initial ordering
  estimate.
* Equal-valued plans prefer earlier science.
* An explicit positive ``earliness_weight`` applies an additional late-start
  discount.

For a windowed visit, the optional deadline discount uses the ``visit`` index stored
on that observation's plan entry, including the group's window limits. Rescoring an
earlier timeline therefore uses the same window as exact decoding, whichever visit
the request is currently trying to place. Sequence blocks and every exported step
retain that same visit index. Scoring does not change placement state.

Cadence visits keep their spacing, from each other and from locked visits. Each plan
entry's ``merit`` is the value its snapshot has where it is placed, as in the
priority-first scheduler.

.. code-block:: python

   from conops import LocalSearchScheduler

   scheduler = LocalSearchScheduler(config, targets, begin, end, time_limit=30.0)
   plan = scheduler.schedule()
   print(scheduler.initial_score, "->", scheduler.score, f"after {scheduler.iterations} changes")

``LocalSearchScheduler`` takes the same arguments as ``PriorityScheduler``, plus:

* ``start_plan``: a plan to start from where it scores higher than the priority-first
  plan, such as the plan a dispatch run of the same requests executed. Its science
  entries are decoded in time order, each at its own start, with a visit's steps
  decoded as one. An entry that cannot be placed at its start is left out. The search
  then improves on the better of the two starts, so the plan returned scores at least
  as well as either. CP-SAT takes ``start_plan`` the same way, with each chunk's hint
  coming from it where it is the better start.
* ``additional_start_plans``: other plans to decode as independent starting
  contenders before searching. Each is checked against the current state with
  separate activity, recorder and battery reservations. ``seed_score`` continues
  to describe the primary ``start_plan``, and ``start_score`` describes the selected
  decoded start.
* ``time_limit``: seconds of search after the priority-first plan is built
  (default 10).
* ``max_iterations``: changes to try at most. A run limited only by time depends on
  machine speed, so set ``max_iterations`` (and ``seed``) for reproducible plans.
* ``seed``: random seed, defaulting to the configuration's.
* ``neighborhood``: how many positions apart a swap or move can be (default 3).
* ``history_length``: length of the late-acceptance history (default 50).
* ``earliness_weight``: optional fraction of a deadline request's value lost if it
  starts at its deadline instead of at the start of the horizon, or at its earliest
  start if that is later (default 0). Valid science keeps its full value by default,
  and equal-valued plans prefer earlier deadline science, then earlier science
  overall. Set a positive value only when delay should reduce science value. It must
  be at most 1, and values below 1 keep a late snapshot worth more than none.

Ground passes and locked entries stay where the priority-first plan put them.

``scheduler.search_iterations`` and ``scheduler.search_limits`` record every
local-search pass in the latest ``schedule()`` call, including momentum replans.
An ending is ``"iteration budget"``, ``"wall clock"`` or ``"disabled"`` (zero
time or zero requested changes). The scalar ``iterations`` reports only the
last pass, so it cannot establish that all earlier passes completed their budgets.
These diagnostics also cover CP-SAT's optional local-search polishing.

Local search has two limitations. By default nothing is rewarded for starting early
beyond the preference between equal-valued plans, and the optional ``earliness_weight``
discount applies only to requests with a deadline. Each change is decoded from the
point it touches, so a search of a
few thousand changes takes tens of seconds for a day with a few hundred targets.

The notebook ``examples/Local_Search_Scheduler_Example.ipynb`` compares the two schedulers
on a one-day plan, as the number of changes grows, and in rolling-horizon runs.

Optimizing plans with CP-SAT
----------------------------

:class:`~conops.schedulers.CpSatScheduler` builds plans with the CP-SAT constraint solver
from Google's OR-Tools, which is an optional dependency (see :doc:`installation`). It
optimizes the same objective as local search, but chooses which snapshots to observe
and in what order by solving a constraint model rather than by trying changes one at
a time.

The scheduler first builds the priority-first plan. It then divides the horizon into
chunks and asks CP-SAT, one chunk after another, for a better choice and order of
snapshots than the plan has there. The solver's model is an approximation of the
spacecraft, so every answer is decoded with the scheduler's exact checks, as in local
search, and is kept only if the decoded plan scores at least as well as the plan the
scheduler already had. The subsections below describe each part in turn.

Chunks and candidates
^^^^^^^^^^^^^^^^^^^^^

The horizon advances in consecutive ``chunk`` lengths (an hour and a half by default). The plan
the scheduler holds at any moment is called the incumbent here. It starts as the
priority-first plan, or as a decoded seed that scores higher (see `Starting from other
plans`_). While one chunk is
solved, the part of the incumbent that comes after the chunk, its continuation, is left
unchanged.

Each chunk is solved against the incumbent as it then stands. After a chunk is kept,
every snapshot of the incumbent is released where the decoder placed it, so the
snapshots of the next chunk, its continuation, the time the model may use and the
solver's hint all come from the current plan. A kept chunk that places more science
than the plan had moves the plan after it later, and the chunks after it are bounded
by where that plan now is.

A request with a cadence has one further bound. A visit placed in a chunk ends at
least a cadence before that request's next visit in the continuation. Without this
bound the decoder would have to move that next visit later to keep the cadence, and
every snapshot after it with it.

A chunk's model may also use up to one further chunk of empty time, where there is some
before the unchanged incumbent continuation. This look-ahead lets a flexible
observation move to after an observation whose visibility window is closing, so that
the plan fits both visits instead of keeping the flexible one first. The look-ahead
adds no solver budget, and the exact whole-horizon comparison described under
`Decoding and accepting a chunk`_ must still accept the proposal before it replaces
the incumbent. The model limits how late a snapshot may start, so a snapshot may finish
after the model's latest permitted start.

For each chunk the scheduler builds a list of candidates. A candidate is one snapshot
of a request in one of its visibility windows. A window gets as many candidates of a
request as the request's exposure needs and the window holds. Each candidate is
optional: the solver decides whether to take it, and for a candidate it takes, its
arrival time and a collection length between the request's ``ss_min`` and ``ss_max``.

What the model contains
^^^^^^^^^^^^^^^^^^^^^^^

CP-SAT chooses candidates and their order under these rules:

* A circuit through the chosen candidates fixes the order.
* Each slew starts on the first simulation step after the task before it ends, and
  once its target is visible. Each snapshot finishes within its window.
* Collection starts no earlier than the request's ``earliest_start`` and by its
  ``deadline``. The slew may start before the earliest start.
* Ground passes are fixed tasks, and snapshots must leave room to slew to them.
* A request's snapshots never add up to more than its remaining exposure.
* A cadence target's visits are at least its cadence apart, and the first of them
  comes at least its cadence after the target's last visit.
* The recorder stays below its planning limit (see `Planning within the recorder`_).
  The rules for this are given next.

The recorder is modelled in the segments between contacts that the recorder section
describes:

* Each candidate's data goes on the recorder in the segment where its collection
  starts. The data is the candidate's rate for the length of its collection, plus its
  fixed amount, at the observed target's rates. It is rounded up to whole kilobits so
  that the model never counts less than the ledger does.
* Each segment's volume is what entered the segment after its contact, plus
  housekeeping and the science already planned there, plus the chunk's candidates.
* What a contact cannot remove stays on the recorder in the next segment.
* Every segment from the chunk's own to the end of the horizon is kept within the
  limit. A candidate is therefore traded against the room it takes from everything
  planned after it.

The objective is dynamic-merit-weighted science. Two of the merit terms change with
time and are treated differently:

* Urgency follows the model's variable for the step at which the chosen candidate's
  slew starts, using the same closing-time function as dispatch.
* Completion deficit is estimated at the chunk's start, then evaluated again during
  exact decoding.

Configured earliness discounts and allocation bonuses (see `Long-range allocation`_)
also apply to the time-dependent urgency contribution. Calibration contributes no
science value.

CP-SAT's native model works in integers, so it rounds urgency fractions conservatively
at the steps it decides on, normally to one part in a million. On an exceptionally
long horizon the scheduler reduces that scale to keep the integer products in range.
The rounding does not reach the plan. Exact decoding evaluates the same urgency
function at full floating-point precision before plans are compared, and the exported
entry's ``merit`` records that unrounded value, including the allocation factor that
applies.

The battery in the model
^^^^^^^^^^^^^^^^^^^^^^^^

Where the battery limits the plan (see `Planning within the battery`_), the battery is
in the model too. The model divides time into runs: the horizon, from the run the chunk
starts in to the horizon's end, is cut into alternating sunlit and eclipse runs.

Each candidate belongs to the run its arrival falls in. Where the candidate's range of
possible arrival times lies within one run, it is placed in that run directly. Where the
range spans several runs, the model has a boolean for each run that says whether the
candidate is in it.

A candidate adds energy to its run as follows:

* For its collection and overhead it adds its net power less the run's idle power. Its
  net power is its mode's draw less what its panels generate at its power-optimal roll.
* It adds a typical slew in, at the slewing power.
* The part of the candidate that spills past the end of its run is counted in each run
  after it, for the seconds of the candidate that run holds.

A run's energy is then its idle power for its whole length, plus what the candidates
and the already planned activities change. Idle power charges the battery in sunlight,
at the charging attitude, and draws from it in eclipse.

Each run starts with the battery deficit the run before it ended with. The deficit entering
a run is bounded below by the previous run's deficit, by zero, and by the smaller of
the recharge floor and the deficit entering the run. Every run's end must stay within
the limit.

In an eclipse run everything draws, so the run's end is its peak. In a sunlit run the
deficit can rise and fall within the run, and the model, being linear, cannot follow
that. The decoder walks the plan exactly and so has the last word: a chunk whose
solution does not hold up keeps the incumbent's snapshots. The incumbent is hinted
into the run variables and the variables for the deficit entering each run, so the solver starts from a feasible
solution.

Decoding and accepting a chunk
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The incumbent's snapshots in each chunk are the solver's starting hint. They
are adjusted where the model's approximate slews need it, so the solver starts from a
feasible solution. Each chunk finishes before the incumbent's next slew and
leaves to the incumbent the exposure it collects later, so the rest of the incumbent
can always follow whatever the solver chooses.

A new snapshot placed before a fixed block, such as a pass or an activity, ends by the
last simulation step from which that block is still reached, because the scheduler
starts the slew into the block on a step.

The model approximates slews in two ways. Each target's roll is chosen before solving.
With a thermal settling table, each slew settles for the change it makes to the Sun's
direction in the body frame, with the Sun where it is at the chunk's origin. Because of
these approximations, each chunk's order is decoded with the scheduler's exact checks,
as in local search.

The decoded order is kept if, followed by the rest of the incumbent, it scores higher
than the incumbent does from the same point. It is also kept where the two score the
same and its science is no later, comparing deadline science first and then all
science. Otherwise, or if the solver found no solution in its time, the incumbent's
snapshots for the chunk are kept. Where the decoded order has a snapshot shorter than
``ss_min`` whose full snapshot the decoder could not place after it, the order is
decoded once more without that short snapshot, and that decoding is the one compared.
The next chunk is solved from where the kept
snapshots leave the spacecraft. Every plan therefore executes as planned and is never
worse than the priority-first plan. ``solver_chunks_used`` shows which chunks kept the
solver's snapshots.

The exact decoding also applies the rules the model leaves out:

* visits stay a cadence clear of locked visits of the same target;
* ``slew_before_visible`` lets a slew start before its target rises;
* each plan entry's ``merit`` is the value its snapshot has where it is placed.

Starting from other plans
^^^^^^^^^^^^^^^^^^^^^^^^^

``CpSatScheduler`` accepts the ``start_plan`` and ``additional_start_plans`` arguments
of ``LocalSearchScheduler`` (see `Improving plans by local search`_). Such a plan is
called a seed below.

The priority-first start and the supplied seeds are decoded independently, each with
its own reservations for sliding activities. A seed's activity times apply only while
that seed is evaluated, and they are kept only if the seed wins the starting-plan
comparison. A losing seed cannot move a mandatory block into the priority-first
science. Locked entries are copied when planning begins, so recomputing the slew into
one (its ingress) preserves the caller's plan and its collection windows.

When a dispatch seed decodes to a better starting plan, that decoded plan is the
incumbent for chunk hints and comparisons. While a chunk is solved, the recorder and
the battery must keep room for the observations the incumbent places later. Those
reservations come from the incumbent's continuation, decoded from the current prefix
(the plan accepted so far), rather than from the priority-first timeline, which is
unrelated to the seed.

* Recorder reservations are kept separately for each store. They include the actual
  shortened collection, sequence calibration data, and contact ingress changes. They
  subtract the old current-chunk prefix, so that the optional candidates that may
  replace it are not counted twice.
* Battery reservations use the continuation's actual blocks and drive history.
* A snapshot that exact decoding cannot place contributes no fixed science load.

An accepted chunk invalidates the old continuation, which is decoded again from the new
prefix before the next chunk.

Using the CP-SAT scheduler
^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   from conops import CpSatScheduler

   scheduler = CpSatScheduler(config, targets, begin, end, solver_time_limit=20.0)
   plan = scheduler.schedule()
   print(scheduler.solver_statuses, scheduler.initial_score, "->", scheduler.score)

``CpSatScheduler`` takes the arguments of ``LocalSearchScheduler``, plus:

* ``solver_time_limit``: seconds CP-SAT may search, shared across the chunks
  (default 20);
* ``solver_deterministic_time``: units of CP-SAT's deterministic time the search may
  take, shared across the chunks. With this limit the search ends at the same point
  every run, whatever the machine's speed. The wall-clock limit still applies. Set
  it, with ``workers`` 1 and ``seed``, for runs that repeat exactly;
* ``chunk``: length of each chunk (default an hour and a half). The search budget is
  shared across the chunks, so shorter chunks each get less of it;
* ``workers``: CP-SAT search workers (default 8). With several workers CP-SAT runs
  tree searches and neighbourhood searches side by side. With one worker it runs a
  single tree search, which seldom improves on the hint within a chunk's budget, so
  the scheduler sets the search up differently: it branches on the values of the best
  solution found so far, and a chunk whose model has no delivered-share terms is
  searched by neighbourhood searches only, run in turn in a fixed order so that the
  search still repeats exactly. Such a chunk does not report ``OPTIMAL``;
* ``local_search_first``: run the local search before the chunks are solved, not
  after (default ``False``). The local search runs for ``time_limit`` seconds or
  ``max_iterations`` changes from the priority-first plan, and the chunks are then
  solved from the searched plan, which is their hint and the plan each chunk has to
  match or beat. With the default order the chunks start from the priority-first
  plan and the local search follows them;
* ``max_candidates``: candidates per chunk at most (default 40), those of the
  incumbent first, then in priority order. A chunk's model grows with the square of
  its candidates, and a search of a few seconds improves a small model more than a
  large one, so raise it together with ``solver_time_limit``.

``time_limit`` defaults to 0 here; set it to spend that many seconds improving the
solver's plan by local search afterwards. The plan's metadata records
``"scheduler": "cp_sat"``, and ``solver_score`` and ``solver_seconds`` give the score
and time of the solver's plan before any local search.

CP-SAT solver diagnostics
^^^^^^^^^^^^^^^^^^^^^^^^^

After ``schedule()``, three lists describe the chunks, with one value per chunk:

* ``solver_statuses`` is CP-SAT's status for each chunk.
* ``solver_chunks_used`` says whether the solver's snapshots were kept over the
  incumbent's.
* ``solver_limits`` says what ended each chunk's search: ``"optimal"``,
  ``"deterministic budget"``, ``"wall clock"``, or ``"solver"`` where the solver ended
  the search itself. A chunk answered from a cached response is ``"reused"`` (see
  `Replan records`_).

Limit endings are inferred from the solver's counters. An unfinished search near
both limits is reported conservatively as ``"wall clock"``, so a possible
load-dependent stop is not labelled deterministic. A completed optimality or
infeasibility proof keeps its solver-proven ending even near the limits.

Where the configuration tracks stored momentum, a schedule is built in several passes
(see `Planning within the wheels`_), and these three lists describe the final momentum
pass. To check every actual solver call in the latest ``schedule()``, inspect
``solver_search_statuses`` and ``solver_search_limits``. They retain earlier passes
even if a later pass finishes optimally. Chunks that need no model contribute no
search record.

A chunk model that CP-SAT finds invalid is one the scheduler built wrong. It is a
different case from a search that ran out of time, and the scheduler does not fall
back to the incumbent for it: it raises a ``ValueError`` naming the model's
fault.

Limitations of the CP-SAT scheduler
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Chunks are solved one after another. A chunk cannot borrow time or
exposure the incumbent uses later, so improvements that would need to
rearrange several chunks at once are left to local search. The model's slews are
approximate; the exact decoding corrects them but can drop or shorten a snapshot the
solver chose. With very short limits (well under a second per chunk) the solver may
find nothing, and the plan is the one the scheduler started from.

The notebook ``examples/CP_SAT_Scheduler_Example.ipynb`` compares CP-SAT with local
search on a one-day plan, chunk by chunk, as the planning time grows, and in
rolling-horizon runs.

Placing time-bound requests first
---------------------------------

:class:`~conops.schedulers.ConstrainedFirstScheduler` is for programs that mix requests
bound to a time with consecutive groups that run unbroken for days and with requests
that can go anywhere. It builds the plan on one timeline in three steps:

1. The time-bound requests: targets with visit windows or a deadline, which includes
   Targets of Opportunity. Each goes in its window.
2. The consecutive groups. Each goes in the earliest stretch that is long enough for
   its whole run, calibration and setup included, and holds none of the science placed
   in step 1.
3. Everything else, in the time that is left.

Within a step the request with the most merit goes first, and between requests of
equal merit the one with the least room to move: the shortest visit window, or the
least time to its deadline.

``PriorityScheduler`` takes requests in order of value whatever their freedom, and
places consecutive groups before all other science. A request that can go anywhere
then takes the time a request with a window needed, where the two differ in value by
any amount. This scheduler gives the time to the request that has no other.

A request is valued at its merit alone. The urgency, completion-deficit, contiguity
and cadence weights in ``targets`` take no part in the order, and the merit each plan
entry carries is its request's. The plan is therefore built for merit-weighted
science: merit times the seconds of science collected. After
:meth:`~conops.schedulers.ConstrainedFirstScheduler.schedule`,
``merit_weighted_seconds`` holds that sum over the plan.

Windows, deadlines, time budgets, cadence spacing, the rules of observation groups
and every constraint, recorder, battery and momentum check hold as they do for
``PriorityScheduler``: the placement of each snapshot is that scheduler's.

.. code-block:: python

   from conops.schedulers import ConstrainedFirstScheduler

   scheduler = ConstrainedFirstScheduler(config, targets, begin, end)
   plan = scheduler.schedule()
   scheduler.merit_weighted_seconds / 3.6e6   # thousands of merit-hours

It takes the arguments of ``PriorityScheduler`` and has no settings of its own. In a
configuration it is ``kind: constrained_first``, for planned and rolling modes.

The order is by step before merit, with two consequences:

* A time-bound request is placed before a request with more merit that is free to go
  elsewhere. Where the plan is full, it can take time that request would have used.
* A consecutive group is placed only where its whole run is clear of time-bound
  science. In a rolling run with a horizon little longer than the group, the group
  waits for a plan whose horizon holds such a stretch.

The plan is built in one pass and nothing placed is moved, so, like
``PriorityScheduler``, it does not search for a better packing.

Placing requests by the price of time
-------------------------------------

:class:`~conops.schedulers.PriceBasedScheduler` does not decide by an order of
requests. It first finds a price for every stretch of the horizon, then builds the
plan from the prices.

**Pricing.** The horizon is cut into bins of ``price_step`` seconds, each with a price
per second, zero at first. Every request chooses for itself the placement worth most
to it: its merit times the science it would collect, less the price of the time it
would occupy.

* A visit with a window of its own, or a single snapshot with a deadline, chooses
  when to begin within the window.
* A consecutive group chooses the stretch its whole run costs least in.
* A request collected in one snapshot chooses the visible time that costs least.
* A request collected in several snapshots takes the cheapest of its visible time,
  in any amounts.

Where the requests together ask for more time than a bin has, its price rises, and
where they ask for less it falls. This is repeated ``price_iterations`` times with a
shrinking step. A request with somewhere cheaper to go moves there as a price rises;
one with nowhere else stays for as long as its merit covers the price. Time therefore
goes to the request with no other use for another time, whichever was considered
first, and a request with a window loses its time to one with more merit only where
that one has nowhere cheaper to go.

**Building the plan.** Requests are placed, with the placement checks of
``PriorityScheduler``, in this order: those the prices chose before those they left
out; among those chosen, by what each pays for its time above the cheapest time in
the horizon, in ``price_levels`` steps; then by merit. A consecutive group and a
single snapshot are placed from the start they chose, or wherever they fit where
they do not fit there.

**The bound.** ``upper_bound_seconds`` is a ceiling on the merit-weighted science any
plan can collect in the horizon under the pricing model, which leaves out the slews
between requests and the minimum length of a snapshot, and holds a request to one
time budget: its category's, or else its group's. No plan collects more, so the
difference from what a plan collects is the most that slews and a better plan
together could account for. ``prices`` holds the bin edges and the price per second
the plan was placed by, which show the stretches of the horizon requests compete for
and what a second there is worth.

.. code-block:: python

   from conops.schedulers import PriceBasedScheduler

   scheduler = PriceBasedScheduler(config, targets, begin, end)
   plan = scheduler.schedule()
   scheduler.merit_weighted_seconds / 3.6e6   # what the plan collects
   scheduler.upper_bound_seconds / 3.6e6      # the ceiling
   scheduler.prices.per_second                # merit per second, by bin

It takes the arguments of ``PriorityScheduler``, plus ``price_step`` (1800 s),
``price_iterations`` (200) and ``price_levels`` (20). In a configuration it is
``kind: price_based``, for planned and rolling modes, with those defaults. A request
is valued at its merit alone, as for ``ConstrainedFirstScheduler``.

The method is Lagrangian relaxation of the rule that one thing is observed at a
time, with a subgradient update of the prices. What it does not see:

* **Slews and snapshot packing.** The pricing model has no slews and lets a request
  of several snapshots take time in any amounts. Where it finds room for every
  request, time lost to slews and to whole snapshots not fitting is not priced, and
  the order among those requests is by merit.
* **Coarse bins.** A price holds for a whole bin. A start chosen for its price is
  taken a bin early when the plan is built, since what precedes it may end inside
  the bin before.
* **One horizon.** In a rolling run each plan is priced over its own horizon; time
  after the horizon has no price.

The plan is built in one pass after the pricing, and nothing placed is moved.

Planning on a time-expanded network
-----------------------------------

``TimeNetworkScheduler`` builds a plan and also reports how far that plan is from the
most any plan could collect. Both come from one model of the horizon, a time-expanded
network: a node is the spacecraft settled on a target at the start of a step, and from
a node the spacecraft either stays for the step, collecting the seconds of it the
target is visible, or slews to another target, arriving after the least time that slew
can take. A plan is a path through the network, so each slew is charged for the pair of
targets it is between, at the time it is made.

.. code-block:: python

   from conops.schedulers import TimeNetworkScheduler

   scheduler = TimeNetworkScheduler(config, targets, begin, end, time_limit=20.0)
   plan = scheduler.schedule()
   scheduler.merit_weighted_seconds / 3600   # what the plan collects, in merit-hours
   scheduler.upper_bound_seconds / 3600      # the ceiling on any plan
   scheduler.gap                             # at most this share could be added

It takes the arguments of ``LocalSearchScheduler``, and:

* ``price_iterations`` (150): the price updates of the ceiling's search, at most.
* ``paths`` (3): how many price shares paths are followed for, each at two sets of
  prices; 0 leaves the priority-first plan and still gives the ceiling.

In a configuration it is ``kind: time_network``, with the local-search settings. It
needs no optional package: the best path is found by dynamic programming and the
prices by a subgradient search, with NumPy alone. No mixed-integer or constraint
solver is called.

**What the network holds of a program.** What is planned is a list of tasks: a
request, or one visit of a request whose visits have windows of their own.

* Visibility, and everything on the timeline before science is placed: ground passes,
  scheduled activities, locked entries and the observations of consecutive groups.
  Nothing is collected during them, the first slew after one is from the attitude it
  leaves the spacecraft at, and a stay before one ends in time for the slew to it.
* Earliest starts and deadlines, narrowed by an observation group's window.
* Visit windows: each visit still to come is a task, at the visit's own pointing where
  it has one, begun only inside its window and collecting one visit's science. A
  visit series that has not begun has a task for each of its visits.
* Whole snapshots: a stay lasts at least the shortest snapshot with the target visible
  throughout, so a request whose shortest and longest snapshots are equal is collected
  whole or not at all. A visit of a sequence is one stay as long as its steps.
* Cadence: a target with a cadence is not entered until its wait from its last visit
  before the plan is over. The path a plan is decoded from also waits between its own
  visits; the ceiling does not.
* Each target's remaining exposure, and the time budgets of categories and observation
  groups.
* ``slew_before_visible``: where it is off, a slew starts only when its target is
  visible.

* The recorder: science fills each recorder at the rate of the task observed, and a
  contact takes off what its link allows. The level at the end of each stretch between
  contacts is a priced limit in the ceiling. A path a plan is decoded from is held to
  it as well: a stay is not begun, and is cut short, where the recorder has no room,
  so where the recorder is the limit the path takes science that generates less.
* The battery: time not spent observing is counted as charging where a sunlit run has
  a charging attitude, and observing a task adds what its instruments draw and what
  its attitude generates less than that. The deficit at the end of each sunlit and
  eclipsed run is a priced limit, in the ceiling and for the path, so the path prefers
  attitudes that light the panels where the battery is short. The path is not held to
  the limit and the network places no charges: the planner reserves a charge wherever
  its forecast needs one. Where no choice of science could take the battery to its
  limit, it is left out.

Momentum is not in the network. A thruster dump is reserved between observations
where the forecast of the stored momentum along the plan reaches its level; the plan
before the dump is kept, and the pass that follows plans on from the dump, which is a
placed block of that pass's network.

Three more rules are held by the path a plan is decoded from, and are not part of the
ceiling:

* Roll: a target is usable only at the times it can be observed at the roll the
  planner would use, where the roll it asks for is within ``max_roll_from_optimum_deg``
  of the power-optimal roll and the attitude at that roll breaks no science
  constraint.
* Groups: where a group has ``prefer_contiguous``, a path that has just observed one
  of its targets counts the others for ``group_contiguity_weight`` more when it
  chooses what is next.
* A visit series that has not begun: the later visits wait for the first, and are
  then due at the series' interval from it.

**The plan.** The best path through the network chooses targets by what the slew to
each costs from where the spacecraft is, as well as by merit. For the plan the
scheduler builds the network of the requests as the decoder has them, with each slew
timed by the planner's slew model, settle, cleanup and setup included, and each stay a
whole number of steps. It follows the best path from the start of the horizon, holding
each target to its limits, and decodes the stays with the exact placement rules of
``LocalSearchScheduler``: every snapshot is checked as that scheduler checks it, and
one that does not fit is left out. A path is followed with the prices counted in full,
in part and not at all, at the prices of the ceiling and at prices searched again on
this network. The best decoded plan is kept if it scores higher than the
priority-first plan, and local search then improves the plan kept for ``time_limit``
seconds. The plan is therefore never worse than ``PriorityScheduler``'s, and executes
as planned. ``network_plan_kept`` says which plan the search started from.

The later visits of a visit series have windows only once its first visit is placed,
so a pass that begins a series is planned around a first visit that is held. Two first
visits are tried: the one the priority-first plan places, and the one the network
chooses on a network that has every visit of the series. The pass is planned around
each and the better plan is kept, which takes about twice as long for that pass.

The ceiling, and what its gap means, are described under `How close a plan is to the
best`_.

Settling the large choices by building the plan
-----------------------------------------------

A plan of a few days has a small number of choices that decide most of what it
collects. ``PriorityScheduler`` makes each by a rule. ``SkeletonSearchScheduler``
makes each by trial: it builds the whole plan for every alternative, with the
placement checks of ``PriorityScheduler``, and keeps the plan with the most
merit-weighted science (merit times the seconds of science collected). The first plan
it builds is the rule's own, so its plan never scores lower than
``PriorityScheduler``'s.

.. code-block:: python

   from conops.schedulers import SkeletonSearchScheduler

   scheduler = SkeletonSearchScheduler(config, requests, begin, end)
   plan = scheduler.schedule()
   scheduler.merit_weighted_seconds   # what the plan collects
   scheduler.choices                  # group: begin time, or None for left out
   scheduler.fill                     # "merit", "rate", "time" or "slack"
   scheduler.left_out                 # obsids left out by the rate floor
   scheduler.held_until               # obsid: time held until
   scheduler.trials                   # every plan built, with its score

It settles four kinds of choice.

* **When each consecutive group runs, or that it does not.** A group that runs
  unbroken for days closes every visit window inside its run. By the rule the group
  waits for any window it would close, whatever the group and the visit are worth.
  The alternatives tried are: the group left out of this plan; begun at the start of
  the horizon; begun once a window it would close has passed; and begun once a window
  the plan as it stands does not meet has passed, which includes the later visits of
  a visit series the plan begins.
* **The order the plan is filled in.** ``merit``: the request of most merit, at the
  earliest time it fits, as the rule does. ``rate``: the request that collects most
  for the time it uses up from the first idle time, its wait included. ``time``: of
  the requests that can begin at the first idle time, the one of most merit, which is
  how a dispatch queue chooses. In this order a request that would leave no time for
  a visit with a window waits for that visit where the plan can then hold both, and a
  consecutive group is chosen with the other requests, so it begins where the
  observation before it ends and not at a time reserved beforehand. ``slack``: as
  ``time``, but a visit that could begin now gives way to a request with no window
  where that visit, and every other visit whose window opens within six hours, can
  still begin in its window afterwards.

  In every order but ``merit``, a request bound to a time, by a visit window or a
  deadline, that has more merit than any request bound to none is placed first, as
  by merit. A Target of Opportunity is such a request, and nothing chosen for its
  rate then takes its time.
* **Which targets to leave out for collecting too little for the time they take.**
  A target's rate is its merit times the fraction of the time it occupies that is
  science. Targets below a floor are left out and the time goes to the next by merit.
  ``floor_levels`` floors are tried, up to half the highest merit in the plan.
* **Which science to hold until a visit window it covers has passed.** For each of
  up to ``max_holds`` windows the plan does not meet, the science placed over the
  window is held until a visit in it could have ended.

The choices are settled in turn, each with the others as last settled, and the round
is repeated while it improves the plan, up to ``max_rounds`` times. A plan already
built is not built again. No more than ``max_trials`` plans are built (20 by
default); with plans left to build once the search stops improving, it is made again
from the plan filled each other way.

``fills`` gives the orders tried, the first of them first; by default all four. With
one order and ``max_trials`` of 2 the plan is filled in that order and nothing else
is searched, at twice the cost of ``PriorityScheduler``: the rule's plan is built
first for the overheads the other orders need, and is not kept unless ``merit`` is
among the orders. Such a plan can score lower than ``PriorityScheduler``'s.

Where the run goes on after the horizon, as in a rolling run, the plans are compared
on a different score. Science that expires within the horizon, a visit in its own
window or a target with a deadline, counts at its merit. Science that could as well
be collected later counts only at the least merit of any target still wanting time,
which is what the time would otherwise collect. A group or a long observation is then
not put where a visit's only window was: over a run the visit is lost and the other
is only moved. ``merit_weighted_seconds`` is still what the plan itself collects.

In a configuration it is ``kind: skeleton_search``, for planned and rolling modes,
with the default settings. What it costs and does not do:

* **Time.** Each alternative is one construction of the plan. With the defaults a
  plan takes about ten times what ``PriorityScheduler`` takes for it.
* **One choice at a time.** An improvement that needs two choices changed together,
  neither of which helps alone, is not found.
* **The rule's placements.** Within a build every request still goes at the earliest
  time it fits. A visit with a window is not placed late in its window to leave room
  before it, except by the existing step that moves a snapshot later to fit another.

Selecting the plan with a mixed-integer program
-----------------------------------------------

``MipScheduler`` chooses what to observe, and roughly when, with a time-indexed
mixed-integer program, and then builds the plan with the planner's own placement
rules. It plans in four steps.

**Selection.** The horizon is cut into slots (15 minutes by default). For each
request, or each visit of a request whose visits have windows, and each time a stay
at it could begin, the program has one binary variable for each length the stay may
have. A stay may begin at the start of any slot, at the first step it can be reached
in each stretch the target is visible for, and at the last step from which it still
fits that stretch. The lengths are all the request has left, one longest snapshot,
and what is left over after whole longest snapshots. A stay that would outlast the
stretch is offered at the whole slots the stretch still has and at the exact time it
still has. A request that may be observed in parts is also offered, at the first
start of a stretch, the exposure still missing once the stretches before it are
filled, so that an observation cut by a reserved block can be completed after the
block. Such a request is offered a shorter stay as well, which ends before the slot
in which the slew to another request has to start for that request to meet its
deadline. The program maximizes the planner's value of the science selected. Its
constraints are:

* one stay in a slot, where a stay takes the slots of its science and of the slew
  before it;
* visibility for the whole stay, clear of ground passes, scheduled activities, locked
  entries and consecutive groups already placed;
* earliest starts, deadlines and visit windows, and one stay for each visit;
* the exposure each request has left;
* the time budget of each category and observation group;
* the cadence of a target;
* the room in each recorder between contacts, from the planner's recorder ledger.

A slew depends on what is observed before it, which the program does not know when
it is written. Each stay is first given the slew that a quarter of the other targets
could reach it within (``slew_share``). The program is then solved again, up to
``refinements`` times, with the slew timed exactly for each pair of targets its last
selection put one after the other with too little time between them.

**Consecutive groups.** A consecutive group with no window of its own, not yet
begun, is a single block in a first program: it is placed whole from some slot, or
left out, together with everything else the horizon could hold. The plan is then
built with each group not begun before the time chosen for it, and a second program
selects the science around the groups. ``PriorityScheduler``'s rule, which holds a
group until every visit window it would close has passed, is used only where the
program's choice gives a plan that collects less than the rule's.
``settle_groups=False`` keeps the rule. ``group_starts`` gives the times chosen.

**Order and decoding.** The stays selected are also put in an order with shorter
slews, by a 2-opt search that keeps every stay where it can be observed. Each order
is decoded with the exact rules of ``LocalSearchScheduler``, once with every stay
held to the program's time and once packed from the start of the horizon. Slews, the
battery, the recorders, momentum and every constraint are checked there, and a
snapshot that does not fit is left out. The best decoded plan is kept where it scores
above the plan found without the program.

**Filling.** Local search then improves the plan for ``time_limit`` seconds, and the
final pass fills idle time with science the program did not select.

.. code-block:: python

   from conops.schedulers import MipScheduler

   scheduler = MipScheduler(
       config, targets, begin, end, solver="scip", solver_time_limit=60.0
   )
   plan = scheduler.schedule()
   for solution in scheduler.solutions:
       print(solution.status, solution.objective, solution.bound)

The solver is ``scip`` (the default), ``highs`` or ``cbc``, which come with OR-Tools
(``coast-sim[cpsat]``), ``gurobi`` where OR-Tools finds a licensed installation, or
``oxmip``, through the ``oxmip`` Python package. ``mip_gap`` (0.05 by default) is the
share of its bound the solver may stop within; OR-Tools gives HiGHS no gap, so it
stops at its own or at ``solver_time_limit``. ``solutions`` holds, for each program
solved, the solver's status, objective, bound, size and time, and the stays selected.

In a configuration it is ``kind: mip``, with the local-search settings and
``mip_solver``, ``mip_gap``, ``slot_seconds``, ``solver_time_limit`` and ``workers``.
What it does not do:

* **The program's bound is on its own model.** The model cuts time into slots and
  times most slews approximately, so its bound is not a ceiling on what a plan can
  collect. ``upper_bound_seconds`` is.
* **The battery and momentum are not in the program.** They are checked when the plan
  is decoded, so a selection that needs a recharge or a dump the program did not allow
  for loses the snapshots that no longer fit.
* **A group is one block.** The program does not check that a group's members are
  visible from the slot it chooses. The planner begins the group at the first time
  from then that they are.

Planning from the program alone
-------------------------------

``MipOnlyScheduler`` solves the same selection program and decodes what the solver
selected with the same exact rules, and does nothing else. It builds no
priority-first plan, searches for no ceiling and runs no local search, so most of
its planning time is the solver's. Use it where planning time matters or the horizon
is long: ``MipScheduler`` spends most of its time on a long horizon in the search
for its ceiling.

.. code-block:: python

   from datetime import timedelta

   from conops.schedulers import MipOnlyScheduler

   scheduler = MipOnlyScheduler(
       config,
       targets,
       begin,
       end,
       solver="scip",
       slot=timedelta(minutes=5),
       solver_time_limit=60.0,
   )
   plan = scheduler.schedule()
   print(scheduler.solver_statuses, scheduler.decoded_scores)

Two figures say how close the result is to the optimum of the program.
``solver_gap`` is the gap the solver reports: how far its own selection is below
its bound. ``optimality_gap`` is how far the plan placed is below the same bound,
and is the figure for the plan itself, since the plan is what the exact rules
place of the selection. The program holds each start to a slot and allows one slew
time before each stay, so its optimum is that of the slotted problem; the shorter
the slot, the closer that is to the real one.

The program takes each stay to fill whole slots, so a selected stay can end before the
target stops being visible or before the next slew has to start, and two stays of one
target can overlap. ``MipOnlyScheduler`` therefore decodes each selection a second time
with every stay lengthened to whichever comes first: the end of the stretch the target
is visible for, the start of the slew to the next reserved block, or the start of the
slew to the next stay of another target at the time the program gave that stay. Stays of
one target that follow one another within one stretch are decoded as one stay. A
lengthened stay collects no more than its request and the request's time budgets have
left. The last stay of a request may also collect what the decoder could not place of
the request's earlier stays. The decoded plan with the highest score is kept, so a
lengthening that makes a later observation miss its window is not used.

In a configuration it is ``kind: mip_only``, with ``mip_solver``, ``mip_gap``,
``slot_seconds``, ``slew_share``, ``downlink_weight``, ``solver_time_limit`` and
``workers``.

A consecutive group with no window of its own is given its start by a program of
the horizon that holds the group as one run it may place from any slot
(``settle_groups``, on unless turned off). Without it the group begins by the
planner's rule, which holds a group back from any visit window it would close,
however little those visits are worth.

``downlink_weight`` makes the program value the data the contacts of its horizon
take off each recorder. By default a recorder is a limit and nothing more, so a
program is as content to select science that adds little data while a recorder is
empty and then find the recorder full, with only science that fills it left to
select. With a weight above zero the program selects the science that fills a
recorder while there is room and a contact to empty it, and keeps the science that
adds little for when the recorder is at its limit. The weight is a share of the
median merit a unit of data carries among the tasks that fill the recorder: a
small share is enough to order the science, and a large one makes the program
prefer data to merit.

No search follows the program, so two settings decide how good the plan is:

* **The slot.** A stay begins at the start of a slot, at the first step its target
  can be reached, or at the last step it still fits. A slot much longer than the
  observations wastes time between them. Choose a slot near the length of a short
  observation, and a longer one only where the program is otherwise too large to
  solve in ``solver_time_limit``: the number of variables grows with the number of
  slots.
* **The slew allowed for.** ``slew_share`` is 0.5 here, the median slew into each
  target, where ``MipScheduler`` uses 0.25. With less time than the slews of the
  plan need, the program selects more than can be placed, and the decoder leaves
  out what does not fit.

What it gives up against ``MipScheduler``:

* **No plan to fall back on.** The result is as good as the program's selection
  decodes. A program the solver does not solve gives a plan of the fixed activities
  alone.
* **No ceiling.** Its two gaps are against the optimum of the slotted program.
  :func:`~conops.schedulers.merit_upper_bound` gives a ceiling on the real problem
  for any scheduler's plan.

Planning with CP-SAT interval models of the horizon
---------------------------------------------------

``CpSatOnlyScheduler`` selects the oxmip GPU backend when a GPU-enabled oxmip
Python package and a supported device are available. Build oxmip from its
``pyoxmip/`` directory with ``maturin develop --release --features gpu`` in the
coast-sim Python environment. Use ``cp_sat_backend="gpu"`` to require a GPU,
``"ortools"`` to use OR-Tools, or ``"oxmip"`` for oxmip's CPU constraint solver.
The same option is available in the scheduler configuration. The GPU backend
evaluates batches of candidate stay orders and checks feasible schedules against
visibility, slews, cadence, exposure, budgets, and recorder capacities. oxmip
uses its CPU solver for neighborhoods that exceed the GPU's size or integer
range.
The whole-horizon upper bound still determines the reported optimality gap.

``CpSatOnlyScheduler`` builds one order of stays over the whole horizon, improves it
a neighborhood at a time, and decodes the result with the exact placement rules.
Install ``coast-sim[cpsat]`` to use the OR-Tools backend.

.. code-block:: python

   from conops.schedulers import CpSatOnlyScheduler

   scheduler = CpSatOnlyScheduler(
       config, targets, begin, end, solver_time_limit=60.0, seed=1
   )
   plan = scheduler.schedule()
   print(scheduler.neighborhoods, scheduler.decoded_scores)

The models are interval models, not the time-indexed program of ``MipScheduler``:
time is in seconds and nothing is held to a slot.

* **Candidates.** For each task and each stretch of the horizon it is visible for,
  there is one candidate: a stay at the task in that stretch. Its science may begin
  at any second the task may be entered in, and it collects any amount between one
  shortest snapshot and all the task has left that whole snapshots add up to. A
  sequence has its set length.
* **Order and slews.** The stays kept are in one order. The slew to a stay starts on
  a simulation step, no sooner than the step after the stay before it ends, and the
  science begins no sooner than the slew between those two tasks later.
* **Limits.** Exposure, one stay for each visit, time budgets and cadence.
* **Recorders.** A stay's data is added to each recorder in the segment, between
  contacts, that its science begins in, and every run of segments holds no more
  than it has room for.

The search has three parts.

#. **Starting order.** A greedy rule takes, at each time, the stay with the highest
   score among those that fit every limit. Three scores are tried (value for the
   time until the stay ends, value for the square root of that time, and value
   alone) and the order worth the most is kept.
#. **Neighborhoods.** A run of ``window`` consecutive stays is taken out of the
   order. A CP-SAT model holds those stays and the stays not in the order that gain
   the most value there, up to ``max_candidates``, each as an optional interval. A
   circuit orders the stays it keeps, starting from the stay before the run and
   ending in time for the slew to the stay after it. The exposure, budgets and
   recorder room the model has are what the rest of the order leaves. The model
   starts from the stays taken out, and its answer replaces them where it is worth
   more. The run then moves half its length along the order, and after the end of
   the order starts again at a random offset.
#. **Time for each model.** A neighborhood's model is first given a short time
   (half a second where the search has a minute or more). Most models are solved to
   their optimum in that time or a little more. A model that is not finished is
   given twice the time when its run comes round again, up to four seconds, and a
   run that finished, or had its four seconds, is not tried again until the order
   changes.
#. **Stopping.** The search ends at ``solver_time_limit``, after a whole pass over
   the order with nothing left to try, or within ``mip_gap`` of the bound.

Every stay of the horizon is a candidate for every neighborhood its visibility
reaches, so a stay can move from one end of the horizon to the other over several
neighborhoods. A single model of every stay of a horizon was tried first: with a few
hundred stays its circuit has a few hundred thousand arcs, and CP-SAT did not improve
on the starting order in minutes.

The battery and momentum are not in the models. The decoder checks them, and the
recorders exactly, and leaves out a snapshot that does not fit. The final order is
decoded once at the models' times and once packed from the start of the horizon.
The two orders the search held before its last improvements are decoded as well,
because the decoder can place more of one of them than of the last. The best plan
decoded is kept.

A consecutive group with no window of its own is first given a start
(``settle_groups``, on by default). The same search is run on the horizon with the
group's members left out and the group as one run of its whole length, worth the
merit of the science its members have left, which the order may hold once from any
step nothing fixed is in. The group is then not begun before the time that search
put it at, or is left out of this plan where the search left it out. This search
has a quarter of ``solver_time_limit`` in addition to the time the plan has.

Its settings:

* ``solver_time_limit``: seconds the search has in all (default 60).
* ``mip_gap``: the share of the bound the search may stop within (default 0.05).
* ``workers``: CP-SAT's search workers. Left unset, CP-SAT uses every core.
* ``seed``: the seed of CP-SAT's search and of the offsets the passes start at.
  With one worker, and time for each neighborhood's model to finish, the same seed
  gives the same plan. With more workers, or models stopped on their time limit,
  two runs can differ.
* ``settle_groups`` (default true): whether the search chooses when each
  consecutive group begins. False begins them by ``PriorityScheduler``'s rule.
* ``ceiling`` (default false): whether to find the ceiling of `How close a plan is
  to the best`_ before planning. ``upper_bound_seconds`` and ``gap`` then report the
  ceiling and the share of it the plan is short of. It takes about as long as
  :func:`~conops.schedulers.merit_upper_bound` does for the same horizon.
* ``window`` (default 10): how many consecutive stays one model replaces.
* ``max_candidates`` (default 60): the most stays one model holds. The circuit has
  an arc for each pair of stays one of which may follow the other, so a model grows
  with the square of this number.

In a configuration it is ``kind: cp_sat_only``, with ``solver_time_limit``,
``mip_gap``, ``workers``, ``seed``, ``window``, ``max_candidates`` and ``ceiling``.

What it gives up:

* **No plan to fall back on.** The result is as good as the final order decodes.
* **A loose bound unless the ceiling is asked for.** ``solver_gap`` and
  ``optimality_gap`` are against the most value the horizon's time, each task's
  exposure and visibility and the time budgets allow, with no slews and no
  recorder. It holds for the whole horizon and is well above what any plan
  collects, so those two gaps overstate how far the plan is from the best. With
  ``ceiling`` set, ``gap`` is against the ceiling of the time-expanded network,
  which is much closer.

Measured results. On the one-day plan of the CP-SAT Scheduler example (100
targets), where the priority-first plan collects 1265 merit-hours, ``CpSatScheduler``
1368 and ``MipOnlyScheduler`` about 1374, ``CpSatOnlyScheduler`` with 20 seconds
collected 1392 to 1395 on three seeds of four and 1357 on the fourth. On an 18-day
plan of 500 requests that are hours long, with a recorder that fills, it was run
with 120 seconds and three seeds on each of three versions of the problem. The
value of the flown plan, against ``MipOnlyScheduler`` on the same problem as 100,
was 101.9 to 102.7, 100.0 to 102.3 and 103.3 to 106.3. The starting order gave most
of that, and the neighborhoods added 3 to 16 percent to its value in the models'
terms. Between seeds the plan's value differed by up to three percent.

How close a plan is to the best
-------------------------------

The schedulers search for a good plan, but a search alone cannot show how much better
the best plan would be. :func:`~conops.schedulers.merit_upper_bound` answers that for
merit-weighted science, merit times the seconds of science collected: it returns a
ceiling that no plan the schedulers build exceeds, and the gap from a plan to the
ceiling is the most a better plan could add. ``TimeNetworkScheduler`` reports the same
ceiling for its own plan; the function gives it for any scheduler's plan.

.. code-block:: python

   from conops.schedulers import CpSatScheduler, merit_upper_bound

   bound = merit_upper_bound(config, targets, begin, end)
   scheduler = CpSatScheduler(config, targets, begin, end, solver_time_limit=40.0)
   plan = scheduler.schedule()
   collected = sum(
       e.merit * e.collection_seconds_between(e.begin, e.end)
       for e in plan
       if e.obstype.name == "AT"
   )
   bound.merit_weighted_seconds / 3600   # the ceiling, in merit-hours
   bound.gap(collected)                  # at most this share could be added

It takes ``step_size``, ``include_passes`` and ``locked`` as the schedulers do, which
must match the plan it is compared with; ``iterations``, the most price updates; and
``lower``, what a known plan collects, with which the search settles sooner. It needs
no optional package, and takes about ten seconds for a day of a hundred targets at a
60 s step.

**How it is found.** The ceiling is from the time-expanded network of `Planning on a
time-expanded network`_. Without the targets' limits, the best path through the
network is found exactly by dynamic programming. The limits (no target collects more
than its remaining exposure, and the targets of a category or an observation group
with a time budget together no more than the budget) are each given a price: a
target's merit is reduced by the prices of its limits, the best path at those prices
is found, and that path's value plus the prices times the limits is at least what any
plan collects, whatever the prices. The prices are raised on limits the path exceeds
and lowered on limits it does not reach, and the lowest ceiling found is kept
(Lagrangian relaxation with a subgradient search).

The network holds the program's rules listed under `Planning on a time-expanded
network`_, each in a form no plan can break: a slew takes the least time it can (the
angle between the targets less the angle between the instruments' boresights, at the
fastest slew rate, with the shortest settle and the cleanup and setup of the two
targets), and a stay is counted from the step its slew ends in. Rules that only forbid
plans are left out, which keeps the ceiling above every plan: the order of a request's
visits, the longest snapshot, momentum and its dumps, a
slew's acceleration and avoidance paths, the slews between a sequence's steps, and
constraints that depend on the roll. A slew into or out of a sequence takes no time,
and an activity that may begin earlier than it is reserved takes none of the horizon.
The recorder and the battery are loosened for the ceiling so that no plan is over
them: where contacts downlink while science is collected, the contact that ends a
stretch is counted as well, and all time not spent observing is counted as charging.

**How tight it is.** The ceiling is not the best plan's value, for two reasons. The
rules above are left out or loosened. And the limits are priced, not enforced: the ceiling is the
best that a weighted mix of paths can collect while meeting the limits on average. Two
targets that each ask for half of the horizon show this. A plan must slew between
them, but half of a path that stays at the first and half of a path that stays at the
second meets both limits with no slew, so the ceiling is both exposures in full. Part
of a plan's gap can therefore be the ceiling's and not a better plan that exists, and
the ceiling cannot tell which.

On the hundred random targets of ``examples/CP_SAT_Scheduler_Example.ipynb`` the best
plans found are within about 10% of the ceiling.

The ceiling of ``PriceBasedScheduler`` (``upper_bound_seconds``) leaves out the slews
altogether, so it is much higher: about twice what the best plans collect on the same
targets.

The scheduling context
----------------------

:class:`~conops.schedulers.SchedulingContext` answers the questions a scheduler asks,
using the models ``DITL`` executes with:

* slew durations and paths from the real :class:`~conops.simulation.Slew`;
* scoped attitude-constraint checks as ``DITL`` records them;
* the attitude a fresh simulation idles at before its first command;
* the ground passes in the horizon.

Future schedulers are built on the same context so that their plans also execute as
planned.

Rolling-horizon replanning
--------------------------

:class:`~conops.ditl.rolling_ditl.RollingHorizonDITL` simulates a mission that is
planned on the ground and replanned periodically. It runs like
:class:`~conops.ditl.ditl.DITL`, but builds its own plan with ``PriorityScheduler`` and
rebuilds it as the simulation runs:

1. **Initial plan.** At the start, a plan is built for the next ``horizon``.
2. **Scheduled replans.** Every ``replan_interval``, the plan is rebuilt. Everything
   already commanded, or due to start within ``commit_lead_time`` (the time a new
   plan takes to reach the spacecraft), is kept, and so are the remaining steps
   of a sequence visit under way at that cutoff, since a visit is taken whole. The
   rest is planned again from where the committed activities leave the
   spacecraft, using each target's remaining exposure.
   With a ``context`` longer than the horizon, each plan is built that far
   ahead and only the activities that begin inside the horizon are written (see
   `Planning further ahead than the plan is written`_).
3. **Targets of Opportunity.** A ToO submitted with
   :meth:`~conops.ditl.rolling_ditl.RollingHorizonDITL.submit_too` joins the target
   pool when it becomes active and goes into the next scheduled plan. A ToO whose
   deadline cannot wait for that plan triggers a rapid replan, which may cut short
   the observation in progress (see `Targets of Opportunity`_ below).

.. code-block:: python

   from datetime import timedelta

   from conops import RollingHorizonDITL

   ditl = RollingHorizonDITL(
       config,
       targets,
       begin=begin,
       end=end,
       horizon=timedelta(days=1),
       replan_interval=timedelta(hours=12),
       commit_lead_time=timedelta(hours=1),
   )
   ditl.submit_too(
       obsid=1000001, ra=105.0, dec=10.0, merit=500, exptime=900, name="GRB",
       submit_time=begin + timedelta(hours=5),
       deadline=begin + timedelta(hours=6),
   )
   ditl.calc()

   for replan in ditl.replans:
       print(replan.reason.value, replan.kept, replan.dropped, replan.added)
   print(ditl.too_response_times())       # seconds to first science, by obsid
   assert ditl.validate_plan_matches_execution() == []

Pass ``scheduler=LocalSearchScheduler`` or ``scheduler=CpSatScheduler`` (and, for example,
``scheduler_options={"time_limit": 10.0}`` or ``{"solver_time_limit": 10.0}``) to build
each plan by local search or with CP-SAT.

Comparing a run with :class:`~conops.ditl.queue_ditl.QueueDITL` dispatch on the same
targets shows what planning ahead gains or costs in science time and ToO response.
A ``RollingHorizonDITL`` instance runs once; create a new one for each simulation.

Choosing the horizon
^^^^^^^^^^^^^^^^^^^^

Each replan compares its candidate plans by their value inside its ``horizon`` and
commits only the first ``replan_interval`` of the plan it keeps. A horizon shorter
than the windows the requests have to be observed in leaves the comparison unable
to tell apart two plans that use those windows differently after the horizon ends.
The replan then changes plan for a gain it cannot measure, and the run can collect
less than dispatch does.

Make the horizon at least as long as the longest visit window or deadline span of
the requests, and at least twice the replan interval. The default, one day, does
this for requests with windows of up to a day.

On the benchmark ``program`` scenario, whose campaign visits have ten-hour windows,
a run that replans every six hours with local search collects less science value
than dispatch with a 12-hour horizon and more than dispatch with a 24-hour horizon:

.. list-table::
   :header-rows: 1

   * - Run
     - 12-hour horizon
     - 24-hour horizon
   * - One day
     - 0.67% below dispatch
     - 1.36% above dispatch
   * - Three days
     - 0.84% below dispatch
     - 0.50% above dispatch

Planning the whole of the three-day run at every replan gives 0.55% above dispatch,
so a horizon longer than the windows adds little. ``scripts/accept_planned_runs.py``
runs this comparison on any of the benchmark scenarios.

Planning further ahead than the plan is written
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

How far ahead a replan plans and how much of that plan is written can be set
apart. ``horizon`` is what is written: the command load. ``context``, when it is
longer, is how far the scheduler plans. Each replan then builds a plan to the end
of the context and writes the activities that begin inside the horizon, with the
remaining steps of a sequence visit that begins there. What begins later is left
out and planned again by the next replan.

The context lets the scheduler place what is inside the horizon knowing what
follows it. A campaign of consecutive observations longer than the horizon can be
started, where a plan of the horizon alone could never hold the whole of it, and
a time-bound visit just past the horizon is not blocked by what is placed before
it. It applies to every scheduler a rolling run can use. Planning time grows with
the context.

.. code-block:: python

   ditl = RollingHorizonDITL(
       config,
       targets,
       begin=begin,
       end=end,
       horizon=timedelta(days=3),  # written to the plan
       context=timedelta(days=4),  # planned
       replan_interval=timedelta(days=1),
   )

In a configuration the setting is ``replanning.context_seconds``. Unset, each
replan plans the horizon and writes all of it. A target placed only after the
horizon is not counted among a replan's unplaced targets.

Targets of Opportunity
^^^^^^^^^^^^^^^^^^^^^^

A ToO normally waits for the next scheduled plan. A **rapid replan** runs at once
instead if the ToO's ``deadline`` falls before that plan could start collecting it,
which is the plan's lead time plus a worst-case slew and the setup time.

A rapid replan may cut short the observation that is running at the commit cutoff,
whether or not that observation has started yet. The cut is made at the cutoff, and
only when all of these conditions hold:

* ``allow_interrupts`` is set;
* the ToO allows it (``interrupt``, an argument of ``submit_too``);
* the observation's category is ``interruptible``;
* the ToO's value, evaluated now, beats the value frozen onto that observation, which
  is the value recorded on its plan entry when it was planned;
* the ToO would not begin collecting by its deadline with the observation left whole;
* the value frozen onto the ToO's first snapshot in the replacement plan beats the
  value frozen onto that observation.

Both frozen values include any `long-range allocation`_'s bonus. Before it values the
ToO's snapshot, the replacement plan accounts for the horizon's share of each bin and
for the allocation already collected or committed.

Where the conditions do not hold, the ToO can start only after the observation ends.
A cut costs the observation's slew, settling and setup again, so it is made only where
the deadline needs it. To find out, the replan first plans the horizon with the
observation whole. If that plan collects the ToO by its deadline, the ToO waits for
the observation, as it does in dispatch.

These rules cover the remaining cases:

* A sequence visit is never cut. The ToO waits for it.
* Science an observation has already collected is kept, and the observation's cleanup
  follows the cut.
* The cut is kept only if the new plan can collect the ToO.
* If several ToOs need a rapid replan at the same time, they are tried highest-ranked
  first. The first that outranks the observation, needs the cut and can be placed
  interrupts it.
* A ToO that may not interrupt does not take the cut observation's place either,
  however it ranks. It is planned in after the interrupting ToO's whole visit,
  including all science and calibration steps and final cleanup. If its deadline falls
  before that visit ends, it waits for the next plan.

Results of a rolling run
^^^^^^^^^^^^^^^^^^^^^^^^

* ``ditl.replans`` lists each replan as a
  :class:`~conops.ditl.rolling_ditl.ReplanRecord` (see `Replan records`_ below).
* ``ditl.too_response_times()`` gives the seconds from each ToO's submission to its
  first science, or None if it was never observed.
* ``ditl.plan`` is the plan that was actually followed: the committed parts of
  every plan. ``validate_plan_matches_execution()`` checks the execution against it.
* Collected science is credited to the targets, so their remaining exposure
  (``exptime``) and ``collected_seconds`` reflect the run, as with a target queue.

Replan records
^^^^^^^^^^^^^^

A :class:`~conops.ditl.rolling_ditl.ReplanRecord` holds, for one replan:

* when and why it ran, and the commit cutoff;
* how many entries were kept, dropped and added, and how many targets did not fit;
* the planning time;
* any ToO that triggered it, and any observation it interrupted;
* how many entries of the run's start plan seeded it;
* for a CP-SAT plan, the solver's status for each chunk, whether each chunk's
  snapshots were kept and what ended each chunk's search (``solver_statuses``,
  ``solver_chunks_used`` and ``solver_limits``).

A replan can build several candidate plans and keep one, and each candidate can take
several search passes. The record therefore also has cumulative lists that cover
all of that work. They are what to check when verifying that a run repeats exactly,
because a search that ended on the ``"wall clock"`` depends on the machine's speed and
load.

* ``search_iterations`` and ``search_limits`` include every local-search pass from all
  candidate plans built during that replan, including candidates later rejected. A
  later completed pass must not hide an earlier timeout, so check for ``"wall clock"``
  here. Both lists default to empty when reading older records or using a scheduler
  without local-search reporting.
* ``solver_search_statuses`` and ``solver_search_limits`` are the corresponding lists
  for CP-SAT. They retain every actual CP-SAT chunk search across all passes and
  candidate plans, including rejected candidates.
* ``solver_statuses``, ``solver_limits`` and ``solver_chunks_used`` keep their
  narrower scope: the final pass of the selected plan.

When auditing reproducibility, check for ``"wall clock"`` in both search-limit lists.
Older records default to empty cumulative lists, so they cannot retrospectively prove
that earlier attempts avoided wall-clock limits.

Within one schedule, CP-SAT can reuse the response to a chunk model it has already
solved instead of searching again. The record reports this as follows:

* ``solver_reused_chunks`` counts cached responses across all candidates, including
  rejected ones, and defaults to zero for older records.
* A cached response is labelled ``"reused"`` in ``solver_limits`` and is excluded from
  the actual-search histories.

Reuse happens only under these conditions:

* The scheduler runs one worker with a deterministic budget.
* The complete compiled model and the solver parameters are equal, including hints
  and all downstream resource reservations.
* The earlier search did not end on the wall clock. Wall-clock-ended searches are
  ineligible for reuse.

Both final and intermediate chunks can reuse responses. Their responses are held in
separate stores, which retain at most 16 models each per schedule. Because the stores
are separate, intermediate-model churn preserves the existing final-chunk retention.
Responses are decoded using the current requests and exact state. Both stores reset on
each schedule.

Starting attitude of a plan
^^^^^^^^^^^^^^^^^^^^^^^^^^^

A planner that is not given the spacecraft's state starts from a default initial pose.
That pose uses the same origin-time roll as a fresh ACS. The planner does not replay
a command-free flight from the origin to each later candidate time, because that
hypothetical idle flight could fault even though the real spacecraft is following a
valid plan. Candidate generation leaves fault management untouched. The actual
ingress and hold still undergo their normal safety checks. A replan continues to use
its supplied execution state.

Long-range allocation
---------------------

:class:`~conops.schedulers.LongRangeAllocator` makes a long-range plan: it decides on
which day (or other period) each request should be observed, over a run of days to
months. The short-term scheduling, rolling replans or dispatch, then decides the order
within each day. This is the split between long-range and short-term planning that
observatories use.

It matters because the short-term scheduling looks only hours ahead. On its own, it
spends each day on the best targets available that day, so a target observable for
only part of the run, such as one the Sun will soon cover, or a request due beyond the
horizon, can miss its chance while time goes to targets that could have waited.

How the allocation is made
^^^^^^^^^^^^^^^^^^^^^^^^^^

The allocator splits the run into bins (a day by default) and decides how much of
each request's remaining exposure to collect in which bin. These rules set how much
a bin can hold and how much a request can be given:

* Each request can be allocated only the seconds its target is visible in a bin,
  between its earliest start and its deadline, from the same visibility windows the
  schedulers use.
* Each bin is expected to hold ``efficiency`` (default 0.75) of its length in science,
  the rest going to slews, setup and ground passes.
* ``reserve`` (default 0.1) of that capacity is kept free for work that isn't known
  yet, such as ToOs. Planned requests are never allocated it. ToOs the simulation has
  received are allocated first and use the reserve before anything else, so a ToO
  that fits in the reserve doesn't push planned requests to later days.
* A request gets either nothing in a bin or at least its ``ss_min``, and never more
  than its remaining exposure. A request with a cadence gets no more than an even
  share per bin.

The allocation is solved as a mixed-integer program with HiGHS, which comes with
OR-Tools (the optional ``cpsat`` extra; see :doc:`installation`), maximizing
merit-weighted time. Requests with a deadline are worth slightly more in earlier
bins.

The program is solved in two levels. ToOs come first, and their allocation is fixed
while the rest are solved, so they give up nothing for planned requests. Each level
starts from a greedy allocation of its requests into the room left. If the solver
finds no solution in time, that level and any after it keep the greedy allocation.

Two further preferences shape the result:

* The planned load is spread evenly over the bins as far as visibility allows, so
  every week keeps some slack. This is a tiebreak: it never costs a second of science
  for less than a thousand seconds of better balance.
* Re-allocating keeps the previous allocation unless changing it gains something:
  keeping a request's seconds where they were is worth an extra 1%. A ToO that fits
  in the reserve leaves every planned request where it was.

``solver="oxmip"`` solves the same mixed-integer program with the oxmip solver in
place of HiGHS, on one thread so that an allocation repeats; it needs the ``oxmip``
Python package and not OR-Tools.

``solver="greedy"`` skips the mixed-integer program. It takes requests in order of
merit, each into the bins with the least competing demand, under the same bounds:
nothing in a bin or at least a snapshot, and no more than an even share of a cadence
request in any bin. It is quicker but not optimal, is the MILP's starting point, and
does not need OR-Tools.

The downlink budget
^^^^^^^^^^^^^^^^^^^

The allocator also makes the data the run generates fit what its ground contacts can
downlink:

* Each bin generates housekeeping, at the ``PASS`` rate during its contacts, plus the
  science data of the requests allocated to it. A request's science data is its
  target's rate for its allocated seconds and its fixed amount per observation, once
  per bin.
* The bin's contacts, from the same booked ground-station passes the schedulers use,
  take off what they can. What they cannot stays on the recorder in the next
  bin, where it must stay within the recorder's planning limit (see `Planning within
  the recorder`_).
* The allocation starts from what is on the recorder, so a run that begins with a full
  recorder allocates its first day no more data than that day downlinks.

Where the contacts cannot keep up, the allocator therefore allocates low-data science
in place of high-data science. Without the budget, the high-data science would be
allocated and then refused day by day.

There is no budget without a planning limit, or when no request generates data, and
nothing is predicted for it then. When there is one,
:attr:`~conops.schedulers.Allocation.downlink`, ``housekeeping`` and ``science``
by bin and :meth:`~conops.schedulers.Allocation.recorder_volumes` report it.

A mission with named stores (see :doc:`data_management`) is budgeted store by store.
Each bin generates on each store what is routed to it, each store's contacts take off
only its reserved share of the link, and each store stays within its own planning
limit. A request is therefore allocated no more than every store it generates data on
can take. :attr:`~conops.schedulers.Allocation.recorders` reports each store's budget
by name, and the totals above sum them.

How scheduling follows the allocation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The allocation says when each request should be observed, and short-term
scheduling follows it:

* A plan covering several bins plans each request's allocated seconds in the bin
  they are allocated to. Collection starting in the bin counts, up to the seconds
  allocated there. A bin that the plan's end cuts short counts pro rata.
* Allocated time is worth ``allocation_bonus`` (``bonus`` in the configuration,
  default 0.5) more of its request's value, shown as the ``allocation`` merit term.
  That is the only way the allocation steers scheduling. Allocated time competes
  with everything else on merit, so a larger bonus follows the allocation more
  closely. A bonus of ``0`` ignores the allocation altogether, so no request is held
  to its bin.
* The rest of a request's exposure, and allocated seconds that don't fit their bin,
  are planned like unallocated requests, by merit. A plan can therefore work ahead
  where that is worth more than the allocated time it displaces.
* Local search and CP-SAT score allocated time the same way, so they improve a plan
  without trading away what the allocation put in a bin.
* Every scheduler freezes the value with the bonus onto the entry. Rolling
  replanning compares the ToO's first planned snapshot with the observation it
  would interrupt, using those frozen values (see `Targets of Opportunity`_ above).
* Dispatch adds the same bonus to the requests allocated to the current bin, for
  the seconds allocated there that the bin has not yet collected. A snapshot
  only partly covered gets that part of the bonus, and once a request has
  collected its allocation the rest competes at its merit.

A request the allocator hasn't seen, such as a ToO submitted after the last
allocation, is treated as allocated throughout.

The allocation is refreshed as the run goes on, using the exposure still remaining:
rolling runs re-allocate at every replan, and dispatch re-allocates at the start of
every bin. A rolling run can instead follow a fixed allocation made elsewhere, such as
a weekly long-range plan (``allocation=``). Each replan then counts what has been
collected or committed in each bin against its seconds.

Using an allocator
^^^^^^^^^^^^^^^^^^

.. code-block:: python

   from datetime import timedelta
   from conops import LongRangeAllocator, RollingHorizonDITL

   allocator = LongRangeAllocator(config, begin, end, bin_length=timedelta(days=1))
   ditl = RollingHorizonDITL(config, targets, begin=begin, end=end, allocator=allocator)
   ditl.calc()
   print(ditl.allocation.seconds[10042])   # seconds allocated to each bin

Pass the same ``allocator`` to :class:`~conops.ditl.QueueDITL` for dispatch, or set
``scheduler.allocation`` in the configuration (see :doc:`configuration`). Schedulers
take the steering as ``allocated``, the seconds each request has in each span of
time, from :meth:`~conops.schedulers.Allocation.allocated`:

.. code-block:: python

   allocation = allocator.allocate(targets, begin.timestamp())
   scheduler = PriorityScheduler(
       config, targets, begin, end,
       allocated=allocation.allocated(
           [t.obsid for t in targets], begin.timestamp(), end.timestamp()
       ),
   )

Comparing scheduling modes
--------------------------

:mod:`conops.benchmark` runs the same scenario through each scheduling mode and
measures them the same way, from telemetry. A
:class:`~conops.benchmark.BenchmarkScenario` provides factories for a fresh
configuration and target pool, since simulations change both, and lists the ToOs
that arrive during the run. Each way of running the scenario is called a contender.
The contenders are:

* :func:`~conops.benchmark.dispatch`: ``QueueDITL`` picks each next target.
* :func:`~conops.benchmark.planned`: one plan built up front by a scheduler and
  executed by ``DITL``. A plan built in advance cannot react to ToOs.
* :func:`~conops.benchmark.rolling`: ``RollingHorizonDITL`` with a scheduler and
  replanning settings.
* :func:`~conops.benchmark.configured`: whatever the scenario configuration's
  ``scheduler`` section selects (see :doc:`configuration`), built with
  :func:`~conops.ditl.create_ditl`, so a configured run can be measured against
  the explicit modes.

A ``planned`` contender with ``seeded_by_dispatch`` starts from a dispatch run. The
scenario is first dispatched by the queue. The scheduler, which must be a local-search
or CP-SAT one, then takes the plan that run executed as its ``start_plan``, with the
scenario's ToOs as requests known in advance. The plan it returns therefore scores at
least as well as the dispatch run in the planner's own terms. The table then shows
both runs, with the dispatch run as the bound the plan must meet.

Dispatch and rolling contenders can be steered by a long-range allocator
(``allocation``, the bin length, and ``allocation_reserve``), which their names show
as ``+alloc``.

.. code-block:: python

   from conops.benchmark import (
       configured, dispatch, format_results, planned, rolling, run_benchmark,
   )
   from conops.schedulers import LocalSearchScheduler, PriorityScheduler

   results = run_benchmark(scenario, [
       dispatch(),
       planned(PriorityScheduler),
       planned(LocalSearchScheduler, time_limit=10.0),
       rolling(LocalSearchScheduler, scheduler_options={"time_limit": 10.0}),
       configured(),
   ])
   print(format_results(results))

Each :class:`~conops.benchmark.BenchmarkResult` reports, measured the same way for every
contender:

* science time and ``dynamic_science``. ``dynamic_science`` is the seconds actually
  collected, weighted by the dynamic ``merit`` the executed entry had when it was
  selected, including the urgency, cadence, completion-deficit and allocation terms
  that apply. Repeated visits use their own recorded values. Calibration earns no
  science value;
* ``weighted_science``, reported separately as a fixed-value diagnostic that uses the
  original input merits. The table labels these two columns ``dynamic value`` and
  ``fixed value``. Dynamic value is the primary planner comparison. Fixed value does
  not replace the planner's configured dynamic objective;
* calibration collection time separately as ``calibration_hours``;
* time slewing, idle and in contact, and the number of observations;
* each ToO's response time, and how many started by their deadline;
* how many other requests with a deadline got their whole exposure;
* each program's share of the science collected;
* for targets with a cadence, how far the mean gap between visits missed the requested
  interval, and how many targets were revisited at all;
* planning and run time, and plan/execution mismatches.

A contender that fails is reported with its error instead of stopping the benchmark:
the table shows the error's type, and the full message is listed below it.

Standard scenarios
^^^^^^^^^^^^^^^^^^

:mod:`conops.benchmark.scenarios` provides seven scenarios, each stressing a different
part of scheduling. All of them share the same setup:

* one low-Earth orbit from a TLE;
* Sun and Earth-limb avoidance;
* the default ground stations;
* a battery that never limits operations. The spacecraft has no solar panels, so the
  battery's recharge alerts are turned off rather than letting it drain into emergency
  charging;
* seeded random targets.

The scenarios are:

* ``baseline``: a day of 200 targets and one ToO with a one-hour deadline;
* ``too-heavy``: eight ToOs across the day, half urgent (merit 1000, deadlines of 30
  minutes to 2 hours) and half routine (merit 500, 4 to 12 hours);
* ``oversubscribed``: 600 targets requesting far more time than the day holds, a third
  of them with deadlines;
* ``cadence``: twelve monitoring targets wanting a visit every four hours, and two
  survey programs with equal time shares but different merit, with the cadence and
  completion-deficit merit terms switched on;
* ``multi-day``: three days, 400 targets and a ToO a day, for replanning over a long
  run;
* ``long-range``: a week of 300 targets, for long-range allocation. Half the targets
  have deadlines spread across the week. The targets form two programs by the Sun's
  avoidance zone: "Early" targets that the Sun covers as the week goes on, and "Late"
  ones it uncovers. Ten ToOs arrive through the week, alternately due within hours
  and within days;
* ``program``: two days with the structure of an observing campaign and no ground
  stations. It is the scenario on which the dispatch-seeded plans are measured against
  the dispatch queue. Its base merits are in bands wider than the dynamic merit terms.
  It contains:

  * deep fields observed in resumable snapshots, with per-category setup and cleanup
    budgets;
  * campaign targets visited as sequences of steps, in visit windows of their own, and
    not interruptible;
  * monitoring targets with a cadence;
  * a pool of fillers;
  * twice-daily calibration blocks that may slide;
  * a fixed maintenance window;
  * a ToO a day with a four-hour response.

``scripts/benchmark_schedulers.py`` runs the standard contenders on one scenario or all of
them, with rolling replans every six hours (or four times in a shorter run) and a
30-minute commit lead time. Runs of two days or more also compare dispatch and rolling
steered by an allocator with one-day bins::

   uv run python scripts/benchmark_schedulers.py --scenario all --time-limit 10

``scripts/accept_planned_runs.py`` checks planned and rolling runs of one scenario
against a dispatch run of the same scenario made afresh for each case. It runs four
cases: one plan built up front and a rolling run, each with local search and with
CP-SAT, and each seeded with the plan the dispatch run executed. A case is accepted
where all of these hold:

* its executed dynamic science value is above the dispatch run's for CP-SAT, and
  equal to it or above for local search;
* the plan and what was flown do not differ;
* every scheduled activity was held for its whole length, starting inside its
  window, with no science collected during the hold;
* every plan, and every replan of a rolling run, was built within the time gate
  (1,800 s by default);
* separate processes produce the same executed plan and value.

The script exits with a non-zero status where any case fails::

   uv run python scripts/accept_planned_runs.py --scenario program --hours 24


Cross-process dispatch verification
-----------------------------------

Setting a random seed does not by itself establish that a run is repeatable.
``scripts/check_program_repeatability.py`` tests repeatability directly: it captures
identical inputs and runs dispatch in fresh Python processes, called workers below.
Run it from the repository root::

   PYTHONPATH=. .venv/bin/python scripts/check_program_repeatability.py \
       --config mission.yaml --program program.json --ephemeris orbit.e \
       --output out/repeatability --hash-seeds 2029 2029 1

Before running it:

* The destination must be new, so that earlier results are preserved.
* Initialize the cached Earth-orientation provider before capture.
* Moving targets must already have saved tracks. This command does not refresh them.
* The default uses analytic planetary models. Supply ``--planetary-kernel`` for an
  explicit SPICE kernel.

The first two workers load the same saved program. Subsequent workers save and reload
it before execution, which also tests the saved-program round trip.

Each worker records the loaded Earth-orientation (EOP) data, source hashes, dependency
versions and actual input hashes. The runtime fingerprint also covers the verification
driver. Each worker checks the runtime and inputs against the captured manifest before
execution, and checks them again after execution. A checkout, dependency or input
change fails verification even if all workers otherwise agree. Changes detected after
execution are retained in the failed run record.

``conops.benchmark.reproducibility.execution_record`` retains exact entries,
decisions, telemetry, ToOs and science reports. ``compare_runs`` reports the
first differing value and event, without rounding away timestamps or attitudes.
Entry and ToO times are recorded as exact Unix seconds, not as the ISO strings a
saved plan holds, which resolve only microseconds. Saving rounds a time that has
more than microsecond precision, so a program built in memory can differ from its
saved and loaded copy. Compare two built programs, or two loaded ones.

Equality passes only for complete, valid runs with identical provenance; two
identical failures do not pass. A run that raises an exception keeps its original
diagnostic state, which is not replaced by a validation of the unfinished plan.

This verification covers dispatch and saved-program round trips. It does not establish
planned-run science quality or solver repeatability.

Sequence-step visibility reuse
------------------------------

A sequence step is observed at a pointing of its own, with its own visibility windows
(see `Observation sequences`_). Within a planning pass, repeated placement attempts
share a sequence step's pointing and visibility windows, so that they are not built
again for each attempt. The sharing is limited as follows:

* Different step indices, visit geometry, roll requests and instruments remain
  separate.
* Each placed step still gets its own plan entry, and its actual slew, roll and hold
  are checked at the attempted time.
* The shared templates are discarded before the next request-building pass or
  schedule. They do not keep collected science or completion history between
  requests.

``Pointing.step_pointing`` still returns a fresh pointing for public callers.
Custom pointing subclasses keep their factory behavior without this reuse.

Exact scalar science queries
----------------------------

A scalar answer is a science constraint's result for one time, pointing and roll.
Repeated planning checks can reuse an explicit science constraint's exact scalar
answers across physically unchanged hardware bindings. This reuse comes from an
additional memo that sits beside the constraint's existing rounded point lookup. No
scheduler setting is needed.

The additional memo reuses an answer only when all of the following match: the
constraint and ephemeris identities, the serialized science geometry, the exact time,
pointing and roll, and the current body frame. Exact memo keys distinguish positive
and negative zero. These rules also apply:

* A pending hardware binding does not itself prevent reuse or force the hardware
  refresh to happen earlier.
* Unsupported geometry serialization disables this additional reuse.
* The extra store holds at most 65,536 answers, retains their native owners while
  needed, and is discarded when the configuration is copied deeply.

The existing lookup behaves as before. The rounded point lookup still takes
precedence within the current binding, and held batches keep their existing
evaluation and refresh order. The additional memo therefore preserves those lookup
semantics and does not change the precision of the original cache.

An explicit ``config.constraint.clear_cache()`` forces fresh evaluation by
clearing both stores, even when the geometry is unchanged. ``cache_stats()``
retains its original point-lookup accounting, so measure native backend calls
separately when assessing the additional memo.

Timed visits at optimization boundaries
---------------------------------------

This section describes two details of how :class:`~conops.schedulers.CpSatScheduler`
handles fixed tasks and timed visits (visits that must fall in a visit window) where
its chunk models begin and end (see `Optimizing plans with CP-SAT`_).

The first concerns the model's time grid. The CP-SAT departure grid applies to new
snapshots. A settled activity or retained task keeps its ingress time in seconds, so
an off-grid finish does not prevent the next fixed task from starting on time. Ingress
still waits for its predecessor and reserves the full modelled slew duration.

The second is a repair after solving. After its native chunk solves, CP-SAT may
recover one missing timed visit with an exact insertion that strictly improves the
decoded horizon objective. Resource limits, commitments, visit windows and the
subsequent momentum forecast still apply. The native solver score and search-ending
inventory continue to describe the solver itself, and the repair adds no solver work
budget.
