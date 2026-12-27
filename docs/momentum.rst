Stored Momentum
===============

A spacecraft that holds an attitude against the environment's torques stores
angular momentum in its reaction wheels, and the wheels have a capacity. COAST
tracks that momentum from the torques themselves, unloads it as magnetorquers and
thruster dumps would, and plans and dispatches science so the wheels stay within
their capacity. This page describes the model, how it is configured, what the
simulations and the planners do with it, and what it leaves out.

The model
---------

What is tracked
^^^^^^^^^^^^^^^

The wheels store the angular impulse of every environmental torque that the
spacecraft rejects while it holds or moves its attitude. COAST adds up the
configured torques and integrates the sum in inertial coordinates by the
trapezoidal rule. Because the integration is done in inertial coordinates, a
change of attitude on its own creates no momentum. The stored momentum is
reported as a vector in the current body frame, together with its norm.

**Runtime snapshots.** ``MomentumState`` and ``MomentumSample`` are frozen
Pydantic models. Construct records with named fields, use ``model_copy()``
instead of ``dataclasses.replace()``, and use ``model_dump()`` instead of
``dataclasses.asdict()``. Taking or copying a snapshot does not advance its
tracker. A saved state can be validated and restored without changing its
physical values::

    from conops.simulation.momentum import MomentumState

    snapshot = tracker.state
    restored = MomentumState.model_validate(snapshot.model_dump())
    tracker.restore(restored)


The integrator is :class:`~conops.simulation.StoredMomentumTracker`. Its
configuration is :class:`~conops.config.momentum.StoredMomentumConfig`, found under
``spacecraft_bus.attitude_control.stored_momentum``. The tracker also needs the
spacecraft's inertia tensor, ``spacecraft_bus.inertia_tensor_body_kg_m2``.

Sources
^^^^^^^

Each torque source is evaluated in the body frame at every sample, from the
ephemeris and the attitude. The telemetry reports each source's torque by name
(``disturbance_torques_body_n_m``), so a run shows which source fills the wheels.
The sources are listed below, each with the setting that turns it on.

* *Gravity gradient* (``gravity_gradient_enabled``). This is the central body's
  torque on the inertia tensor, :math:`3\mu/r^3\,(\hat r \times I\hat r)`. During
  an inertial hold the radial direction sweeps round the body once per orbit, and
  the torque is secular. It is the dominant source for a spacecraft with a few
  hundred kg m² of inertia difference, and it fills a few N m s of wheel capacity
  in hours to a day.
* *Solar radiation pressure* (``solar_radiation_pressure_enabled``). This is the
  torque of sunlight on the spacecraft's surfaces. Each plate that the Sun shines
  on takes the force of the light it absorbs and the light it reflects, both
  specularly and diffusely:
  :math:`F = -P A \cos\theta\,[(1-\rho_s)\hat s + 2(\rho_s\cos\theta + \rho_d/3)\hat n]`.
  The pressure is scaled from its value at one astronomical unit by the Sun's
  distance. A plate that faces away from the Sun takes no force, and no plate
  takes any in eclipse. The torque is secular for an inertial hold and for a
  Sun-referenced hold.
* *Aerodynamic drag* (``aerodynamic_drag_enabled``). This is the torque of the
  atmosphere on the same surfaces. The flow is the spacecraft's velocity relative
  to the atmosphere, and the atmosphere rotates with the Earth:
  :math:`v_{rel} = v - \omega_\oplus \times r`. Each plate that faces the flow
  takes the force
  :math:`F = -\tfrac12 \rho |v_{rel}|^2 C_d A (\hat n \cdot \hat v)^+ \hat v`,
  with its own drag coefficient. The flow direction turns once per orbit, so
  during an inertial hold the torque largely averages out. The density is the
  uncertain input: it differs by a factor of twenty between quiet Sun and solar
  maximum.
* *Residual dipole* (``residual_dipole_body_a_m2``). The spacecraft has a magnetic
  dipole of its own, and the geomagnetic field exerts the torque
  :math:`m \times B` on it. For a dipole of a few A m² in low Earth orbit, this
  torque is of the order of solar radiation pressure.
* *Linear build-up* (``linear_buildup_rate_n_m``). This is a simplified model for
  studies that need a known dump cadence without a spacecraft mass and surface
  model. It applies a torque of the configured size along the momentum already
  stored, so the norm of the stored momentum grows at that rate, in N m s per
  second, at every attitude and orbit position. With ``capacity_n_m_s`` and
  ``thruster_dump`` set, the wheels reach the dump level after
  ``planning_level × capacity_n_m_s / linear_buildup_rate_n_m`` seconds of
  build-up, so a rate of ``planning_level × capacity_n_m_s / 43200`` calls for a
  dump every 12 hours. Dispatch begins a dump when the level is reached. A planner
  may place a dump earlier where that suits the plan, so the dumps in a plan are
  at most about that far apart. With
  per-wheel limits (``wheels`` and no ``capacity_n_m_s``) the load checked
  against the capacity depends on the momentum's direction in the body, and the
  interval is then at least this long.
* *Magnetorquer unloading* (``magnetorquer_max_dipole_a_m2``,
  ``magnetorquer_time_constant_s``). This is a negative source, because it removes
  momentum. The torquers command the dipole that would remove the stored momentum
  over the time constant, capped at their greatest dipole. At the cap, the
  unloading torque is the cap times the field. Magnetorquers turn the spacecraft
  only about axes across the field. They therefore take out the component of the
  stored momentum that lies across the field and leave the component along it.
  The component that is left turns as the field turns round the orbit.

Surfaces
^^^^^^^^

Sunlight and drag act on the plates in ``spacecraft_bus.surfaces``
(:class:`~conops.config.SurfaceModel`). Each plate is flat and has a centre, an
outward normal, an area, a specular and a diffuse reflectivity, and a drag
coefficient. The torques are taken about the model's centre of mass.

Three functions build plates from the rest of the configuration:

* :func:`~conops.config.box_surfaces` builds them from a box.
* :func:`~conops.config.panel_surfaces` builds them from the solar panels that
  have a geometry.
* :func:`~conops.config.telescope_surfaces` builds them from the telescopes'
  apertures.

When no surfaces are configured, :func:`~conops.config.guess_surfaces` builds a
placeholder. The placeholder is a 1.5 × 1.5 × 2 m box, the panels and the
apertures, about a centre of mass 5 cm behind the boresight. Its torques are of
the right order and nothing more, and a mission's mass properties should replace
it.

Plates do not shadow one another.

Atmosphere
^^^^^^^^^^

The density that drag uses comes from ``stored_momentum.atmosphere``
(:class:`~conops.config.AtmosphereConfig`). Its ``model`` field chooses between
two models:

* ``model: "table"`` (the default) is a piecewise exponential profile by geodetic
  height. It is Vallado's table for moderate solar activity and needs no data. It
  gives the density to within a factor of a few at any height a spacecraft flies.
* ``model: "msis"`` is NRLMSIS 2.1, through the optional ``pymsis`` package. The
  model is evaluated at the solar flux (``f107``, ``f107a``) and the geomagnetic
  activity (``ap``) that the run assumes. A run therefore states one level of
  activity and does not fetch the indices of its dates. Use this model where the
  density matters. Install it with the ``momentum`` extra (see
  :doc:`installation`).

``density_scale`` is a factor applied to the density of either model, for
sensitivity studies.

Geomagnetic field
^^^^^^^^^^^^^^^^^

The magnetorquers unload against the geomagnetic field, and the same field
torques the residual dipole. ``stored_momentum.geomagnetic_field`` chooses the
field model:

* ``"dipole"`` (the default) is a tilted dipole whose axis passes through the
  geomagnetic poles. Its strength is 31.2 µT at the magnetic equator on the
  surface and falls with the cube of the radius. It gives the strength and
  direction to ten or twenty per cent of the real field, which is enough for the
  torques' order of magnitude.
* ``"igrf"`` is the International Geomagnetic Reference Field, through the
  optional ``ppigrf`` package, evaluated at the sample's epoch. The package is in
  the ``momentum`` extra.

The telemetry reports the field at each sample in body coordinates
(``geomagnetic_field_body_t``). Where drag is tracked, it also reports the
atmosphere's density (``atmosphere_density_kg_m3``).

Sampling
^^^^^^^^

The torque is taken as linear between samples. How closely the samples are spaced
depends on whether the spacecraft is holding an attitude or slewing.

A held attitude is sampled at the simulation's step, which is the ephemeris
resolution. That is enough, since the torques on a held attitude vary only with
the orbit.

A slew is sampled more finely, wherever it falls. The simulations ask the ACS for
the attitude flown at intermediate times within the step. The intermediate times
are spaced every ``max_attitude_step_deg`` (5° by default) of motion at the
fastest configured slew rate. The orbit at each of those times comes from the
ephemeris's own interpolation between its samples (cubic Hermite in position and
velocity, which is how its constraints evaluate the orbit at such a time). The
planners' forecast samples the same way.

Tracking therefore works at whatever resolution the ephemeris has. The attitude
step is a convergence control. It does not guarantee a bound on the integration
error.

Configuration
-------------

The settings below are under ``spacecraft_bus.attitude_control.stored_momentum``.

* ``gravity_gradient_enabled``, ``solar_radiation_pressure_enabled`` and
  ``aerodynamic_drag_enabled`` (bool, default ``False``) select the sources that
  are tracked.
* ``atmosphere`` (:class:`~conops.config.AtmosphereConfig`) holds ``model``
  (``table`` or ``msis``), ``f107``, ``f107a`` and ``ap`` (150, 150 and 4 by
  default), and ``density_scale``.
* ``linear_buildup_rate_n_m`` (float or None) is the rate of the linear build-up
  model, in N m. None, the default, turns it off.
* ``geomagnetic_field`` is ``dipole`` or ``igrf``. The default is ``dipole``.
* ``magnetorquer_max_dipole_a_m2`` (float or None) and
  ``magnetorquer_time_constant_s`` (default 1800) describe the torquers. Set the
  dipole to None for a spacecraft without torquers.
* ``residual_dipole_body_a_m2`` (three floats or None) is the spacecraft's own
  dipole.
* ``initial_momentum_body_n_m_s`` (three floats) is the wheels' momentum at the
  start.
* ``max_attitude_step_deg`` (default 5) is the attitude step along slews.
* ``max_sample_interval_s`` (default 10, at most 10) applies where
  ``enforce_capacity`` is on. It is the longest interval, in seconds, that the
  enforcement forecast integrates over. The interval is shortened further to
  ``max_attitude_step_deg`` of motion at the fastest configured slew rate. With a
  torque source enabled, the ephemeris must be sampled at least this finely, and
  an error is raised otherwise. The run's own tracker samples at the ephemeris
  resolution whatever this setting is.
* ``capacity_n_m_s`` (float or None) is the wheels' total capacity, taken as the
  same about every axis. None takes the limit from ``wheels`` (see `Wheels`_), with
  each wheel held within its own capacity, and sets no capacity where there are no
  wheels.
* ``wheels`` (list of :class:`~conops.config.MomentumWheel`, default empty) lists
  the momentum wheels, each with its ``spin_axis``, ``capacity_n_m_s`` and position
  in the body. The momentum is shared among them and each limits it (see
  `Wheels`_).
* ``planning_level`` (default 0.8) is the fraction of the capacity at which a
  thruster dump is called for. The rest of the capacity is margin.
* ``thruster_dump`` (:class:`~conops.config.ThrusterDumpConfig` or None) describes
  the thruster dumps. ``duration_seconds`` (default 120) is how long the dump
  holds the spacecraft, and ``residual_fraction`` (default 0) is the fraction it
  leaves in the wheels. ``attitude``
  (:class:`~conops.config.activity_attitude.ActivityAttitude`) is the attitude the
  dump is fired at. Its ``kind`` is ``inherited`` (the default), which holds the
  attitude the spacecraft already has, or ``fixed``, which takes ``ra_deg``,
  ``dec_deg`` and ``roll_deg`` (see `Dumps`_). The ``power_positive`` kind is
  rejected for a dump. ``before_observation`` and ``inside_interruptible`` (both
  false by default) put a dump before an observation or inside one instead of
  after it, in dispatch and in the planners (see `Dispatch`_ and `Planners`_).
  ``before_every_slew`` (false by default) has dispatch and the planners take a
  dump before each slew to a new target. A dump needs a
  capacity. None means the spacecraft has no
  thrusters, and nothing empties the wheels. The telemetry shows the stored
  momentum as it grows, a planner logs where its forecast passes the capacity,
  and a planned simulation records a ``momentum_capacity`` event at the capacity
  (see `At the capacity`_). A queue simulation records no such event without
  thrusters.
* ``enforce_capacity`` (bool, default ``False``) enforces the capacity on the
  executed motion as well. Every slew and hold is certified against the capacity
  before it is flown, and an observation is admitted only where it fits. The run
  fails otherwise (see the capacity enforcement under :doc:`configuration`).
  Enforcement integrates into the same tracker as everything on this page, so it
  combines with the dumps: a dump empties the wheels, and enforcement forecasts on
  from what they hold.
* ``slew_momentum_enabled`` (bool, default ``False``) says whether the momentum
  that the body has while it slews counts against the capacity (see
  `Slews`_). It needs a capacity and an inertia tensor. Turning it on enables
  tracking, even with no torque source enabled.
* ``slew_rate_fractions`` (floats, default ``[1, 0.75, 0.5, 0.25, 0.125]``) lists
  the fractions of the configured slew rates at which a slew may be flown where
  its momentum does not fit. The list descends from 1, and the first fraction
  that fits is taken.
* ``roll_step_deg`` (integer, default 30) applies where ``enforce_capacity`` is
  on. It is the step, in degrees, of the rolls that are tried when an observation
  is admitted. The observation's preferred roll is tried first, and then every
  multiple of the step from 0° to below 360°. An observation that commands its
  own roll is tried at that roll only. The step must divide 360.

The following rules apply to the configuration as a whole:

* The inertia tensor's principal moments must be positive and satisfy the
  triangle inequalities. A planar body's equality is allowed within rounding.
* Enabling any source with no inertia tensor is an error.
* The tracker reloads the configuration at the start of every run, so changes
  between runs take effect without rebuilding the simulation.

A minimal configuration that tracks gravity gradient and drag with thruster dumps:

.. code-block:: yaml

   spacecraft_bus:
     inertia_tensor_body_kg_m2: [[1000, 0, 0], [0, 1200, 0], [0, 0, 800]]
     attitude_control:
       stored_momentum:
         gravity_gradient_enabled: true
         aerodynamic_drag_enabled: true
         atmosphere: {model: msis, f107: 120, f107a: 120, ap: 8}
         capacity_n_m_s: 4.0
         planning_level: 0.8
         thruster_dump: {duration_seconds: 180, residual_fraction: 0.05}

A configuration that uses only the linear build-up model and calls for a dump
every 12 hours (0.8 × 4.0 N m s at 7.407e-5 N m takes 43200 s):

.. code-block:: yaml

   spacecraft_bus:
     inertia_tensor_body_kg_m2: [[1000, 0, 0], [0, 1200, 0], [0, 0, 800]]
     attitude_control:
       stored_momentum:
         linear_buildup_rate_n_m: 7.407e-5
         capacity_n_m_s: 4.0
         planning_level: 0.8
         thruster_dump: {duration_seconds: 180}

Wheels
------

``wheels`` describes the momentum wheels themselves. Each
:class:`~conops.config.MomentumWheel` has:

* ``name`` (default ``Wheel``).
* ``spin_axis`` (three floats): the axis it spins about, in body coordinates,
  normalised to a unit vector.
* ``capacity_n_m_s`` (float): the greatest momentum it holds along that axis, in
  either sense.
* ``position_m`` (three floats or None), ``radius_m`` (default 0.15) and
  ``thickness_m`` (default 0.06): where it sits and its size, for the
  :doc:`3-D spacecraft plot <spacecraft_3d_visualization>`. None places it inside
  the bus along its spin axis.

What the wheels hold together is shared among them, and each is held within its
own capacity. The sharing is the capacity-weighted minimum-norm law
(:class:`~conops.config.WheelArray`): of all the ways to make the momentum up
along the spin axes, the one with the least sum of squared fractions of each
wheel's capacity. Three wheels have only one way; with more, a larger wheel takes
more. Each wheel's share is in the telemetry as ``wheel_momentum_n_m_s``, in the
order the wheels are configured.

The limit therefore depends on where the momentum points in the body. Three
orthogonal wheels of 4 N m s hold 4 N m s along any one spin axis, and 6.9 N m s
along the diagonal between all three, where each takes a third. As the spacecraft
turns, the same stored momentum moves between the wheels.

Everything on this page still works in one figure, ``total_capacity_n_m_s``: the
momentum the wheels hold whichever way it points, their weakest direction. What
is checked against it, and against the planning level, is the fullest wheel's
fraction of its own capacity as that fraction of the total: the norm along the
weakest direction and less along any other. So a dump is called for when a wheel
reaches the planning level of its own capacity, the capacity fault is a wheel at
its capacity, and slew momentum and ``enforce_capacity`` admit and certify motion
against each wheel. With several wheels a single figure would dump earlier than
the wheels need.

``capacity_n_m_s`` given alongside ``wheels`` replaces their limits with that one
figure, the same about every axis, as with no wheels; their shares are still
reported. Wheels whose spin axes do not span three dimensions cannot share a
momentum in every direction, so they need ``capacity_n_m_s`` and report no shares.

A four-wheel pyramid about the boresight, each wheel held within 4 N m s, with a
total of 5.3 N m s for the planning level:

.. code-block:: yaml

   spacecraft_bus:
     attitude_control:
       stored_momentum:
         gravity_gradient_enabled: true
         wheels:
           - {name: RW1, spin_axis: [0.577,  0.577,  0.577], capacity_n_m_s: 4.0}
           - {name: RW2, spin_axis: [0.577, -0.577,  0.577], capacity_n_m_s: 4.0}
           - {name: RW3, spin_axis: [0.577, -0.577, -0.577], capacity_n_m_s: 4.0}
           - {name: RW4, spin_axis: [0.577,  0.577, -0.577], capacity_n_m_s: 4.0}
         thruster_dump: {duration_seconds: 180}

Dumps
-----

Two mechanisms unload the wheels, and they are different in kind.

Magnetorquers unload continuously. They are a torque source in the integrator and
need no block of time in the schedule.

A thruster dump is a hold during which no science is observed. It is a
desaturation activity (``ScheduledActivity.desaturation``) that holds an attitude
for the dump's length, in the ``DESAT`` ACS mode, and unloads the wheels when it
ends. By default it holds the attitude the spacecraft already has. While the dump
holds:

* the telemetry reports ``DESAT``;
* an instrument that defines a mode named ``DESAT`` is in that mode;
* the attitude constraint scopes take an entry for ``DESAT``, which is hardware
  safety unless set;
* the bus power table takes an entry for ``DESAT``, which is the nominal power
  unless set.

Dumps are never timer-based. By default a dump does not change the attitude.

A firing attitude can be fixed instead, by setting ``thruster_dump.attitude`` to
the ``fixed`` kind with an RA, a Dec and a roll. The spacecraft then slews to that
attitude before every dump, and the dump's hold begins when the slew has ended.
The attitude is used as it is given. COAST does not work one out from the
thrusters' mounting or from the direction of the Sun.

Dispatch does not start the slew to a fixed firing attitude while a visit of an
observation sequence is under way. The dump waits for the visit to end. The
planners plan the slew from the attitude of whatever precedes the dump, and the
dump begins when that slew ends.

A dump can also be written into an observation sequence as a step with
``momentum_dump`` set (see :doc:`planning`). That dump is held at the step's own
pointing for the step's duration, and the ``duration_seconds`` and ``attitude`` of
``thruster_dump`` do not apply to it.

A fixed firing attitude can be blocked when a dump is called for: the Earth's limb
crosses any inertial attitude once an orbit, for example. The dump then waits for
the attitude, and neither dispatch nor the planners stop:

* Dispatch moves the dump to the first time the attitude can be held for the whole
  firing. If the slew or the firing is still not allowed at that time, the dump
  waits a step and tries again. Only one dump waits at a time, and observing goes
  on until it, as long as the forecast over each observation stays under the
  wheels' capacity.
* A dump gives way to a scheduled activity that it would make late: one that
  could not begin by its latest start once the firing and the turn from the firing
  attitude to the activity's own are over. It does not give way where the wheels
  would reach their capacity meanwhile.
* The planners reserve the firing when the slew to the attitude arrives, where the
  attitude can be held for the firing from then. Otherwise they reserve it at the
  first time the attitude can be held for it, one longest slew later, so that the
  slew to the attitude is flown while the attitude is allowed. Where the firing
  attitude cannot be reached from what precedes the dump, because the spacecraft
  can neither stay where it is nor wait at the firing attitude, the plan holds a
  safe attitude just before the dump. The hold is an entry named
  ``Hold before thruster dump``, at an attitude chosen as for any activity that
  holds the attitude it finds.
* Where a planner cannot reserve one of its own dumps at the time chosen, it moves
  that dump later by one longest slew and builds the plan again. A mission
  activity that cannot be reserved is still an error.
* Where the attitude cannot be held for a firing in the rest of the run or the
  plan, no dump is made, and the next run or plan calls for it again.
* The wait is not bounded by the wheels' capacity in dispatch. If the wheels reach
  their capacity while a dump waits, the capacity fault is recorded as for any run
  in which a dump comes too late. The planners look no later than where their
  forecast reaches the capacity.
* In safe mode no turn is made. An activity with a fixed attitude that comes due
  in safe mode is held at the attitude safe mode has, and a dump that comes due
  there is not begun. Where safe mode begins while an activity turns to its
  attitude or holds it, the activity runs on at the attitude safe mode has and is
  recorded there, not at the attitude it asked for. A dump stops where safe mode
  began and unloads nothing.

The rest of this section describes when a thruster dump happens. Dispatch, which
selects observations as a queue simulation runs, calls for dumps from the momentum
the wheels hold. The planners reserve dumps in a plan from a forecast.

Dispatch
^^^^^^^^

Dispatch calls for a dump when the stored momentum reaches the planning level,
which is the ``planning_level`` fraction of the capacity. The dump goes between
observations. The observation under way runs on, and the dump begins once it has
ended and before another starts. The margin between the planning level and the
capacity is what this wait draws on.

Dispatch also looks ahead. Before it begins an observation, it forecasts the
momentum over that observation, starting from the wheels as they are. A visit of
an observation sequence (see :doc:`planning`) is forecast whole: every step at its
own pointing, with the slews between the steps and the cleanup after the last.
A step with ``momentum_dump`` set unloads the wheels in the forecast when it ends,
as it does when the visit runs, so a visit that stores more than the capacity over
its whole length is admitted when the stretch before each dump step and the
stretch after it each stay under the capacity. What dispatch does next depends on
what the forecast reaches.

* Where the forecast reaches the planning level before the observation would
  collect, the wheels are emptied first: the dump goes before the observation.
* Where the forecast reaches the planning level during the observation but does
  not reach the capacity, the observation runs and the dump follows it.
* Where the forecast would reach the capacity during a plain observation, the
  observation is bounded to end where the planning level is reached, and the dump
  follows. If the observation's minimum snapshot is collected later than that and
  still fits, the observation ends there instead. If the minimum snapshot does
  not fit within the capacity from the wheels as they are, the wheels are emptied
  first and the observation is left for a later selection. If it does not fit
  even from empty wheels, the observation is held out of this selection and the
  reason is logged. It is not marked done, because the torque varies round the
  orbit and the minimum snapshot may fit later.
* Where the forecast would reach the capacity during a visit, the visit is not
  cut. The wheels are emptied first if the visit fits from empty wheels. If it
  does not fit even then, the visit is rejected and marked done, and the reason
  is logged.

With ``thruster_dump.before_observation`` set, dispatch takes the dump before an
observation whose forecast reaches the planning level while it collects, instead
of after it. It does so only where a second forecast over the same observation,
started from what the dump would leave in the wheels, stays under the planning
level. An observation that reaches the level even from emptied wheels is handled
as it is without the setting, because a dump before it would not keep it under
the level.

With ``thruster_dump.inside_interruptible`` set, a dump that is called for at the
planning level during an observation begins without waiting for the observation
to end, provided the observation's category has ``interruptible`` set (see
:doc:`configuration`) and the observation is not a visit of an observation
sequence. The observation's collection stops, its cleanup and handoff budget is
paid, and the dump is held. At the first selection after the dump, dispatch
offers only the interrupted target, so that target is observed again for the
exposure it has left where it can still be admitted. Where it cannot, the
selection is made among all targets. Each part of the observation is a plan entry
of its own. The wheels are unloaded only when the dump's firing ends, so before
dispatch begins such an observation it forecasts the stored momentum from the
time the level is reached to the end of the cleanup and handoff budget and of
the firing that follows it. Where that forecast stays under the capacity, the
observation is not shortened and the dump is taken inside it when the level is
reached. Where the forecast reaches the capacity, the observation is shortened to
end at the planning level, with its cleanup and handoff paid by then, and the
dump follows it. A minimum snapshot can end later than the planning level; where
the dump that follows it would then fire too late to stay under the capacity, the
dump is taken first if the snapshot and the dump after it fit from emptied
wheels, and the target is held out of the selection if they do not. An
observation of a category that is not interruptible is handled as it is without
the setting, and the dump follows it.

With ``thruster_dump.before_every_slew`` set, dispatch takes a dump before each
slew to an observation of a target other than the one it observed last, whatever
the wheels hold. The dump is held at the attitude ``thruster_dump.attitude``
gives, and the observation is selected again when the dump has ended. No second
dump is taken where one has already ended since the last slew to an observation,
for example a dump called for at the planning level after the observation before,
or a ``momentum_dump`` step that ends a visit of an observation sequence.
A further snapshot of the target observed last gets no dump, and neither do the
slews between the steps of a visit. A Target of Opportunity that interrupts an
observation is slewed to without a dump. The dumps called for at the planning
level and at the capacity are taken as they are without the setting.

The planners read ``before_observation`` and ``inside_interruptible`` too, and
place the dump from their own forecast. They also take the dump that
``before_every_slew`` asks for (see `Planners`_).

A consecutive observation group (see :doc:`planning`) with
``momentum_dumps_inside`` set to false keeps the dumps called for at the planning
level out of the time between its first observation and its last. When the
group's first observation is selected, dispatch forecasts the momentum over the
time the group's members still take: their remaining science, their setup and
cleanup, and the calibration steps of a member that is an observation sequence.
This forecast holds the first observation's attitude throughout and leaves out
the slews and the waits between members, so it is an estimate of what the group
stores. Where it reaches the planning level, and the same forecast started from
what a dump would leave in the wheels does not, the dump goes before the first
observation. Once the group has collected science, a dump called for at the
planning level waits until the group's last observation has ended, or until the
group ends early at a member that can no longer be observed, and the group's
observations are selected while the dump waits. A dump with a fixed firing
attitude that was called for before the group began and has not yet fired waits
in the same way. ``before_observation``, ``inside_interruptible`` and
``before_every_slew`` do not apply to the group's observations while the group is
under way. The capacity still
applies inside the group: a forecast that would reach the capacity during one of
its observations is handled as described above for any observation, and a dump
at the capacity is taken when the capacity is reached (see `At the capacity`_).
A dump that such a forecast puts before one of the group's observations fires
before that observation and does not wait for the group's last one.
The planners apply the setting from their own forecast (see `Planners`_).

An observation category (see :doc:`configuration`) with
``thruster_dumps_at_pointing`` set to false takes no thruster dump at the pointing
of its observations. The setting applies to a dump that holds the attitude the
spacecraft has when the dump begins, which is the default
``thruster_dump.attitude``. Such a dump is at the pointing of a target when it
begins during an observation of the target, counted from the start of the slew to
it, or while the boresight is within 0.001° of the target's right ascension and
declination. An instrument mounted off the boresight puts the boresight away
from its target's coordinates, so while the spacecraft holds the attitude of the
request it last slewed to, that request's coordinates are tested as well. A visit
window can point a visit elsewhere than its request (``VisitWindow.ra``), so
while the spacecraft holds the attitude of the visit it last slewed to, it is at
the pointing of that visit's request.
Dispatch tests against every queued target of the
category, so the rule covers the time before an observation that follows another
at the same pointing, and the time after an observation until the spacecraft
slews away. A step of an observation sequence that points away from its target is
at the target's pointing only while the visit is under way.

While the spacecraft is at such a pointing, dispatch begins no dump below the
capacity. A dump called for at the planning level waits, and the next observation
is selected while it waits, so the dump follows that observation unless its
category also has the setting. ``inside_interruptible`` begins no dump inside an
observation of the category, and ``before_observation`` and ``before_every_slew``
place no dump before a slew that starts at the pointing. An observation admitted
from the pointing begins without a dump where its forecast stays under the
capacity. Where its forecast reaches the capacity, a plain observation is
shortened to its minimum snapshot as described above, if that fits within the
capacity, and the dump follows it.

No dump can be taken between the slew to the pointing and the slew away from it,
so dispatch looks ahead when it admits an observation from an attitude at which a
dump may be taken. The time it looks over begins with the observation selected,
where its own category has the setting. It continues through the members of the
observation's consecutive group (see :doc:`planning`) that follow it, for as long
as no dump can go between one member and the next: either the earlier member's
category has the setting, or the later member's category has it and the two
members have the same pointing. It ends with the last of these observations whose
category has the setting. Dispatch forecasts the momentum over that time as it
does for a group with ``momentum_dumps_inside`` set to false: the forecast holds
the selected observation's attitude, counts the time the following members still
take, and leaves out the slews and the waits between members. Where the forecast
reaches the capacity, and the same forecast started from what a dump would leave
in the wheels does not, dispatch takes the dump before the slew to the selected
observation. A group with ``momentum_dumps_inside`` set to false does not hold
this dump back.

A dump that an observation needs before it begins, called for while the
spacecraft is at such a pointing, fires at the attitude of that observation where
the observation is at another pointing and its category takes dumps there. The
spacecraft slews to that attitude, fires, and the observation is selected after
the dump. The log entry of the dump says "at the attitude of" the observation.

Where a dump before the slew does not keep the forecast under the capacity,
dispatch logs that and admits the observation as it does without the setting. A
dump that is then taken at the pointing, before an observation or at the capacity
(see `At the capacity`_), is logged with the target whose pointing it is. The same
happens when the spacecraft stays at the pointing after the observation with
nothing else to observe until the wheels are full. The setting does not change
where a dump with a fixed firing attitude is taken, and it does not apply to the
``momentum_dump`` steps of an observation sequence or to a scheduled desaturation
activity. With ``enforce_capacity`` on, observations are admitted by the capacity
enforcement and the look-ahead is not made. The planners apply the setting from
their own forecast (see `Planners`_).

At the capacity
^^^^^^^^^^^^^^^

The capacity is a red line. Where the stored momentum reaches it, fault
management records a ``momentum_capacity`` event against the ``stored_momentum``
state. The event names the observation under way, if there is one. No safe mode
is requested. A queue simulation records the event only where thruster dumps are
configured.

The dump is then an emergency and does not wait for the observation to end. It
begins once the observation's cleanup and handoff budget is paid, and the
observation's collection is stopped a budget before the dump begins. The same is
done before a target-of-opportunity preemption. When the wheels are unloaded, a
second event clears the state.

A planned simulation records the event the same way, against the plan entry under
way. It relies on the plan's dumps, and unloads the wheels at the end of each
entry marked ``desaturation``.

Planners
^^^^^^^^

Every plan built with momentum tracking on is forecast for it.
:class:`~conops.schedulers.momentum.MomentumForecast` integrates the configured
sources along the plan's timeline with the same tracker. It integrates each slew
along its path, each observation, contact, charge and activity at its attitude,
and the idle time between them at the attitude held. Each thruster dump unloads
the wheels as it ends.

Where the forecast reaches the planning level and the spacecraft has thrusters,
the planner reserves a dump. The dump is a desaturation activity that holds the
attitude of whatever precedes it, or the fixed firing attitude where one is
configured. The planner keeps the science placed before the dump as it is, and
plans on from there with the dumps reserved so far.

As in dispatch, the dump goes between observations. Its place depends on the
observation inside which the planning level is reached:

* The dump goes after that observation where the capacity is not reached before
  the dump would end.
* Where the capacity would be reached by then, and the observation fits from
  empty wheels, the dump goes before the observation.
* Where the capacity would be reached by then, and the observation does not fit
  from empty wheels, a visit is left out and a plain observation is cut at the
  planning level.

With ``thruster_dump.before_observation`` set, the planner forecasts the plan a
second time with the wheels unloaded where that observation begins. Where the
second forecast stays under the planning level until the observation has ended,
the dump goes before the observation. Where it does not, the dump is placed as it
is without the setting.

With ``thruster_dump.inside_interruptible`` set, the planner splits a plain
observation of an interruptible category where the planning level is reached
inside it. The dump is reserved as a fixed activity, and the plan is built again
around it: the observation's collection ends its cleanup and handoff budget
before the firing begins, and the exposure the observation has left is planned
after the dump with the other science. The firing begins once that budget is paid
from the time the level is reached, where the forecast stays under the capacity
until the firing ends. Otherwise the firing begins when the level is reached and
the collection ends that much earlier. A plan holds no snapshot shorter than the
target's minimum snapshot, so the observation is split only where it has
collected that much before the dump. Where the level is reached earlier in the
observation than that, the dump goes before the observation, provided the
observation then ends under the level or can be split later. A replan of a
rolling run that starts where an earlier plan split an observation finds the
level reached as the second part begins, and reserves the dump there again. A
visit of an observation sequence and an observation of a category that is not
interruptible are not split.

A consecutive observation group with ``momentum_dumps_inside`` set to false is
under way in a plan from the start of its first observation to the end of its
last, and from the start of the plan where the group collected science before the
plan was made, as in a replan of a rolling run that falls inside the group. Where
the planning level is reached while the group is under way, the planner places
the dump by the first of the rules below that applies. The forecast it uses is
the plan's own, so it covers the members the group still has to observe together
with the slews and waits between them.

* Where the group has not begun, the planner forecasts the plan again with the
  wheels unloaded where the group's first observation begins. If that forecast
  stays under the planning level until the group's last observation has ended, the
  dump goes before the first observation.
* Otherwise the dump goes after the group's last observation, provided the
  capacity is not reached before the dump would end there.
* Where the capacity would be reached by then and the group has not begun, the
  dump goes before the first observation if the group then stays within the
  capacity. The planning level is then reached inside the group, and the dump
  called for there goes after the last observation.
* Where the group has begun, or does not fit within the capacity from unloaded
  wheels, the dump goes between two members: before the member in which the
  capacity would be reached, or after the last member that ends before the
  capacity is reached. No other science is planned between the members on either
  side of that dump.

``before_observation`` and ``inside_interruptible`` do not apply to the
observations of such a group.

An observation category with ``thruster_dumps_at_pointing`` set to false takes no
thruster dump at the pointing of its observations, as in dispatch. The planner
applies it to a dump that holds the attitude the spacecraft has, which is the
default ``thruster_dump.attitude``. Once the planner has found a place for a dump
as described above, it tests the attitude the dump would hold there: the attitude
of the plan entry the spacecraft was last slewed to before the dump begins, or the
attitude the plan starts from. The spacecraft is at a target's pointing after a
plain observation of the target, including one that a visit window points
elsewhere than the request (``VisitWindow.ra``), for as long as it stays there
before the next slew. It is also at the pointing while the boresight, or the
coordinates of the observation whose attitude it holds, are within 0.001° of the
target's coordinates, of one of its visit windows, or of the attitude the target
is observed at with an instrument mounted off the boresight. A replan of a
rolling run that starts at such a pointing is covered by the test on the attitude
the plan starts from.

Where the dump would fire at such a pointing, the planner follows its forecast
along the plan to the first later entry that leaves the spacecraft at another
attitude. The plan holds every wait before that entry, such as the wait for a
time with no antenna repoint before an observation whose category forbids
repoints, so the forecast covers those waits. The dump is then placed by the
first of these rules that applies:

* The dump goes after that entry, where the capacity is not reached before the
  dump would end there.
* The dump goes before that entry and fires at that entry's attitude, where the
  entry is an observation and the capacity is not reached before the dump would
  end. The spacecraft slews from the pointing to that attitude and fires there
  before the observation begins.
* The dump goes before the slew to the first of the observations that keep the
  spacecraft at the pointing, where the wheels unloaded there stay within the
  capacity until a dump can next be taken. This is the case of a consecutive
  group whose second member is at the pointing of its first and would reach the
  capacity: the dump goes before the first member.
* Otherwise the dump stays where it was placed, and the log entry of the dump
  names the target whose pointing it is taken at.

Where nothing later in the plan leaves the pointing and the capacity is not
reached, no dump is reserved, and the log says that the dump is left to the next
plan. The planner places no observation at such a pointing directly before a
reserved dump that holds the attitude it finds, so a search that moves
observations cannot bring a dump to the pointing. A plan built with a dump
reserved can still differ before the dump from the plan the dump was placed in,
for example where a planner leaves out the first part of an observation that the
dump was to split. The planner therefore tests every reserved dump again against
each plan it builds, and places a dump that the plan leaves at such a pointing
again by the rules above. ``inside_interruptible`` splits no observation at such
a pointing. The setting does not apply to a dump with a
fixed firing attitude, to the ``momentum_dump`` steps of an observation sequence,
to a scheduled desaturation activity, or to the dump that the planner reserves
before an observation whose slew would reach the capacity (see `Slews`_).

With ``thruster_dump.before_every_slew`` set, a planner takes a dump before each
slew to an observation of another request than the one observed last, as dispatch
does. The planner finds the slew to the observation from the end of a dump that
begins when the plan entry before the observation ends, so the slew starts at
least the dump's length after that entry. A dump with the default firing attitude
holds the attitude that entry leaves. When the plan is finished, such a dump is
written on the last simulation steps before the slew starts, which is where
dispatch takes it; where the attitude cannot be held in the dump's mode then,
the dump stays at the end of the entry before. With a fixed firing attitude the
spacecraft slews there when that entry ends, the dump fires from the first time
the attitude can be held for the dump's length, and the slew to the observation
starts from the firing attitude. Every planner kind finds the slew to an
observation through the same two functions, and both find it from the end of
this dump, so an observation that a search moves or removes takes its dump with
it. The dump is written to the plan as a desaturation activity, and the forecast
of the stored momentum unloads the wheels where it ends.

The planner takes no such dump in the cases where dispatch takes none: before a
further snapshot of the request observed last, between the steps of a visit,
after a visit that ends in a ``momentum_dump`` step, after a scheduled
desaturation activity or a dump reserved at the planning level, between the
members of a consecutive group with ``momentum_dumps_inside`` set to false, and
while the spacecraft is at a pointing whose category sets
``thruster_dumps_at_pointing`` to false. Where a pass, a charge or another
activity separates two snapshots of one request, the planner keeps time for a
dump after it when it finds the slew, and leaves the dump out when the plan is
finished, so that time stays idle. With a fixed firing attitude the slew to the
observation was found from the firing attitude, so the finished plan gives the
observation a slew from the entry before it instead, and the observation collects
when it did. The dump is taken in that case only where no slew from the entry
before is allowed. A rolling-horizon run gives each replan the request of the last
observation slew flown or committed and whether a dump has ended since, so a
replan that falls between a dump and the slew it precedes takes no second dump.
The planner's battery forecast counts the time of such a dump as idle time.

Where the planning level is reached outside any observation, the dump goes at
that time. If that time falls inside a scheduled activity or a tracked ground
station pass, the dump goes after it where the capacity is not reached before the
dump would end, and before it otherwise.

A dump found earlier than one already reserved replaces that dump and those after
it.

The planner works in passes. A pass reserves a dump for each crossing of the
planning level that the forecast reaches in turn, with the wheels unloaded at
each dump before it, and then builds the plan again once. A dump that overlaps
planned work, or that has a fixed firing attitude, is the last one its pass
reserves, because the plan after it has to be built again before later dumps can
be placed. The next pass checks those dumps against the plan as built. The passes of one plan share the spans integrated so
far. Each span is keyed on its times, its attitude or slew, and the momentum it
starts from, so a pass integrates only from its new dump onwards.

A rolling-horizon run gives each replan the momentum it will have when its horizon
starts.

Without thrusters the plan stands, and the log says where the forecast passes the
capacity. See :doc:`planning`, Planning within the wheels.

Slews
-----

The momentum tracked is the whole spacecraft's. While the body turns at an angular
velocity :math:`\omega`, the body itself has :math:`I\omega` of that momentum
and the wheels hold the rest. What the wheels hold is the actuator momentum,
:math:`R H - I\omega` in body coordinates, where :math:`H` is the stored vector in
inertial coordinates. At rest the stored momentum and the actuator momentum are
the same.

Along a slew the body's share is large. A 1000 kg m² body turning at 0.5°/s
has 8.7 N m s, an order of magnitude above a day's build-up from the
environment on the example orbit. The simulations and the planners' forecast
therefore give the tracker the body's rate at every sample. The simulations take
the rate from the ACS's executed motion, and the forecast takes it from the slew's
profile. The telemetry reports what the wheels hold beside the stored momentum.

What the capacity means
^^^^^^^^^^^^^^^^^^^^^^^

What ``capacity_n_m_s`` means is set by ``slew_momentum_enabled``.

* Off, which is the default, the capacity is the room left for stored momentum at
  the configured slew rates. Only the stored momentum is checked against it. The
  body's share is reported and not counted.
* On, the capacity is the wheels' whole capacity, and what the wheels hold along
  each slew is checked against it. A slew's momentum must fit the room that the
  stored momentum leaves.

The body's share is a transient and is not what a dump removes. The planning
level, and the dumps it calls for, are therefore on the stored momentum alone. The
capacity, in fault management and in the forecast's checks, is on what the wheels
hold.

Slower slews
^^^^^^^^^^^^

With ``slew_momentum_enabled`` on, a slew whose momentum does not fit is flown
slower.

Dispatch does this after it has chosen an observation. It forecasts what the
wheels hold over the slew into the observation, starting from the wheels as they
are, at each of ``slew_rate_fractions`` in turn, and flies the slew at the first
fraction that fits. Acceleration and settling are unchanged, so the slew takes
longer and the observation's collection starts later.

The planners do the same for a plan. Where the forecast finds a slew in which the
wheels reach the capacity, the observation's slew is capped at the next fraction
and the plan is built again. Every plan entry has ``slew_rate_fraction``. A
planned simulation flies the slew at that fraction, and dispatch honours it as the
first fraction it tries.

Slews that fit at no rate
^^^^^^^^^^^^^^^^^^^^^^^^^

Slowing a slew is not always enough. There are two cases.

In the first, no fraction fits from the wheels as they are, but the slowest
fraction fits from empty wheels. The wheels are then emptied first. Dispatch calls
for a thruster dump and the observation follows it, and the planners reserve a
dump before the observation. Without thrusters, dispatch holds the observation
out, and a plan stands with the overload logged.

In the second, the slowest fraction does not fit even from empty wheels, so the
slew cannot be flown within the capacity at all. Dispatch holds the observation
out and marks it done, and the planners leave it out.

Slews inside a visit
^^^^^^^^^^^^^^^^^^^^

Dispatch forecasts every slew in a visit, including pointing changes and roll-only
transitions between steps. It admits a rate fraction that fits the entire visit,
uses that fraction for the later steps and their timing, and checks the remaining
visit again against the actual wheel state before each step. The planners also
forecast every slew along a plan, step slews included.

Telemetry and reporting
-----------------------

Housekeeping telemetry contains the following at every step:

* each source's torque by name (``disturbance_torques_body_n_m``) and their total
  (``disturbance_torque_body_n_m``);
* the stored momentum in body coordinates and its norm
  (``stored_momentum_body_n_m_s``, ``stored_momentum_norm_n_m_s``);
* what the wheels hold, which is the stored momentum less the body's own while it
  turns (``actuator_momentum_body_n_m_s``, ``actuator_momentum_norm_n_m_s``);
* each configured wheel's share of it (``wheel_momentum_n_m_s``);
* the geomagnetic field in body coordinates, where a source uses one
  (``geomagnetic_field_body_t``);
* the atmosphere's density, where drag is tracked (``atmosphere_density_kg_m3``).

The event log contains ``MOMENTUM`` events for each dump called for, each unload,
each slew flown slower and each selection decision the forecast makes. Fault
management reports the capacity events.

The timelines (:doc:`visualization`) draw dumps on the activities row. The
momentum example notebook plots the stored momentum with each source's share,
emptied at every dump.

What is left out
----------------

* The momentum of a slew between the samples. The body's rate is sampled every
  ``max_attitude_step_deg`` of motion, so a peak between samples is read a sample
  late. The attitude step is the convergence control.
* Self-shadowing between plates, for sunlight and drag alike.
* A thruster firing attitude worked out from the thrusters' mounting or from the
  Sun. A dump holds the attitude the spacecraft has, or the fixed attitude set in
  ``thruster_dump.attitude``.
* Propellant accounting for dumps.
* Redistributing momentum among redundant wheels. More than three wheels share
  the momentum by one fixed law, so they are full a little before the most that
  any sharing could hold. Wheel speeds, zero crossings, friction and a failed
  wheel are not modelled.
* The wheels' individual limits where the planners bound an idle hold's escape.
  There the norm of the stored momentum is used in place of the fullest wheel's
  share, and the norm is never less than that share.
* The accuracy of the environment. The built-in atmosphere table and the dipole
  field are order-of-magnitude models. The optional ``msis`` and ``igrf`` models
  are the ones to use where the numbers matter. The density's solar-activity
  inputs are what the run assumes and are not a forecast.
