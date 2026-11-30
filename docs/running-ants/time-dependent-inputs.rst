Time-Dependent Problems
===============================================

Time-dependent problems add temporal evolution to the neutron transport equation
and require additional parameters beyond the standard inputs.


Time Stepping Parameters
------------------------

Time stepping is configured via a ``TimeDependentData`` object:

.. code-block:: python

    from ants.datatypes import TimeDependentData, TemporalDiscretization

    time_data = TimeDependentData(
        steps=100,    # number of time steps
        dt=0.01,      # time step size (seconds)
        time_disc=TemporalDiscretization.BDF1,  # optional; BDF1 is the default
    )

In 2D, ``dt`` can also be an array with the width of each step, shape
``(steps,)``, for backward Euler and TR-BDF2 in ``timed2d``, ``hybrid2d``, and
``vhybrid2d.adaptive_time_dependent``. Small steps after a source turns on or
off and larger steps after that resolve the fast transient for fewer steps::

    # Steps from dt / 64 growing by 1.5 up to dt
    widths = np.minimum(dt / 64 * 1.5 ** np.arange(steps), dt)
    time_data = TimeDependentData(steps=steps, dt=widths)


Time Integrators
----------------

Four time integration schemes are available via the ``TemporalDiscretization`` enum:

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Enum value
     - Order
     - Type
     - Notes
   * - ``BDF1``
     - 1st
     - Implicit
     - Backward Euler. Default. Unconditionally stable; lowest accuracy.
   * - ``BDF2``
     - 2nd
     - Implicit
     - Second-order backward difference. More accurate than BDF1 for smooth
       transients; still unconditionally stable.
   * - ``CN``
     - 2nd
     - Implicit
     - Crank-Nicolson. Second-order; can exhibit oscillations on stiff problems.
       Requires edge-based initial flux (see below).
   * - ``TR_BDF2``
     - 2nd
     - Implicit
     - Trapezoidal Rule / BDF2 composite. Combines CN accuracy with BDF2
       damping. Recommended for stiff multigroup problems. Requires edge-based
       initial flux (see below).


Initial Flux
------------

The initial angular flux in ``SourceData`` is at the cell centers for BDF1 and
BDF2, and at the cell edges for CN and TR-BDF2.

**BDF1 and BDF2** — cell-centered initial flux:

.. code-block:: python

    # 1D: shape (I, N, G)
    sources = SourceData(
        initial_flux=np.zeros((cells_x, angles, groups)),
        ...
    )

    # 2D: shape (I, J, N², G)
    sources = SourceData(
        initial_flux=np.zeros((cells_x, cells_y, angles**2, groups)),
        ...
    )

    # 3D: shape (I, J, K, N, G), N is the number of ordinates
    sources = SourceData(
        initial_flux=np.zeros((cells_x, cells_y, cells_z, ordinates, groups)),
        ...
    )

**CN and TR-BDF2** — edge-based initial flux. In 1D this is still
``initial_flux``, with one more row than there are cells. In 2D the x and y
faces are passed separately as ``initial_flux_x`` and ``initial_flux_y``, and
3D adds the z faces as ``initial_flux_z``:

.. code-block:: python

    # 1D: initial_flux shape (I+1, N, G)
    sources = SourceData(
        initial_flux=np.zeros((cells_x + 1, angles, groups)),
        ...
    )

    # 2D: initial_flux_x shape (I+1, J, N², G), initial_flux_y shape (I, J+1, N², G)
    sources = SourceData(
        initial_flux_x=np.zeros((cells_x + 1, cells_y, angles**2, groups)),
        initial_flux_y=np.zeros((cells_x, cells_y + 1, angles**2, groups)),
        ...
    )

    # 3D: initial_flux_x shape (I+1, J, K, N, G), initial_flux_y shape
    # (I, J+1, K, N, G), initial_flux_z shape (I, J, K+1, N, G)
    sources = SourceData(
        initial_flux_x=np.zeros((cells_x + 1, cells_y, cells_z, ordinates, groups)),
        initial_flux_y=np.zeros((cells_x, cells_y + 1, cells_z, ordinates, groups)),
        initial_flux_z=np.zeros((cells_x, cells_y, cells_z + 1, ordinates, groups)),
        ...
    )


Time-Dependent Sources
-----------------------

Sources that vary in time have a leading time axis of size ``T``:

* **1D external**: shape ``(T, I, N, G)``
* **2D external**: shape ``(T, I, J, N², G)``
* **3D external**: shape ``(T, I, J, K, N, G)``
* **1D boundary**: shape ``(T, 2, N/2, G)``
* **2D boundary x**: shape ``(T, 2, J, N²/2, G)``
* **2D boundary y**: shape ``(T, 2, I, N²/2, G)``
* **3D boundary x**: shape ``(T, 2, J, K, N/2, G)``
* **3D boundary y**: shape ``(T, 2, I, K, N/2, G)``
* **3D boundary z**: shape ``(T, 2, I, J, N/2, G)``

Boundary sources only hold the incoming angles of each side. Angle and group
dimensions of size 1 are broadcast (see :doc:`standard-inputs`). In 3D, ``N`` is
the number of ordinates. The lower side takes the ordinates with a positive
cosine on that axis and the upper side the ones with a negative cosine, kept in
the order of the quadrature.

``T`` is 1 for a source that is constant in time. Otherwise it depends on the
time integrator, with ``edges_t = np.linspace(0, t_final, steps + 1)``, or
``edges_t = np.concatenate(([0.0], np.cumsum(dt)))`` for steps of different
widths:

.. list-table::
   :header-rows: 1
   :widths: 16 22 22 40

   * - Integrator
     - External ``T``
     - Boundary ``T``
     - Times
   * - ``BDF1``, ``BDF2``
     - ``steps``
     - ``steps``
     - ``edges_t[1:]`` for both
   * - ``CN``
     - ``steps + 1``
     - ``steps``
     - External at ``edges_t``, boundary at ``edges_t[1:]``
   * - ``TR_BDF2``
     - ``2 * steps + 1``
     - ``2 * steps``
     - External at ``ants.gamma_time_steps(edges_t)``, boundary at
       ``ants.gamma_time_steps(edges_t)[1:]``

The time axis is always required, so a steady source of shape ``(I, N, G)``
must be reshaped to ``(1, I, N, G)``. For a steady source repeated across all
steps, use::

    from ants.external1d import time_dependence_constant
    external = time_dependence_constant(external_ss)  # adds T=1 leading dimension

Helper functions such as ``ants.boundary1d.time_dependence_decay_02()`` and
``ants.boundary2d.time_dependence_decay_03()`` generate time-dependent boundary
arrays from a base boundary condition and a time axis.

A dense time-dependent source stores every angle and group of every step. A
``CompactSource`` (see :doc:`standard-inputs`) stores each spatial profile once,
with an index of shape ``(T, N, G)`` when the profiles change between steps and
an optional amplitude ``scale`` of shape ``(T,)``. The solvers expand one step at
a time, so a decaying one-group boundary source costs a few values per step
instead of ``N x G``::

    from ants.datatypes import CompactSource

    # Left boundary in group 2, decaying exponentially in time
    values = np.array([[1.0], [0.0]])       # (2, S) for [x(0), x(X)]
    index = np.full((1, groups), -1)        # (1, G), same for all angles
    index[0, 2] = 0
    scale = np.exp(-edges_t[1:] / 1e-6)     # (T,)
    boundary_x = CompactSource(values, index, scale=scale)

An existing dense array is converted with ``CompactSource.from_dense(array,
time=True)``, or ``CompactSource.from_steps(...)`` from one step at a time.
Compact boundary indices cover all angles; only the incoming angles are used.


Available Time-Dependent Solvers
---------------------------------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Module
     - Description
   * - ``ants.timed1d``
     - One-dimensional time-dependent solver
   * - ``ants.timed2d``
     - Two-dimensional time-dependent solver
   * - ``ants.timed3d``
     - Three-dimensional time-dependent solver
   * - ``ants.hybrid1d``
     - 1D time-dependent with collision-based hybrid acceleration
   * - ``ants.hybrid2d``
     - 2D time-dependent with collision-based hybrid acceleration
   * - ``ants.hybrid3d``
     - 3D time-dependent with collision-based hybrid acceleration
   * - ``ants.vhybrid1d``
     - 1D time-dependent with vectorized hybrid (per-step coarse resolution)
   * - ``ants.vhybrid2d``
     - 2D time-dependent with vectorized hybrid (per-step coarse resolution)
   * - ``ants.vhybrid3d``
     - 3D time-dependent with vectorized hybrid (per-step coarse resolution)

All modules expose a public function ``time_dependent()``. ``vhybrid1d`` and
``vhybrid2d`` also have ``adaptive_time_dependent()``, which picks the coarse
resolution of each step (see :doc:`../hybrid-method/adaptive`).


Hybrid Methods for Acceleration
--------------------------------

The collision-based hybrid method decomposes the problem into:

* **Uncollided component**: solved on the fine angular/energy grid
* **Collided component**: solved on a coarser angular/energy grid

This reduces computational cost when the collided flux is smoother than the
uncollided flux (common in multigroup streaming-dominated problems).

Standard hybrid (``hybrid1d``, ``hybrid2d``, ``hybrid3d``) requires two
``MaterialData`` objects (one for each resolution) and a ``HybridData`` object encoding the group indexing::

    from ants.datatypes import HybridData
    from ants.utils import hybrid as hytools

    fine_idx, coarse_idx, factor = hytools.indexing(edges_g, edges_gidx_u, edges_gidx_c)
    hybrid_data = HybridData(fine_idx=fine_idx, coarse_idx=coarse_idx, factor=factor)

The vectorized hybrid (``vhybrid1d``, ``vhybrid2d``, ``vhybrid3d``) instead accepts
per-step integer arrays and handles coarsening internally::

    vgroups_c = np.array([groups_c] * steps, dtype=np.int32)
    vangles_c = np.array([angles_c] * steps, dtype=np.int32)
    flux = time_dependent(mat_data, vgroups_c, sources, geometry,
                          quadrature_u, vangles_c, solver, time_data, edges_g)

See :doc:`examples` for complete runnable examples of each solver.
