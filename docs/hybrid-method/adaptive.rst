Adaptive Variable Hybrid Method
================================

The variable hybrid methods (``vhybrid1d`` and ``vhybrid2d``) take the collided
grid of each time step as an input. The adaptive method in
``ants.vhybrid1d.adaptive_time_dependent`` and
``ants.vhybrid2d.adaptive_time_dependent`` picks it during the solve instead.
Each time step is solved on a collided grid, the error of the hybrid solution
is estimated, and the step is solved again on the next finer grid until the
estimate is below the tolerance. Backward Euler and TR-BDF2 are supported.


Running the Adaptive Method in ANTS
-------------------------------------

The inputs are those of ``ants.timed2d.time_dependent`` with the fine energy
grid ``edges_g`` and the list of collided grids:

.. code-block:: python

   from ants.vhybrid2d import adaptive_time_dependent

   # (groups_c, angles_c), ordered coarse to fine
   grids_c = [(10, 2), (18, 2), (18, 4), (35, 4), (70, 4)]
   flux, levels, estimates, tries = adaptive_time_dependent(
       materials, sources, geometry, quadrature, solver, time_data, edges_g,
       grids_c, 0.01, sweeps=2, weight="flux-material", passes=3,
   )

The collided angles are the number of angles per dimension given to
``ants.angular_xy``. A grid with all of the fine groups and angles has no
hybrid error, and a step solved on it is the ``timed2d`` solution.

The function returns:

* ``flux``: the scalar flux of the last step, shape
  ``(cells_x, cells_y, groups)``. ``TimeDependentData.save_to_file`` saves
  every step.

* ``levels``: the index in ``grids_c`` of the grid used on each step.

* ``estimates``: the error estimate of each step.

* ``tries``: the number of hybrid solves of each step.

The 1D function has the same inputs and outputs, without ``refresh`` and
``drift``, and the time step width and tolerance are the same for every step.


Error Estimate
---------------

A hybrid step gives the flux :math:`\phi^{n+1}` from the final sweep of every
fine group and ordinate, and :math:`\phi_u + \phi_c` from the uncollided and
collided solves. The defect :math:`\delta = \phi^{n+1} - (\phi_u + \phi_c)` is
zero when the collided solve is exact. The difference between the hybrid step
and a source iteration solve of the same step, from the same starting flux, is

.. math::

   e = \sum_{k \geq 1} K^k \delta,

where :math:`K` is one fine grid sweep of the scattering and fission source.
The estimate sums ``sweeps`` terms of this series and adds a geometric tail
from the ratio of the last two terms. With ``sweeps=0`` only the defect is
used, which costs nothing but is less reliable. The error is measured in the
collision rate norm relative to the flux,

.. math::

   \| e \| = \frac{\sum_{i,g} \left( \sigma_{t,g} + (v_g \Delta t)^{-1} \right)
                   V_i \, |e_{i,g}|}
                  {\sum_{i,g} \left( \sigma_{t,g} + (v_g \Delta t)^{-1} \right)
                   V_i \, |\phi^{n+1}_{i,g}|},

with :math:`V_i` the cell volume. For TR-BDF2 each stage is controlled with
its own time term, and the estimate of the step is the larger of the two.

The estimate is of the error made on the current step. The error carried in
from earlier steps, and for TR-BDF2 the error of the first stage carried into
the second, is not included, so the error of the solution can be a few times
the estimate over a long transient. A tolerance below the error wanted gives
some margin.


Choosing the Grid
------------------

Each step starts on the grid of the step before. While the estimate is above
the tolerance, the step is solved again on the next grid in ``grids_c``, up to
the last one. When the estimate is below ``coarsen`` times the tolerance, the
next step moves down one grid. If a step has to move back up right after
moving down, the number of steps before the next move down doubles.


Collided Cross Sections
------------------------

The ``weight`` option sets how the cross sections are collapsed to the
collided groups:

.. list-table::
   :header-rows: 1
   :widths: 30 70
   :class: text-start

   * - ``weight``
     - Collapse
   * - ``None``
     - The same collapse as ``time_dependent``.
   * - ``"constant"``, ``"1/E"``, ``"thermal-fission"``
     - The NJOY GROUPR weights (``iwt`` 2, 3, and 4) from
       ``ants.utils.hybrid.weight_function``. An array with a weight for each
       fine group can also be given.
   * - ``"flux"``
     - The collided flux of each cell from the last step, so every cell has
       its own collided cross sections.
   * - ``"flux-material"``
     - The collided flux of the last step summed over each material.

Except for ``None``, the weight also splits the collided flux back to the fine
groups. The first step has no collided flux yet and uses the constant weight,
and
``passes`` solves it again that many times, each weighted with the collided
flux of the solve before.


Other Options
--------------

.. list-table::
   :header-rows: 1
   :widths: 20 15 65
   :class: text-start

   * - Option
     - Default
     - Description
   * - ``tolerance``
     - (required)
     - Tolerance of the error estimate. In 2D it can be an array of shape
       ``(steps,)``, for example scaled with the time step width.
   * - ``coarsen``
     - 0.1
     - Fraction of the tolerance below which the next step moves down a grid.
   * - ``sweeps``
     - 1
     - Fine grid sweeps of the error estimate.
   * - ``passes``
     - 1
     - Extra solves of the first step with a flux weight.
   * - ``resolves``
     - 0
     - Solves of a step on the same grid with its own collided flux before
       moving up a grid. Only used with a flux weight.
   * - ``refresh``
     - 1
     - (2D) Steps between the estimate sweeps on each grid. The steps between
       scale the defect by the ratio of the last estimate to its defect on that
       grid. The sweeps are always done when the estimate is above the
       tolerance.
   * - ``drift``
     - 1.0
     - (2D) The estimate sweeps are also done when the time step width has
       changed by more than this factor since the last sweeps on that grid.

In 2D the time step width can change between steps (see
:doc:`../running-ants/time-dependent-inputs`).


Comparing the Cost
-------------------

The wall clock time depends on the machine and the number of threads.
``ants.spatial_sweep_2d.cell_updates()`` returns the number of cell and
ordinate updates of every group in the 2D sweeps since the last call. Divided
by the number of cells, fine ordinates, and fine groups, it is the number of
fine grid sweeps, which can be compared between source iteration, the hybrid
method, and the adaptive method. The count can be off when the groups are
solved in parallel.
