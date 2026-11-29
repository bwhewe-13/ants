########################################################################
#                        ___    _   _____________
#                       /   |  / | / /_  __/ ___/
#                      / /| | /  |/ / / /  \__ \
#                     / ___ |/ /|  / / /  ___/ /
#                    /_/  |_/_/ |_/ /_/  /____/
#
# Two-Dimensional Hybrid Multigroup Neutron Transport Problems
#
########################################################################

# cython: boundscheck=False
# cython: nonecheck=False
# cython: wraparound=False
# cython: infertypes=False
# cython: initializedcheck=False
# cython: cdivision=True
# cython: profile=False
# distutils: language = c++
# distutils: extra_compile_args = -O3 -march=native -ffast-math

from dataclasses import replace

import numpy as np
from tqdm.auto import tqdm

from libc.math cimport sqrt

import ants

from ants cimport cytools_2d as tools
from ants cimport multi_group_2d as mg
from ants cimport parameters
from ants.cytools_1d cimport _vhybrid_velocity, int_array_1d
from ants.parameters cimport params

from ants.datatypes import TemporalDiscretization, create_params
from ants.quadrature import (
    _check_reflection,
    _harmonic_data,
    _harmonic_order,
    _scatter_harmonics,
)
from ants.timed2d import _harmonic_arrays, _time_steps
from ants.utils import hybrid as hytools
from ants.utils.sources import TimeSource
from ants.vhybrid1d import _group_fraction


# TR-BDF2 gamma and BDF2 stage coefficient
cdef double TR_GAMMA = 0.5
cdef double TR_COEF = (2.0 - TR_GAMMA) / (1.0 - TR_GAMMA)

# Uncollided is fine grid (N^2 x G)
# Collided is coarse grid (N'^2 x G')
# Scattering is carried as spherical harmonic moments, see timed2d


def time_dependent(materials_u, groups_c, sources, geometry, quadrature_u, \
        angles_c, solver, time_data, edges_g):
    # Unpack Python DataTypes to Cython memoryviews
    cdef double[:,:] xs_total_u = materials_u.total
    cdef double[:,:,:,:] xs_scatter_u = _scatter_harmonics(materials_u.scatter)
    cdef double[:,:,:] xs_fission_u = tools._fission_matrix(materials_u.fission, materials_u.chi)
    cdef double[:] velocity_u = materials_u.velocity
    cdef int[:,:] medium_map = geometry.medium_map
    cdef double[:] delta_x = geometry.delta_x
    cdef double[:] delta_y = geometry.delta_y
    cdef double[:] angle_xu = quadrature_u.angle_x
    cdef double[:] angle_yu = quadrature_u.angle_y
    cdef double[:] angle_wu = quadrature_u.angle_w

    # Convert uncollided dictionary to type params
    params_u = create_params(materials_u, quadrature_u, geometry, solver, time_data)
    info_u = parameters._to_params(params_u)
    # The angular flux is found with one sweep of each ordinate
    _check_reflection(quadrature_u, geometry, True)

    # Sources of each time step, the boundaries are expanded to all angles
    external_u = TimeSource(sources.external)
    boundary_xu = TimeSource(sources.boundary_x, quadrature_u.angle_x, \
            (2, info_u.cells_y, info_u.angles**2, info_u.groups), "boundary_x")
    boundary_yu = TimeSource(sources.boundary_y, quadrature_u.angle_y, \
            (2, info_u.cells_x, info_u.angles**2, info_u.groups), "boundary_y")

    cdef double[:,:,:,:] initial_flux_x
    cdef double[:,:,:,:] initial_flux_y
    cdef double[:,:,:,:] initial_flux
    if time_data.time_disc == TemporalDiscretization.CN or time_data.time_disc == TemporalDiscretization.TR_BDF2:
        initial_flux_x = sources.initial_flux_x
        initial_flux_y = sources.initial_flux_y
    else:
        initial_flux = sources.initial_flux

    # Convert collided dictionary to type params
    params_c = create_params(materials_u, quadrature_u, geometry, solver, time_data)
    params_c.groups = groups_c[0]
    params_c.angles = angles_c[0]
    info_c = parameters._to_params(params_c)

    # Spherical harmonics for the scattering source and flux moments
    P_source_u_np, P_weights_u_np = _harmonic_arrays(materials_u, quadrature_u)
    cdef double[:,:] P_source_u = P_source_u_np
    cdef double[:,:] P_weights_u = P_weights_u_np

    # Combine fission and scattering - Uncollided groups
    xs_matrix_u = tools.array_4d(info_u.materials, info_u.groups, info_u.groups, \
                                 info_u.moments)
    tools._xs_matrix_aniso(xs_matrix_u, xs_scatter_u, xs_fission_u, info_u)

    # Optionally create a memmap file to stream per-step output
    flux_file = None
    if time_data.save_to_file is not None:
        flux_file = np.lib.format.open_memmap(
            time_data.save_to_file, mode='w+', dtype=np.float64,
            shape=(info_u.steps, info_u.cells_x, info_u.cells_y, info_u.groups)
        )

    if params_u.time_disc == TemporalDiscretization.BDF1:
        # Run Backward Euler
        parameters._check_bdf_timed2d(info_u, initial_flux.shape[0], external_u.steps, \
                    boundary_xu.steps, boundary_yu.steps, xs_total_u.shape[0])
        flux_final = backward_euler(groups_c, angles_c, initial_flux.copy(), xs_total_u,
                        xs_matrix_u, velocity_u, external_u, boundary_xu, \
                        boundary_yu, medium_map, delta_x, delta_y, angle_xu, \
                        angle_yu, angle_wu, edges_g, P_source_u, P_weights_u, \
                        flux_file, info_u, info_c)
    elif params_u.time_disc == TemporalDiscretization.CN:
        # Run Crank Nicolson method
        parameters._check_cn_timed2d(info_u, initial_flux_x.shape[0], \
                    initial_flux_y.shape[1], external_u.steps, boundary_xu.steps, \
                    boundary_yu.steps, xs_total_u.shape[0])

        # Create params with edges for CN method
        info_edge = parameters._to_params(params_u)
        info_edge.flux_at_edges = 1

        flux_final = crank_nicolson(groups_c, angles_c, initial_flux_x.copy(), \
                        initial_flux_y.copy(), xs_total_u, xs_matrix_u, velocity_u, \
                        external_u, boundary_xu, boundary_yu, \
                        medium_map, delta_x, delta_y, angle_xu, angle_yu, angle_wu, \
                        edges_g, P_source_u, P_weights_u, flux_file, info_u, \
                        info_c, info_edge)
    elif params_u.time_disc == TemporalDiscretization.BDF2:
        # Run BDF2 method
        parameters._check_bdf_timed2d(info_u, initial_flux.shape[0], external_u.steps, \
                    boundary_xu.steps, boundary_yu.steps, xs_total_u.shape[0])
        flux_final = bdf2(groups_c, angles_c, initial_flux.copy(), xs_total_u, \
                    xs_matrix_u, velocity_u, external_u, boundary_xu, \
                    boundary_yu, medium_map, delta_x, delta_y, angle_xu, \
                    angle_yu, angle_wu, edges_g, P_source_u, P_weights_u, \
                    flux_file, info_u, info_c)

    elif params_u.time_disc == TemporalDiscretization.TR_BDF2:
        # Run TR-BDF2 method
        parameters._check_tr_bdf_timed2d(info_u, initial_flux_x.shape[0], \
                    initial_flux_y.shape[1], external_u.steps, boundary_xu.steps, \
                    boundary_yu.steps, xs_total_u.shape[0])

        # Create params with edges for CN method
        info_edge = parameters._to_params(params_u)
        info_edge.flux_at_edges = 1

        flux_final = tr_bdf2(groups_c, angles_c, initial_flux_x.copy(), \
                        initial_flux_y.copy(), xs_total_u, xs_matrix_u, velocity_u, \
                        external_u, boundary_xu, boundary_yu, \
                        medium_map, delta_x, delta_y, angle_xu, angle_yu, angle_wu, \
                        edges_g, P_source_u, P_weights_u, flux_file, info_u, \
                        info_c, info_edge)

    return np.asarray(flux_final)


cdef double[:,:,:] backward_euler(int[:] groups_c, int[:] angles_c, \
        double[:,:,:,:]& flux_last, double[:,:]& xs_total_u, double[:,:,:,:]& xs_scatter_u, \
        double[:]& velocity_u, object external_u, object boundary_xu, \
        object boundary_yu, int[:,:]& medium_map, double[:]& delta_x, \
        double[:]& delta_y, double[:]& angle_xu, double[:]& angle_yu, double[:]& angle_wu,
        double[:]& edges_g, double[:,:]& P_source_u, double[:,:]& P_weights_u, \
        object flux_file, params info_u, params info_c):

    # Initialize time step
    cdef int step

    # Create sigma_t + 1 / (v * dt) - Uncollided
    xs_total_vu = tools.array_2d(info_u.materials, info_u.groups)
    xs_total_vu[:,:] = xs_total_u[:,:]
    tools._total_velocity(xs_total_vu, velocity_u, 1.0, info_u)

    # Combine last time step and source term
    q_star = tools.array_4d(info_u.cells_x, info_u.cells_y, \
                            info_u.angles * info_u.angles, info_u.groups)

    # Initialize flux moments
    flux_u = tools.array_4d(info_u.cells_x, info_u.cells_y, info_u.groups, \
                            info_u.moments)
    tools._angular_to_moments(flux_last, flux_u, P_weights_u, info_u)
    flux_out = tools.array_3d(info_u.cells_x, info_u.cells_y, info_u.groups)

    boundary_c = tools.array_4d(2, 1, 1, 1)

    # Iterate over time steps
    for step in tqdm(range(info_u.steps), desc="vBDF1*   ", ascii=True):

        ########################################################################
        # Variable Hybrid Method
        ########################################################################
        # Get New Angles, Groups for timestep
        # Set up Collided Angles
        if (step == 0) or ((step > 0) and (angles_c[step] != angles_c[step - 1])):
            info_c.angles = angles_c[step]
            angle_xc = tools.array_1d(info_c.angles)
            angle_yc = tools.array_1d(info_c.angles)
            angle_wc = tools.array_1d(info_c.angles)
            angle_xc, angle_yc, angle_wc = ants._angular_xy(info_c.angles, info_c.bc_x, info_c.bc_y)
            P_source_c, P_weights_c = _harmonic_data(angle_xc, angle_yc, \
                                    angle_wc, _harmonic_order(info_c.moments))
            source_c = _collided_source(info_c)

        if (step == 0) or ((step > 0) and (groups_c[step] != groups_c[step - 1])):
            info_c.groups = groups_c[step]

            # Initialize flux, external sources of appropriate size
            flux_c = tools.array_4d(info_c.cells_x, info_c.cells_y, info_c.groups, \
                                    info_c.moments)
            source_c = _collided_source(info_c)

            # len(edges_gidx_c) = groups_c + 1
            edges_gidx_c = int_array_1d(info_c.groups + 1)
            edges_gidx_c = ants._energy_grid(grid=info_u.groups, \
                                             energy_groups=info_c.groups)

            star_coef_c = tools.array_1d(info_c.groups)
            _vhybrid_velocity(star_coef_c, velocity_u, edges_gidx_c, 1.0, info_c)

        ########################################################################
        # Boundary sources of the time step for all angles
        bcx_full = boundary_xu(step)
        bcy_full = boundary_yu(step)

        # Update q_star as external + 1/(v*dt) * psi
        tools._time_source_star_bdf1(flux_last, q_star, external_u(step), \
                                     velocity_u, info_u)

        # Run hybrid method
        hybrid_method(flux_u, flux_c, xs_total_u, xs_total_vu, xs_scatter_u, \
                q_star, source_c, bcx_full, bcy_full, boundary_c, medium_map, \
                delta_x, delta_y, angle_xu, angle_xc, angle_yu, angle_yc, \
                angle_wu, angle_wc, star_coef_c, edges_g, edges_gidx_c, \
                P_source_u, P_weights_u, P_source_c, P_weights_c, info_u, info_c)

        # Solve for angular flux of time step
        mg._known_source_angular(flux_last, xs_total_vu, q_star, \
                                    bcx_full, bcy_full, medium_map, \
                                    delta_x, delta_y, angle_xu, angle_yu, angle_wu, \
                                    info_u)

        # Step 5: Update and repeat
        tools._angular_to_scalar(flux_last, flux_out, angle_wu, info_u)
        if flux_file is not None:
            flux_file[step] = flux_out

    return flux_out


cdef double[:,:,:] crank_nicolson(int[:] groups_c, int[:] angles_c, \
        double[:,:,:,:]& flux_last_x, double[:,:,:,:]& flux_last_y, double[:,:]& xs_total_u, \
        double[:,:,:,:]& xs_scatter_u, double[:]& velocity_u, object external_u, \
        object boundary_xu, object boundary_yu, \
        int[:,:]& medium_map, double[:]& delta_x, double[:]& delta_y, double[:]& angle_xu, \
        double[:]& angle_yu, double[:]& angle_wu, double[:]& edges_g, \
        double[:,:]& P_source_u, double[:,:]& P_weights_u, object flux_file, \
        params info_u, params info_c, params info_edge):
    # flux_last_x = (cells_x + 1, cells_y, angles**2, groups) - x edges
    # flux_last_y = (cells_x, cells_y + 1, angles**2, groups) - y edges

    # Initialize time step
    cdef int step

    # Create sigma_t + 2 / (v * dt) - Uncollided
    xs_total_vu = tools.array_2d(info_u.materials, info_u.groups)
    xs_total_vu[:,:] = xs_total_u[:,:]
    tools._total_velocity(xs_total_vu, velocity_u, 2.0, info_u)

    # Combine last time step and source term
    q_star = tools.array_4d(info_u.cells_x, info_u.cells_y, \
                            info_u.angles * info_u.angles, info_u.groups)

    # Initialize flux moments
    flux_u = tools.array_4d(info_u.cells_x, info_u.cells_y, info_u.groups, \
                            info_u.moments)
    tools._angular_edge_to_moments(flux_last_x, flux_last_y, flux_u, \
                                   P_weights_u, info_u)
    flux_out = tools.array_3d(info_u.cells_x, info_u.cells_y, info_u.groups)

    boundary_c = tools.array_4d(2, 1, 1, 1)

    # Iterate over time steps
    for step in tqdm(range(info_u.steps), desc="vCN*     ", ascii=True):

        ########################################################################
        # Variable Hybrid Method
        ########################################################################
        # Get New Angles, Groups for timestep
        # Set up Collided Angles
        if (step == 0) or ((step > 0) and (angles_c[step] != angles_c[step - 1])):
            info_c.angles = angles_c[step]
            angle_xc = tools.array_1d(info_c.angles)
            angle_yc = tools.array_1d(info_c.angles)
            angle_wc = tools.array_1d(info_c.angles)
            angle_xc, angle_yc, angle_wc = ants._angular_xy(info_c.angles, info_c.bc_x, info_c.bc_y)
            P_source_c, P_weights_c = _harmonic_data(angle_xc, angle_yc, \
                                    angle_wc, _harmonic_order(info_c.moments))
            source_c = _collided_source(info_c)

        if (step == 0) or ((step > 0) and (groups_c[step] != groups_c[step - 1])):
            info_c.groups = groups_c[step]

            # Initialize flux, external sources of appropriate size
            flux_c = tools.array_4d(info_c.cells_x, info_c.cells_y, info_c.groups, \
                                    info_c.moments)
            source_c = _collided_source(info_c)

            # len(edges_gidx_c) = groups_c + 1
            edges_gidx_c = int_array_1d(info_c.groups + 1)
            edges_gidx_c = ants._energy_grid(grid=info_u.groups, \
                                             energy_groups=info_c.groups)

            star_coef_c = tools.array_1d(info_c.groups)
            _vhybrid_velocity(star_coef_c, velocity_u, edges_gidx_c, 2.0, info_c)

        ########################################################################
        # Boundary sources of the time step for all angles
        bcx_full = boundary_xu(step)
        bcy_full = boundary_yu(step)

        # Update q_star
        tools._time_source_star_cn_aniso(flux_last_x, flux_last_y, flux_u, \
                        xs_total_u, xs_scatter_u, velocity_u, q_star, \
                        external_u(step), external_u(step + 1), medium_map, \
                        delta_x, delta_y, angle_xu, angle_yu, P_source_u, \
                        2.0, info_u)

        # Run hybrid method
        hybrid_method(flux_u, flux_c, xs_total_u, xs_total_vu, xs_scatter_u, \
                q_star, source_c, bcx_full, bcy_full, boundary_c, medium_map, \
                delta_x, delta_y, angle_xu, angle_xc, angle_yu, angle_yc, \
                angle_wu, angle_wc, star_coef_c, edges_g, edges_gidx_c, \
                P_source_u, P_weights_u, P_source_c, P_weights_c, info_u, info_c)

        # Solve for angular flux of previous time step
        mg._interface_angular(flux_last_x, flux_last_y, xs_total_vu, \
                q_star, bcx_full, bcy_full, medium_map, \
                delta_x, delta_y, angle_xu, angle_yu, angle_wu, info_edge)

        # Step 5: Update and repeat
        tools._angular_edge_to_scalar(flux_last_x, flux_last_y, \
                                      flux_out, angle_wu, info_u)
        if flux_file is not None:
            flux_file[step] = flux_out
        tools._angular_edge_to_moments(flux_last_x, flux_last_y, flux_u, \
                                       P_weights_u, info_u)

    return flux_out


cdef double[:,:,:] bdf2(int[:]& groups_c, int[:]& angles_c, double[:,:,:,:]& flux_last_1, \
        double[:,:]& xs_total_u, double[:,:,:,:]& xs_scatter_u, double[:]& velocity_u, \
        object external_u, object boundary_xu, \
        object boundary_yu, int[:,:]& medium_map, double[:]& delta_x, \
        double[:]& delta_y, double[:]& angle_xu, double[:]& angle_yu, double[:]& angle_wu, \
        double[:]& edges_g, double[:,:]& P_source_u, double[:,:]& P_weights_u, \
        object flux_file, params info_u, params info_c):

    # Initialize time step
    cdef int step
    cdef double[:,:,:,:] flux_swap
    cdef double coef = 1.0

    # Create sigma_t + 1 / (v * dt) - Uncollided
    xs_total_vu = tools.array_2d(info_u.materials, info_u.groups)
    xs_total_vu[:,:] = xs_total_u[:,:]
    tools._total_velocity(xs_total_vu, velocity_u, 1.0, info_u)

    # Combine last time step and source term
    q_star = tools.array_4d(info_u.cells_x, info_u.cells_y, \
                            info_u.angles * info_u.angles, info_u.groups)

    # Initialize angular flux for previous time steps
    flux_last_2 = tools.array_4d(info_u.cells_x, info_u.cells_y, \
                                 info_u.angles * info_u.angles, info_u.groups)

    # Initialize flux moments
    flux_u = tools.array_4d(info_u.cells_x, info_u.cells_y, info_u.groups, \
                            info_u.moments)
    tools._angular_to_moments(flux_last_1, flux_u, P_weights_u, info_u)
    flux_out = tools.array_3d(info_u.cells_x, info_u.cells_y, info_u.groups)

    boundary_c = tools.array_4d(2, 1, 1, 1)

    # Iterate over time steps
    for step in tqdm(range(info_u.steps), desc="vBDF2*   ", ascii=True):

        ########################################################################
        # Variable Hybrid Method
        ########################################################################
        # Get New Angles, Groups for timestep
        # Set up Collided Angles
        if (step == 0) or ((step > 0) and (angles_c[step] != angles_c[step - 1])):
            info_c.angles = angles_c[step]
            angle_xc = tools.array_1d(info_c.angles)
            angle_yc = tools.array_1d(info_c.angles)
            angle_wc = tools.array_1d(info_c.angles)
            angle_xc, angle_yc, angle_wc = ants._angular_xy(info_c.angles, info_c.bc_x, info_c.bc_y)
            P_source_c, P_weights_c = _harmonic_data(angle_xc, angle_yc, \
                                    angle_wc, _harmonic_order(info_c.moments))
            source_c = _collided_source(info_c)

        if (step == 0) or ((step > 0) and (groups_c[step] != groups_c[step - 1])):
            info_c.groups = groups_c[step]

            # Initialize flux, external sources of appropriate size
            flux_c = tools.array_4d(info_c.cells_x, info_c.cells_y, info_c.groups, \
                                    info_c.moments)
            source_c = _collided_source(info_c)

            # len(edges_gidx_c) = groups_c + 1
            edges_gidx_c = int_array_1d(info_c.groups + 1)
            edges_gidx_c = ants._energy_grid(grid=info_u.groups, \
                                             energy_groups=info_c.groups)

            star_coef_c = tools.array_1d(info_c.groups)
            coef = 1.0 if step == 0 else 1.5
            _vhybrid_velocity(star_coef_c, velocity_u, edges_gidx_c, coef, info_c)

        if (step == 1):
            star_coef_c = tools.array_1d(info_c.groups)
            _vhybrid_velocity(star_coef_c, velocity_u, edges_gidx_c, 1.5, info_c)

        ########################################################################
        # Boundary sources of the time step for all angles
        bcx_full = boundary_xu(step)
        bcy_full = boundary_yu(step)

        # Update q_star
        if step == 0:
            # Run BDF1 on first step
            tools._time_source_star_bdf1(flux_last_1, q_star, external_u(step), \
                                         velocity_u, info_u)
        else:
            # Run BDF2 on all other steps
            tools._time_source_star_bdf2(flux_last_1, flux_last_2, q_star, \
                                         external_u(step), velocity_u, info_u)

        # Run hybrid method
        hybrid_method(flux_u, flux_c, xs_total_u, xs_total_vu, xs_scatter_u, \
                q_star, source_c, bcx_full, bcy_full, boundary_c, medium_map, \
                delta_x, delta_y, angle_xu, angle_xc, angle_yu, angle_yc, \
                angle_wu, angle_wc, star_coef_c, edges_g, edges_gidx_c, \
                P_source_u, P_weights_u, P_source_c, P_weights_c, info_u, info_c)

        # Step 5: Update steps
        # flux_last_2 is not needed after q_star, so it is overwritten
        # with the new step and swapped with flux_last_1 (no copy)
        mg._known_source_angular(flux_last_2, xs_total_vu, q_star, \
                                        bcx_full, bcy_full, \
                                        medium_map, delta_x, delta_y, angle_xu, \
                                        angle_yu, angle_wu, info_u)
        flux_swap = flux_last_1
        flux_last_1 = flux_last_2
        flux_last_2 = flux_swap

        tools._angular_to_scalar(flux_last_1, flux_out, angle_wu, info_u)
        if flux_file is not None:
            flux_file[step] = flux_out

        # Create sigma_t + 3 / (2 * v * dt) (For BDF2 time steps)
        if step == 0:
            xs_total_vu[:,:] = xs_total_u[:,:]
            tools._total_velocity(xs_total_vu, velocity_u, 1.5, info_u)

    return flux_out


cdef double[:,:,:] tr_bdf2(int[:] groups_c, int[:] angles_c, double[:,:,:,:]& flux_ell_x, \
        double[:,:,:,:]& flux_ell_y, double[:,:]& xs_total_u, double[:,:,:,:]& xs_scatter_u, \
        double[:]& velocity_u, object external_u, object boundary_xu, \
        object boundary_yu, int[:,:]& medium_map, double[:]& delta_x, \
        double[:]& delta_y, double[:]& angle_xu, double[:]& angle_yu, double[:]& angle_wu, \
        double[:]& edges_g, double[:,:]& P_source_u, double[:,:]& P_weights_u, \
        object flux_file, params info_u, params info_c, params info_edge):

    # Initialize time step
    cdef int step
    cdef double[:,:,:,:] flux_swap

    # Initialize gamma
    cdef double gamma = 0.5
    cdef double coef = (2.0 - gamma) / (1.0 - gamma)

    # Create sigma_t + 2 / (gamma * v * dt) - CN Step
    xs_total_vu_cn = tools.array_2d(info_u.materials, info_u.groups)
    xs_total_vu_cn[:,:] = xs_total_u[:,:]
    tools._total_velocity(xs_total_vu_cn, velocity_u, 2.0 / gamma, info_u)

    # Create sigma_t + (2 - gamma) / ((1 - gamma) * v * dt) - BDF2 Step
    xs_total_vu_bdf2 = tools.array_2d(info_u.materials, info_u.groups)
    xs_total_vu_bdf2[:,:] = xs_total_u[:,:]
    tools._total_velocity(xs_total_vu_bdf2, velocity_u, coef, info_u)

    # Create angular flux of previous time steps, flux_last_gamma also holds
    # q_star so the \ell + gamma solve fills flux_next and the two swap
    flux_last_gamma = tools.array_4d(info_u.cells_x, info_u.cells_y, \
                               info_u.angles * info_u.angles, info_u.groups)
    flux_next = tools.array_4d(info_u.cells_x, info_u.cells_y, \
                               info_u.angles * info_u.angles, info_u.groups)

    # Initialize flux moments - Uncollided
    flux_u = tools.array_4d(info_u.cells_x, info_u.cells_y, info_u.groups, \
                            info_u.moments)
    tools._angular_edge_to_moments(flux_ell_x, flux_ell_y, flux_u, P_weights_u, info_u)
    flux_out = tools.array_3d(info_u.cells_x, info_u.cells_y, info_u.groups)

    boundary_c = tools.array_4d(2, 1, 1, 1)

    # Iterate over time steps
    for step in tqdm(range(info_u.steps), desc="vTR-BDF2*", ascii=True):



        ########################################################################
        # Variable Hybrid Method
        ########################################################################
        # Get New Angles, Groups for timestep
        # Set up Collided Angles
        if (step == 0) or ((step > 0) and (angles_c[step] != angles_c[step - 1])):
            info_c.angles = angles_c[step]
            angle_xc = tools.array_1d(info_c.angles)
            angle_yc = tools.array_1d(info_c.angles)
            angle_wc = tools.array_1d(info_c.angles)
            angle_xc, angle_yc, angle_wc = ants._angular_xy(info_c.angles, info_c.bc_x, info_c.bc_y)
            P_source_c, P_weights_c = _harmonic_data(angle_xc, angle_yc, \
                                    angle_wc, _harmonic_order(info_c.moments))
            source_c = _collided_source(info_c)

        if (step == 0) or ((step > 0) and (groups_c[step] != groups_c[step - 1])):
            info_c.groups = groups_c[step]

            # Initialize flux, external sources of appropriate size
            flux_c = tools.array_4d(info_c.cells_x, info_c.cells_y, info_c.groups, \
                                    info_c.moments)
            source_c = _collided_source(info_c)

            # len(edges_gidx_c) = groups_c + 1
            edges_gidx_c = int_array_1d(info_c.groups + 1)
            edges_gidx_c = ants._energy_grid(grid=info_u.groups, \
                                             energy_groups=info_c.groups)

            star_coef_cn_c = tools.array_1d(info_c.groups)
            _vhybrid_velocity(star_coef_cn_c, velocity_u, edges_gidx_c, 2.0 / gamma, info_c)

            star_coef_bdf2_c = tools.array_1d(info_c.groups)
            _vhybrid_velocity(star_coef_bdf2_c, velocity_u, edges_gidx_c, coef, info_c)

        ########################################################################
        # Boundary sources of the time step for all angles (Ell and Gamma steps)
        bcx_full = boundary_xu(step * 2)
        bcy_full = boundary_yu(step * 2)
        bcxa_full = boundary_xu(step * 2 + 1)
        bcya_full = boundary_yu(step * 2 + 1)

        ################################################################
        # Crank Nicolson
        ################################################################
        # Update q_star for CN step
        tools._time_source_star_cn_aniso(flux_ell_x, flux_ell_y, flux_u, xs_total_u, \
                xs_scatter_u, velocity_u, flux_last_gamma, external_u(step * 2), external_u(step * 2 + 1), \
                medium_map, delta_x, delta_y, angle_xu, angle_yu, P_source_u, \
                2.0 / gamma, info_u)

        # Run hybrid method
        hybrid_method(flux_u, flux_c, xs_total_u, xs_total_vu_cn, xs_scatter_u, \
                flux_last_gamma, source_c, bcx_full, bcy_full, boundary_c, \
                medium_map, delta_x, delta_y, angle_xu, angle_xc, angle_yu, \
                angle_yc, angle_wu, angle_wc, star_coef_cn_c, edges_g, \
                edges_gidx_c, P_source_u, P_weights_u, P_source_c, P_weights_c, \
                info_u, info_c)

        # Solve for angular flux of time step \ell + gamma
        mg._known_source_angular(flux_next, xs_total_vu_cn, flux_last_gamma, \
                        bcx_full, bcy_full, medium_map, \
                        delta_x, delta_y, angle_xu, angle_yu, angle_wu, info_u)
        flux_swap = flux_last_gamma
        flux_last_gamma = flux_next
        flux_next = flux_swap

        ################################################################
        # BDF2
        ################################################################
        tools._time_source_star_tr_bdf2_mem(flux_ell_x, flux_ell_y, flux_last_gamma, \
                            external_u(step * 2 + 2), velocity_u, gamma, info_u)

        hybrid_method(flux_u, flux_c, xs_total_u, xs_total_vu_bdf2, xs_scatter_u, \
                flux_last_gamma, source_c, bcxa_full, bcya_full, boundary_c, \
                medium_map, delta_x, delta_y, angle_xu, angle_xc, angle_yu, \
                angle_yc, angle_wu, angle_wc, star_coef_bdf2_c, edges_g, \
                edges_gidx_c, P_source_u, P_weights_u, P_source_c, P_weights_c, \
                info_u, info_c)

        # Solve for angular flux of previous time step
        mg._interface_angular(flux_ell_x, flux_ell_y, xs_total_vu_bdf2, flux_last_gamma, \
                bcxa_full, bcya_full, medium_map, delta_x, delta_y, \
                angle_xu, angle_yu, angle_wu, info_edge)

        # Step 5: Update and repeat
        tools._angular_edge_to_scalar(flux_ell_x, flux_ell_y, flux_out, \
                                      angle_wu, info_u)
        if flux_file is not None:
            flux_file[step] = flux_out
        tools._angular_edge_to_moments(flux_ell_x, flux_ell_y, flux_u, \
                                       P_weights_u, info_u)

    return flux_out


cdef double[:,:,:,:] _collided_source(params info_c):
    # Isotropic collided source is the same for every collided ordinate
    cdef int angles = 1 if info_c.moments == 1 else info_c.angles * info_c.angles
    return tools.array_4d(info_c.cells_x, info_c.cells_y, angles, info_c.groups)


cdef void hybrid_method(double[:,:,:,:]& flux_u, double[:,:,:,:]& flux_c, \
        double[:,:]& xs_total_u, double[:,:]& xs_total_vu, \
        double[:,:,:,:]& xs_scatter_u, double[:,:,:,:]& q_star, \
        double[:,:,:,:]& source_c, double[:,:,:,:]& boundary_xu, \
        double[:,:,:,:]& boundary_yu, double[:,:,:,:]& boundary_c, \
        int[:,:]& medium_map, double[:]& delta_x, double[:]& delta_y, \
        double[:]& angle_xu, double[:]& angle_xc, double[:]& angle_yu, \
        double[:]& angle_yc, double[:]& angle_wu, double[:]& angle_wc, \
        double[:]& star_coef_c, double[:]& edges_g, int[:]& edges_gidx_c, \
        double[:,:]& P_source_u, double[:,:]& P_weights_u, \
        double[:,:]& P_source_c, double[:,:]& P_weights_c, \
        params info_u, params info_c):

    # Step 1: Solve Uncollided Equation known_source (I x N x G) -> (I x G x K)
    flux_u[:,:,:,:] = mg._known_source_moments(xs_total_vu, q_star, boundary_xu, \
                            boundary_yu, medium_map, delta_x, delta_y, angle_xu, \
                            angle_yu, angle_wu, P_weights_u, info_u)

    # Step 2: Compute collided source (I x J x N'^2 x G')
    tools._vhybrid_source_c_aniso(flux_u, xs_scatter_u, source_c, medium_map, \
                            edges_gidx_c, P_source_c, info_u, info_c)

    # Step 3: Solve Collided Equation (I x J x G' x K)
    tools._coarsen_moments(flux_u, flux_c, edges_gidx_c, info_c)
    flux_c[:,:,:,:] = mg.variable_source_iteration_moments(flux_c, xs_total_u, \
                            star_coef_c, xs_scatter_u, source_c, boundary_c, \
                            boundary_c, medium_map, delta_x, delta_y, angle_xc, \
                            angle_yc, angle_wc, edges_g, edges_gidx_c, P_source_c, \
                            P_weights_c, info_c)

    # Step 4: Create a new source and solve for angular flux
    tools._vhybrid_source_total_aniso(flux_u, flux_c, xs_scatter_u, q_star, \
                    medium_map, edges_g, edges_gidx_c, P_source_u, info_u, info_c)


def adaptive_time_dependent(materials_u, sources, geometry, quadrature_u, \
        solver, time_data, edges_g, grids_c, tolerance, coarsen=0.1, sweeps=1, \
        weight=None, passes=1, resolves=0, refresh=1, drift=1.0):
    # Backward Euler or TR-BDF2 with the collided grid of each step from
    # grids_c (groups_c, angles_c), ordered coarse to fine
    assert time_data.time_disc in (TemporalDiscretization.BDF1, \
        TemporalDiscretization.TR_BDF2), "Adaptive hybrid method uses " \
        "backward Euler or TR-BDF2"
    grids_c = np.asarray(grids_c, dtype=np.int32)

    # Unpack Python DataTypes to Cython memoryviews
    cdef double[:,:] xs_total_u = materials_u.total
    cdef double[:,:,:,:] xs_scatter_u = _scatter_harmonics(materials_u.scatter)
    cdef double[:,:,:] xs_fission_u = tools._fission_matrix(materials_u.fission, materials_u.chi)
    cdef double[:] velocity_u = materials_u.velocity
    cdef int[:,:] medium_map = geometry.medium_map
    cdef double[:] delta_x = geometry.delta_x
    cdef double[:] delta_y = geometry.delta_y
    cdef double[:] angle_xu = quadrature_u.angle_x
    cdef double[:] angle_yu = quadrature_u.angle_y
    cdef double[:] angle_wu = quadrature_u.angle_w

    # Time step widths, dt can change between steps
    cdef double[:] time_steps = _time_steps(time_data)
    time_data = replace(time_data, dt=time_steps[0])
    cdef double[:] tolerances = np.broadcast_to(np.asarray(tolerance, \
                    dtype=np.float64), (time_steps.shape[0],)).copy()

    params_u = create_params(materials_u, quadrature_u, geometry, solver, time_data)
    info_u = parameters._to_params(params_u)
    _check_reflection(quadrature_u, geometry, True)
    params_c = create_params(materials_u, quadrature_u, geometry, solver, time_data)
    params_c.groups = grids_c[0, 0]
    params_c.angles = grids_c[0, 1]
    info_c = parameters._to_params(params_c)

    external_u = TimeSource(sources.external)
    boundary_xu = TimeSource(sources.boundary_x, quadrature_u.angle_x, \
            (2, info_u.cells_y, info_u.angles**2, info_u.groups), "boundary_x")
    boundary_yu = TimeSource(sources.boundary_y, quadrature_u.angle_y, \
            (2, info_u.cells_x, info_u.angles**2, info_u.groups), "boundary_y")
    bdf1 = time_data.time_disc == TemporalDiscretization.BDF1
    if bdf1:
        parameters._check_bdf_timed2d(info_u, sources.initial_flux.shape[0], \
                external_u.steps, boundary_xu.steps, boundary_yu.steps, \
                xs_total_u.shape[0])
    else:
        parameters._check_tr_bdf_timed2d(info_u, sources.initial_flux_x.shape[0], \
                sources.initial_flux_y.shape[1], external_u.steps, \
                boundary_xu.steps, boundary_yu.steps, xs_total_u.shape[0])

    P_source_u_np, P_weights_u_np = _harmonic_arrays(materials_u, quadrature_u)
    cdef double[:,:] P_source_u = P_source_u_np
    cdef double[:,:] P_weights_u = P_weights_u_np

    xs_matrix_u = tools.array_4d(info_u.materials, info_u.groups, info_u.groups, \
                                 info_u.moments)
    tools._xs_matrix_aniso(xs_matrix_u, xs_scatter_u, xs_fission_u, info_u)

    flux_file = None
    if time_data.save_to_file is not None:
        flux_file = np.lib.format.open_memmap(
            time_data.save_to_file, mode='w+', dtype=np.float64,
            shape=(info_u.steps, info_u.cells_x, info_u.cells_y, info_u.groups)
        )

    levels = np.zeros((info_u.steps,), dtype=np.int32)
    estimates = np.zeros((info_u.steps,))
    tries = np.zeros((info_u.steps,), dtype=np.int32)
    if bdf1:
        flux_final = adaptive_backward_euler(grids_c, sources.initial_flux.copy(), \
                xs_total_u, xs_matrix_u, velocity_u, external_u, boundary_xu, \
                boundary_yu, medium_map, delta_x, delta_y, angle_xu, angle_yu, \
                angle_wu, edges_g, P_source_u, P_weights_u, time_steps, \
                tolerances, coarsen, sweeps, \
                _group_weight(weight, edges_g), passes, resolves, refresh, \
                drift, levels, estimates, tries, flux_file, info_u, info_c)
    else:
        info_edge = parameters._to_params(params_u)
        info_edge.flux_at_edges = 1
        flux_final = adaptive_tr_bdf2(grids_c, sources.initial_flux_x.copy(), \
                sources.initial_flux_y.copy(), xs_total_u, xs_matrix_u, \
                velocity_u, external_u, boundary_xu, boundary_yu, medium_map, \
                delta_x, delta_y, angle_xu, angle_yu, angle_wu, edges_g, \
                P_source_u, P_weights_u, time_steps, tolerances, \
                coarsen, sweeps, _group_weight(weight, edges_g), passes, \
                resolves, refresh, drift, levels, estimates, tries, flux_file, \
                info_u, info_c, info_edge)
    return np.asarray(flux_final), levels, estimates, tries


def _defect_norm(flux, flux_hybrid, weight):
    # Size of the defect phi^{n+1} - (phi_u + phi_c) relative to the flux
    norm = np.sum(weight * np.fabs(flux))
    if norm == 0.0:
        return 0.0
    return np.sum(weight * np.fabs(np.asarray(flux) - np.asarray(flux_hybrid))) / norm


cdef double _hybrid_estimate(double[:,:,:] flux, double[:,:,:] flux_hybrid, \
        int sweeps, double[:,:]& xs_total_vu, double[:,:,:] xs_matrix, \
        double[:,:,:,:]& source, double[:,:,:,:]& zero_external, \
        double[:,:,:,:]& zero_x, double[:,:,:,:]& zero_y, int[:,:]& medium_map, \
        double[:]& delta_x, double[:]& delta_y, double[:]& angle_x, \
        double[:]& angle_y, double[:]& angle_w, object weight, double ratio, \
        params info):
    # Error estimate in the collision rate norm
    cdef int kk
    cdef double norm, last, current, rho
    norm = np.sum(weight * np.fabs(flux))
    if norm == 0.0:
        return 0.0
    defect = np.asarray(flux) - np.asarray(flux_hybrid)
    last = np.sum(weight * np.fabs(defect))
    if sweeps == 0:
        if ratio >= 1.0:
            return last / norm
        return ratio / (1 - ratio) * last / norm
    error = np.zeros_like(defect)
    current = last
    for kk in range(sweeps):
        tools._source_total(source, defect, xs_matrix, medium_map, \
                            zero_external, info)
        defect = np.asarray(mg._known_source_scalar(xs_total_vu, source, \
                    zero_x, zero_y, medium_map, delta_x, delta_y, angle_x, \
                    angle_y, angle_w, info))
        error += defect
        last, current = current, np.sum(weight * np.fabs(defect))
    rho = min(current / last, 0.99) if last > 0.0 else 0.0
    return (np.sum(weight * np.fabs(error)) + rho / (1 - rho) * current) / norm


cdef double[:,:,:] adaptive_backward_euler(int[:,:] grids_c, \
        double[:,:,:,:]& flux_last, double[:,:]& xs_total_u, \
        double[:,:,:,:]& xs_scatter_u, double[:]& velocity_u, object external_u, \
        object boundary_xu, object boundary_yu, int[:,:]& medium_map, \
        double[:]& delta_x, double[:]& delta_y, double[:]& angle_xu, \
        double[:]& angle_yu, double[:]& angle_wu, double[:]& edges_g, \
        double[:,:]& P_source_u, double[:,:]& P_weights_u, double[:] time_steps, \
        double[:] tolerance, double coarsen, int sweeps, \
        object group_weight, int passes, int resolves, int refresh, \
        double drift, int[:] levels, double[:] estimates, int[:] tries, object flux_file, \
        params info_u, params info_c):

    # Initialize time step and grid level
    cdef int step, level = 0, wait = 1, hold = 0, redo, resolve, start, solved
    cdef bint coarsened = False
    cdef double estimate, previous, ratio
    cdef params info_w

    # Create sigma_t + 1 / (v * dt) - Uncollided, again each time dt changes
    xs_total_vu = tools.array_2d(info_u.materials, info_u.groups)

    q_star = tools.array_4d(info_u.cells_x, info_u.cells_y, \
                            info_u.angles * info_u.angles, info_u.groups)
    flux_u = tools.array_4d(info_u.cells_x, info_u.cells_y, info_u.groups, \
                            info_u.moments)
    flux_next = tools.array_4d(info_u.cells_x, info_u.cells_y, \
                               info_u.angles * info_u.angles, info_u.groups)
    flux_out = tools.array_3d(info_u.cells_x, info_u.cells_y, info_u.groups)
    boundary_c = tools.array_4d(2, 1, 1, 1)

    # Sweeps of the defect for the error estimate
    source = tools.array_4d(info_u.cells_x, info_u.cells_y, \
                            info_u.angles * info_u.angles, info_u.groups)
    zero_external = tools.array_4d(info_u.cells_x, info_u.cells_y, 1, 1)
    zero_x = tools.array_4d(2, info_u.cells_y, info_u.angles * info_u.angles, \
                            info_u.groups)
    zero_y = tools.array_4d(2, info_u.cells_x, info_u.angles * info_u.angles, \
                            info_u.groups)

    # Collided cross section rows (materials or cells)
    mm = np.asarray(medium_map)
    volume = (np.asarray(delta_x)[:,None] * np.asarray(delta_y)[None,:])[:,:,None]
    mode = 0
    collided_weight = None
    if group_weight is not None:
        static_weight, mode = group_weight
        if mode == 1:
            rows = mm.ravel()
            row_map = np.arange(mm.size, dtype=np.int32).reshape(mm.shape)
        else:
            rows = np.arange(info_u.materials)
            row_map = mm
        flux_uncollided = np.zeros((info_u.cells_x, info_u.cells_y, info_u.groups))

    # Collided angles, sources, and group indices of each grid
    collided = [None] * grids_c.shape[0]
    resolve_wait = np.ones((grids_c.shape[0],), dtype=np.int32)
    resolve_skip = np.zeros((grids_c.shape[0],), dtype=np.int32)

    # Estimate refresh on each grid
    age = np.full((grids_c.shape[0],), refresh, dtype=np.int32)
    effectivity = np.zeros((grids_c.shape[0],))
    swept_dt = np.zeros((grids_c.shape[0],))

    for step in tqdm(range(info_u.steps), desc="aBDF1*   ", ascii=True):
        if (step == 0) or (time_steps[step] != time_steps[step - 1]):
            info_u.dt = time_steps[step]
            info_c.dt = time_steps[step]
            xs_total_vu[:,:] = xs_total_u[:,:]
            tools._total_velocity(xs_total_vu, velocity_u, 1.0, info_u)
            norm_weight, ratio = _norm_weight(xs_total_vu, xs_scatter_u, \
                                              medium_map, volume)
        bcx_full = boundary_xu(step)
        bcy_full = boundary_yu(step)

        # Extra passes for first step without collided flux
        redo = passes if (mode > 0) and (collided_weight is None) else 0

        # Re-solves on this grid
        resolve = 0
        start = level
        solved = level if redo > 0 else -1

        while True:
            info_c.groups = grids_c[level, 0]
            info_c.angles = grids_c[level, 1]
            if collided[level] is None:
                collided[level] = _collided_grid(velocity_u, xs_scatter_u, \
                                                 info_u, info_c)
            angle_xc, angle_yc, angle_wc, P_source_c, P_weights_c, source_c, \
                flux_c, zero_c, edges_gidx_c, star_coef_c, row_matrix \
                = collided[level]
            _vhybrid_velocity(star_coef_c, velocity_u, edges_gidx_c, 1.0, info_c)

            tools._time_source_star_bdf1(flux_last, q_star, external_u(step), \
                                         velocity_u, info_u)
            if group_weight is None:
                hybrid_method(flux_u, flux_c, xs_total_u, xs_total_vu, \
                        xs_scatter_u, q_star, source_c, bcx_full, bcy_full, \
                        boundary_c, medium_map, delta_x, delta_y, angle_xu, \
                        angle_xc, angle_yu, angle_yc, angle_wu, angle_wc, \
                        star_coef_c, edges_g, edges_gidx_c, P_source_u, \
                        P_weights_u, P_source_c, P_weights_c, info_u, info_c)
            else:
                coarse = np.repeat(np.arange(info_c.groups), \
                                   np.diff(np.asarray(edges_gidx_c)))
                fraction = _row_fraction(static_weight, collided_weight, \
                                         coarse, rows.size, info_c.groups)
                starts = np.asarray(edges_gidx_c)[:info_c.groups]
                xs_total_vc = np.add.reduceat(np.asarray(xs_total_vu)[rows] \
                                              * fraction, starts, axis=1)
                xs_scatter_c = np.add.reduceat(row_matrix[rows] \
                                * fraction[:,None,:,None], starts, axis=2)
                info_w = info_c
                info_w.materials = rows.size

                # Uncollided, collided source, and collided solve
                flux_u[:,:,:,:] = mg._known_source_moments(xs_total_vu, q_star, \
                        bcx_full, bcy_full, medium_map, delta_x, delta_y, \
                        angle_xu, angle_yu, angle_wu, P_weights_u, info_u)
                flux_uncollided[:,:,:] = flux_u[:,:,:,0]
                tools._vhybrid_source_c_aniso(flux_u, xs_scatter_u, source_c, \
                        medium_map, edges_gidx_c, P_source_c, info_u, info_c)
                tools._coarsen_moments(flux_u, flux_c, edges_gidx_c, info_c)
                flux_c[:,:,:,:] = mg.multi_group_moments(flux_c, xs_total_vc, \
                        np.ascontiguousarray(xs_scatter_c), source_c, boundary_c, \
                        boundary_c, row_map, delta_x, delta_y, angle_xc, \
                        angle_yc, angle_wc, P_source_c, P_weights_c, info_w)

                # Split collided flux and add scattering source
                flux_total = np.asarray(flux_u)
                flux_total += np.asarray(flux_c)[:,:,coarse,:] \
                                * fraction[row_map][:,:,:,None]
                tools._vhybrid_source_total_aniso(flux_u, zero_c, xs_scatter_u, \
                        q_star, medium_map, edges_g, edges_gidx_c, P_source_u, \
                        info_u, info_c)

            mg._known_source_angular(flux_next, xs_total_vu, q_star, bcx_full, \
                        bcy_full, medium_map, delta_x, delta_y, angle_xu, \
                        angle_yu, angle_wu, info_u)
            tools._angular_to_scalar(flux_next, flux_out, angle_wu, info_u)
            tries[step] += 1

            if redo > 0:
                redo -= 1
                collided_weight = _collided_weight(flux_out, flux_uncollided, \
                                    mode, mm, volume, info_u)
                continue

            # flux_u is now phi_u + phi_c on the fine groups
            defect = _defect_norm(flux_out, flux_u[:,:,:,0], norm_weight)
            estimate = effectivity[level] * defect
            if (age[level] >= refresh) or (estimate > tolerance[step]) \
                    or (time_steps[step] > drift * swept_dt[level]) \
                    or (drift * time_steps[step] < swept_dt[level]):
                estimate = _hybrid_estimate(flux_out, flux_u[:,:,:,0], sweeps, \
                            xs_total_vu, xs_scatter_u[:,:,:,0], source, \
                            zero_external, zero_x, zero_y, medium_map, delta_x, \
                            delta_y, angle_xu, angle_yu, angle_wu, norm_weight, \
                            ratio, info_u)
                effectivity[level] = estimate / defect if defect > 0.0 else 0.0
                age[level] = 0
                swept_dt[level] = time_steps[step]
            if estimate <= tolerance[step]:
                if resolve > 0:
                    resolve_wait[level] = 1
                break

            # Re-solve with the new collided flux before the next grid
            if (mode > 0) and (resolve < resolves) \
                    and ((resolve == 0) or (estimate < 0.5 * previous)) \
                    and ((resolve > 0) or ((solved != level) \
                                           and (resolve_skip[level] == 0))):
                solved = level
                resolve += 1
                previous = estimate
                collided_weight = _collided_weight(flux_out, flux_uncollided, \
                                    mode, mm, volume, info_u)
                continue
            if resolve > 0:
                resolve_skip[level] = resolve_wait[level]
                resolve_wait[level] *= 2
            elif resolve_skip[level] > 0:
                resolve_skip[level] -= 1
            if level == grids_c.shape[0] - 1:
                break
            level += 1
            resolve = 0

        flux_last[:,:,:,:] = flux_next[:,:,:,:]
        age += 1
        if mode > 0:
            collided_weight = _collided_weight(flux_out, flux_uncollided, mode, \
                                               mm, volume, info_u)
        levels[step] = level
        estimates[step] = estimate
        if flux_file is not None:
            flux_file[step] = np.asarray(flux_out)
        if coarsened:
            wait = 2 * wait if level > start else 1
            hold = wait
            coarsened = False
        if hold > 0:
            hold -= 1
        elif (estimate < coarsen * tolerance[step]) and (level > 0):
            level -= 1
            coarsened = True

    return flux_out


cdef double[:,:,:] adaptive_tr_bdf2(int[:,:] grids_c, \
        double[:,:,:,:]& flux_ell_x, double[:,:,:,:]& flux_ell_y, \
        double[:,:]& xs_total_u, double[:,:,:,:]& xs_scatter_u, \
        double[:]& velocity_u, object external_u, object boundary_xu, \
        object boundary_yu, int[:,:]& medium_map, double[:]& delta_x, \
        double[:]& delta_y, double[:]& angle_xu, double[:]& angle_yu, \
        double[:]& angle_wu, double[:]& edges_g, double[:,:]& P_source_u, \
        double[:,:]& P_weights_u, double[:] time_steps, \
        double[:] tolerance, double coarsen, int sweeps, object group_weight, \
        int passes, int resolves, int refresh, double drift, int[:] levels, \
        double[:] estimates, int[:] tries, object flux_file, params info_u, \
        params info_c, params info_edge):

    # Initialize time step and grid level
    cdef int step, stage, level = 0, wait = 1, hold = 0, redo, resolve
    cdef int start, solved
    cdef bint coarsened = False
    cdef double estimate, previous, step_estimate
    cdef double[:,:] xs_total_vu

    # Create sigma_t + 2 / (gamma * v * dt) - CN Step and
    # sigma_t + (2 - gamma) / ((1 - gamma) * v * dt) - BDF2 Step
    constants = [2.0 / TR_GAMMA, TR_COEF]
    xs_totals = [tools.array_2d(info_u.materials, info_u.groups) \
                 for constant in constants]

    # Combine last time step and source term
    q_star = tools.array_4d(info_u.cells_x, info_u.cells_y, \
                            info_u.angles * info_u.angles, info_u.groups)
    flux_gamma = tools.array_4d(info_u.cells_x, info_u.cells_y, \
                                info_u.angles * info_u.angles, info_u.groups)
    flux_next = tools.array_4d(info_u.cells_x, info_u.cells_y, \
                               info_u.angles * info_u.angles, info_u.groups)
    flux_u = tools.array_4d(info_u.cells_x, info_u.cells_y, info_u.groups, \
                            info_u.moments)
    flux_out = tools.array_3d(info_u.cells_x, info_u.cells_y, info_u.groups)
    flux_edge = tools.array_3d(info_u.cells_x, info_u.cells_y, info_u.groups)
    boundary_c = tools.array_4d(2, 1, 1, 1)

    # Sweeps of the defect for the error estimate
    source = tools.array_4d(info_u.cells_x, info_u.cells_y, \
                            info_u.angles * info_u.angles, info_u.groups)
    zero_external = tools.array_4d(info_u.cells_x, info_u.cells_y, 1, 1)
    zero_x = tools.array_4d(2, info_u.cells_y, info_u.angles * info_u.angles, \
                            info_u.groups)
    zero_y = tools.array_4d(2, info_u.cells_x, info_u.angles * info_u.angles, \
                            info_u.groups)

    # Collided cross section rows (materials or cells)
    mm = np.asarray(medium_map)
    volume = (np.asarray(delta_x)[:,None] * np.asarray(delta_y)[None,:])[:,:,None]
    mode = 0
    collided_weight = None
    rows = row_map = static_weight = None
    flux_uncollided = np.zeros((info_u.cells_x, info_u.cells_y, info_u.groups))
    if group_weight is not None:
        static_weight, mode = group_weight
        if mode == 1:
            rows = mm.ravel()
            row_map = np.arange(mm.size, dtype=np.int32).reshape(mm.shape)
        else:
            rows = np.arange(info_u.materials)
            row_map = mm

    # Collided angles, sources, and group indices of each grid
    collided = [None] * grids_c.shape[0]
    stars = [None] * grids_c.shape[0]
    resolve_wait = np.ones((grids_c.shape[0],), dtype=np.int32)
    resolve_skip = np.zeros((grids_c.shape[0],), dtype=np.int32)

    # Estimate refresh on each stage and grid
    age = np.full((2, grids_c.shape[0]), refresh, dtype=np.int32)
    effectivity = np.zeros((2, grids_c.shape[0]))
    swept_dt = np.zeros((2, grids_c.shape[0]))

    for step in tqdm(range(info_u.steps), desc="aTR-BDF2*", ascii=True):
        if (step == 0) or (time_steps[step] != time_steps[step - 1]):
            info_u.dt = time_steps[step]
            info_c.dt = time_steps[step]
            info_edge.dt = time_steps[step]
            norm_weights = []
            ratios = []
            for stage in range(2):
                xs_total_vu = xs_totals[stage]
                xs_total_vu[:,:] = xs_total_u[:,:]
                tools._total_velocity(xs_total_vu, velocity_u, \
                                      constants[stage], info_u)
                norm_weight, ratio = _norm_weight(xs_total_vu, xs_scatter_u, \
                                                  medium_map, volume)
                norm_weights.append(norm_weight)
                ratios.append(ratio)
            stars = [None] * grids_c.shape[0]

        start = level
        step_estimate = 0.0

        for stage in range(2):
            xs_total_vu = xs_totals[stage]
            bcx_full = boundary_xu(step * 2 + stage)
            bcy_full = boundary_yu(step * 2 + stage)

            # Extra passes for first step without collided flux
            redo = passes if (stage == 0) and (mode > 0) \
                    and (collided_weight is None) else 0

            # Re-solves on this grid
            resolve = 0
            solved = level if redo > 0 else -1

            while True:
                info_c.groups = grids_c[level, 0]
                info_c.angles = grids_c[level, 1]
                if collided[level] is None:
                    collided[level] = _collided_grid(velocity_u, xs_scatter_u, \
                                                     info_u, info_c)
                if stars[level] is None:
                    stars[level] = [_stage_velocity(velocity_u, \
                                    collided[level][8], constant, info_c) \
                                    for constant in constants]
                angle_xc, angle_yc, angle_wc, P_source_c, P_weights_c, \
                    source_c, flux_c, zero_c, edges_gidx_c, _, row_matrix \
                    = collided[level]

                # Update q_star for CN or BDF2 stage
                if stage == 0:
                    tools._angular_edge_to_moments(flux_ell_x, flux_ell_y, \
                                                   flux_u, P_weights_u, info_u)
                    tools._time_source_star_cn_aniso(flux_ell_x, flux_ell_y, \
                            flux_u, xs_total_u, xs_scatter_u, velocity_u, \
                            q_star, external_u(step * 2), \
                            external_u(step * 2 + 1), medium_map, delta_x, \
                            delta_y, angle_xu, angle_yu, P_source_u, \
                            2.0 / TR_GAMMA, info_u)
                else:
                    q_star[:,:,:,:] = flux_gamma[:,:,:,:]
                    tools._time_source_star_tr_bdf2_mem(flux_ell_x, flux_ell_y, \
                            q_star, external_u(step * 2 + 2), velocity_u, \
                            TR_GAMMA, info_u)

                if group_weight is None:
                    hybrid_method(flux_u, flux_c, xs_total_u, xs_total_vu, \
                            xs_scatter_u, q_star, source_c, bcx_full, bcy_full, \
                            boundary_c, medium_map, delta_x, delta_y, angle_xu, \
                            angle_xc, angle_yu, angle_yc, angle_wu, angle_wc, \
                            stars[level][stage], edges_g, edges_gidx_c, \
                            P_source_u, P_weights_u, P_source_c, P_weights_c, \
                            info_u, info_c)
                else:
                    _weighted_hybrid(flux_u, flux_c, zero_c, flux_uncollided, \
                            static_weight, collided_weight, rows, row_map, \
                            row_matrix, xs_total_vu, xs_scatter_u, q_star, \
                            source_c, bcx_full, bcy_full, boundary_c, \
                            medium_map, delta_x, delta_y, angle_xu, angle_xc, \
                            angle_yu, angle_yc, angle_wu, angle_wc, edges_g, \
                            edges_gidx_c, P_source_u, P_weights_u, P_source_c, \
                            P_weights_c, info_u, info_c)

                # Angular flux of the cell centers for the estimate
                mg._known_source_angular(flux_next, xs_total_vu, q_star, \
                            bcx_full, bcy_full, medium_map, delta_x, delta_y, \
                            angle_xu, angle_yu, angle_wu, info_u)
                tools._angular_to_scalar(flux_next, flux_out, angle_wu, info_u)
                tries[step] += 1

                if redo > 0:
                    redo -= 1
                    collided_weight = _collided_weight(flux_out, flux_uncollided, \
                                        mode, mm, volume, info_u)
                    continue

                # flux_u is now phi_u + phi_c on the fine groups
                defect = _defect_norm(flux_out, flux_u[:,:,:,0], \
                                      norm_weights[stage])
                estimate = effectivity[stage, level] * defect
                if (age[stage, level] >= refresh) \
                        or (estimate > tolerance[step]) \
                        or (time_steps[step] > drift * swept_dt[stage, level]) \
                        or (drift * time_steps[step] < swept_dt[stage, level]):
                    estimate = _hybrid_estimate(flux_out, flux_u[:,:,:,0], \
                                sweeps, xs_total_vu, xs_scatter_u[:,:,:,0], \
                                source, zero_external, zero_x, zero_y, \
                                medium_map, delta_x, delta_y, angle_xu, \
                                angle_yu, angle_wu, norm_weights[stage], \
                                ratios[stage], info_u)
                    effectivity[stage, level] = estimate / defect \
                                                if defect > 0.0 else 0.0
                    age[stage, level] = 0
                    swept_dt[stage, level] = time_steps[step]
                if estimate <= tolerance[step]:
                    if resolve > 0:
                        resolve_wait[level] = 1
                    break

                # Re-solve with the new collided flux before the next grid
                if (mode > 0) and (resolve < resolves) \
                        and ((resolve == 0) or (estimate < 0.5 * previous)) \
                        and ((resolve > 0) or ((solved != level) \
                                               and (resolve_skip[level] == 0))):
                    solved = level
                    resolve += 1
                    previous = estimate
                    collided_weight = _collided_weight(flux_out, flux_uncollided, \
                                        mode, mm, volume, info_u)
                    continue
                if resolve > 0:
                    resolve_skip[level] = resolve_wait[level]
                    resolve_wait[level] *= 2
                elif resolve_skip[level] > 0:
                    resolve_skip[level] -= 1
                if level == grids_c.shape[0] - 1:
                    break
                level += 1
                resolve = 0

            step_estimate = max(step_estimate, estimate)
            if mode > 0:
                collided_weight = _collided_weight(flux_out, flux_uncollided, \
                                    mode, mm, volume, info_u)
            if stage == 0:
                flux_gamma[:,:,:,:] = flux_next[:,:,:,:]
            else:
                # Angular flux of the edges at ell + 1
                mg._interface_angular(flux_ell_x, flux_ell_y, xs_total_vu, \
                        q_star, bcx_full, bcy_full, medium_map, delta_x, \
                        delta_y, angle_xu, angle_yu, angle_wu, info_edge)

        tools._angular_edge_to_scalar(flux_ell_x, flux_ell_y, flux_edge, \
                                      angle_wu, info_u)
        age += 1
        levels[step] = level
        estimates[step] = step_estimate
        if flux_file is not None:
            flux_file[step] = np.asarray(flux_edge)
        if coarsened:
            wait = 2 * wait if level > start else 1
            hold = wait
            coarsened = False
        if hold > 0:
            hold -= 1
        elif (step_estimate < coarsen * tolerance[step]) and (level > 0):
            level -= 1
            coarsened = True

    return flux_edge


cdef void _weighted_hybrid(double[:,:,:,:]& flux_u, double[:,:,:,:]& flux_c, \
        double[:,:,:,:]& zero_c, object flux_uncollided, object static_weight, \
        object collided_weight, object rows, object row_map, object row_matrix, \
        double[:,:]& xs_total_vu, double[:,:,:,:]& xs_scatter_u, \
        double[:,:,:,:]& q_star, double[:,:,:,:]& source_c, \
        double[:,:,:,:]& boundary_xu, double[:,:,:,:]& boundary_yu, \
        double[:,:,:,:]& boundary_c, int[:,:]& medium_map, double[:]& delta_x, \
        double[:]& delta_y, double[:]& angle_xu, double[:]& angle_xc, \
        double[:]& angle_yu, double[:]& angle_yc, double[:]& angle_wu, \
        double[:]& angle_wc, double[:]& edges_g, int[:]& edges_gidx_c, \
        double[:,:]& P_source_u, double[:,:]& P_weights_u, \
        double[:,:]& P_source_c, double[:,:]& P_weights_c, params info_u, \
        params info_c):
    # Hybrid method with flux weighted collided cross sections
    cdef params info_w = info_c
    coarse = np.repeat(np.arange(info_c.groups), np.diff(np.asarray(edges_gidx_c)))
    fraction = _row_fraction(static_weight, collided_weight, coarse, rows.size, \
                             info_c.groups)
    starts = np.asarray(edges_gidx_c)[:info_c.groups]
    xs_total_vc = np.add.reduceat(np.asarray(xs_total_vu)[rows] * fraction, \
                                  starts, axis=1)
    xs_scatter_c = np.add.reduceat(row_matrix[rows] * fraction[:,None,:,None], \
                                   starts, axis=2)
    info_w.materials = rows.size

    # Uncollided, collided source, and collided solve
    flux_u[:,:,:,:] = mg._known_source_moments(xs_total_vu, q_star, boundary_xu, \
            boundary_yu, medium_map, delta_x, delta_y, angle_xu, angle_yu, \
            angle_wu, P_weights_u, info_u)
    flux_uncollided[:,:,:] = flux_u[:,:,:,0]
    tools._vhybrid_source_c_aniso(flux_u, xs_scatter_u, source_c, medium_map, \
                                  edges_gidx_c, P_source_c, info_u, info_c)
    tools._coarsen_moments(flux_u, flux_c, edges_gidx_c, info_c)
    flux_c[:,:,:,:] = mg.multi_group_moments(flux_c, xs_total_vc, \
            np.ascontiguousarray(xs_scatter_c), source_c, boundary_c, boundary_c, \
            row_map, delta_x, delta_y, angle_xc, angle_yc, angle_wc, P_source_c, \
            P_weights_c, info_w)

    # Split collided flux and add scattering source
    flux_total = np.asarray(flux_u)
    flux_total += np.asarray(flux_c)[:,:,coarse,:] * fraction[row_map][:,:,:,None]
    tools._vhybrid_source_total_aniso(flux_u, zero_c, xs_scatter_u, q_star, \
            medium_map, edges_g, edges_gidx_c, P_source_u, info_u, info_c)


def _norm_weight(xs_total_v, xs_matrix, medium_map, volume):
    # Collision rate weights and the bound on the scattering operator
    removal = np.asarray(xs_total_v)
    ratio = np.max(np.asarray(xs_matrix)[:,:,:,0].sum(axis=1) / removal)
    return removal[np.asarray(medium_map)] * volume, ratio


def _stage_velocity(double[:] velocity_u, int[:] edges_gidx_c, double constant, \
        params info_c):
    # Collided velocity for each stage
    star_coef_c = tools.array_1d(info_c.groups)
    _vhybrid_velocity(star_coef_c, velocity_u, edges_gidx_c, constant, info_c)
    return star_coef_c


def _group_weight(weight, edges_g):
    # Static group weight and flux mode (0 none, 1 cell, 2 material)
    if weight is None:
        return None
    if isinstance(weight, str) and (weight in ("flux", "flux-material")):
        mode = 1 if weight == "flux" else 2
        return (hytools.weight_function(edges_g, "constant"), mode)
    if isinstance(weight, str):
        return (hytools.weight_function(edges_g, weight), 0)
    return (np.asarray(weight, dtype=float), 0)


def _collided_weight(flux, flux_uncollided, int mode, mm, volume, params info):
    # Collided flux of each cell (1) or the volume sum of each material (2)
    collided = np.maximum(np.asarray(flux) - flux_uncollided, 0.0)
    if mode == 1:
        return collided.reshape(-1, info.groups)
    average = np.zeros((info.materials, info.groups))
    np.add.at(average, mm.ravel(), (collided * volume).reshape(-1, info.groups))
    return average


def _row_fraction(static_weight, collided_weight, coarse, int rows, int groups_c):
    # Fine group fractions, static weight where collided flux is zero
    fraction = np.broadcast_to(_group_fraction(static_weight, coarse, \
                               groups_c), (rows, coarse.size))
    if collided_weight is None:
        return np.ascontiguousarray(fraction)
    total = np.zeros((rows, groups_c))
    for gg in range(groups_c):
        total[:,gg] = collided_weight[:,coarse == gg].sum(axis=1)
    found = (total > 0.0)[:,coarse]
    return np.where(found, _group_fraction(collided_weight, coarse, groups_c), \
                    fraction)


def _collided_grid(double[:] velocity_u, xs_matrix_u, params info_u, \
        params info_c):
    angle_xc, angle_yc, angle_wc = ants._angular_xy(info_c.angles, \
                                                    info_c.bc_x, info_c.bc_y)
    P_source_c, P_weights_c = _harmonic_data(angle_xc, angle_yc, angle_wc, \
                                    _harmonic_order(info_c.moments))
    source_c = _collided_source(info_c)
    flux_c = tools.array_4d(info_c.cells_x, info_c.cells_y, info_c.groups, \
                            info_c.moments)
    zero_c = tools.array_4d(info_c.cells_x, info_c.cells_y, info_c.groups, \
                            info_c.moments)
    edges_gidx_c = ants._energy_grid(grid=info_u.groups, energy_groups=info_c.groups)
    star_coef_c = tools.array_1d(info_c.groups)
    _vhybrid_velocity(star_coef_c, velocity_u, edges_gidx_c, 1.0, info_c)
    # Scatter summed over the outgoing fine groups of each coarse group
    row_matrix = np.add.reduceat(np.asarray(xs_matrix_u), \
                    np.asarray(edges_gidx_c)[:info_c.groups], axis=1)
    return (angle_xc, angle_yc, angle_wc, P_source_c, P_weights_c, source_c, \
            flux_c, zero_c, edges_gidx_c, star_coef_c, row_matrix)
