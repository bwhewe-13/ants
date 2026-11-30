########################################################################
#                        ___    _   _____________
#                       /   |  / | / /_  __/ ___/
#                      / /| | /  |/ / / /  \__ \
#                     / ___ |/ /|  / / /  ___/ /
#                    /_/  |_/_/ |_/ /_/  /____/
#
# Tests for the two-dimensional adaptive variable hybrid method.
#
########################################################################

from importlib.resources import files as _res_files
from pathlib import Path

import numpy as np
import pytest

import ants
from ants import hybrid2d, timed2d, vhybrid2d
from ants.datatypes import (
    GeometryData,
    MaterialData,
    SolverData,
    SourceData,
    TimeDependentData,
)
from ants.utils import hybrid as hytools

KWARGS = {"tol_angular": 1e-12, "tol_energy": 1e-10, "max_iter_angular": 500}

# Skipped when the unreleased sources/materials directory is absent
_MATERIAL = _res_files("ants").joinpath("sources/materials/stainless-steel-440.npz")
pytestmark = pytest.mark.skipif(
    not Path(str(_MATERIAL)).is_file(), reason="Material sources not available"
)


def uranium_block(cells=12, angles=4):
    # Uranium block in stainless steel with a DT source on the x = 0 face
    groups = 87
    edges_x = np.linspace(0, 10.0, cells + 1)
    centers = 0.5 * (edges_x[1:] + edges_x[:-1])
    edges_g, _ = ants.energy_grid(87, groups)
    inside = (centers > 3.0) & (centers < 7.0)
    medium_map = np.zeros((cells, cells), dtype=np.int32)
    medium_map[np.ix_(inside, inside)] = 1
    layers = np.array(["stainless-steel-440", "uranium-%20%"])
    materials = ants.materials(87, layers, datatype=True)
    materials.velocity = ants.energy_velocity(groups, edges_g)
    boundary_x, boundary_y = ants.boundary2d.deuterium_tritium(0, -1, edges_g)
    sources = SourceData(
        initial_flux=np.zeros((cells, cells, angles**2, groups)),
        external=np.zeros((1, cells, cells, 1, 1)),
        boundary_x=boundary_x[None],
        boundary_y=boundary_y[None],
    )
    geometry = GeometryData(
        medium_map=medium_map,
        delta_x=np.diff(edges_x),
        delta_y=np.diff(edges_x),
        bc_x=[0, 0],
        bc_y=[0, 0],
        geometry=3,
    )
    quadrature = ants.angular_xy(angles, bc_x=[0, 0], bc_y=[0, 0])
    return materials, sources, geometry, quadrature, edges_g


@pytest.mark.hybrid
@pytest.mark.slab2d
@pytest.mark.bdf1
@pytest.mark.parametrize("weight", [None, "1/E", "flux", "flux-material"])
def test_fine_grid(weight):
    # The fine collided grid has no defect and is the timed2d solution
    solver = SolverData(**KWARGS)
    materials, sources, geometry, quadrature, edges_g = uranium_block()
    time_data = TimeDependentData(steps=3, dt=1e-8)
    reference = timed2d.time_dependent(
        materials, sources, geometry, quadrature, solver, time_data
    )
    flux, _, estimates, tries = vhybrid2d.adaptive_time_dependent(
        materials,
        sources,
        geometry,
        quadrature,
        solver,
        time_data,
        edges_g,
        [(87, 4)],
        1e-6,
        weight=weight,
    )
    assert np.allclose(flux, reference, rtol=1e-6, atol=1e-12)
    assert np.all(estimates < 1e-8) and np.all(tries[1:] == 1)
    # The flux weights solve the first step again
    assert tries[0] == (2 if weight in ("flux", "flux-material") else 1)


@pytest.mark.hybrid
@pytest.mark.slab2d
@pytest.mark.bdf1
def test_flux_weight():
    # Flux weighting is more accurate than group widths
    solver = SolverData(**KWARGS)
    materials, sources, geometry, quadrature, edges_g = uranium_block()
    time_data = TimeDependentData(steps=3, dt=1e-8)
    reference = timed2d.time_dependent(
        materials, sources, geometry, quadrature, solver, time_data
    )
    errors = []
    for weight in [None, "flux", "flux-material"]:
        flux, _, _, _ = vhybrid2d.adaptive_time_dependent(
            materials,
            sources,
            geometry,
            quadrature,
            solver,
            time_data,
            edges_g,
            [(22, 2)],
            1.0,
            weight=weight,
        )
        errors.append(np.linalg.norm(flux - reference) / np.linalg.norm(reference))
    assert errors[1] < 0.25 * errors[0]
    assert errors[2] < 0.25 * errors[0]


@pytest.mark.hybrid
@pytest.mark.slab2d
@pytest.mark.bdf1
def test_grid_levels():
    # A tight tolerance moves to the finest grid on the first step
    solver = SolverData(**KWARGS)
    materials, sources, geometry, quadrature, edges_g = uranium_block()
    time_data = TimeDependentData(steps=2, dt=1e-8)
    grids = [(11, 2), (43, 2), (87, 4)]
    _, levels, _, tries = vhybrid2d.adaptive_time_dependent(
        materials,
        sources,
        geometry,
        quadrature,
        solver,
        time_data,
        edges_g,
        grids,
        1e-6,
        weight="flux-material",
    )
    # The first try is solved again with its own collided flux
    assert np.all(levels == 2) and tries[0] == 4


@pytest.mark.hybrid
@pytest.mark.slab2d
@pytest.mark.bdf1
def test_first_step_weight():
    # Extra passes on the first step reduce the error
    solver = SolverData(**KWARGS)
    materials, sources, geometry, quadrature, edges_g = uranium_block()
    time_data = TimeDependentData(steps=1, dt=1e-8)
    reference = timed2d.time_dependent(
        materials, sources, geometry, quadrature, solver, time_data
    )
    errors = []
    for weight, passes in [
        ("constant", 1),
        ("flux", 1),
        ("flux", 3),
        ("flux-material", 1),
    ]:
        flux, _, _, tries = vhybrid2d.adaptive_time_dependent(
            materials,
            sources,
            geometry,
            quadrature,
            solver,
            time_data,
            edges_g,
            [(22, 2)],
            1.0,
            weight=weight,
            passes=passes,
        )
        errors.append(np.linalg.norm(flux - reference) / np.linalg.norm(reference))
        assert tries[0] == (1 if weight == "constant" else passes + 1)
    assert errors[1] < 0.5 * errors[0]
    assert errors[2] < 0.5 * errors[1]
    assert errors[3] < 0.5 * errors[0]


def edge_sources(sources, cells=12, angles=4, groups=87):
    # TR-BDF2 starts from the angular flux of the cell edges
    return SourceData(
        initial_flux_x=np.zeros((cells + 1, cells, angles**2, groups)),
        initial_flux_y=np.zeros((cells, cells + 1, angles**2, groups)),
        external=sources.external,
        boundary_x=sources.boundary_x,
        boundary_y=sources.boundary_y,
    )


@pytest.mark.hybrid
@pytest.mark.slab2d
@pytest.mark.trbdf2
@pytest.mark.parametrize("weight", [None, "flux", "flux-material"])
def test_tr_bdf2_fine_grid(weight):
    # Both stages on the fine collided grid are the timed2d solution
    solver = SolverData(**KWARGS)
    materials, sources, geometry, quadrature, edges_g = uranium_block()
    sources = edge_sources(sources)
    time_data = TimeDependentData(steps=3, dt=1e-8, time_disc=4)
    reference = timed2d.time_dependent(
        materials, sources, geometry, quadrature, solver, time_data
    )
    flux, _, estimates, _ = vhybrid2d.adaptive_time_dependent(
        materials,
        sources,
        geometry,
        quadrature,
        solver,
        time_data,
        edges_g,
        [(87, 4)],
        1e-6,
        weight=weight,
    )
    assert np.allclose(flux, reference, rtol=1e-6, atol=1e-12)
    assert np.all(estimates < 1e-8)


@pytest.mark.hybrid
@pytest.mark.slab2d
@pytest.mark.trbdf2
@pytest.mark.parametrize(("groups_c", "angles_c"), [(11, 2), (22, 4)])
def test_tr_bdf2_estimate(groups_c, angles_c):
    # The estimate of one step is close to the error from timed2d
    solver = SolverData(**KWARGS)
    materials, sources, geometry, quadrature, edges_g = uranium_block()
    sources = edge_sources(sources)
    dt = 1e-8
    time_data = TimeDependentData(steps=1, dt=dt, time_disc=4)
    reference = timed2d.time_dependent(
        materials, sources, geometry, quadrature, solver, time_data
    )
    flux, _, estimates, _ = vhybrid2d.adaptive_time_dependent(
        materials,
        sources,
        geometry,
        quadrature,
        solver,
        time_data,
        edges_g,
        [(groups_c, angles_c)],
        1.0,
        sweeps=2,
        weight="flux-material",
        passes=3,
    )
    removal = materials.total + 1 / (materials.velocity * dt)
    volume = np.outer(geometry.delta_x, geometry.delta_y)[:, :, None]
    weight = removal[geometry.medium_map] * volume
    error = np.sum(weight * np.fabs(flux - reference))
    error /= np.sum(weight * np.fabs(reference))
    assert 0.5 < estimates[0] / error < 2.0


@pytest.mark.hybrid
@pytest.mark.slab2d
@pytest.mark.trbdf2
def test_tr_bdf2_flux_weight():
    # Flux weighting is more accurate than group widths
    solver = SolverData(**KWARGS)
    materials, sources, geometry, quadrature, edges_g = uranium_block()
    sources = edge_sources(sources)
    time_data = TimeDependentData(steps=3, dt=1e-8, time_disc=4)
    reference = timed2d.time_dependent(
        materials, sources, geometry, quadrature, solver, time_data
    )
    errors = []
    for weight in [None, "flux-material"]:
        flux, _, _, _ = vhybrid2d.adaptive_time_dependent(
            materials,
            sources,
            geometry,
            quadrature,
            solver,
            time_data,
            edges_g,
            [(22, 2)],
            1.0,
            weight=weight,
            passes=3,
        )
        errors.append(np.linalg.norm(flux - reference) / np.linalg.norm(reference))
    assert errors[1] < 0.25 * errors[0]


@pytest.mark.hybrid
@pytest.mark.slab2d
@pytest.mark.parametrize("time_disc", [1, 4])
@pytest.mark.parametrize("weight", [None, "flux-material"])
def test_variable_time_steps(time_disc, weight):
    # The fine collided grid is the timed2d solution with variable dt
    solver = SolverData(**KWARGS)
    materials, sources, geometry, quadrature, edges_g = uranium_block()
    if time_disc == 4:
        sources = edge_sources(sources)
    dt = np.array([2.5e-9, 2.5e-9, 5e-9, 1e-8])
    time_data = TimeDependentData(steps=4, dt=dt, time_disc=time_disc)
    reference = timed2d.time_dependent(
        materials, sources, geometry, quadrature, solver, time_data
    )
    flux, _, estimates, _ = vhybrid2d.adaptive_time_dependent(
        materials,
        sources,
        geometry,
        quadrature,
        solver,
        time_data,
        edges_g,
        [(87, 4)],
        1e-6,
        weight=weight,
    )
    assert np.allclose(flux, reference, rtol=1e-6, atol=1e-12)
    assert np.all(estimates < 1e-8)


@pytest.mark.hybrid
@pytest.mark.slab2d
@pytest.mark.bdf1
def test_step_tolerance():
    # Only the step with a tight tolerance uses the fine grid
    solver = SolverData(**KWARGS)
    materials, sources, geometry, quadrature, edges_g = uranium_block()
    time_data = TimeDependentData(steps=3, dt=1e-8)
    _, levels, _, _ = vhybrid2d.adaptive_time_dependent(
        materials,
        sources,
        geometry,
        quadrature,
        solver,
        time_data,
        edges_g,
        [(22, 2), (87, 4)],
        np.array([1.0, 1e-6, 1.0]),
        coarsen=0.5,
    )
    assert np.all(levels == [0, 1, 0])


def hybrid_inputs(materials, edges_g, groups_c, angles_c):
    # Collided materials, quadrature and indexing for hybrid2d
    groups = materials.total.shape[1]
    edges_gidx_u = np.arange(groups + 1, dtype=np.int32)
    edges_gidx_c = ants._energy_grid(groups, groups_c)
    hybrid_data = hytools.indexing(edges_g, edges_gidx_u, edges_gidx_c)
    total, scatter, fission = hytools.coarsen_materials(
        materials.total, materials.scatter, materials.fission, edges_g, edges_gidx_c
    )
    velocity = hytools.coarsen_velocity(materials.velocity, edges_gidx_c)
    materials_c = MaterialData(
        total=total, scatter=scatter, fission=fission, velocity=velocity
    )
    quadrature_c = ants.angular_xy(angles_c, bc_x=[0, 0], bc_y=[0, 0])
    return materials_c, quadrature_c, hybrid_data


@pytest.mark.hybrid
@pytest.mark.slab2d
@pytest.mark.parametrize("time_disc", [1, 4])
@pytest.mark.parametrize(("groups_c", "angles_c"), [(87, 4), (43, 2)])
def test_hybrid_variable_time_steps(time_disc, groups_c, angles_c):
    # One grid without weighting is hybrid2d with variable dt
    solver = SolverData(**KWARGS)
    materials, sources, geometry, quadrature, edges_g = uranium_block()
    if time_disc == 4:
        sources = edge_sources(sources)
    dt = np.array([2.5e-9, 2.5e-9, 5e-9, 1e-8])
    time_data = TimeDependentData(steps=4, dt=dt, time_disc=time_disc)
    materials_c, quadrature_c, hybrid_data = hybrid_inputs(
        materials, edges_g, groups_c, angles_c
    )
    flux = hybrid2d.time_dependent(
        materials,
        materials_c,
        sources,
        geometry,
        quadrature,
        quadrature_c,
        solver,
        time_data,
        hybrid_data,
    )
    reference, _, _, _ = vhybrid2d.adaptive_time_dependent(
        materials,
        sources,
        geometry,
        quadrature,
        solver,
        time_data,
        edges_g,
        [(groups_c, angles_c)],
        1.0,
    )
    assert np.allclose(flux, reference, rtol=1e-10, atol=1e-14)


@pytest.mark.hybrid
@pytest.mark.slab2d
@pytest.mark.parametrize("time_disc", [1, 4])
def test_estimate_refresh(time_disc):
    # Refreshing the estimate does not change the flux
    solver = SolverData(**KWARGS)
    materials, sources, geometry, quadrature, edges_g = uranium_block()
    if time_disc == 4:
        sources = edge_sources(sources)
    time_data = TimeDependentData(steps=6, dt=1e-8, time_disc=time_disc)
    results = [
        vhybrid2d.adaptive_time_dependent(
            materials,
            sources,
            geometry,
            quadrature,
            solver,
            time_data,
            edges_g,
            [(43, 4)],
            1.0,
            sweeps=2,
            refresh=refresh,
        )
        for refresh in [1, 3]
    ]
    (flux, _, estimates, _), (flux_r, _, estimates_r, _) = results
    assert np.array_equal(flux, flux_r)
    assert np.allclose(estimates[[0, 3]], estimates_r[[0, 3]])
    assert np.allclose(estimates, estimates_r, rtol=0.2)


@pytest.mark.hybrid
@pytest.mark.slab2d
@pytest.mark.parametrize("time_disc", [1, 4])
@pytest.mark.parametrize(("drift", "swept"), [(1.0, [0, 3]), (2.5, [0])])
def test_estimate_drift(time_disc, drift, swept):
    # A change in dt larger than drift refreshes the estimate
    solver = SolverData(**KWARGS)
    materials, sources, geometry, quadrature, edges_g = uranium_block()
    if time_disc == 4:
        sources = edge_sources(sources)
    dt = np.array([1e-8, 1e-8, 1e-8, 2e-8, 2e-8, 2e-8])
    time_data = TimeDependentData(steps=6, dt=dt, time_disc=time_disc)
    results = [
        vhybrid2d.adaptive_time_dependent(
            materials,
            sources,
            geometry,
            quadrature,
            solver,
            time_data,
            edges_g,
            [(43, 4)],
            1.0,
            sweeps=2,
            refresh=refresh,
            drift=drift,
        )
        for refresh in [1, 100]
    ]
    (_, _, estimates, _), (_, _, estimates_r, _) = results
    unswept = np.setdiff1d(np.arange(6), swept)
    assert np.allclose(estimates[swept], estimates_r[swept])
    assert not np.isclose(estimates[unswept], estimates_r[unswept]).any()
