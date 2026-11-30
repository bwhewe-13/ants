########################################################################
#                        ___    _   _____________
#                       /   |  / | / /_  __/ ___/
#                      / /| | /  |/ / / /  \__ \
#                     / ___ |/ /|  / / /  ___/ /
#                    /_/  |_/_/ |_/ /_/  /____/
#
# Tests for the one-dimensional adaptive variable hybrid method.
#
########################################################################

from importlib.resources import files as _res_files
from pathlib import Path

import numpy as np
import pytest

import ants
from ants import timed1d, vhybrid1d
from ants.datatypes import GeometryData, SolverData, SourceData, TimeDependentData
from ants.utils import hybrid as hytools

KWARGS = {"tol_angular": 1e-12, "tol_energy": 1e-10, "max_iter_angular": 500}

# Skipped when the unreleased sources/materials directory is absent
_MATERIAL = _res_files("ants").joinpath("sources/materials/stainless-steel-440.npz")
pytestmark = pytest.mark.skipif(
    not Path(str(_MATERIAL)).is_file(), reason="Material sources not available"
)


def uranium_slab(dt, initial=0.0, time_disc=1):
    # Uranium slab in stainless steel with a DT boundary source, TR-BDF2
    # starts from the angular flux of the cell edges
    cells_x, angles, groups = 100, 8, 87
    edges_x = np.linspace(0, 10.0, cells_x + 1)
    edges_g, _ = ants.energy_grid(87, groups)
    layers = [[0, "stainless-steel-440", "0-4, 6-10"], [1, "uranium-%20%", "4-6"]]
    materials = ants.materials(87, np.array(layers)[:, 1], datatype=True)
    materials.velocity = ants.energy_velocity(groups, edges_g)
    spectrum = initial / np.sqrt(np.arange(1, groups + 1))
    sources = SourceData(
        initial_flux=np.ones((cells_x + (time_disc == 4), angles, groups)) * spectrum,
        external=np.zeros((1, cells_x, 1, 1)),
        boundary_x=ants.boundary1d.deuterium_tritium(0, edges_g)[None],
    )
    geometry = GeometryData(
        medium_map=ants.spatial1d(layers, edges_x),
        delta_x=np.diff(edges_x),
        bc_x=[0, 0],
        geometry=1,
    )
    quadrature = ants.angular_x(angles, bc_x=[0, 0])
    return materials, sources, geometry, quadrature, edges_g


@pytest.mark.hybrid
@pytest.mark.slab1d
@pytest.mark.bdf1
@pytest.mark.parametrize(
    "weight", [None, "1/E", "thermal-fission", "flux", "flux-material"]
)
def test_fine_grid(weight):
    # The fine collided grid has no defect and is the timed1d solution
    solver = SolverData(**KWARGS)
    materials, sources, geometry, quadrature, edges_g = uranium_slab(1e-8)
    time_data = TimeDependentData(steps=3, dt=1e-8)
    reference = timed1d.time_dependent(
        materials, sources, geometry, quadrature, solver, time_data
    )
    flux, _, estimates, tries = vhybrid1d.adaptive_time_dependent(
        materials,
        sources,
        geometry,
        quadrature,
        solver,
        time_data,
        edges_g,
        [(87, 8)],
        1e-6,
        weight=weight,
    )
    assert np.allclose(flux, reference, rtol=1e-6, atol=1e-12)
    assert np.all(estimates < 1e-8) and np.all(tries[1:] == 1)
    # The flux weights solve the first step again
    assert tries[0] == (2 if weight in ("flux", "flux-material") else 1)


@pytest.mark.hybrid
@pytest.mark.slab1d
@pytest.mark.bdf1
@pytest.mark.parametrize("dt", [1e-9, 1e-7])
@pytest.mark.parametrize(("groups_c", "angles_c"), [(11, 2), (87, 2), (11, 8)])
def test_estimate(dt, groups_c, angles_c):
    # The estimate of one step is close to the error from timed1d
    solver = SolverData(**KWARGS)
    materials, sources, geometry, quadrature, edges_g = uranium_slab(dt, 1e2)
    time_data = TimeDependentData(steps=1, dt=dt)
    reference = timed1d.time_dependent(
        materials, sources, geometry, quadrature, solver, time_data
    )
    flux, _, estimates, _ = vhybrid1d.adaptive_time_dependent(
        materials,
        sources,
        geometry,
        quadrature,
        solver,
        time_data,
        edges_g,
        [(groups_c, angles_c)],
        1.0,
        sweeps=4,
    )
    removal = materials.total + 1 / (materials.velocity * dt)
    weight = removal[geometry.medium_map] * geometry.delta_x[:, None]
    error = np.sum(weight * np.fabs(flux - reference))
    error /= np.sum(weight * np.fabs(reference))
    assert 0.5 < estimates[0] / error < 2.0


@pytest.mark.hybrid
@pytest.mark.slab1d
@pytest.mark.bdf1
def test_grid_levels():
    # Loose tolerance uses the coarsest grid, tight uses the finest
    solver = SolverData(**KWARGS)
    materials, sources, geometry, quadrature, edges_g = uranium_slab(1e-8)
    time_data = TimeDependentData(steps=4, dt=1e-8)
    grids = [(11, 2), (43, 4), (87, 8)]
    _, levels, _, _ = vhybrid1d.adaptive_time_dependent(
        materials, sources, geometry, quadrature, solver, time_data, edges_g, grids, 1.0
    )
    assert np.all(levels == 0)
    _, levels, _, tries = vhybrid1d.adaptive_time_dependent(
        materials,
        sources,
        geometry,
        quadrature,
        solver,
        time_data,
        edges_g,
        grids,
        1e-6,
    )
    assert np.all(levels == 2) and tries[0] == 3


@pytest.mark.smoke
def test_weight_function():
    # Each weight is the integral of its function over the group
    edges_g = np.array([2e7, 1e6, 1e3, 1.0, 0.05, 1e-3])
    assert np.allclose(hytools.weight_function(edges_g), -np.diff(edges_g))
    assert np.allclose(
        hytools.weight_function(edges_g, "1/E"), np.log(edges_g[:-1] / edges_g[1:])
    )
    # Between the thermal and fission breaks iwt=4 is 1/E
    weight = hytools.weight_function(edges_g, "thermal-fission")
    assert np.isclose(weight[2], np.log(1e3))
    assert np.all(weight > 0.0)


@pytest.mark.hybrid
@pytest.mark.slab1d
@pytest.mark.bdf1
def test_flux_weight():
    # Flux weighting is more accurate than group widths
    solver = SolverData(**KWARGS)
    materials, sources, geometry, quadrature, edges_g = uranium_slab(1e-8)
    time_data = TimeDependentData(steps=10, dt=1e-8)
    reference = timed1d.time_dependent(
        materials, sources, geometry, quadrature, solver, time_data
    )
    errors = []
    for weight in [None, "flux"]:
        flux, _, _, _ = vhybrid1d.adaptive_time_dependent(
            materials,
            sources,
            geometry,
            quadrature,
            solver,
            time_data,
            edges_g,
            [(22, 4)],
            1.0,
            weight=weight,
        )
        errors.append(np.linalg.norm(flux - reference) / np.linalg.norm(reference))
    assert errors[1] < 0.25 * errors[0]


@pytest.mark.hybrid
@pytest.mark.slab1d
@pytest.mark.bdf1
def test_first_step_weight():
    # Extra passes on the first step reduce the error
    solver = SolverData(**KWARGS)
    materials, sources, geometry, quadrature, edges_g = uranium_slab(1e-8)
    time_data = TimeDependentData(steps=1, dt=1e-8)
    reference = timed1d.time_dependent(
        materials, sources, geometry, quadrature, solver, time_data
    )
    errors = []
    for weight, passes in [
        ("constant", 1),
        ("flux", 1),
        ("flux", 3),
        ("flux-material", 1),
    ]:
        flux, _, _, tries = vhybrid1d.adaptive_time_dependent(
            materials,
            sources,
            geometry,
            quadrature,
            solver,
            time_data,
            edges_g,
            [(22, 4)],
            1.0,
            weight=weight,
            passes=passes,
        )
        errors.append(np.linalg.norm(flux - reference) / np.linalg.norm(reference))
        assert tries[0] == (1 if weight == "constant" else passes + 1)
    assert errors[1] < 0.5 * errors[0]
    assert errors[2] < 0.5 * errors[1]
    assert errors[3] < 0.5 * errors[0]


@pytest.mark.hybrid
@pytest.mark.slab1d
@pytest.mark.bdf1
def test_resolves():
    # Re-solves keep the step on the coarse grid
    solver = SolverData(**KWARGS)
    materials, sources, geometry, quadrature, edges_g = uranium_slab(1e-8)
    time_data = TimeDependentData(steps=6, dt=1e-8)
    grids = [(43, 8), (87, 8)]
    levels = []
    for resolves in [0, 1]:
        _, level, _, _ = vhybrid1d.adaptive_time_dependent(
            materials,
            sources,
            geometry,
            quadrature,
            solver,
            time_data,
            edges_g,
            grids,
            0.004,
            coarsen=0.5,
            sweeps=2,
            weight="flux",
            passes=3,
            resolves=resolves,
        )
        levels.append(level)
    assert np.any(levels[0][1:] == 1)
    assert np.all(levels[1] == 0)


@pytest.mark.hybrid
@pytest.mark.slab1d
@pytest.mark.bdf1
def test_resolves_backoff():
    # Failed re-solves on a grid are skipped next time
    solver = SolverData(**KWARGS)
    materials, sources, geometry, quadrature, edges_g = uranium_slab(1e-8)
    time_data = TimeDependentData(steps=12, dt=1e-8)
    grids = [(87, 2), (87, 8)]
    tries = []
    for resolves in [0, 1]:
        _, levels, _, count = vhybrid1d.adaptive_time_dependent(
            materials,
            sources,
            geometry,
            quadrature,
            solver,
            time_data,
            edges_g,
            grids,
            0.005,
            coarsen=0.5,
            sweeps=2,
            weight="flux",
            resolves=resolves,
        )
        assert np.all(levels == 1)
        tries.append(count)
    assert np.sum(tries[1] - tries[0]) == 2


@pytest.mark.hybrid
@pytest.mark.slab1d
@pytest.mark.trbdf2
@pytest.mark.parametrize("weight", [None, "flux", "flux-material"])
def test_tr_bdf2_fine_grid(weight):
    # Both stages on the fine collided grid are the timed1d solution
    solver = SolverData(**KWARGS)
    materials, sources, geometry, quadrature, edges_g = uranium_slab(1e-8, 1e2, 4)
    time_data = TimeDependentData(steps=3, dt=1e-8, time_disc=4)
    reference = timed1d.time_dependent(
        materials, sources, geometry, quadrature, solver, time_data
    )
    flux, _, estimates, _ = vhybrid1d.adaptive_time_dependent(
        materials,
        sources,
        geometry,
        quadrature,
        solver,
        time_data,
        edges_g,
        [(87, 8)],
        1e-6,
        weight=weight,
    )
    assert np.allclose(flux, reference, rtol=1e-6, atol=1e-12)
    assert np.all(estimates < 1e-8)


@pytest.mark.hybrid
@pytest.mark.slab1d
@pytest.mark.trbdf2
def test_tr_bdf2_variable_hybrid():
    # One grid with the group width weight is the variable hybrid method
    solver = SolverData(**KWARGS)
    materials, sources, geometry, quadrature, edges_g = uranium_slab(1e-8, 1e2, 4)
    time_data = TimeDependentData(steps=3, dt=1e-8, time_disc=4)
    reference = vhybrid1d.time_dependent(
        materials,
        np.array([22] * 3, dtype=np.int32),
        sources,
        geometry,
        quadrature,
        np.array([4] * 3, dtype=np.int32),
        solver,
        time_data,
        edges_g,
    )
    flux, levels, _, tries = vhybrid1d.adaptive_time_dependent(
        materials,
        sources,
        geometry,
        quadrature,
        solver,
        time_data,
        edges_g,
        [(22, 4)],
        1.0,
    )
    assert np.allclose(flux, reference, rtol=1e-10, atol=1e-14)
    # One solve for each stage
    assert np.all(levels == 0) and np.all(tries == 2)


@pytest.mark.hybrid
@pytest.mark.slab1d
@pytest.mark.trbdf2
@pytest.mark.parametrize(("groups_c", "angles_c"), [(11, 2), (87, 2), (11, 8)])
def test_tr_bdf2_estimate(groups_c, angles_c):
    # The estimate of one step is close to the error from timed1d. With no
    # initial flux the CN stage error carried into the BDF2 stage is small
    solver = SolverData(**KWARGS)
    dt = 1e-8
    materials, sources, geometry, quadrature, edges_g = uranium_slab(dt, 0.0, 4)
    time_data = TimeDependentData(steps=1, dt=dt, time_disc=4)
    reference = timed1d.time_dependent(
        materials, sources, geometry, quadrature, solver, time_data
    )
    flux, _, estimates, _ = vhybrid1d.adaptive_time_dependent(
        materials,
        sources,
        geometry,
        quadrature,
        solver,
        time_data,
        edges_g,
        [(groups_c, angles_c)],
        1.0,
        sweeps=4,
    )
    removal = materials.total + 1 / (materials.velocity * dt)
    weight = removal[geometry.medium_map] * geometry.delta_x[:, None]
    error = np.sum(weight * np.fabs(flux - reference))
    error /= np.sum(weight * np.fabs(reference))
    assert 0.5 < estimates[0] / error < 2.0


@pytest.mark.hybrid
@pytest.mark.slab1d
@pytest.mark.trbdf2
def test_tr_bdf2_grid_levels():
    # Loose tolerance uses the coarsest grid, tight uses the finest
    solver = SolverData(**KWARGS)
    materials, sources, geometry, quadrature, edges_g = uranium_slab(1e-8, 0.0, 4)
    time_data = TimeDependentData(steps=4, dt=1e-8, time_disc=4)
    grids = [(11, 2), (43, 4), (87, 8)]
    _, levels, _, _ = vhybrid1d.adaptive_time_dependent(
        materials, sources, geometry, quadrature, solver, time_data, edges_g, grids, 1.0
    )
    assert np.all(levels == 0)
    _, levels, _, tries = vhybrid1d.adaptive_time_dependent(
        materials,
        sources,
        geometry,
        quadrature,
        solver,
        time_data,
        edges_g,
        grids,
        1e-6,
    )
    # The second stage starts on the grid of the first
    assert np.all(levels == 2) and tries[0] == 4


@pytest.mark.hybrid
@pytest.mark.slab1d
@pytest.mark.trbdf2
def test_tr_bdf2_flux_weight():
    # Flux weighting is more accurate than group widths
    solver = SolverData(**KWARGS)
    materials, sources, geometry, quadrature, edges_g = uranium_slab(1e-8, 0.0, 4)
    time_data = TimeDependentData(steps=6, dt=1e-8, time_disc=4)
    reference = timed1d.time_dependent(
        materials, sources, geometry, quadrature, solver, time_data
    )
    errors = []
    for weight in [None, "flux"]:
        flux, _, _, _ = vhybrid1d.adaptive_time_dependent(
            materials,
            sources,
            geometry,
            quadrature,
            solver,
            time_data,
            edges_g,
            [(22, 4)],
            1.0,
            weight=weight,
            passes=3,
        )
        errors.append(np.linalg.norm(flux - reference) / np.linalg.norm(reference))
    assert errors[1] < 0.25 * errors[0]
