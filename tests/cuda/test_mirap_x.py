"""MIRAP-X on the GPU: files of random numbers whose forces and virials are the
derivatives of their energies, that keep their energies when the atoms turn, and
whose results do not depend on what the kernels keep in memory. Skipped without
the GPU part of MDAPY or a device."""

import numpy as np
import pytest

import mdapy
from mdapy.calculators import MIRAP, _gpu
from mdapy.calculators.testing import check_calculator
from mdapy.errors import InvalidParameter
from mdapy.simulation import MolecularDynamics

from calculators.mirap_files_of_any_size import write_mirap
from calculators.test_mirap import crystal, scattered, triclinic

ELEMENTS = ["Cr", "Co", "Ni"]
WANTED = ("energy", "atomic_energies", "forces", "virial")


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = tmp_path_factory.mktemp("mirap_x") / "model.txt"
    return write_mirap(path, [8, 6, 4], [3, 2], [16], equivariant={})


@pytest.fixture(scope="module")
def device():
    cuda = _gpu.module()
    if cuda is None:
        pytest.skip("no GPU part of MDAPY")
    try:
        cuda.device_name()
    except RuntimeError:
        pytest.skip("no CUDA device")


def test_on_the_processor_it_says_so(model):
    with pytest.raises(InvalidParameter, match="runs on a GPU alone"):
        MIRAP(model)


@pytest.mark.parametrize(
    "system",
    [
        crystal(ELEMENTS, repeat=3, seed=1),
        crystal(["Cr", "Ni"], repeat=3, seed=2, vacuum=9.0),
        triclinic(ELEMENTS, seed=4),
        scattered(ELEMENTS, seed=1),
    ],
    ids=["crystal", "slab", "triclinic", "scattered"],
)
def test_forces_and_virial_by_differences(device, model, system):
    potential = MIRAP(model, device="cuda", precision="double")
    check_calculator(potential, system, rtol=1e-6, atol=1e-6)


def test_what_it_does_not_give(device, model):
    potential = MIRAP(model, device="cuda")
    assert not potential._heat_flux
    with pytest.raises(InvalidParameter, match="no descriptors"):
        potential.descriptors(crystal(ELEMENTS))


def test_the_atoms_turned(device, model):
    """A cluster turned as a whole: energies the same, forces turned."""
    system = crystal(ELEMENTS, repeat=2, seed=3)
    x = np.asarray(system["positions"])
    x = x - x.mean(axis=0)
    turn, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))
    turn *= np.sign(np.linalg.det(turn))
    box = mdapy.Box(40.0 * np.eye(3))
    elements = system["element"]
    potential = MIRAP(model, device="cuda", precision="double")
    results = []
    # the last, inverted: no odd terms
    for r in (np.eye(3), turn, -turn):
        cluster = mdapy.System(x @ r.T + 20.0, box).with_columns(element=elements)
        results.append((r, potential.compute(cluster, WANTED)))
    first = results[0][1]
    for r, result in results[1:]:
        np.testing.assert_allclose(
            result.atomic_energies, first.atomic_energies, rtol=0, atol=1e-11
        )
        np.testing.assert_allclose(result.forces, first.forces @ r.T, atol=1e-10)


@pytest.mark.parametrize("precision, tolerance", [("double", 1e-11), ("mixed", 1e-4)])
def test_what_is_kept_changes_nothing(device, model, monkeypatch, precision, tolerance):
    system = crystal(ELEMENTS, repeat=4, seed=5)
    reference = MIRAP(model, device="cuda", precision="double").compute(system, WANTED)
    for settings in (
        {},
        {"MDAPY_MIRAP_KEEP": "0"},
        {"MDAPY_MIRAP_KEEP": "0.4", "MDAPY_MIRAP_CHUNK": "500"},
        {"MDAPY_MIRAP_BLAS": "0"},
    ):
        with monkeypatch.context() as patch:
            for key, value in settings.items():
                patch.setenv(key, value)
            potential = MIRAP(model, device="cuda", precision=precision)
            result = potential.compute(system, WANTED)
        for key in ("atomic_energies", "forces"):
            np.testing.assert_allclose(
                getattr(result, key),
                getattr(reference, key),
                rtol=0,
                atol=tolerance,
                err_msg=f"{key} {settings}",
            )


def test_systems_of_other_sizes_one_after_the_other(device, model):
    """The room of the kernels follows the atoms, up and down."""
    potential = MIRAP(model, device="cuda", precision="double")
    for repeat in (2, 4, 3, 5, 2):
        system = crystal(ELEMENTS, repeat=repeat, seed=repeat)
        fresh = MIRAP(model, device="cuda", precision="double")
        np.testing.assert_allclose(
            potential.compute(system, WANTED).forces,
            fresh.compute(system, WANTED).forces,
            rtol=0,
            atol=1e-11,
        )


@pytest.mark.parametrize("blas", ["1", "0"])
@pytest.mark.parametrize("precision, close", [("double", 1e-10), ("mixed", 1e-4)])
def test_atoms_without_neighbors(device, model, monkeypatch, blas, precision, close):
    """One alone, two apart, and one beside a pair: the energy of the lone atom
    and no force, and the pair as it is by itself."""
    monkeypatch.setenv("MDAPY_MIRAP_BLAS", blas)
    potential = MIRAP(model, device="cuda", precision=precision)
    where = np.array([[5.0, 5.0, 5.0], [7.2, 5.0, 5.0], [30.0, 30.0, 30.0]])

    def compute(atoms, elements):
        system = mdapy.System(where[atoms], mdapy.Box(60 * np.eye(3)))
        return potential.compute(
            system.with_columns(element=elements),
            ("energy", "atomic_energies", "forces"),
        )

    alone = compute([0], ["Cr"])
    assert np.isfinite(alone.energy) and not alone.forces.any()
    apart = compute([0, 2], ["Cr", "Ni"])
    assert apart.atomic_energies[0] == pytest.approx(alone.energy, abs=close)
    assert np.abs(apart.forces).max() < close
    pair = compute([0, 1], ["Cr", "Ni"])
    assert np.abs(pair.forces).max() > 1e-6
    beside = compute([0, 1, 2], ["Cr", "Ni", "Cr"])
    np.testing.assert_allclose(beside.forces[:2], pair.forces, atol=close)
    assert np.abs(beside.forces[2]).max() < close
    assert beside.atomic_energies[2] == pytest.approx(alone.energy, abs=close)


def test_dynamics_keep_the_energy(device, model):
    system = crystal(["Cr", "Co", "Ni"], repeat=4, jitter=0.02, seed=6)
    potential = MIRAP(model, device="cuda", precision="double")
    energies = {}
    for steps in (1, 2):
        with MolecularDynamics(system, potential, timestep=0.001 / steps) as md:
            md.velocities(300, seed=1)
            md.run(100 * steps, thermo=10 * steps)
            energies[steps] = np.asarray(md.thermo["total_energy"])
    # the error of the steps, of second order
    spread = [np.ptp(energies[steps]) for steps in (1, 2)]
    assert spread[1] < 0.35 * spread[0]
