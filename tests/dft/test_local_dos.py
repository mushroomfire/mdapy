# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The local density of states of a window of energies, on a GPU. Its integral
is the number of states that the energies give, with every kind of
pseudopotential and of spin; the window of all the electrons gives the density of
the field; with the symmetry of the crystal and without it the same. The weights
of the window need no GPU."""

import numpy as np
import pytest

from mdapy.build import build_crystal
from mdapy.errors import InvalidParameter
from mdapy.properties import _tunneling as tunneling
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell

from dft import espresso, gpu

HARTREE = 27.211386245988


def test_the_window():
    e = np.linspace(-3, 3, 6001)
    for sigma in (0.05, 0.3):
        f = tunneling._weights(e, tunneling._edges(-1.0, 0.0, sigma))
        assert f.min() >= 0.0 and f.max() <= 1.0
        assert np.trapezoid(f, e) == pytest.approx(1.0, abs=1e-6)
    sharp = tunneling._edges(0.0, 1.0, 0.0)
    # the level of the edge itself, to the accuracy of the bands, is below it
    at = np.array([-1e-7, 0.0, 1e-7, 1e-3, 1.0, 1.001])
    np.testing.assert_array_equal(tunneling._weights(at, sharp), [0, 0, 0, 1, 1, 0])


def crystal(element):
    lattice, a = {"Al": ("fcc", 4.04), "Si": ("diamond", 5.431), "Fe": ("bcc", 2.83)}[
        element
    ]
    return primitive_cell(build_crystal(lattice, a, elements=element))


CASES = {
    "Al": ("Al", "Al_std.upf", 15, {}),
    "Al-ultrasoft": ("Al", "pslibrary/Al.pbe-n-rrkjus_psl.1.0.0.UPF", 15, {}),
    "Al-PAW": ("Al", "pslibrary/Al.pbe-n-kjpaw_psl.1.0.0.UPF", 15, {}),
    "Si-glides": ("Si", "Si_std.upf", 12, dict(smearing="fixed")),
    "Fe-PAW-spin": (
        "Fe",
        "pslibrary/Fe.pbe-spn-kjpaw_psl.1.0.0.UPF",
        25,
        dict(magmoms={"Fe": 2.5}),
    ),
    "Si-spin-orbit": (
        "Si",
        "pd-fr/Si_r.upf",
        12,
        dict(smearing="fixed", spin_orbit=True),
    ),
    "Si-hse": ("Si", "Si_std.upf", 12, dict(smearing="fixed", functional="hse")),
    "Al-r2scan": ("Al", "Al_std.upf", 15, dict(functional="r2scan")),
    "Fe-U": (
        "Fe",
        "Fe_std.upf",
        25,
        # the two fields of DFT+U are as close as they are converged
        dict(magmoms={"Fe": 2.5}, hubbard={"Fe": ("3D", 4.0)}, tolerance=1e-12),
    ),
}


def calculator(file, cutoff, element, **options):
    from mdapy.calculators import DFT

    options = {
        "smearing": "marzari-vanderbilt",
        "sigma": 0.3,
        "kpoints": (3, 3, 3),
        "tolerance": 1e-9,
        "pseudopotentials": {element: espresso.pseudo(file)},
        **options,
    }
    if options["smearing"] == "fixed":
        del options["sigma"]
    return DFT(cutoff * HARTREE, **options)


@pytest.mark.filterwarnings("ignore:.*PP_TAUMOD")
@pytest.mark.parametrize("case", CASES)
def test_the_states_of_a_window(case):
    gpu.device()
    element, file, cutoff, options = CASES[case]
    system = crystal(element)
    structure = electronic_structure(
        system, calculator(file, cutoff, element, **options)
    )
    low, high, width = -2.0, 3.0, 0.2
    found = structure.local_dos(low, high, mesh=3, sigma=width)
    k = np.stack(np.meshgrid(*[np.arange(3) / 3] * 3, indexing="ij"), -1).reshape(-1, 3)
    e = structure.energies(k, bands=structure.bands + 12)
    states = tunneling._weights(e, (low, high, width)).sum() / len(k)
    states *= 2 if e.shape[0] == 1 and not structure.spinors else 1
    print(f"\n{case}: {found.integral():.10f} states, by the energies {states:.10f}")
    assert found.unit == "e/Å^3" and states > 0.5
    assert found.integral() == pytest.approx(states, abs=2e-6)
    # without the symmetry of the crystal
    plain = electronic_structure(
        system, calculator(file, cutoff, element, symmetry=False, **options)
    )
    other = plain.local_dos(low, high, mesh=3, sigma=width)
    worst = np.abs(other.values - found.values).max() / found.values.max()
    fields = np.abs(plain.density().values - structure.density().values).max()
    fields /= structure.density().values.max()
    print(
        f"{case}: without symmetry {worst:.1e} of the largest value, the densities of "
        f"the two fields {fields:.1e}"
    )
    assert worst < 2e-5
    # every electron: the density, of full bands that of the field
    if options.get("smearing") == "fixed":
        every = structure.local_dos(-50.0, 0.0, mesh=3)
        assert every.integral() == pytest.approx(8.0, abs=1e-6)
        # the field is on the same mesh
        own = structure._ElectronicStructure__fixed["kpoints"] * 3
        assert np.abs(own - np.round(own)).max() < 1e-6
        where = structure.density().values
        np.testing.assert_allclose(every.values, where, atol=1e-5 * where.max())


def test_what_is_refused():
    gpu.device()
    silicon = electronic_structure(
        crystal("Si"), calculator("Si_std.upf", 12, "Si", smearing="fixed")
    )
    for low, high in ((1.0, 0.0), (0.0, 0.0), (0.0, float("inf"))):
        with pytest.raises(InvalidParameter, match="below high"):
            silicon.local_dos(low, high)
    with pytest.raises(InvalidParameter, match="sigma must be"):
        silicon.local_dos(-1.0, 0.0, sigma=-0.1)
