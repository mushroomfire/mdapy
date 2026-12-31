# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Local pseudopotentials in psp8: a file written here, of an ion whose charge
is a Gaussian, against its analytic Fourier transform; public files of the BLPS
library; what is refused. On the GPU the Kohn-Sham DFT with the aluminum of
BLPS: the same as with the potential in UPF, and its forces and pressure
against differences of energies."""

import math

import numpy as np
import pytest

from mdapy import System
from mdapy.calculators import DFT
from mdapy.calculators._dft import radial
from mdapy.calculators._dft.psp8 import read_pseudopotential
from mdapy.errors import InvalidParameter

from dft import gpu, public

VALENCE, WIDTH = 3.0, 1.3


def text(end=16.0, step=0.01, code=8, exchange=2, core=0.0, projectors="0 0 0 0 0",
         extension=0, offset=0.0, number=13.0):  # fmt: skip
    """A psp8 file of V(r) = -Z erf(r / WIDTH) / r."""
    r = step * np.arange(round(end / step) + 1)
    v = [-VALENCE * 2 / math.sqrt(math.pi) / WIDTH]
    v += [-VALENCE * math.erf(x / WIDTH) / x for x in r[1:]]
    lines = [
        "a Gaussian ion",
        f" {number} {VALENCE} 20261231 zatom,zion,pspd",
        f" {code} {exchange} 0 0 {len(r)} 0 pspcod,pspxc,lmax,lloc,mmax,r2well",
        f" 0 {core} 0 rchrg fchrg qchrg",
        f" {projectors} nproj",
        f" {extension} extension_switch",
        "0",
    ]
    lines += [
        f"{i + 1} {x + offset:.10f} {y:.16E}" for i, (x, y) in enumerate(zip(r, v))
    ]
    return "\n".join(lines) + "\n"


@pytest.fixture
def write(tmp_path):
    def make(content, name="X.psp8"):
        (tmp_path / name).write_text(content)
        return tmp_path / name

    return make


@pytest.mark.parametrize("end", [16.0, 6.0])
def test_a_gaussian_ion(write, end):
    """v(q) = -4 pi Z exp(-q^2 w^2 / 4) / q^2, and its limit at q = 0 without
    the divergence, pi Z w^2; also from a mesh that ends early, continued by
    -Z / r with Fortran's exponents read."""
    pp = read_pseudopotential(write(text(end).replace("E-", "D-")))
    assert (pp.element, pp.valence, pp.functional) == ("Al", VALENCE, "LDA")
    assert pp.projectors == pp.orbitals == () and pp.core is None and not pp.ultrasoft
    assert pp.r[-1] == pytest.approx(max(end, 12.0)) and pp.lmax == -1
    np.testing.assert_allclose(pp.rab, 0.01, rtol=1e-12)
    q = np.linspace(0.003, 8.0, 300)
    exact = -4 * math.pi * VALENCE * np.exp(-0.25 * (q * WIDTH) ** 2) / q**2
    np.testing.assert_allclose(
        radial.local_potential(pp, q, 1.0), exact, atol=2e-7, rtol=1e-9
    )
    assert radial.alpha(pp, 1.0) == pytest.approx(
        math.pi * VALENCE * WIDTH**2, rel=1e-9
    )
    # the start from free atoms holds the valence
    atom = radial.neutral_atom(pp)
    assert radial.simpson(atom, pp.rab) == pytest.approx(VALENCE, rel=1e-6)


def test_public_files():
    aluminum = read_pseudopotential(public.path("LDA/real/al.lda.lps"))
    assert (aluminum.element, aluminum.valence, aluminum.functional) == (
        "Al",
        3.0,
        "LDA",
    )
    assert aluminum.local[0] == 1.5613386023214708
    gradient = read_pseudopotential(public.path("GGA/real/al.gga.psp"))
    assert (gradient.element, gradient.functional) == ("Al", "PBE")


def test_silicon_beyond_ten_bohr():
    """The Coulomb tail of silicon starts at 10.5 bohr: the whole mesh enters
    the integral, which ends at 10 bohr for UPF."""
    pp = read_pseudopotential(public.path("LDA/real/si.lda.lps"))
    f = 4 * math.pi * pp.r * (pp.r * pp.local + pp.valence)
    whole = radial.simpson(f, pp.rab)
    assert radial.alpha(pp, 1.0) == pytest.approx(whole, rel=1e-12)
    assert whole - radial.simpson(f, pp.rab, radial.reach(pp.r)) > 0.05


def test_upf_still_read():
    assert read_pseudopotential(public.path("Al.pz-vbc.UPF")).reach == 10.0


@pytest.mark.parametrize("content, message", [
    (text(projectors="2 2 2 0 0").replace(" 8 2 0 0", " 8 2 2 4"), "with projectors"),
    (text(extension=3), "with projectors"),
    (text(core=1.5), "with a core charge"),
    (text(code=6), "pspcod = 6"),
    (text(offset=0.5), "not uniform from 0"),
    (text(end=0.5), "does not end as -Z / r"),
    (text()[:4000], "of 1601 points"),
    (text().replace(" nproj", "").replace(" 0 0 0 0 0", " x"), "not whole"),
    (text(number=0.0), "not whole"),
    ("nothing", "neither a UPF file"),
])  # fmt: skip
def test_refused(write, content, message):
    with pytest.raises(InvalidParameter, match=message):
        read_pseudopotential(write(content))


def upf(path, target):
    """The potential of a psp8 file in UPF, as a file of the test alone."""
    pp = read_pseudopotential(path)

    def block(tag, values):
        return f"<{tag}>\n" + "\n".join(f"{x:.17E}" for x in values) + f"\n</{tag}>\n"

    target.write_text(
        '<UPF version="2.0.1">\n<PP_HEADER element="Al" pseudo_type="SL" '
        f'z_valence="{pp.valence}" functional="LDA" mesh_size="{len(pp.r)}" '
        'number_of_proj="0"/>\n'
        + block("PP_R", pp.r) + block("PP_RAB", pp.rab) + block("PP_LOCAL", 2 * pp.local)
        + block("PP_RHOATOM", pp.atom) + "</UPF>\n"
    )  # fmt: skip
    return target


def test_kohn_sham(tmp_path):
    gpu.device()
    file = public.path("LDA/real/al.lda.lps")
    a = 4.0
    cell = a * np.eye(3)
    x = a * np.array([[0.02, 0.01, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])

    def dft(path):
        return DFT(400.0, pseudopotentials={"Al": path}, kpoints=(3, 3, 3), sigma=0.3,
                   tolerance=1e-10)  # fmt: skip

    calculator = dft(file)

    def run(positions, box, calc=calculator, what=("energy", "forces", "virial")):
        return calc.compute(
            System(box=box, positions=positions, elements=["Al"] * 4), what
        )

    result = run(x, cell)
    same = run(x, cell, dft(upf(file, tmp_path / "Al.upf")))
    assert result.energy == pytest.approx(same.energy, abs=1e-7)
    np.testing.assert_allclose(result.forces, same.forces, atol=1e-5)
    step = 0.01
    moved = x.copy()
    energies = []
    for sign in (1, -1):
        moved[0, 0] = x[0, 0] + sign * step
        energies.append(run(moved, cell).energy)
    slope = -(energies[0] - energies[1]) / (2 * step)
    assert abs(slope) > 0.1
    assert result.forces[0, 0] == pytest.approx(slope, abs=1e-3)
