# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest

import mdapy
from mdapy import Box, System
from mdapy.analysis import (
    BondAngleDistribution,
    DifferentialDisplacement,
    MeanSquaredDisplacement,
    RadialDistributionFunction,
    StructureFactor,
    WarrenCowley,
    disregistry,
)
from mdapy.build import (
    add_vacancies,
    build_crystal,
    dislocation_cylinder,
    random_alloy,
)
from mdapy.errors import InvalidParameter
from mdapy.identify import CommonNeighborAnalysis
from mdapy.properties.defects import (
    StackingFaultResult,
    charge_transition_levels,
    configuration_coordinate,
    defect_formation_energy,
    finite_size_correction,
    huang_rhys,
)
from mdapy.properties.thermodynamics import pressure_temperature_diagram

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from mdapy.visualization import plot  # noqa: E402


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_style_figure_and_save(tmp_path):
    with plot.style():
        assert plt.rcParams["font.size"] == 7 and not plt.rcParams["axes.spines.top"]
        fig, axes = plot.figure("double", nrows=1, ncols=2)
        assert fig.get_size_inches()[0] == pytest.approx(180 / 25.4)
        assert fig.get_size_inches()[1] == pytest.approx(0.75 * 180 / 25.4 / 2)
        plot.panel_label(axes[0], "a")
        assert axes[0].texts[0].get_text() == "a"
        files = plot.save(fig, tmp_path / "figure.png")
    assert [f.suffix for f in files] == [".pdf", ".svg", ".png"]
    assert all(f.stat().st_size > 0 for f in files)
    assert plot.figure(60.0, 40.0)[0].get_size_inches()[1] == pytest.approx(40 / 25.4)
    assert plot.figure()[0].get_size_inches()[0] == pytest.approx(88 / 25.4)
    with pytest.raises(InvalidParameter, match="width must be"):
        plot.figure("triple")


def test_style_options():
    """The options change the text, the lines and the colors, settings of
    matplotlib by name take precedence, and each change ends with the context."""
    from matplotlib.colors import to_hex

    with plot.style():
        assert plt.rcParams["lines.linewidth"] == plot.STYLE["lines.linewidth"]
        cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        assert [to_hex(c) for c in cycle] == list(plot.COLORS)
    with plot.style(font_size=14, line_width=2.5, colors=["red", "#123456"]):
        assert plt.rcParams["font.size"] == 14
        assert plt.rcParams["axes.labelsize"] == 14
        assert plt.rcParams["xtick.labelsize"] == pytest.approx(12)
        assert plt.rcParams["legend.fontsize"] == pytest.approx(12)
        assert plt.rcParams["lines.linewidth"] == 2.5
        assert plt.rcParams["axes.spines.top"] is False  # the rest of STYLE stays
        fig, ax = plot.figure()
        lines = [ax.plot([0, 1], [k, k])[0] for k in range(3)]
        assert [to_hex(line.get_color()) for line in lines] == [
            "#ff0000",
            "#123456",
            "#ff0000",
        ]
        assert lines[0].get_linewidth() == 2.5
    with plot.style(colors="green", settings={"axes.grid": True, "font.size": 9}):
        assert plt.rcParams["axes.grid"] is True
        assert plt.rcParams["font.size"] == 9
        cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        assert cycle == ["green"]
    with plot.style(font_size=12, settings={"font.size": 10}):
        assert plt.rcParams["font.size"] == 10  # settings win
        assert plt.rcParams["axes.labelsize"] == 12
    assert plt.rcParams["font.size"] != 14 and not plt.rcParams["axes.grid"]
    for options, message in (
        ({"font_size": 0}, "font_size must be positive"),
        ({"line_width": -1.0}, "line_width must be positive"),
        ({"colors": []}, "at least one color"),
        ({"colors": ["notacolor"]}, "matplotlib"),
        ({"settings": {"axes.gridx": True}}, "matplotlib"),
        ({"settings": {"font.size": "huge"}}, "matplotlib"),
        ({"colors": 3}, "a color or a sequence of colors"),
        ({"settings": "axes.grid"}, "settings must map"),
        ({"settings": [1, 2]}, "settings must map"),
    ):
        with pytest.raises(InvalidParameter, match=message), plot.style(**options):
            pass  # pragma: no cover - the context does not start
    assert plt.rcParams["font.size"] != 14


def test_parity():
    rng = np.random.default_rng(0)
    reference = rng.normal(size=200)
    predicted = reference + 0.01
    ax = plot.parity(reference, predicted, label="test", unit="meV", scale=1000)
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("reference", "predicted")
    assert ax.get_legend().get_texts()[0].get_text() == "test: RMSE 10 meV"
    dense = plot.parity(reference, predicted, density=True)
    assert dense.get_legend().get_texts()[0].get_text().startswith("RMSE 0.01")
    empty = plot.parity([np.nan], [np.nan])
    assert "nan" in empty.get_legend().get_texts()[0].get_text()
    with pytest.raises(InvalidParameter, match="same size"):
        plot.parity([1.0], [1.0, 2.0])


def test_parity_of_several_sets():
    """Sets drawn on the same axes widen its range, which holds them all,
    and its one diagonal; each has its error in the legend."""
    ax = plot.parity([0.0, 1.0], [0.1, 1.0], label="small")
    plot.parity([-5.0, 3.0], [-5.0, 3.5], ax=ax, label="wide")
    plot.parity([0.5], [0.5], ax=ax, label="inside")
    low, high = ax.get_xlim()
    assert low < -5.0 and high > 3.5 and ax.get_ylim() == (low, high)
    assert len(ax.lines) == 1
    np.testing.assert_allclose(ax.lines[0].get_xdata(), [low, high])
    texts = [t.get_text() for t in ax.get_legend().get_texts()]
    assert [t.split(":")[0] for t in texts] == ["small", "wide", "inside"]


def test_scatter():
    """A point for each atom with finite values, at most max_points of them,
    the same each time."""
    crystal = build_crystal("fcc", 3.6, elements="Cu", repeat=(4, 4, 4))
    value = np.arange(len(crystal), dtype=float)
    value[3] = np.nan
    system = crystal.with_columns(value=value)
    ax = plot.scatter(system, "positions.z", "value * 2")
    points = ax.collections[0].get_offsets()
    keep = np.arange(len(system)) != 3
    np.testing.assert_allclose(points[:, 0], system["positions.z"][keep])
    np.testing.assert_allclose(points[:, 1], 2 * value[keep])
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("positions.z", "value * 2")
    few = plot.scatter(system, "positions.x", "value", max_points=10, color="k")
    drawn = few.collections[0].get_offsets()
    assert len(drawn) == 10 and np.isfinite(drawn).all()
    np.testing.assert_array_equal(
        plot.scatter(system, "positions.x", "value", max_points=10)
        .collections[0]
        .get_offsets(),
        drawn,
    )
    some = plot.scatter(system, "positions.x", "value", atoms=value < 5)
    np.testing.assert_allclose(some.collections[0].get_offsets()[:, 1], [0, 1, 2, 4])
    with pytest.raises(InvalidParameter, match="positive"):
        plot.scatter(system, "positions.x", "value", max_points=0)
    with pytest.raises(InvalidParameter, match="one component"):
        plot.scatter(system, "positions", "value")


def test_results():
    crystal = random_alloy(
        build_crystal("fcc", 3.6, repeat=(4, 4, 4)), {"Cu": 1, "Ni": 1}, seed=1
    )
    rdf = RadialDistributionFunction(cutoff=6.0, bins=60).compute(crystal)
    assert len(plot.rdf(rdf).lines) == 2
    assert len(plot.rdf(rdf, partial=True).get_legend().get_texts()) == 3
    sq = StructureFactor(q_max=4.0, bins=40).compute(crystal)
    assert len(plot.structure_factor(sq).lines) == 1
    angles = BondAngleDistribution(cutoff=3.0, bins=36).compute(crystal)
    assert plot.bond_angles(angles).get_xlim() == (0, 180)
    walk = np.cumsum(
        np.random.default_rng(2).normal(scale=0.1, size=(40, 20, 3)), axis=0
    )
    frames = [mdapy.System(x, mdapy.Box(30.0), elements="Ar") for x in walk]
    displacement = MeanSquaredDisplacement().compute(frames)
    ax = plot.msd(displacement, timestep=0.1, fit=(1, 20))
    assert ax.get_legend().get_texts()[1].get_text().startswith("D = ")
    assert len(plot.msd(displacement).lines) == 1
    curve = StackingFaultResult(
        np.linspace(0, 1, 5), np.zeros((5, 3)), np.array([0, 0.1, 0.03, 0.1, 0.0]), 10.0
    )
    assert plot.stacking_fault(curve).lines[0].get_ydata()[1] == pytest.approx(100.0)
    line = plot.stacking_fault(curve, label="fcc").lines[0]
    assert line.get_label() == "fcc" and line.get_marker() == "o"
    structures = CommonNeighborAnalysis().compute(crystal)
    bars = plot.structure_counts(structures)
    assert len(bars.patches) == len(structures.names)


def test_dislocation_cores():
    """The three columns about a screw dislocation of bcc joined by arrows, one
    after the other around it, and the disregistry from 0 to b."""
    a, elastic = 2.87, (243.3, 145.0, 116.1)
    system = dislocation_cylinder("bcc screw", a, elastic, 15.0)
    reference = dislocation_cylinder("bcc screw", a, elastic, 15.0, displaced=False)
    b = [0, 0, -a * np.sqrt(3) / 2]
    result = DifferentialDisplacement(reference, b, 1.2 * a).compute(system)
    _, ax = plt.subplots()
    assert plot.differential_displacement(result, ax=ax) is ax
    columns, arrows = ax.collections
    assert len(columns.get_offsets()) == len(reference)  # one atom to a column
    assert len(np.unique(np.round(columns.get_array(), 2))) == 3
    size = np.hypot(arrows.U, arrows.V)
    longest = np.argsort(size)[-3:]
    step = a * np.sqrt(6) / 3
    np.testing.assert_allclose(size[longest], step, rtol=1e-3)
    tails = arrows.XY[longest]
    heads = tails + np.stack([arrows.U, arrows.V], axis=1)[longest]
    for head in heads:  # a closed triangle
        assert np.linalg.norm(tails - head, axis=1).min() < 0.01
    half = plot.differential_displacement(result, scale=2 / 3, color="k")
    assert np.hypot(half.collections[1].U, half.collections[1].V).max() < step / 1.9
    plt.close("all")
    edge = plot.differential_displacement(result, component="edge")
    # the anisotropic crystal moves a little across the line too
    assert np.hypot(edge.collections[1].U, edge.collections[1].V).max() < step / 8
    assert edge.get_xlabel() == "x (Å)" and edge.get_ylabel() == "y (Å)"
    with pytest.raises(InvalidParameter, match="component"):
        plot.differential_displacement(result, component="z")
    with pytest.raises(InvalidParameter, match="scale"):
        plot.differential_displacement(result, scale=0)
    line = plot.disregistry(disregistry(system, reference, b), label="Fe").lines[0]
    assert line.get_label() == "Fe" and line.get_marker() == "o"
    assert line.get_ydata()[0] < 0.1 and line.get_ydata()[-1] > 0.9


def test_a_charged_defect():
    crystal = build_crystal("diamond", 3.567, elements="C", repeat=(2, 2, 2))
    vacancy = add_vacancies(crystal, atoms=[0])
    with pytest.warns(UserWarning, match="spread over the cell"):
        flat = finite_size_correction(
            crystal, vacancy, 1, 5.7, np.zeros(64), np.zeros(63)
        )
    states = []
    for charge, energy in ((1, 5.0), (0, 6.0), (-1, 9.0)):
        correction = finite_size_correction(
            crystal, vacancy, charge, 5.7, np.zeros(64), charge * flat.model + 0.1
        )
        states.append(
            defect_formation_energy(
                crystal,
                vacancy,
                0.0,
                energy - correction.energy,
                {"C": 0.0},
                vbm=0.0,
                correction=correction,
            )  # fmt: skip
        )
    ax = plot.site_potentials(correction)
    difference, model, rest = (line.get_ydata() for line in ax.lines[:3])
    assert len(difference) == len(model) == 63
    np.testing.assert_allclose(difference - model, rest)
    assert ax.lines[4].get_ydata()[0] == correction.shift
    # an atom at the defect itself, where the point charge has no value
    here = finite_size_correction(
        crystal, crystal, 1, 5.7, np.zeros(64), np.append(-5.0, flat.model),
        position=[0.0] * 3,
    )  # fmt: skip
    assert np.isneginf(here.model).sum() == 1
    ax = plot.site_potentials(here)
    assert [len(line.get_ydata()) for line in ax.lines[:3]] == [64, 63, 63]
    levels = charge_transition_levels(states, 4.0)
    ax = plot.formation_energies(levels, color="C2")
    np.testing.assert_allclose(ax.lines[0].get_xdata(), [0.0, 1.0, 3.0, 4.0])
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [5.0, 6.0, 6.0, 5.0])
    assert [t.get_text() for t in ax.texts] == ["+1", "0", "-1"]
    assert len(ax.lines) == 2 + 3


def test_the_lineshape_of_a_defect():
    molecule = System([[5, 5, 5], [5, 5, 6.2]], Box([20, 20, 20]), elements=["C", "O"])
    springs = np.diag([2.0, 3.0, 40.0])
    constants = np.array([[springs, -springs], [-springs, springs]])
    longer = molecule.with_columns(positions=[[5, 5, 5], [5, 5, 6.3]])
    modes = huang_rhys(molecule, constants, excited=longer)
    ax = plot.huang_rhys_factors(modes, smearing=0.004, label="C–O")
    x, y = ax.lines[0].get_data()
    # of phonon energies in meV, the area the whole factor
    assert np.trapezoid(y, x) == pytest.approx(modes.total, rel=1e-3)
    bars = [a for a in ax.figure.axes if a is not ax][0]
    (segment,) = bars.collections[0].get_segments()
    np.testing.assert_allclose(segment[:, 0], 1000 * modes.energies[-1])
    assert segment[1, 1] == modes.total

    emission, absorption = modes.luminescence(2.0), modes.absorption(2.0)
    ax = plot.lineshape(emission, label="emission")
    np.testing.assert_array_equal(ax.lines[0].get_ydata(), emission.intensity)
    low, high = ax.get_xlim()
    assert low < 2.0 < high < 2.2
    assert ax.get_ylabel().startswith("luminescence")
    plot.lineshape(absorption, ax=ax)
    assert ax.get_xlim()[0] == low and ax.get_xlim()[1] > high

    q = np.linspace(-0.2, 0.4, 7)
    result = configuration_coordinate(q, 3 * q**2 - 5, 2 * (q - 0.2) ** 2 - 3)
    ax = plot.configuration_coordinate(result)
    points = [line.get_ydata() for line in ax.lines[1::2]]
    np.testing.assert_allclose(points[0], 3 * q**2, atol=1e-12)
    np.testing.assert_allclose(points[1], 2 * (q - 0.2) ** 2 + 2, atol=1e-12)
    np.testing.assert_allclose(ax.lines[2].get_ydata().min(), 2, atol=1e-4)


def test_curves_of_few_points_show_them():
    crystal = build_crystal("fcc", 3.6, repeat=(3, 3, 3), elements="Cu")
    for bins, marker in ((plot._DOTS_UP_TO, "o"), (plot._DOTS_UP_TO + 1, "None")):
        rdf = RadialDistributionFunction(cutoff=5.0, bins=bins).compute(crystal)
        assert plot.rdf(rdf).lines[0].get_marker() == marker
        assert plot.rdf(rdf, partial=True).lines[0].get_marker() == marker
        sq = StructureFactor(q_max=4.0, bins=bins).compute(crystal)
        assert plot.structure_factor(sq).lines[0].get_marker() == marker
        angles = BondAngleDistribution(cutoff=3.0, bins=bins).compute(crystal)
        assert plot.bond_angles(angles).lines[0].get_marker() == marker
    walk = np.cumsum(np.random.default_rng(2).normal(scale=0.1, size=(8, 5, 3)), axis=0)
    frames = [mdapy.System(x, mdapy.Box(30.0), elements="Ar") for x in walk]
    ax = plot.msd(MeanSquaredDisplacement().compute(frames), fit=(1, 6))
    # the MSD of eight frames shows them; the fitted line has none
    assert [line.get_marker() for line in ax.lines] == ["o", "None"]


def test_phonons():
    from mdapy.properties.phonons import phonons, primitive_cell

    from calculators.test_testing import Harmonic

    a = 3.6
    cell = primitive_cell(build_crystal("fcc", a, elements="Ar"))
    result = phonons(cell, Harmonic(k=0.7, r0=a / np.sqrt(2)), supercell=3)
    bands = result.band_structure("fcc", points=5)
    ax = plot.band_structure(bands)
    # a line for each branch on each of the six straight pieces of the path,
    # with the marks of the seven points and of zero
    assert len(ax.lines) == 3 * 6 + 7 + 1
    assert [t.get_text() for t in ax.get_xticklabels()] == [x for _, x in bands.labels]
    one = plot.band_structure(bands, color="k")
    assert all(line.get_color() == "k" for line in one.lines[:6])
    # colored by what moves: a piece for each step but those across the breaks
    bands = result.band_structure("fcc", points=5, parts=True)
    for name in ("longitudinal", "participation_ratio", "Ar"):
        ax = plot.band_structure(bands, color_by=name)
        (pieces,) = ax.collections
        assert len(pieces.get_segments()) == 3 * 6 * 4
        values = pieces.get_array()
        assert np.isfinite(values).all() and pieces.get_clim() == (0, 1)
        assert len(ax.figure.axes) == 2 and ax.get_ylim()[1] > bands.frequencies.max()
        if name != "longitudinal":
            np.testing.assert_allclose(values, 1)
        else:  # next to Γ the values of the other end: two transverse, then one
            np.testing.assert_allclose(values[:3], [0, 0, 1], atol=1e-6)
    with pytest.raises(InvalidParameter, match="parts=True"):
        plot.band_structure(
            result.band_structure("fcc", points=5), color_by="longitudinal"
        )
    with pytest.raises(InvalidParameter, match="not both"):
        plot.band_structure(bands, color="k", color_by="longitudinal")
    with pytest.raises(InvalidParameter, match="no atoms of 'Cu'"):
        plot.band_structure(bands, color_by="Cu")
    dos = result.dos(6, sigma=0.2, projected=True)
    assert len(plot.phonon_dos(dos).lines) == 1
    assert len(plot.phonon_dos(dos, projected=True).get_legend().get_texts()) == 2


@pytest.mark.parametrize("spins", [1, 2])
def test_electronic_structure(spins):
    # the results as the DFT gives them, without the DFT
    from mdapy.properties import _paths
    from mdapy.properties.electronic import ElectronicBandStructure, ElectronicDOS

    cell = 1.8 * (1 - np.eye(3))
    sections = _paths.standard_path(cell, cell, "fcc")
    k, distances, labels, _ = _paths.sample(
        sections, 5, 2 * np.pi * np.linalg.inv(cell).T
    )
    energies = np.sort(np.random.default_rng(0).normal(size=(spins, len(k), 4)), axis=2)
    bands = ElectronicBandStructure(k, distances, energies, 7.5, labels)
    ax = plot.electronic_bands(bands)
    # a line for each band of each spin on each of the six straight pieces,
    # with the marks of the seven points and of the Fermi level
    assert len(ax.lines) == spins * 4 * 6 + 7 + 1
    assert [t.get_text() for t in ax.get_xticklabels()] == [x for _, x in bands.labels]
    assert (ax.get_legend() is not None) == (spins == 2)
    if spins == 2:
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ["up", "down"]
    one = plot.electronic_bands(bands, color="k")
    assert all(line.get_color() == "k" for line in one.lines[: spins * 24])
    grid = np.linspace(-5.0, 3.0, 50)
    dos = ElectronicDOS(
        grid, np.abs(np.sin(grid))[None].repeat(spins, 0), 7.5, np.full(3, 4)
    )
    ax = plot.electronic_dos(dos)
    assert len(ax.lines) == {1: 2, 2: 4}[spins]
    # with spin the down to the left, each named on its side
    if spins == 2:
        np.testing.assert_array_equal(ax.lines[1].get_xdata(), -dos.dos[1])
        assert [t.get_text() for t in ax.texts] == ["up", "down"]


@pytest.mark.parametrize("spins", [1, 2])
def test_quasiparticle_bands(spins):
    from mdapy.properties.electronic import QuasiparticleBandStructure

    shape = (spins, 4, 3)
    low = np.sort(np.random.default_rng(1).normal(size=shape), axis=2) + [-9, -6, 0]
    fields = dict.fromkeys(
        ("errors", "exchange", "correlation", "semilocal", "renormalization"),
        np.zeros(shape),
    )
    path = QuasiparticleBandStructure(
        energies=low * 1.2, kohn_sham=low, doubtful=np.zeros(shape, bool), **fields,
        kpoints=np.zeros((4, 3)), bands=np.array([2, 4]), occupied=np.full(spins, 4),
        fermi=1.0, mesh=np.full(3, 2), cutoffs=np.ones(8), dielectric=np.eye(3), _tables=(),
        distances=np.array([0, 1, 1, 2.0]), labels=((0.0, "L"), (1.0, "Γ|K"), (2.0, "X")),
    )  # fmt: skip
    assert path.highest_occupied() == pytest.approx(1.2 * low[..., :2].max())
    assert path.highest_occupied(kohn_sham=True) == low[..., :2].max()
    ax = plot.quasiparticle_bands(path)
    # two pieces of each band of both kinds, three points and the zero
    assert len(ax.lines) == 2 * 2 * 3 * spins + 4
    # the highest occupied band of both touches zero
    for lines in (ax.lines[:6], ax.lines[6:12]):
        if spins == 1:
            assert max(x.get_ydata().max() for x in lines[:4]) == pytest.approx(0)
    names = [t.get_text() for t in ax.get_legend().get_texts()]
    assert names == (["functional", "GW"] if spins == 1 else ["functional", "GW up", "GW down"])  # fmt: skip
    from dataclasses import replace

    with pytest.raises(InvalidParameter, match="an occupied band"):
        plot.quasiparticle_bands(replace(path, occupied=np.zeros(spins, int)))


@pytest.mark.parametrize("mode", [True, False])
def test_style_keeps_interactive_mode(mode):
    """A notebook turns interactive mode on when its first figure loads the
    backend; if that was inside the style, later figures must still show."""
    import matplotlib.pyplot as plt

    before = plt.isinteractive()
    try:
        plt.ioff()
        with plot.style():
            plt.ion() if mode else plt.ioff()
            assert plt.rcParams["font.size"] == plot.STYLE["font.size"]
        assert plt.isinteractive() is mode
        assert (
            plt.rcParams["font.size"] != plot.STYLE["font.size"]
        )  # the rest goes back
        plt.ioff()
        with pytest.raises(ZeroDivisionError), plot.style():
            plt.ion() if mode else plt.ioff()
            1 / 0
        assert plt.isinteractive() is mode
    finally:
        plt.ion() if before else plt.ioff()


def test_style_shows_the_figures_of_a_notebook_in_the_style(monkeypatch):
    """A notebook draws after the cell: its figures show while the style holds."""
    import matplotlib.pyplot as plt

    sizes = []
    monkeypatch.setattr(plt, "show", lambda: sizes.append(plt.rcParams["font.size"]))
    with plot.style():
        pass
    assert sizes == []  # another backend: nothing shows by itself
    monkeypatch.setattr(
        plt, "get_backend", lambda: "module://matplotlib_inline.backend_inline"
    )
    with plot.style():
        pass
    assert sizes == [plot.STYLE["font.size"]]
    with pytest.raises(ZeroDivisionError), plot.style():
        1 / 0
    assert len(sizes) == 1  # not after an error


def test_labels_are_upright():
    assert plot.STYLE["mathtext.default"] == "regular"
    system = build_crystal("fcc", 3.6, elements="Cu", repeat=(3, 3, 3))
    with plot.style():
        fig, ax = plot.figure("single")
        plot.rdf(RadialDistributionFunction(cutoff=4.0).compute(system), ax=ax)
        labels = ax.get_xlabel() + ax.get_ylabel()
        plt.close(fig)
    assert "$" not in labels


def test_scattering_fit():
    x = np.linspace(1.0, 10.0, 20)
    options = {
        "measured": np.cos(x),
        "smoothed": 0.9 * np.cos(x),
        "model": 0.8 * np.cos(x),
        "scatter": np.full(20, 0.1),
    }
    ax = plot.scattering_fit(SimpleNamespace(q=x, r=None, **options))
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("q (1/Å)", "S(q)")
    for line, name in zip(ax.lines, ("measured", "smoothed", "model"), strict=True):
        np.testing.assert_array_equal(line.get_xdata(), x)
        np.testing.assert_array_equal(line.get_ydata(), options[name])
    edges = ax.collections[0].get_paths()[0].vertices[:, 1]
    assert edges.max() == pytest.approx((options["model"] + 0.1).max())
    _, given = plt.subplots()
    ax = plot.scattering_fit(SimpleNamespace(q=None, r=x, **options), ax=given)
    assert ax is given and len(ax.lines) == 2  # the data of G(r) are not smoothed
    assert ax.get_xlabel() == "r (Å)" and "G(r)" in ax.get_ylabel()


def test_boundaries_of_several_gaps():
    """Two gaps of the same phases at one temperature, of which one closes; gaps
    that move fast; and one at a single temperature: every end of every tie line
    is drawn, and nothing joins the two gaps."""
    from mdapy.properties.thermodynamics import BinaryPhaseDiagram, TieLine

    gaps = {
        100.0: [(0.1, 0.2), (0.6, 0.9)],
        200.0: [(0.12, 0.18), (0.4, 0.7)],
        300.0: [(0.2, 0.5)],
        500.0: [(0.7, 0.8)],
    }
    lines = [
        TieLine(t, "a", low, "a", high)
        for t, pairs in gaps.items()
        for low, high in reversed(pairs)
    ]
    diagram = BinaryPhaseDiagram(
        elements=("A", "B"),
        phases=("a",),
        temperatures=np.array([100.0, 200.0, 300.0, 400.0, 500.0]),
        fractions=np.linspace(0, 1, 11),
        stable=np.zeros((5, 11), dtype=int),
        tie_lines=tuple(lines),
    )
    drawn = {
        tuple(map(tuple, k.get_xydata())) for k in plot.phase_diagram(diagram).lines
    }
    assert drawn == {
        ((0.1, 100.0), (0.12, 200.0), (0.2, 300.0)),
        ((0.6, 100.0), (0.4, 200.0)),
        ((0.2, 100.0), (0.18, 200.0)),
        ((0.9, 100.0), (0.7, 200.0), (0.5, 300.0)),
        ((0.7, 500.0),),
        ((0.8, 500.0),),
    }
    for line in plot.phase_diagram(diagram).lines:
        assert (line.get_marker() == ".") == (len(line.get_xdata()) == 1)


def test_phase_diagram():
    from mdapy.properties.thermodynamics import binary_phase_diagram

    t = np.linspace(1000.0, 1700.0, 15)
    k = 8.617e-5
    fractions = np.linspace(0, 1, 5)

    def mixing(x):
        return k * t * (x * np.log(max(x, 1e-12)) + (1 - x) * np.log(max(1 - x, 1e-12)))

    solid = {float(x): (t, mixing(x)) for x in fractions}
    liquid = {
        float(x): (
            t,
            mixing(x) + (1 - x) * 0.13 * (1 - t / 1300) + x * 0.17 * (1 - t / 1600),
        )
        for x in fractions
    }
    diagram = binary_phase_diagram(
        {"solid": solid, "liquid": liquid}, t, elements=("Cu", "Ni")
    )
    ax = plot.phase_diagram(diagram)
    assert ax.get_xlabel() == "fraction of Ni" and ax.get_ylabel() == "temperature (K)"
    assert len(ax.lines) >= 2
    assert {text.get_text() for text in ax.texts} == {"solid", "liquid"}
    bare = plot.phase_diagram(diagram, labels=False)
    assert not bare.texts


def test_pressure_temperature():
    ranges = np.arange(800.0, 2001.0, 50.0)

    def phase(energy, entropy, volume, pressure):
        work = volume * pressure * 0.00624
        return SimpleNamespace(
            pressure=pressure,
            temperatures=ranges,
            free_energy=energy + work - entropy * ranges,
            enthalpy=np.full_like(ranges, energy + work),
            volume=np.full_like(ranges, volume),
        )

    diagram = pressure_temperature_diagram(
        {
            "solid": [phase(-3.5, 1e-3, 12.0, p) for p in (0.0, 5.0)],
            "liquid": [phase(-3.35, 1.1e-3, 12.6, p) for p in (0.0, 5.0)],
        }
    )
    with plot.style():
        fig, ax = plot.figure("single")
        plot.pressure_temperature(diagram, ax=ax)
        names = {text.get_text() for text in ax.texts}
        assert names == {"solid", "liquid"} and len(ax.lines) == 1
        assert "$" not in ax.get_xlabel() + ax.get_ylabel()
        plot.pressure_temperature(diagram, ax=ax, labels=False)
        plt.close(fig)


def _cells(ax):
    """The text written at each cell of a matrix."""
    return {(t.get_position()): t.get_text() for t in ax.texts}


def test_warren_cowley_of_a_known_order():
    # L1_2 Cu3Au among the 12 nearest: Au has only Cu around it
    crystal = build_crystal("l1_2", 3.75, elements=["Cu", "Au"], repeat=(4, 4, 4))
    result = WarrenCowley(num_neighbors=12).compute(crystal)
    assert result.elements == ("Cu", "Au")
    np.testing.assert_allclose(result.alpha, [[1 / 9, -1 / 3], [-1 / 3, 1]], atol=1e-12)
    with plot.style():
        ax = plot.warren_cowley(result)
        assert _cells(ax) == {
            (0, 0): "0.11",
            (0, 1): "-0.33",
            (1, 0): "-0.33",
            (1, 1): "1.00",
        }
        assert [t.get_text() for t in ax.get_xticklabels()] == ["Cu", "Au"]
        assert [t.get_text() for t in ax.get_yticklabels()] == ["Cu", "Au"]
        assert ax.get_xlabel() == "Central element"
        assert ax.get_ylabel() == "Neighboring element"
        bar = ax.figure.axes[-1]
        assert bar.get_ylabel() == "Warren–Cowley α"
        np.testing.assert_allclose(bar.get_yticks(), [-2, 0, 1])
        plt.close(ax.figure)


def test_warren_cowley_puts_each_pair_at_its_place():
    # row a, column b: the central element a along x, its neighbor b along y
    result = SimpleNamespace(
        elements=("A", "B", "C"),
        alpha=np.array([[0.1, 0.2, 0.3], [0.4, -0.001, 0.6], [0.7, np.nan, -1.5]]),
    )
    fig, ax = plt.subplots()
    assert plot.warren_cowley(result, ax=ax, vmin=-3, vmax=2, cmap="viridis") is ax
    cells = _cells(ax)
    assert cells[(0, 1)] == "0.20" and cells[(1, 0)] == "0.40"
    assert cells[(0, 2)] == "0.30" and cells[(2, 0)] == "0.70"
    assert cells[(1, 1)] == "0.00"  # no -0.00
    assert cells[(2, 1)] == "–"  # no atoms to tell
    assert cells[(2, 2)] == "-1.50"
    image = ax.images[0]
    assert image.get_cmap().name == "viridis" and image.origin == "lower"
    assert image.get_clim() == (-3, 2)
    assert image.get_array()[1, 0] == 0.2  # y, then x
    plt.close(fig)


def test_warren_cowley_is_readable_on_dark_cells():
    result = SimpleNamespace(
        elements=("A", "B"), alpha=np.array([[1.0, -2.0], [-2.0, 0.0]])
    )
    fig, ax = plt.subplots()
    plot.warren_cowley(result, ax=ax)
    colors = {t.get_position(): t.get_color() for t in ax.texts}
    assert colors[(0, 0)] == "w" and colors[(0, 1)] == "k" and colors[(1, 1)] == "k"
    plt.close(fig)


def test_warren_cowley_of_shells():
    crystal = build_crystal("cscl", 2.95, elements=["Cu", "Zn"], repeat=(4, 4, 4))
    result = WarrenCowley(num_neighbors=(8, 6)).compute(crystal)
    fig, ax = plt.subplots()
    plot.warren_cowley(result, ax=ax, shell=1)
    assert _cells(ax) == {
        (0, 0): "-1.00",
        (0, 1): "1.00",
        (1, 0): "1.00",
        (1, 1): "-1.00",
    }
    plt.close(fig)
    with pytest.raises(InvalidParameter, match="of 2 shells: choose one"):
        plot.warren_cowley(result)
    for shell in (2, -1):
        with pytest.raises(InvalidParameter, match="is not among 2 shells"):
            plot.warren_cowley(result, shell=shell)
    one = WarrenCowley(num_neighbors=8).compute(crystal)
    with pytest.raises(InvalidParameter, match="of one shell"):
        plot.warren_cowley(one, shell=0)


def elastic_result(c11=168.6, c12=121.6, c44=75.4):
    from mdapy.properties.elastic import ElasticResult

    c = np.zeros((6, 6))
    c[:3, :3] = c12
    np.fill_diagonal(c, [c11, c11, c11, c44, c44, c44])
    return ElasticResult(c)


def surface_of(ax, monkeypatch):
    """What elastic_surface gives plot_surface: the points and their colors."""
    calls = []
    draw = ax.plot_surface

    def record(*args, **options):
        calls.append((args, options))
        return draw(*args, **options)

    monkeypatch.setattr(ax, "plot_surface", record)
    return calls


def test_elastic_surface_lies_at_the_moduli(monkeypatch):
    result = elastic_result()
    with plot.style():
        fig = plt.figure()
        ax = fig.add_subplot(projection="3d")
        calls = surface_of(ax, monkeypatch)
        assert plot.elastic_surface(result, ax=ax, points=20) is ax
    ((x, y, z), options) = calls[0]
    assert x.shape == (20, 40)
    points = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    young = result.young_modulus(points)
    np.testing.assert_allclose(np.linalg.norm(points, axis=1), young, rtol=1e-12)
    low, high = result.young_modulus([[1, 0, 0], [1, 1, 1]])
    expected = matplotlib.colormaps["viridis"]((young - young.min()) / np.ptp(young))
    np.testing.assert_allclose(options["facecolors"].reshape(-1, 4), expected)
    assert young.min() == pytest.approx(low) and young.max() <= high
    reach = np.abs(young).max()
    assert ax.get_xlim() == pytest.approx((-reach, reach))
    assert ax.get_zlabel() == "z (GPa)"
    bar = fig.axes[-1]
    assert bar.get_ylabel() == "Young's modulus (GPa)"
    assert bar.get_ylim() == pytest.approx((young.min(), young.max()))


def test_elastic_surface_of_the_compressibility(monkeypatch):
    result = elastic_result(240.0, 140.0, 40.0)
    ax = plot.elastic_surface(
        result, "linear_compressibility", points=8, colormap="magma"
    )
    assert ax.name == "3d"
    assert ax.get_zlabel() == "z (1/GPa)"
    assert ax.figure.axes[-1].get_ylabel() == "linear compressibility (1/GPa)"
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    calls = surface_of(ax, monkeypatch)
    plot.elastic_surface(result, "linear_compressibility", ax=ax, points=8)
    points = np.stack(calls[0][0], axis=-1).reshape(-1, 3)
    np.testing.assert_allclose(
        np.linalg.norm(points, axis=1),
        result.linear_compressibility(points),
        rtol=1e-12,
    )


@pytest.mark.parametrize(
    "options, message",
    [
        ({"quantity": "bulk_modulus"}, "quantity"),
        ({"quantity": "shear_modulus"}, "extreme"),
        ({"quantity": "poisson_ratio", "extreme": "mean"}, "extreme"),
        ({"extreme": "min"}, "no extreme"),
        ({"points": 2}, "points"),
        ({"colormap": "no such map"}, "colormap"),
    ],
)
def test_elastic_surface_errors(options, message):
    with pytest.raises(InvalidParameter, match=message):
        plot.elastic_surface(elastic_result(), **options)


def test_elastic_surface_needs_axes_in_3d():
    _, ax = plot.figure()
    with pytest.raises(InvalidParameter, match="3D"):
        plot.elastic_surface(elastic_result(), ax=ax)


def test_panel_label_on_axes_in_3d():
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    plot.panel_label(ax, "a")
    (label,) = ax.texts
    assert label.get_text() == "a" and label.get_transform() is ax.transAxes


def test_the_extremes_across_a_direction():
    from mdapy.visualization.plot import _elastic_values

    c11, c12, c44 = 168.6, 121.6, 75.4
    result = elastic_result(c11, c12, c44)
    axes = unit = np.array([[0, 0, 1], [1, 1, 1], [1, 1, 0], [1, 0, 0]], dtype=float)
    unit = axes / np.linalg.norm(axes, axis=1, keepdims=True)
    low = _elastic_values(result, "shear_modulus", "min", unit)
    high = _elastic_values(result, "shear_modulus", "max", unit)
    # the same across a cube axis and across [111]: C44 and the slip shear
    slip = 3 * c44 * (c11 - c12) / (4 * c44 + c11 - c12)
    np.testing.assert_allclose(low[:2], [c44, slip], rtol=1e-12)
    np.testing.assert_allclose(high[:2], [c44, slip], rtol=1e-12)
    # across [110], from C' to C44
    assert low[2] == pytest.approx((c11 - c12) / 2, rel=1e-12)
    assert high[2] == pytest.approx(c44, rel=1e-12)
    low = _elastic_values(result, "poisson_ratio", "min", unit)
    high = _elastic_values(result, "poisson_ratio", "max", unit)
    assert low[2] == pytest.approx(
        result.poisson_ratio([1, 1, 0], [1, -1, 0]), rel=1e-12
    )
    assert high[2] == pytest.approx(
        result.poisson_ratio([1, 1, 0], [0, 0, 1]), rel=1e-12
    )
    assert low[3] == pytest.approx(high[3]) and low[3] == pytest.approx(
        result.poisson_ratio([1, 0, 0], [0, 1, 0])
    )


@pytest.mark.parametrize("quantity", ["shear_modulus", "poisson_ratio"])
def test_the_extremes_against_every_direction_across(quantity):
    from properties.test_elastic_anisotropy import triclinic

    from mdapy.properties.elastic import ElasticResult
    from mdapy.visualization.plot import _across, _elastic_values

    result = ElasticResult(triclinic(17))
    n = np.random.default_rng(18).normal(size=(30, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    first, second = _across(n)
    np.testing.assert_allclose((first * n).sum(1), 0, atol=1e-14)
    np.testing.assert_allclose((second * n).sum(1), 0, atol=1e-14)
    np.testing.assert_allclose((first * second).sum(1), 0, atol=1e-14)
    angles = np.linspace(0, np.pi, 4001)
    sampled = []
    for k in range(len(n)):
        m = np.cos(angles)[:, None] * first[k] + np.sin(angles)[:, None] * second[k]
        a = np.repeat(n[k : k + 1], len(m), axis=0)
        if quantity == "shear_modulus":
            sampled.append(result.shear_modulus(normal=a, direction=m))
        else:
            sampled.append(result.poisson_ratio(a, m))
    sampled = np.array(sampled)
    low = _elastic_values(result, quantity, "min", n)
    high = _elastic_values(result, quantity, "max", n)
    assert np.all(low <= sampled.min(axis=1) + 1e-12)
    assert np.all(high >= sampled.max(axis=1) - 1e-12)
    span = sampled.max(axis=1) - sampled.min(axis=1)
    # the samples miss the extremes by the square of half their spacing
    size = np.abs(sampled).max(axis=1)
    np.testing.assert_array_less(np.abs(low - sampled.min(axis=1)), 1e-5 * size)
    np.testing.assert_array_less(np.abs(high - sampled.max(axis=1)), 1e-5 * size)
    assert span.min() > 0


def test_elastic_surface_of_the_smallest_poisson_ratio(monkeypatch):
    result = elastic_result()
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    calls = surface_of(ax, monkeypatch)
    plot.elastic_surface(result, "poisson_ratio", ax=ax, extreme="min", points=12)
    points = np.stack(calls[0][0], axis=-1).reshape(-1, 3)
    from mdapy.visualization.plot import _elastic_values

    values = _elastic_values(
        result, "poisson_ratio", "min", points / np.linalg.norm(points, axis=1)[:, None]
    )
    np.testing.assert_allclose(
        np.linalg.norm(points, axis=1), np.abs(values), rtol=1e-12
    )
    assert values.min() < 0
    assert ax.get_zlabel() == "z"
    assert fig.axes[-1].get_ylabel() == "smallest Poisson ratio"
    ax = plot.elastic_surface(result, "shear_modulus", extreme="max", points=6)
    assert ax.figure.axes[-1].get_ylabel() == "largest shear modulus (GPa)"


def test_elastic_section_in_the_cube_plane():
    result = elastic_result()
    ax = plot.elastic_section(result, points=8, label="Cu")
    line, *guides = ax.lines
    assert len(guides) == 2  # the axes through the origin
    x, y = line.get_data()
    angles = np.linspace(0, 2 * np.pi, 9)
    directions = np.stack([np.cos(angles), np.sin(angles), np.zeros(9)], axis=1)
    np.testing.assert_allclose(
        np.hypot(x, y), result.young_modulus(directions), rtol=1e-12
    )
    np.testing.assert_allclose(x / np.hypot(x, y), np.cos(angles), atol=1e-12)
    np.testing.assert_allclose(y / np.hypot(x, y), np.sin(angles), atol=1e-12)
    assert line.get_label() == "Cu" and line.get_linestyle() == "-"
    assert ax.get_xlabel() == "[1 0 0] (GPa)" and ax.get_ylabel() == "[0 1 0] (GPa)"


@pytest.mark.parametrize(
    "normal, first, second",
    [
        ((1, 1, 0), "[0 0 1]", "[1 -1 0]"),
        ((1, 1, 1), "[2 -1 -1]", "[0 1 -1]"),
        ((0, 0, -2), "[1 0 0]", "[0 -1 0]"),
        ((0.3, 0.2, 0.9), "[-0.07 0.98 -0.20]", "[-3 0 1]"),
    ],
)
def test_elastic_section_names_the_axes_of_its_plane(normal, first, second):
    ax = plot.elastic_section(
        elastic_result(), "linear_compressibility", normal, points=6
    )
    assert ax.get_xlabel() == first + " (1/GPa)"
    assert ax.get_ylabel() == second + " (1/GPa)"


def test_elastic_section_dashes_negative_values():
    result = elastic_result()
    _, ax = plot.figure()
    plot.elastic_section(
        result, "poisson_ratio", ax=ax, extreme="min", color="C1", label="min"
    )
    solid, dashed = ax.lines[:2]
    assert solid.get_linestyle() == "-" and dashed.get_linestyle() == "--"
    assert solid.get_label() == "min" and dashed.get_label().startswith("_")
    assert solid.get_color() == dashed.get_color()
    assert ax.get_xlabel() == "[1 0 0]"
    x, y = dashed.get_data()
    # dashed around [110], where a stretch makes [1-10] grow
    angle = np.degrees(np.arctan2(y, x))[np.isfinite(x)]
    assert np.any(np.isclose(angle % 90, 45))
    negative = SimpleNamespace(young_modulus=lambda d: -np.ones(len(d)))
    _, ax = plot.figure()
    plot.elastic_section(negative, ax=ax, points=4, label="all")
    line, *guides = ax.lines
    assert len(guides) == 2
    assert line.get_linestyle() == "--" and line.get_label() == "all"


@pytest.mark.parametrize(
    "options, message",
    [
        ({"normal": (0, 0, 0)}, "normal"),
        ({"normal": (1, 0)}, "normal"),
        ({"normal": (np.inf, 0, 1)}, "normal"),
        ({"points": 2}, "points"),
        ({"quantity": "poisson_ratio"}, "extreme"),
    ],
)
def test_elastic_section_errors(options, message):
    with pytest.raises(InvalidParameter, match=message):
        plot.elastic_section(elastic_result(), **options)


def test_time_correlations():
    from mdapy.analysis import (
        DynamicStructureFactor,
        SelfVanHove,
        SpinStructureFactor,
        VelocityAutocorrelation,
        WaveVectors,
    )

    rng = np.random.default_rng(0)
    crystal = random_alloy(
        build_crystal("fcc", 4.0, repeat=(3, 3, 3)), {"Cu": 1, "Ni": 1}, seed=1
    )
    frames = [
        crystal.with_columns(velocities=rng.normal(size=(108, 3))) for _ in range(80)
    ]
    result = VelocityAutocorrelation(10.0).compute(frames, interval=0.01)
    ax = plot.velocity_autocorrelation(result)
    assert ax.lines[0].get_ydata()[0] == 1.0 and ax.get_legend() is None
    ax = plot.velocity_autocorrelation(result, partial=True)
    assert len(ax.get_legend().get_texts()) == 3
    ax = plot.vibrational_dos(result, partial=True)
    assert len(ax.lines) == 3 and len(ax.collections) == 1
    few = VelocityAutocorrelation(10.0).compute(frames[:20], interval=0.01)
    assert few.dos_error is None and not plot.vibrational_dos(few).collections

    cell = build_crystal("fcc", 4.0, elements="Cu")
    path = WaveVectors.path(crystal, cell, "fcc")
    shells = WaveVectors.shells(crystal, 3.0, 4, most=5)
    points = WaveVectors.points(crystal, [[1 / 3, 0, 0], [0, 1, 0]], cell=cell)
    one = WaveVectors.points(crystal, [1 / 3, 0, 0], cell=cell)
    for waves, label in (
        (path, ""),
        (shells, "q (1/Å)"),
        (points, "wave vector"),
        (one, "wave vector"),
    ):
        found = DynamicStructureFactor(waves, 10.0, currents=True).compute(
            frames, interval=0.01
        )
        ax = plot.dynamic_structure_factor(found, "transverse", log=waves is shells)
        assert ax.get_xlabel() == label and ax.get_ylabel() == "frequency (THz)"
        assert ax.collections[0].get_array().size == found.s.size
    ax = plot.dynamic_structure_factor(found, unit="meV", vmax=2.0)
    assert ax.get_ylabel() == "energy (meV)" and ax.collections[0].get_clim()[1] == 2.0
    with pytest.raises(InvalidParameter, match="quantity"):
        plot.dynamic_structure_factor(found, "f")
    with pytest.raises(InvalidParameter, match="unit"):
        plot.dynamic_structure_factor(found, unit="K")
    with pytest.raises(InvalidParameter, match="without"):
        plot.dynamic_structure_factor(found, "incoherent")

    magnet = [f.with_columns(magmoms=rng.normal(size=(108, 3))) for f in frames]
    found = SpinStructureFactor(path, 10.0, axis=(0, 0, 1)).compute(
        magnet, interval=0.01
    )
    ax = plot.dynamic_structure_factor(found, "transverse")
    assert "mu_B" in ax.figure.axes[-1].get_ylabel()
    with pytest.raises(InvalidParameter, match="total"):
        plot.dynamic_structure_factor(found)

    found = SelfVanHove([0.01, 0.05]).compute(frames, interval=0.01)
    assert len(plot.van_hove(found).lines) == 2  # atoms at rest
    moving = [
        f.with_columns(positions=f["positions"] + 0.1 * rng.normal(size=(108, 3)))
        for f in frames
    ]
    found = SelfVanHove([0.01, 0.05]).compute(moving, interval=0.01)
    ax = plot.van_hove(found, element="Ni", gaussian=True)
    assert len(ax.lines) == 4 and ax.get_legend().get_texts()[1].get_text() == "0.05 ps"
    with pytest.raises(InvalidParameter, match="element"):
        plot.van_hove(found, element="Fe")
