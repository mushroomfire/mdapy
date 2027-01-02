# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""CIF files: displacement parameters, occupancies, charges, magnetic moments
and space groups named by symbol, worked out by hand; round trips of written
files; pymatgen and ASE reading what MDAPY writes."""

import numpy as np
import polars as pl
import pytest

import mdapy
from mdapy.errors import FileFormatError, InvalidParameter, MissingProperty

S = np.sqrt(3) / 2


def cif(tmp_path, body, a=4.0, b=None, c=None, gamma=90, name="x", beta=90):
    path = tmp_path / "a.cif"
    path.write_text(
        f"data_{name}\n_cell_length_a {a}\n_cell_length_b {b or a}\n"
        f"_cell_length_c {c or a}\n_cell_angle_beta {beta}\n"
        f"_cell_angle_gamma {gamma}\n{body}"
    )
    return path


def site_loop(tags, *rows):
    return "loop_\n" + "\n".join(tags.split()) + "\n" + "\n".join(rows) + "\n"


SITES = "_atom_site_label _atom_site_fract_x _atom_site_fract_y _atom_site_fract_z"
ANISO = " ".join(
    ["_atom_site_aniso_label"]
    + [f"_atom_site_aniso_U_{ij}" for ij in ("11", "22", "33", "12", "13", "23")]
)


def tensor(system, k=0):
    return system["u_aniso"][k].reshape(3, 3)


@pytest.mark.parametrize("kind", ["U", "B"])
def test_displacements_of_a_hexagonal_cell(tmp_path, kind):
    # U11 = U22 = 2 U12 is isotropic in the basal plane of a hexagonal cell
    scale = 1.0 if kind == "U" else 8 * np.pi**2
    row = "Mg1 " + " ".join(f"{scale * v!r}" for v in (0.02, 0.02, 0.03, 0.01, 0, 0))
    body = site_loop(SITES, "Mg1 0 0 0") + site_loop(
        ANISO.replace("_U_", f"_{kind}_"), row
    )
    system = mdapy.io.read(cif(tmp_path, body, a=3.2, c=5.2, gamma=120))
    np.testing.assert_allclose(tensor(system), np.diag([0.02, 0.02, 0.03]), atol=1e-12)
    assert system["u_iso"][0] == pytest.approx(0.07 / 3)
    assert system["site_label"].tolist() == ["Mg1"]


def test_displacements_turn_with_the_operations(tmp_path):
    body = "loop_\n_symmetry_equiv_pos_as_xyz\nx,y,z\n-y,x,z\n" + site_loop(
        SITES + " _atom_site_B_iso_or_equiv",
        f"C1 0.2 0.1 0 {8 * np.pi**2 * 0.5!r}",
        "O1 0.5 0.5 0.5 ?",
    )
    body += site_loop(ANISO, "C1 0.01 0.02 0.03 0.004 0 0")
    system = mdapy.io.read(cif(tmp_path, body))
    assert system["element"].tolist() == ["C", "C", "O"]
    np.testing.assert_allclose(
        tensor(system, 0), [[0.01, 0.004, 0], [0.004, 0.02, 0], [0, 0, 0.03]]
    )
    # a fourfold turn about z exchanges x and y and turns the sign of xy
    np.testing.assert_allclose(
        tensor(system, 1), [[0.02, -0.004, 0], [-0.004, 0.01, 0], [0, 0, 0.03]]
    )
    np.testing.assert_allclose(system["u_iso"][:2], 0.5)
    assert np.isnan(system["u_iso"][2]) and np.isnan(system["u_aniso"][2]).all()


def test_charges_occupancies_disorder_and_dummies(tmp_path):
    body = site_loop(
        "_atom_site_label _atom_site_type_symbol _atom_site_fract_x "
        "_atom_site_fract_y _atom_site_fract_z _atom_site_occupancy "
        "_atom_site_disorder_group _atom_site_calc_flag",
        "Na1 Na+ 0 0 0 1 . d",
        "Cl1 Cl1- 0.5 0 0 0.6 1 d",
        "Br1 Br- 0.5 0 0 0.4 2 d",
        "Fe1 Fe 0 0.5 0 ? . d",
        "Q1 Cu . . . 1 . dum",
    )
    with pytest.warns(UserWarning) as told:
        system = mdapy.io.read(cif(tmp_path, body))
    assert any("dummy sites" in str(w.message) for w in told)
    assert any("partly occupied" in str(w.message) for w in told)
    assert system["element"].tolist() == ["Na", "Cl", "Br", "Fe"]
    assert system["charge"].tolist() == [1, -1, -1, 0]
    assert system["occupancy"].tolist() == [1, 0.6, 0.4, 1]
    assert system["disorder_group"].tolist() == ["", "1", "2", ""]
    # oxidation numbers of the types count before the signs of their symbols
    body = site_loop(
        "_atom_type_symbol _atom_type_oxidation_number", "Fe2.5+ 2.5"
    ) + site_loop(
        "_atom_site_type_symbol _atom_site_fract_x _atom_site_fract_y "
        "_atom_site_fract_z",
        "Fe2.5+ 0 0 0",
    )
    assert mdapy.io.read(cif(tmp_path, body))["charge"].tolist() == [2.5]


def test_a_block_without_atoms_is_no_frame(tmp_path):
    path = cif(tmp_path, site_loop(SITES, "Cu1 0 0 0"))
    path.write_text("data_global\n_journal_name_full 'x'\n" + path.read_text())
    assert mdapy.io.read(path).info["name"] == "x"
    assert len(mdapy.io.read_trajectory(path)) == 1


@pytest.mark.parametrize(
    "symbol, number, setting, at, cell",
    [
        ("F m -3 m", 225, 1, (0, 0, 0), {}),
        ("F d -3 m :2", 227, 2, (0.125, 0.125, 0.125), {}),
        ("F d -3 m:1", 227, 1, (0, 0, 0), {}),
        ("P n m a", 62, 1, (0.1, 0.25, 0.3), {"b": 5.0, "c": 6.0}),
        ("P 21/c", 14, 1, (0.1, 0.2, 0.3), {"b": 5.0, "c": 6.0, "beta": 99}),
        ("C 2/c", 15, 1, (0.1, 0.2, 0.3), {"b": 5.0, "c": 6.0, "beta": 99}),
        ("R -3 c", 167, 1, (0, 0, 0.352), {"c": 13.0, "gamma": 120}),
        ("P 63/m m c", 194, 1, (1 / 3, 2 / 3, 0.25), {"c": 5.2, "gamma": 120}),
    ],
)
def test_space_groups_named_by_symbol(tmp_path, symbol, number, setting, at, cell):
    crystal = pytest.importorskip("ase.spacegroup").crystal
    body = f"_symmetry_space_group_name_H-M '{symbol}'\n" + site_loop(
        SITES, "Cu1 " + " ".join(repr(float(v)) for v in at)
    )
    system = mdapy.io.read(cif(tmp_path, body, **cell))
    theirs = crystal(
        "Cu",
        [at],
        spacegroup=number,
        setting=setting,
        cellpar=[4, cell.get("b", 4), cell.get("c", 4), 90, cell.get("beta", 90),
                 cell.get("gamma", 90)],
    )  # fmt: skip
    ours = mdapy.System(
        theirs.positions, mdapy.Box(theirs.cell.array), elements=["Cu"] * len(theirs)
    )
    assert wrapped(system) == wrapped(ours)


def test_a_short_monoclinic_symbol_of_another_cell_choice(tmp_path):
    site = site_loop(SITES, "Cu1 0.1 0.2 0.3")
    cell = {"b": 5.0, "c": 6.0, "beta": 99}
    named = mdapy.io.read(
        cif(tmp_path, "_symmetry_space_group_name_H-M 'P 21/n'\n" + site, **cell)
    )
    operations = (
        "loop_\n_symmetry_equiv_pos_as_xyz\n'x,y,z'\n'-x,-y,-z'\n"
        "'-x+1/2,y+1/2,-z+1/2'\n'x+1/2,-y+1/2,z+1/2'\n"
    )
    listed = mdapy.io.read(cif(tmp_path, operations + site, **cell))
    assert wrapped(named) == wrapped(listed) and len(named) == 4


def test_space_groups_named_by_hall_and_rhombohedral_axes(tmp_path):
    body = "_space_group_name_Hall '-F 4 2 3'\n" + site_loop(SITES, "Cu1 0 0 0")
    assert len(mdapy.io.read(cif(tmp_path, body))) == 4
    # rhombohedral axes: two atoms of a general site on the threefold axis
    body = "_symmetry_space_group_name_H-M 'R -3 c'\n" + site_loop(
        SITES, "Al1 0.352 0.352 0.352"
    )
    path = cif(tmp_path, body, a=5.13)
    text = path.read_text().replace("beta 90", "beta 55.3")
    path.write_text(text.replace("gamma 90", "gamma 55.3\n_cell_angle_alpha 55.3"))
    assert len(mdapy.io.read(path)) == 4


@pytest.mark.parametrize(
    "line, message",
    [
        ("_symmetry_space_group_name_H-M 'F d -3 m'", "may mean F d -3 m:1"),
        ("_symmetry_space_group_name_H-M 'F d -3 m:3'", "knows no space group"),
        ("_space_group_IT_number 225", "number alone does not tell"),
    ],
)
def test_symbols_that_tell_no_setting(tmp_path, line, message):
    body = line + "\n" + site_loop(SITES, "Si1 0 0 0")
    with pytest.raises(FileFormatError, match=message):
        mdapy.io.read(cif(tmp_path, body))


def test_antiferromagnet_by_centering(tmp_path):
    body = (
        "loop_\n_space_group_symop_magn_operation.xyz\nx,y,z,+1\n"
        "loop_\n_space_group_symop_magn_centering.xyz\nx,y,z,+1\n"
        "x+1/2,y+1/2,z+1/2,-1\n"
        + site_loop(SITES, "Fe1 0 0 0")
        + site_loop(
            "_atom_site_moment.label _atom_site_moment.crystalaxis_x "
            "_atom_site_moment.crystalaxis_y _atom_site_moment.crystalaxis_z",
            "Fe1 0 0 2.2(1)",
        )
    )
    system = mdapy.io.read(cif(tmp_path, body, a=2.87))
    np.testing.assert_allclose(system["magmoms"], [[0, 0, 2.2], [0, 0, -2.2]])


def test_moments_are_axial_vectors(tmp_path):
    body = (
        "loop_\n_space_group_symop_magn_operation.xyz\nx,y,z,+1\n-x,y,z,+1\n"
        + site_loop(SITES, "Fe1 0.25 0 0", "O1 0.5 0.5 0.5")
        + site_loop(
            "_atom_site_moment_label _atom_site_moment_Cartn_x "
            "_atom_site_moment_Cartn_y _atom_site_moment_Cartn_z",
            "Fe1 1 2 3",
        )
    )
    system = mdapy.io.read(cif(tmp_path, body))
    # a mirror keeps the component along its normal and turns the others
    np.testing.assert_allclose(system["magmoms"], [[1, 2, 3], [1, -2, -3], [0, 0, 0]])


def test_crystal_axis_components_of_a_hexagonal_cell(tmp_path):
    body = site_loop(SITES, "Mn1 0 0 0") + site_loop(
        "_atom_site_moment_label _atom_site_moment_crystalaxis_x "
        "_atom_site_moment_crystalaxis_y _atom_site_moment_crystalaxis_z",
        "Mn1 1 1 0",
    )
    system = mdapy.io.read(cif(tmp_path, body, gamma=120))
    np.testing.assert_allclose(system["magmoms"], [[0.5, S, 0]], atol=1e-12)


def test_moments_that_break_the_symmetry_warn(tmp_path):
    body = (
        "loop_\n_space_group_symop_magn_operation.xyz\nx,y,z,+1\n-x,-y,-z,-1\n"
        + site_loop(SITES, "Fe1 0 0 0")
        + site_loop(
            "_atom_site_moment_label _atom_site_moment_Cartn_x "
            "_atom_site_moment_Cartn_y _atom_site_moment_Cartn_z",
            "Fe1 0 0 2",
        )
    )
    with pytest.warns(UserWarning, match="moments do not follow"):
        system = mdapy.io.read(cif(tmp_path, body))
    np.testing.assert_allclose(system["magmoms"], [[0, 0, 0]])


MOMENT = (
    "_atom_site_moment_label _atom_site_moment_Cartn_x "
    "_atom_site_moment_Cartn_y _atom_site_moment_Cartn_z"
)


@pytest.mark.parametrize(
    "body, message",
    [
        (site_loop(MOMENT, "Qq 0 0 1"), "which is no atom site"),
        (
            site_loop(
                "_atom_site_moment_label _atom_site_moment_spherical_modulus",
                "Fe1 1",
            ),
            "the moments need",
        ),
        (
            "loop_\n_symmetry_equiv_pos_as_xyz\nx,y,z\n-x,-y,-z\n"
            + site_loop(MOMENT, "Fe1 0 0 1"),
            "no magnetic ones",
        ),
        ("_space_group_symop_magn_operation.xyz 'x,y,z'\n", "\\+1 or -1"),
        (site_loop(ANISO, "Qq 1 1 1 0 0 0"), "which is no atom site"),
        (
            site_loop("_atom_site_aniso_label _atom_site_aniso_U_11", "Fe1 1"),
            "_u_22 is missing",
        ),
        (
            "loop_\n_atom_site_U_iso_or_equiv\n1\n2\n",
            "has 2 values for 1 rows",
        ),
        ("_atom_site_U_iso_or_equiv x\n", "is not a number"),
    ],
)
def test_errors(tmp_path, body, message):
    path = cif(tmp_path, site_loop(SITES, "Fe1 0 0 0") + body)
    with pytest.raises(FileFormatError, match=message):
        mdapy.io.read(path)


# ------------------------------------------------------------------ writing


def triclinic(handed=1):
    rng = np.random.default_rng(3)
    matrix = np.array([[5.0, 0.4, 0.3], [1.0, 6.0, -0.2], [0.5, 0.7, 7.0 * handed]])
    u = rng.normal(size=(5, 3, 3)) * 0.05
    u = u @ u.transpose(0, 2, 1) + 0.01 * np.eye(3)
    return mdapy.System(
        rng.random((5, 3)) @ matrix,
        mdapy.Box(matrix),
        elements=["Fe", "O", "H", "H", "Fe"],
        info={"name": "sample"},
    ).with_columns(
        site_label=pl.Series(["Fe1", "O1", "H1", "H1", "Fe1"]),
        charge=np.array([3.0, -2.0, 1.0, 1.0, 2.5]),
        occupancy=np.array([1.0, 1.0, 0.5, 0.5, 1.0]),
        u_iso=np.trace(u, axis1=1, axis2=2) / 3,
        u_aniso=u.reshape(5, 9),
        disorder_group=pl.Series(["", "", "1", "2", ""]),
        magmoms=rng.normal(size=(5, 3)),
        mass=np.array([55.845, 15.999, 2.0141, 1.008, 55.845]),
    )


def turned(system, frame):
    """The rotation that takes the box of system into that of frame."""
    axes = [0, 2, 1] if np.linalg.det(system.box.matrix) < 0 else [0, 1, 2]
    return np.linalg.solve(system.box.matrix[axes], frame.box.matrix), axes


@pytest.mark.parametrize("handed", [1, -1])
@pytest.mark.filterwarnings("ignore:.*partly occupied:UserWarning")
def test_round_trip(tmp_path, handed):
    system = triclinic(handed)
    path = tmp_path / "a.cif"
    mdapy.io.write(path, system)
    back = mdapy.io.read(path)
    rotation, axes = turned(system, back)
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-10)
    assert np.linalg.det(rotation) == pytest.approx(1)
    fractions = system.box.to_fractional(system["positions"])
    np.testing.assert_allclose(
        back.box.to_fractional(back["positions"]),
        (fractions - np.floor(fractions))[:, axes],
        atol=1e-10,
    )
    np.testing.assert_allclose(
        back["magmoms"], system["magmoms"] @ rotation, atol=1e-10
    )
    np.testing.assert_allclose(
        back["u_aniso"].reshape(-1, 3, 3),
        rotation.T @ system["u_aniso"].reshape(-1, 3, 3) @ rotation,
        atol=1e-10,
    )
    for name in ("charge", "occupancy", "u_iso"):
        np.testing.assert_allclose(back[name], system[name], atol=1e-12)
    for name in ("element", "disorder_group"):
        assert back[name].tolist() == system[name].tolist()
    assert back["site_label"].tolist() == ["Fe1", "O1", "H1", "H1_2", "Fe1_2"]
    np.testing.assert_allclose(back["mass"][2:4], [2.0141, 1.008], atol=1e-3)
    assert back.info["name"] == "sample"


def test_plain_systems_frames_and_names(tmp_path):
    system = mdapy.build.build_crystal("rocksalt", 5.64, elements=("Na", "Cl"))
    path = tmp_path / "a.cif"
    moments = system.with_columns(magmoms=np.arange(8.0))
    mdapy.io.write(path, [system, system.with_info(name="two words"), moments], "cif")
    frames = list(mdapy.io.read_trajectory(path))
    assert [f.info["name"] for f in frames] == ["frame_1", "frame_2", "frame_3"]
    assert frames[0].table.columns == ["element", "positions", "site_label"]
    assert frames[0]["site_label"][:2].tolist() == ["Na1", "Cl1"]
    np.testing.assert_allclose(frames[0]["positions"], system["positions"], atol=1e-10)
    np.testing.assert_allclose(frames[2]["magmoms"][:, 2], np.arange(8.0), atol=1e-10)
    mdapy.io.write(path, [system.with_info(name="a"), system.with_info(name="a")])
    names = [f.info["name"] for f in mdapy.io.read_trajectory(path)]
    assert names == ["a", "a_2"]


def wrapped(system):
    f = system.box.to_fractional(system["positions"])
    return sorted(
        (e, *np.round(row - np.floor(row + 1e-6), 5))
        for e, row in zip(system["element"].tolist(), f)
    )


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_pymatgen_and_ase_read_our_files(tmp_path):
    parser = pytest.importorskip("pymatgen.io.cif").CifParser
    ase_io = pytest.importorskip("ase.io")
    system = triclinic().drop("disorder_group", "u_aniso", "u_iso", "occupancy")
    path = tmp_path / "a.mcif"
    mdapy.io.write(path, system)
    ours = mdapy.io.read(path)
    theirs = ase_io.read(path, format="cif")
    assert theirs.get_chemical_symbols() == ours["element"].tolist()
    np.testing.assert_allclose(theirs.cell.array, ours.box.matrix, atol=1e-10)
    np.testing.assert_allclose(theirs.positions, ours["positions"], atol=1e-9)
    structure = parser(path, occupancy_tolerance=10).parse_structures(primitive=False)[
        0
    ]
    # pymatgen orders the sites by species
    offset = (
        structure.frac_coords[None] - ours.box.to_fractional(ours["positions"])[:, None]
    )
    order = np.linalg.norm(offset - np.round(offset), axis=2).argmin(axis=1)
    assert sorted(order.tolist()) == list(range(len(ours)))
    moments = [structure[k].properties["magmom"] for k in order]

    # pymatgen turns the cell otherwise: compare along the lattice vectors
    def along(moments, matrix):
        return moments @ np.linalg.inv(matrix) * np.linalg.norm(matrix, axis=1)

    np.testing.assert_allclose(
        along(
            np.array([m.get_moment(saxis=(0, 0, 1)) for m in moments]),
            structure.lattice.matrix,
        ),
        along(ours["magmoms"], ours.box.matrix),
        atol=1e-6,
    )


def rutile(tmp_path):
    body = (
        "_symmetry_space_group_name_H-M 'P 42/m n m'\n"
        + site_loop(
            "_atom_site_label _atom_site_type_symbol _atom_site_fract_x "
            "_atom_site_fract_y _atom_site_fract_z _atom_site_occupancy",
            "Ti1 Ti4+ 0 0 0 1",
            "O1 O2- 0.30478 0.30478 0 1",
        )
        + site_loop(
            ANISO,
            "Ti1 0.007 0.007 0.005 -0.0001 0 0",
            "O1 0.006 0.006 0.004 -0.002 0 0",
        )
    )
    return mdapy.io.read(cif(tmp_path, body, a=4.5937, c=2.9587))


def test_writing_the_space_group(tmp_path):
    system = rutile(tmp_path)
    path = tmp_path / "s.cif"
    mdapy.io.write(path, system, symmetry=True)
    text = path.read_text()
    assert "_space_group_IT_number 136" in text and "'P4_2/mnm'" in text
    sites = text[text.index("_atom_site_label\n") : text.index("_atom_site_aniso")]
    assert sum(line.startswith(("Ti", "O")) for line in sites.splitlines()) == 2
    back = mdapy.io.read(path)
    assert wrapped(back) == wrapped(system)
    order = [np.flatnonzero(np.all(
        np.abs(back["positions"] - p) < 1e-6, axis=1))[0] for p in system["positions"]
    ]  # fmt: skip
    np.testing.assert_allclose(back["u_aniso"][order], system["u_aniso"], atol=1e-10)
    np.testing.assert_allclose(back["charge"][order], system["charge"])
    ase_io = pytest.importorskip("ase.io")
    theirs = ase_io.read(path)
    assert len(theirs) == 6


def test_space_group_of_a_supercell_with_an_origin_shift(tmp_path):
    system = mdapy.build.build_crystal("fcc", 3.6, elements="Cu", repeat=(2, 1, 1))
    system = system.with_columns(positions=system["positions"] + [0.1, 0.2, 0.3])
    path = tmp_path / "s.cif"
    mdapy.io.write(path, system, symmetry=True)
    assert "H-M" not in path.read_text()  # not in the standard setting
    back = mdapy.io.read(path)
    np.testing.assert_allclose(
        np.array(wrapped(back))[:, 1:].astype(float),
        np.array(wrapped(system))[:, 1:].astype(float),
        atol=1e-4,
    )


def test_zero_moments_keep_the_space_group(tmp_path):
    system = mdapy.build.build_crystal("fcc", 3.6, elements="Cu")
    path = tmp_path / "s.cif"
    mdapy.io.write(path, system.with_columns(magmoms=np.zeros(4)), symmetry=True)
    assert "moment" not in path.read_text()
    assert len(mdapy.io.read(path)) == 4


def test_refusals(tmp_path):
    path = tmp_path / "a.cif"
    cu = mdapy.build.build_crystal("fcc", 3.6, elements="Cu")
    with pytest.raises(MissingProperty, match="element"):
        mdapy.io.write(path, mdapy.System([[0, 0, 0]], mdapy.Box(3)))
    with pytest.raises(InvalidParameter, match="at least one atom"):
        mdapy.io.write(path, cu.filter(pl.lit(False)))
    for value, message in ((0, "tolerance"), (-1, "tolerance")):
        with pytest.raises(InvalidParameter, match=message):
            mdapy.io.write(path, cu, symmetry=True, tolerance=value)
    with pytest.raises(InvalidParameter, match="site label"):
        mdapy.io.write(path, cu.with_columns(site_label=pl.Series(["a b"] * 4)))
    with pytest.raises(InvalidParameter, match="missing values"):
        mdapy.io.write(
            path, cu.with_columns(occupancy=pl.Series([None] * 4, dtype=pl.Float64))
        )
    with pytest.raises(InvalidParameter, match="disorder groups"):
        mdapy.io.write(path, cu.with_columns(disorder_group=pl.Series(["a b"] * 4)))
    with pytest.raises(InvalidParameter, match="periodic"):
        mdapy.io.write(path, cu.with_box(mdapy.Box(3.6, pbc=[1, 1, 0])), symmetry=True)
    with pytest.raises(InvalidParameter, match="magnetic space groups"):
        mdapy.io.write(path, cu.with_columns(magmoms=np.ones(4)), symmetry=True)
    u = np.tile(np.diag([0.01, 0.02, 0.03]).ravel(), (4, 1))
    with pytest.raises(InvalidParameter, match="does not follow the symmetry"):
        mdapy.io.write(path, cu.with_columns(u_aniso=u), symmetry=True)
    big = mdapy.build.build_crystal("fcc", 3.6, elements="Cu", repeat=(8, 8, 8))
    with pytest.raises(InvalidParameter, match="up to 2000 atoms"):
        mdapy.io.write(path, big, symmetry=True)
    assert not path.exists()
