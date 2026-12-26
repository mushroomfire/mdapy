# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

import sys
from pathlib import Path

import numpy as np
import pytest

import mdapy
from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import EAM, VASP
from mdapy.errors import CalculationFailed, InvalidParameter, MissingProperty
from mdapy.simulation import minimize

FAKE = f'"{sys.executable}" "{Path(__file__).with_name("fake_vasp.py")}"'


def potcars(folder, *setups):
    """A folder of POTCARs, one folder per setup, each naming itself."""
    for setup in setups:
        (folder / setup).mkdir(parents=True)
        (folder / setup / "POTCAR").write_text(f"  PAW_PBE {setup} 01Jan2000\n")
    return folder


def alloy(seed=1):
    """Copper and nickel at random, the atoms of the two elements mixed."""
    cell = build_crystal("fcc", 3.6, elements="Cu", repeat=(2, 2, 2))
    system = random_alloy(cell, {"Cu": 0.5, "Ni": 0.5}, seed=seed)
    rng = np.random.default_rng(seed)
    return system.with_columns(
        positions=system["positions"] + rng.normal(scale=0.08, size=(32, 3))
    )


def test_a_single_point_as_vasp_would_give_it(tmp_path):
    system = alloy()
    folder = potcars(tmp_path / "potpaw_PBE", "Cu", "Ni_pv")
    vasp = VASP(
        {"encut": 400, "ediff": 1e-6, "lreal": False, "magmom": "32*1.5"},
        kpoints=(3, 3, 3),
        potcars=folder,
        setups={"Ni": "Ni_pv"},
        command=FAKE,
        directory=tmp_path / "run",
    )
    result = vasp.compute(system, ("energy", "forces", "virial"))
    expected = EAM.zhou(["Cu", "Ni"]).compute(system, ("energy", "forces", "virial"))
    # as printed in an OUTCAR, the atoms back in their order
    assert result.energy == pytest.approx(expected.energy, abs=1e-8)
    np.testing.assert_allclose(result.forces, expected.forces, atol=1e-6)
    np.testing.assert_allclose(result.virial, expected.virial, atol=1e-5)
    run = tmp_path / "run"
    incar = (run / "INCAR").read_text().splitlines()
    assert incar == [
        "ENCUT = 400",
        "EDIFF = 1e-06",
        "LREAL = .FALSE.",
        "MAGMOM = " + " ".join(["1.5"] * 32),  # of each atom, in the POSCAR's order
        "NSW = 0",
        "IBRION = -1",
        "ISIF = 2",
    ]
    assert (run / "KPOINTS").read_text() == "MDAPY\n0\nGamma\n3 3 3\n0 0 0\n"
    # POTCARs in the order of the POSCAR, which holds each element together
    written = mdapy.io.read(run / "POSCAR", format="poscar")
    first = written.table["element"].cast(str).to_list()[0]
    order = ["Cu", "Ni_pv"] if first == "Cu" else ["Ni_pv", "Cu"]
    assert (run / "POTCAR").read_text() == "".join(
        f"  PAW_PBE {s} 01Jan2000\n" for s in order
    )
    elements = written.table["element"].cast(str).to_list()
    assert elements == sorted(elements, key=elements.index)  # grouped


def test_settings_from_the_environment(tmp_path, monkeypatch):
    root = tmp_path / "pp"
    potcars(root / "potpaw_PBE", "Cu")
    monkeypatch.setenv("VASP_PP_PATH", str(root))
    monkeypatch.setenv("MDAPY_VASP_COMMAND", FAKE)
    monkeypatch.chdir(tmp_path)
    vasp = VASP()
    assert vasp.potcars == root / "potpaw_PBE"
    assert vasp.command == FAKE and vasp.directory == tmp_path / "vasp"
    assert vasp.cutoff == 0.0 and vasp.elements is None
    assert repr(vasp) == f"VASP(command={FAKE!r}, directory={str(tmp_path / 'vasp')!r})"
    copper = build_crystal("fcc", 3.6, elements="Cu", repeat=(2, 2, 2))
    result = vasp.compute(copper)
    assert result.energy == pytest.approx(
        EAM.zhou(["Cu"]).compute(copper).energy, abs=1e-7
    )
    assert not (tmp_path / "vasp" / "KPOINTS").exists()  # KSPACING in charge
    # the folder of the variable itself, and the commands of ASE and VASP
    monkeypatch.setenv("VASP_PP_PATH", str(root / "potpaw_PBE"))
    monkeypatch.delenv("MDAPY_VASP_COMMAND")
    monkeypatch.setenv("ASE_VASP_COMMAND", "mpirun vasp_std")
    assert VASP().potcars == root / "potpaw_PBE"
    assert VASP().command == "mpirun vasp_std"
    monkeypatch.delenv("ASE_VASP_COMMAND")
    monkeypatch.delenv("VASP_PP_PATH")
    assert VASP().command == "vasp_std" and VASP().potcars is None


def test_restarts_keep_or_drop_the_wave_functions(tmp_path):
    folder = potcars(tmp_path / "pp", "Cu")
    copper = build_crystal("fcc", 3.6, elements="Cu", repeat=(2, 2, 2))
    for restart in (True, False):
        run = tmp_path / f"run{restart}"
        run.mkdir()
        for name in ("WAVECAR", "CHGCAR"):
            (run / name).write_text("old")
        vasp = VASP(potcars=folder, command=FAKE, directory=run, restart=restart)
        vasp.compute(copper)
        assert (run / "WAVECAR").exists() is restart
        assert (run / "CHGCAR").exists() is restart


@pytest.mark.filterwarnings("ignore:the minimization stopped at max_steps")
def test_a_minimization_with_vasp(tmp_path):
    # copper with one atom off its site
    system = build_crystal("fcc", 3.615, elements="Cu", repeat=(2, 2, 2))
    moved = system["positions"].copy()
    moved[0] += [0.15, -0.1, 0.05]
    system = system.with_columns(positions=moved)
    vasp = VASP(
        potcars=potcars(tmp_path / "pp", "Cu"), command=FAKE, directory=tmp_path
    )
    # the same first ten steps as with the potential itself
    relaxed = minimize(system, vasp, max_force=0.01, max_steps=10)
    reference = minimize(system, EAM.zhou(["Cu"]), max_force=0.01, max_steps=10)
    assert relaxed.steps == reference.steps == 10
    np.testing.assert_allclose(
        relaxed.system["positions"], reference.system["positions"], atol=1e-5
    )
    assert relaxed.energy == pytest.approx(reference.energy, abs=1e-7)


def test_failures(tmp_path):
    folder = potcars(tmp_path / "pp", "Cu")
    copper = build_crystal("fcc", 3.6, elements="Cu", repeat=(2, 2, 2))
    run = tmp_path / "run"
    for tag, message in (
        ("FAKE_FAIL", "exit status 3: VERY BAD NEWS"),
        ("FAKE_UNCONVERGED", "no result"),
        ("FAKE_SILENT", "no result"),
    ):
        vasp = VASP({tag: 1}, potcars=folder, command=FAKE, directory=run)
        with pytest.raises(CalculationFailed, match=message):
            vasp.compute(copper)
    with pytest.raises(InvalidParameter, match="no POTCAR for Ni"):
        VASP(potcars=folder, command=FAKE, directory=run).compute(alloy())
    with pytest.raises(InvalidParameter, match="no POTCARs"):
        VASP(potcars=None, command=FAKE, directory=run).compute(copper)
    with pytest.raises(MissingProperty, match="element column"):
        VASP(potcars=folder, command=FAKE, directory=run).compute(
            mdapy.System(copper["positions"], box=copper.box)
        )
    with pytest.raises(InvalidParameter, match="atomic_energies"):
        VASP(potcars=folder, command=FAKE, directory=run).compute(
            copper, ("atomic_energies",)
        )


def test_invalid_parameters():
    with pytest.raises(InvalidParameter, match="ISIF, NSW"):
        VASP({"nsw": 10, "ISIF": 3})
    with pytest.raises(InvalidParameter, match="three integers"):
        VASP(kpoints=(3, 3))
    with pytest.raises(InvalidParameter, match="three integers"):
        VASP(kpoints=(3.0, 3.0, 3.0))
    with pytest.raises(InvalidParameter, match="at least 1"):
        VASP(kpoints=(3, 0, 3))


@pytest.mark.parametrize(
    "tag, given, written",
    [
        ("MAGMOM", [5, -1, 4, -2], "5 4 -1 -2"),
        ("magmom", "2*5.0 2*-1", "5.0 -1 5.0 -1"),
        ("MAGMOM", ["2*5", 4, -2], "5 4 5 -2"),
        ("MAGMOM", np.arange(12).reshape(4, 3), "0 1 2 6 7 8 3 4 5 9 10 11"),
        ("M_CONSTR", "3*0 1 2 3 6*1.5", "0 0 0 1.5 1.5 1.5 1 2 3 1.5 1.5 1.5"),
        ("EFOR", list(range(12)), "0 1 2 6 7 8 3 4 5 9 10 11"),
    ],
)
def test_values_of_each_atom_follow_the_atoms(tmp_path, tag, given, written):
    """The POSCAR holds the atoms of an element together: the moments too."""
    folder = potcars(tmp_path / "pp", "Fe", "Ni")
    system = mdapy.System(
        [[0, 0, 0], [1.8, 1.8, 0], [3.6, 0, 0], [5.4, 1.8, 0]],
        mdapy.Box([7.2, 3.6, 3.6]),
        elements=["Fe", "Ni", "Fe", "Ni"],
    )

    def incar(system, value):
        vasp = VASP({tag: value}, potcars=folder, directory=tmp_path, command="false")
        with pytest.raises(CalculationFailed):  # the files are what counts here
            vasp.compute(system)
        return (tmp_path / "INCAR").read_text().splitlines()[0]

    assert incar(system, given) == f"{tag.upper()} = {written}"
    # in the order of the POSCAR already: as given
    grouped = system.gather([0, 2, 1, 3])
    assert incar(grouped, "4*1 # all") == f"{tag.upper()} = 4*1 # all"
    vasp = VASP({tag: "4*1 # all"}, potcars=folder, directory=tmp_path)
    with pytest.raises(InvalidParameter, match="must be numbers"):
        vasp.compute(system)
    vasp = VASP({tag: [1, 2, 3]}, potcars=folder, directory=tmp_path)
    with pytest.raises(InvalidParameter, match="has 3 values for 4 atoms"):
        vasp.compute(system)


def test_tags_of_atoms_and_of_vectors_in_a_left_handed_box(tmp_path):
    """b and c are swapped in the POSCAR: values along x, y and z only follow
    their atoms, those along the lattice vectors follow the vectors."""
    folder = potcars(tmp_path / "pp", "Fe", "Ni")
    system = mdapy.System(
        [[0, 0, 0], [1, 2, 3], [2, 1, 5]],
        mdapy.Box([[0, 4, 0], [5, 0, 0], [0, 0, 6]]),
        elements=["Fe", "Ni", "Fe"],
    )
    vectors = np.arange(9.0).reshape(3, 3)

    def run(system, **tags):
        vasp = VASP(tags, potcars=folder, directory=tmp_path, command="false")
        with pytest.raises(CalculationFailed):  # the files are what counts here
            vasp.compute(system)
        lines = (tmp_path / "INCAR").read_text().splitlines()
        return mdapy.io.read(tmp_path / "POSCAR"), dict(x.split(" = ") for x in lines)

    tags = {
        "EFOR": vectors,
        "M_CONSTR": vectors,
        "MAGMOM": [1, 2, 3],
        "SAXIS": [0, 1, 2],
        "DIPOL": "2*0.1 0.3",
        "QSPIRAL": [0, 0.25, 0.5],
        "IDIPOL": 3,
        "NGY": 40,
        "NGZ": 48,
        "NKREDZ": 2,
    }
    written, incar = run(system, **tags)
    order = [0, 2, 1]
    np.testing.assert_allclose(
        written.box.matrix, system.box.matrix[[0, 2, 1]], atol=1e-12
    )
    # the same places in space, so that vectors along x, y and z stay as they are
    np.testing.assert_allclose(
        written["positions"], system["positions"][order], atol=1e-12
    )
    for tag in ("EFOR", "M_CONSTR"):
        values = np.array(incar[tag].split(), dtype=float).reshape(3, 3)
        np.testing.assert_array_equal(values, vectors[order])
    assert incar["MAGMOM"] == "1 3 2"
    assert incar["SAXIS"] == "0 1 2"
    assert incar["DIPOL"] == "0.1 0.3 0.1"
    assert incar["QSPIRAL"] == "0 0.5 0.25"
    assert incar["IDIPOL"] == "2"
    assert (incar["NGY"], incar["NGZ"]) == ("48", "40")
    assert incar["NKREDY"] == "2" and "NKREDZ" not in incar
    assert run(system, IDIPOL=4)[1]["IDIPOL"] == "4"
    # nothing changes in a right-handed box
    right = system.with_box(mdapy.Box([4, 5, 6]))
    incar = run(right, IDIPOL=3, QSPIRAL=[0, 0.25, 0.5], NGY=40)[1]
    assert (incar["IDIPOL"], incar["QSPIRAL"], incar["NGY"]) == (
        "3",
        "0 0.25 0.5",
        "40",
    )
    for wrong, message in (([0, 1], "needs 3 values"), ("a b c", "must be numbers")):
        vasp = VASP({"DIPOL": wrong}, potcars=folder, directory=tmp_path)
        with pytest.raises(InvalidParameter, match=message):
            vasp.compute(system)


def test_the_mesh_follows_the_lattice_vectors_of_a_left_handed_box(tmp_path):
    """The POSCAR of a left-handed box has b and c exchanged, and so the mesh."""
    folder = potcars(tmp_path / "pp", "Cu")
    copper = build_crystal("fcc", 3.6, elements="Cu", repeat=(2, 2, 3))
    turned = copper.with_box(mdapy.Box(copper.box.matrix[[1, 0, 2]]))
    results = {}
    for name, system in (("right", copper), ("left", turned)):
        run = tmp_path / name
        vasp = VASP(kpoints=(4, 3, 2), potcars=folder, command=FAKE, directory=run)
        results[name] = vasp.compute(system)
        mesh = (run / "KPOINTS").read_text().splitlines()[3]
        assert mesh == ("4 3 2" if name == "right" else "4 2 3")
        written = mdapy.io.read(run / "POSCAR").box.matrix
        assert np.linalg.det(written) > 0
    assert results["left"].energy == pytest.approx(results["right"].energy, abs=1e-8)
