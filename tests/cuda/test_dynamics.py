"""Molecular dynamics on the GPU against MDAPY's own dynamics on the
processor, the same equations: in double precision the same trajectories to
rounding, in every ensemble; in mixed precision the energy kept as well.
Skipped without the GPU part of MDAPY or a device."""

import ctypes

import numpy as np
import pytest
from simulation import kept_momentum
from simulation.two_temperature_cases import Before, filled_run, flying, in_parts, slab

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import EAM, LennardJones, _gpu
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.simulation import MolecularDynamics, _electrons
from mdapy.simulation.controls import TwoTemperature

cuda = _gpu.module()
if cuda is None:
    pytest.skip("no GPU part of MDAPY", allow_module_level=True)
try:
    cuda.device_name()
except RuntimeError:
    pytest.skip("no CUDA device", allow_module_level=True)


def crystal(repeat=6, tilt=0.0, seed=0):
    system = build_crystal("fcc", 3.6, elements="Cu", repeat=(repeat,) * 3)
    matrix = system.box.matrix.copy()
    matrix[1, 0] += tilt * matrix[0, 0]
    system = system.with_box(mdapy.Box(matrix, pbc=True), scale_positions=True)
    rng = np.random.default_rng(seed)
    kinds = rng.choice(["Cu", "Ni"], len(system))
    return system.with_columns(element=list(kinds))


def run(system, potential, steps, **options):
    with MolecularDynamics(system, potential, timestep=0.002) as md:
        md.velocities(600, seed=1)
        md.run(steps, thermo=steps // 4, **options)
        return md.system, md.thermo


RUNS = [
    {"ensemble": "nve"},
    {"ensemble": "nvt", "temperature": (300, 500)},
    {"ensemble": "npt", "temperature": 300, "pressure": 1.0},
    {
        "ensemble": "npt",
        "temperature": 300,
        "pressure": (0.0, 2.0),
        "barostat": "aniso",
    },
    {"ensemble": "nph", "pressure": 0.5, "barostat": "tri"},
]


@pytest.mark.parametrize("options", RUNS)
def test_the_runs_of_the_processor_in_double_precision(options):
    system = crystal(tilt=0.2 if options.get("barostat") == "tri" else 0.0)
    cpu = EAM.zhou(["Cu", "Ni"])
    gpu = EAM.zhou(["Cu", "Ni"], device="cuda", precision="double")
    a, ta = run(system, gpu, 200, **options)
    b, tb = run(system, cpu, 200, **options)
    np.testing.assert_allclose(a.box.matrix, b.box.matrix, rtol=0, atol=1e-8)
    d = a["positions"] - b["positions"]
    d -= np.round(d @ np.linalg.inv(b.box.matrix)) @ b.box.matrix
    assert np.abs(d).max() < 1e-7
    np.testing.assert_allclose(a["velocities"], b["velocities"], rtol=0, atol=1e-6)
    np.testing.assert_array_equal(a["image"], b["image"])
    for column in ("temperature", "potential_energy", "pressure", "volume"):
        np.testing.assert_allclose(ta[column], tb[column], rtol=1e-8, atol=1e-8)


def test_stillinger_weber_runs_as_on_the_processor(tmp_path):
    """The terms of each atom kept with it, which leaves the totals."""
    from mdapy.calculators import StillingerWeber

    from calculators.potential_files import write_sw

    path = write_sw(tmp_path / "SiGe.sw", ("Si", "Ge"))
    system = build_crystal("diamond", 5.43, elements="Si", repeat=(4, 4, 4))
    rng = np.random.default_rng(0)
    system = system.with_columns(element=list(rng.choice(["Si", "Ge"], len(system))))
    options = {"ensemble": "npt", "temperature": 600, "pressure": 0.0}
    a, ta = run(
        system, StillingerWeber(path, device="cuda", precision="double"), 200, **options
    )
    b, tb = run(system, StillingerWeber(path), 200, **options)
    np.testing.assert_allclose(a.box.matrix, b.box.matrix, atol=1e-8)
    d = a["positions"] - b["positions"]
    d -= np.round(d @ np.linalg.inv(b.box.matrix)) @ b.box.matrix
    assert np.abs(d).max() < 1e-7
    for column in ("temperature", "potential_energy", "pressure"):
        np.testing.assert_allclose(ta[column], tb[column], rtol=1e-8, atol=1e-8)


def test_tersoff_runs_as_on_the_processor(tmp_path):
    """The terms of each atom kept with it, which leaves the totals."""
    from mdapy.calculators import Tersoff

    from calculators.potential_files import write_tersoff

    path = write_tersoff(tmp_path / "SiC.tersoff", ("Si", "C"))
    system = build_crystal("diamond", 5.43, elements="Si", repeat=(4, 4, 4))
    rng = np.random.default_rng(0)
    system = system.with_columns(
        element=list(rng.choice(["Si", "C"], len(system), p=[0.8, 0.2]))
    )
    options = {"ensemble": "npt", "temperature": 600, "pressure": 0.0}
    a, ta = run(
        system, Tersoff(path, device="cuda", precision="double"), 100, **options
    )
    b, tb = run(system, Tersoff(path), 100, **options)
    np.testing.assert_allclose(a.box.matrix, b.box.matrix, atol=1e-8)
    d = a["positions"] - b["positions"]
    d -= np.round(d @ np.linalg.inv(b.box.matrix)) @ b.box.matrix
    assert np.abs(d).max() < 1e-7
    for column in ("temperature", "potential_energy", "pressure"):
        np.testing.assert_allclose(ta[column], tb[column], rtol=1e-8, atol=1e-8)


def test_meam_runs_as_on_the_processor(tmp_path):
    """Screening beyond rc, the shares of each centre kept with it."""
    from mdapy.calculators import MEAM

    from calculators.meam_files import CASES, write_library, write_parameters
    from calculators.test_meam import crystal as meam_crystal

    names, lines, structure, a = CASES["silicon and carbon, dia, screening beyond rc"]
    library = write_library(tmp_path / "library.meam")
    parameters = write_parameters(tmp_path / "x.meam", lines)
    cpu = MEAM(library, names, parameters)
    gpu = MEAM(library, names, parameters, device="cuda", precision="double")
    repeat = int(np.ceil((2 * (cpu.cutoff + 1.0) + 1.0) / a)) + 1
    system = meam_crystal(
        structure, a, cpu.elements, repeat=repeat, jitter=0.05, seed=3
    )
    options = {"ensemble": "npt", "temperature": 300, "pressure": 0.0}
    x, tx = run(system, gpu, 100, **options)
    y, ty = run(system, cpu, 100, **options)
    np.testing.assert_allclose(x.box.matrix, y.box.matrix, atol=1e-8)
    d = x["positions"] - y["positions"]
    d -= np.round(d @ np.linalg.inv(y.box.matrix)) @ y.box.matrix
    assert np.abs(d).max() < 1e-7
    for column in ("temperature", "potential_energy", "pressure"):
        np.testing.assert_allclose(tx[column], ty[column], rtol=1e-8, atol=1e-8)


def test_nep_runs_as_on_the_processor(tmp_path):
    """The derivatives of each atom's energy, its virial from its neighbors'."""
    from mdapy.calculators import NEP

    from calculators.nep_files import write_nep

    path = write_nep(tmp_path / "nep.txt", zbl="universal")
    system = crystal(repeat=3)
    options = {"ensemble": "nvt", "temperature": 600}
    x, tx = run(system, NEP(path, device="cuda", precision="double"), 100, **options)
    y, ty = run(system, NEP(path), 100, **options)
    d = x["positions"] - y["positions"]
    d -= np.round(d @ np.linalg.inv(y.box.matrix)) @ y.box.matrix
    assert np.abs(d).max() < 1e-7
    for column in ("temperature", "potential_energy", "pressure"):
        np.testing.assert_allclose(tx[column], ty[column], rtol=1e-8, atol=1e-8)


def test_mirap_runs_as_on_the_processor():
    """The model of the system's elements, its experts merged for them."""
    from mdapy.calculators import MIRAP

    from calculators.test_mirap import FILES

    path = FILES / "experts.txt"
    system = build_crystal("fcc", 3.56, elements="Cr", repeat=(3, 3, 3))
    kinds = np.random.default_rng(0).choice(["Cr", "Ni"], len(system))
    system = system.with_columns(element=list(kinds))
    options = {"ensemble": "nvt", "temperature": 600}
    x, tx = run(system, MIRAP(path, device="cuda", precision="double"), 100, **options)
    y, ty = run(system, MIRAP(path), 100, **options)
    d = x["positions"] - y["positions"]
    d -= np.round(d @ np.linalg.inv(y.box.matrix)) @ y.box.matrix
    assert np.abs(d).max() < 1e-7
    for column in ("temperature", "potential_energy", "pressure"):
        np.testing.assert_allclose(tx[column], ty[column], rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("precision", ["mixed", "double"])
@pytest.mark.parametrize("kind", ["eam", "nep", "mirap"])
def test_runs_that_share_a_potential_are_those_with_their_own(
    tmp_path, kind, precision
):
    """Three runs of other sizes and temperatures, a few steps of each in turn:
    to the last bit what each gives with a potential that it has alone."""
    from mdapy.calculators import MIRAP, NEP

    from calculators.nep_files import write_nep
    from calculators.test_mirap import FILES

    options = {"device": "cuda", "precision": precision}
    path = write_nep(tmp_path / "nep.txt", zbl="universal")
    make = {
        "eam": lambda: EAM.zhou(["Cu", "Ni"], **options),
        "nep": lambda: NEP(path, **options),
        "mirap": lambda: MIRAP(FILES / "experts.txt", **options),
    }[kind]
    settings = [
        {"ensemble": "nvt", "thermostat": "langevin", "seed": 5},
        {"ensemble": "npt", "pressure": 0.0},
        {"ensemble": "nvt"},
    ]

    def frames(k, potential):
        system = crystal(5 - k, seed=k)
        if kind == "mirap":
            names = system.table["element"].replace("Cu", "Cr")
            system = system.with_columns(element=names)
        md = MolecularDynamics(system, potential, timestep=0.002)
        md.velocities(600 + 200 * k, seed=k + 1)
        read = md.iterate(60, save_every=7, thermo=3, temperature=600 + 200 * k,
                          **settings[k])  # fmt: skip
        return md, read

    alone = []
    for k in range(3):
        md, read = frames(k, make())
        for _ in read:
            pass
        alone.append(md)
    shared = make()
    runs = [frames(k, shared) for k in range(3)]
    left = [read for _, read in runs]
    while left:
        left = [read for read in left if next(read, None) is not None]
    for (a, _), b in zip(runs, alone):
        for column in ("positions", "velocities"):
            np.testing.assert_array_equal(a.system[column], b.system[column])
        assert a.thermo.equals(b.thermo)


def test_parallel_tempering_as_on_the_processor():
    """The same exchanges, and the same atoms to rounding."""
    from mdapy.simulation import ParallelTempering

    done = []
    for device in ("cpu", "cuda"):
        more = {} if device == "cpu" else {"precision": "double"}
        potential = EAM.zhou(["Cu", "Ni"], device=device, **more)
        pt = ParallelTempering(crystal(3), potential, [600, 630, 660, 700],
                               timestep=0.002, seed=2)  # fmt: skip
        pt.run(100, exchange_every=5, ensemble="npt", pressure=0.0, thermo=20)
        done.append((pt, pt.systems))
    (a, xa), (b, xb) = done
    assert a.exchanges.equals(b.exchanges) and a.exchanges["accepted"].sum() > 5
    assert a.thermo["replica"].equals(b.thermo["replica"])
    for x, y in zip(xa, xb):
        np.testing.assert_allclose(x.box.matrix, y.box.matrix, atol=1e-8)
        d = x["positions"] - y["positions"]
        d -= np.round(d @ np.linalg.inv(y.box.matrix)) @ y.box.matrix
        assert np.abs(d).max() < 1e-7


def test_mixed_precision_keeps_the_energy():
    system = crystal(repeat=8)
    gpu = EAM.zhou(["Cu", "Ni"], device="cuda")
    with MolecularDynamics(system, gpu, timestep=0.002) as md:
        md.velocities(600, seed=1)
        md.run(5000, thermo=500)
        total = md.thermo["total_energy"].to_numpy()
    # eV per atom over 10 ps, after the first record: from the perfect
    # crystal, where no force acts, the error of the time step moves the
    # energy by 5e-5 in both precisions
    assert np.ptp(total[1:]) / len(system) < 1e-5
    assert abs(total[0] - total[1:].mean()) / len(system) < 1e-4
    cpu = EAM.zhou(["Cu", "Ni"])
    a, _ = run(system, gpu, 40)
    b, _ = run(system, cpu, 40)
    d = a["positions"] - b["positions"]
    d -= np.round(d @ np.linalg.inv(b.box.matrix)) @ b.box.matrix
    assert np.abs(d).max() < 1e-4


def test_langevin_dynamics_holds_the_temperature_and_repeats():
    system = crystal()
    gpu = EAM.zhou(["Cu", "Ni"], device="cuda")
    options = {
        "ensemble": "nvt",
        "temperature": 400,
        "thermostat": "langevin",
        "seed": 7,
    }
    with MolecularDynamics(system, gpu, timestep=0.002) as md:
        md.velocities(400, seed=1)
        md.run(2000, thermo=10, **options)
        temperature = md.thermo["temperature"].to_numpy()[50:]
        first = md.system
    assert temperature.mean() == pytest.approx(400, rel=0.03)
    second, _ = run(system, gpu, 2000, **options)
    with MolecularDynamics(system, gpu, timestep=0.002) as md:
        md.velocities(400, seed=1)
        md.run(2000, thermo=10, **options)
        np.testing.assert_array_equal(md.system["positions"], first["positions"])


def test_frames_of_iterate_and_a_cluster():
    """iterate on the GPU, and atoms in a box periodic in no direction."""
    system = crystal()
    gpu = EAM.zhou(["Cu", "Ni"], device="cuda", precision="double")
    with MolecularDynamics(system, gpu, timestep=0.002) as md:
        md.velocities(300, seed=1)
        frames = list(md.iterate(100, save_every=50, ensemble="nvt", temperature=300))
    assert [f.info["timestep"] for f in frames] == [0, 50, 100]
    cluster = crystal(repeat=4).with_box(
        mdapy.Box(40.0, origin=(-12.0, -12.0, -12.0), pbc=False)
    )
    a, _ = run(cluster, gpu, 100, ensemble="nvt", temperature=300)
    b, _ = run(cluster, EAM.zhou(["Cu", "Ni"]), 100, ensemble="nvt", temperature=300)
    assert np.abs(a["positions"] - b["positions"]).max() < 1e-7


def held(system):
    """The crystal turned, so that the frame of the dynamics is not the
    system's, with atoms held along all, one or two of its axes."""
    c, s = np.cos(0.3), np.sin(0.3)
    q = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array(
        [[1, 0, 0], [0, c, -s], [0, s, c]]
    )
    turned = system.with_box(
        mdapy.Box(system.box.matrix @ q.T, pbc=True), scale_positions=True
    )
    movable = np.ones((len(system), 3), dtype=bool)
    movable[:100] = False
    movable[100:300, 0] = False
    movable[300:400, 1:] = False
    return turned.with_columns(movable=movable)


@pytest.mark.parametrize(
    "options",
    [
        {"ensemble": "nvt", "temperature": 300},
        {"ensemble": "npt", "temperature": 300, "pressure": 1.0, "barostat": "tri"},
    ],
)
def test_held_atoms_as_on_the_processor(options):
    system = held(crystal(tilt=0.2))
    gpu = EAM.zhou(["Cu", "Ni"], device="cuda", precision="double")
    a, ta = run(system, gpu, 200, **options)
    b, tb = run(system, EAM.zhou(["Cu", "Ni"]), 200, **options)
    np.testing.assert_allclose(a.box.matrix, b.box.matrix, rtol=0, atol=1e-8)
    # held atoms on a face of the turned box may wrap to either face
    d = a["positions"] - b["positions"]
    d -= np.round(d @ np.linalg.inv(a.box.matrix)) @ a.box.matrix
    assert np.abs(d).max() < 1e-7
    np.testing.assert_allclose(a["velocities"], b["velocities"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(ta["temperature"], tb["temperature"], rtol=1e-8)
    assert np.abs(a["velocities"][~system["movable"]]).max() < 1e-12


@pytest.mark.parametrize("precision", ["mixed", "double"])
def test_held_atoms_stay(precision):
    """Held atoms keep still along their held directions, also under a
    Langevin thermostat, whose noise the GPU draws."""
    system = held(crystal())
    gpu = EAM.zhou(["Cu", "Ni"], device="cuda", precision=precision)
    options = {"ensemble": "nvt", "temperature": 300, "thermostat": "langevin"}
    with MolecularDynamics(system, gpu, timestep=0.002) as md:
        md.velocities(600, seed=1)
        md.run(500, seed=2, **options)
        a = md.system
    still = ~system["movable"]
    assert np.abs(a["velocities"][still]).max() < 1e-12
    unwrapped = a["positions"] + a["image"] @ a.box.matrix
    np.testing.assert_allclose(unwrapped[still], system["positions"][still], atol=1e-9)
    assert np.abs(a["velocities"][~still]).max() > 1.0


def test_errors():
    gpu = EAM.zhou(["Cu", "Ni"], device="cuda")
    with pytest.raises(InvalidParameter, match="thicker than the cutoff and the skin"):
        run(crystal(repeat=1), gpu, 10)
    # two atoms on one site
    lj = LennardJones({"Cu": (0.4, 2.3), "Ni": (0.5, 2.2)}, 5.0, device="cuda")
    system = crystal()
    positions = system["positions"].copy()
    positions[1] = positions[0]
    with pytest.raises(CalculationFailed, match="not finite"):
        run(system.with_columns(positions=positions), lj, 20)


def walls(seed=0):
    """A shaken crystal with its bottom, top and middle layers."""
    system = crystal(seed=seed)
    rng = np.random.default_rng(seed)
    system = system.with_columns(
        positions=system["positions"] + rng.normal(0, 0.03, (len(system), 3))
    )
    z = system.box.to_fractional(system["positions"])[:, 2]
    return system, z < 0.2, z > 0.8, (z > 0.45) & (z < 0.55)


def test_controls_as_on_the_processor():
    from mdapy.simulation.controls import AddForce, Hold, Move

    system, bottom, top, middle = walls()
    controls = [
        Hold(bottom, directions="xz"),
        Move(top, (0.4, -0.2, 0.1), name="top"),
        AddForce(middle, (0.0, 0.05, 0.02)),
    ]
    out = []
    for potential in (
        EAM.zhou(["Cu", "Ni"], device="cuda", precision="double"),
        EAM.zhou(["Cu", "Ni"]),
    ):
        with MolecularDynamics(system, potential, timestep=0.002) as md:
            md.velocities(300, seed=1)
            md.run(200, ensemble="nvt", temperature=300, thermo=50, controls=controls)
            out.append((md.system, md.thermo))
    (a, ta), (b, tb) = out
    d = a["positions"] - b["positions"]
    d -= np.round(d @ np.linalg.inv(a.box.matrix)) @ a.box.matrix
    assert np.abs(d).max() < 1e-7
    np.testing.assert_allclose(a["velocities"], b["velocities"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(ta["temperature"], tb["temperature"], rtol=1e-8)
    np.testing.assert_allclose(
        np.stack(ta["top_force"]), np.stack(tb["top_force"]), rtol=0, atol=1e-6
    )


@pytest.mark.parametrize("precision", ["mixed", "double"])
def test_heat_baths(precision):
    """A hot and a cold bath: the energy changes by the heat they gave, and a
    seed gives the same run."""
    from mdapy.simulation.controls import Hold, Langevin

    system, bottom, top, middle = walls()
    potential = EAM.zhou(["Cu", "Ni"], device="cuda", precision=precision)
    runs = []
    for _ in range(2):
        with MolecularDynamics(system, potential, timestep=0.002) as md:
            md.velocities(300, seed=1)
            md.run(
                2000,
                thermo=100,
                controls=[
                    Langevin(bottom, 600.0, damping=0.1, seed=3, name="hot"),
                    Langevin(top, 100.0, damping=0.1, seed=4, name="cold"),
                    Hold(middle, directions="z"),
                ],
            )
            runs.append((md.thermo, md.system))
    thermo, end = runs[0]
    energy = thermo["total_energy"].to_numpy()
    heat = thermo["hot_energy"].to_numpy() + thermo["cold_energy"].to_numpy()
    assert thermo["hot_energy"][-1] > 5.0 and thermo["cold_energy"][-1] < -5.0
    assert np.abs(energy - energy[0] - heat).max() < 0.05
    np.testing.assert_array_equal(runs[1][1]["velocities"], end["velocities"])
    assert np.abs(end["velocities"][middle, 2]).max() < 1e-12


def test_deformation_as_on_the_processor():
    """A box stretched, compressed and sheared on the GPU, then with a
    barostat on the lengths left: the runs of the processor."""
    from mdapy.simulation.controls import Deform

    system, *_ = walls()
    out = []
    for potential in (
        EAM.zhou(["Cu", "Ni"], device="cuda", precision="double"),
        EAM.zhou(["Cu", "Ni"]),
    ):
        with MolecularDynamics(system, potential, timestep=0.002) as md:
            md.velocities(300, seed=1)
            md.run(
                200,
                ensemble="nvt",
                temperature=300,
                thermo=50,
                controls=Deform(xx=0.2, zz=-0.1, xy=0.3),
            )
            md.run(
                100,
                ensemble="npt",
                temperature=300,
                pressure=0.0,
                barostat="aniso",
                controls=Deform(yy=0.2, kind="true"),
            )
            out.append((md.system, md.thermo))
    (a, ta), (b, tb) = out
    np.testing.assert_allclose(a.box.matrix, b.box.matrix, rtol=0, atol=1e-9)
    d = a["positions"] - b["positions"]
    d -= np.round(d @ np.linalg.inv(a.box.matrix)) @ a.box.matrix
    assert np.abs(d).max() < 1e-7
    np.testing.assert_allclose(a["velocities"], b["velocities"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(ta["temperature"], tb["temperature"], rtol=1e-8)
    np.testing.assert_allclose(
        np.stack(ta["stress"]), np.stack(tb["stress"]), rtol=0, atol=1e-6
    )


def test_adaptive_timestep_as_on_the_processor():
    """The time step of a fast atom on the GPU: the steps and the runs of
    the processor."""
    from mdapy.simulation.controls import AdaptiveTimestep

    system = crystal()
    velocities = np.zeros((len(system), 3))
    velocities[7] = (300.0, -150.0, 80.0)
    system = system.with_columns(velocities=velocities)
    out = []
    for potential in (
        EAM.zhou(["Cu", "Ni"], device="cuda", precision="double"),
        EAM.zhou(["Cu", "Ni"]),
    ):
        with MolecularDynamics(system, potential, timestep=0.002) as md:
            md.run(200, thermo=20, controls=AdaptiveTimestep(0.04, every=2))
            out.append((md.system, md.thermo))
    (a, ta), (b, tb) = out
    np.testing.assert_allclose(ta["time"], tb["time"], rtol=1e-9)
    assert ta["time"][-1] < 0.3  # shorter steps than 0.002 ps
    d = a["positions"] - b["positions"]
    d -= np.round(d @ np.linalg.inv(a.box.matrix)) @ a.box.matrix
    assert np.abs(d).max() < 1e-7
    np.testing.assert_allclose(a["velocities"], b["velocities"], rtol=0, atol=1e-6)


def test_the_step_of_the_fastest_atom():
    """By its velocity, by its force and by both, and for atoms at rest."""
    from mdapy.simulation._integrator import _FTM2V, _step_limit

    rng = np.random.default_rng(2)
    n = 500
    masses = rng.uniform(1.0, 200.0, n)
    atoms = _gpu.cuda().Atoms(n)
    atoms.set_masses(masses)
    for speed, force in ((1.0, 1.0), (50.0, 1e-3), (1e-3, 80.0), (30.0, 40.0),
                         (0.0, 0.0)):  # fmt: skip
        v, f = speed * rng.normal(size=(n, 3)), force * rng.normal(size=(n, 3))
        v[:7] = 0.0
        f[3:11] = 0.0
        atoms.set_velocities(v)
        atoms.set_forces(f)
        expected = _step_limit(v, f, masses, 0.05)
        assert atoms.step_limit(0.05, _FTM2V) == pytest.approx(expected, rel=1e-13)


@pytest.mark.parametrize("target", ["ufm", "springs", "gas"])
def test_a_switch_as_on_the_processor(target):
    """A Switch on the GPU to the Uhlenbeck-Ford model (one kind of atom, its
    cutoff the longer), to springs and to nothing: the runs and the
    differences of the energies of the processor."""
    from mdapy.calculators import Springs, UhlenbeckFord
    from mdapy.simulation.controls import Switch

    system = crystal()
    out = []
    for device in ("cuda", "cpu"):
        if target == "ufm":
            other = UhlenbeckFord(
                (0.5, 1.5),
                7.0,
                device=device,
                **({"precision": "double"} if device == "cuda" else {}),
            )
        elif target == "springs":
            other = Springs(system["positions"], 1.5)
        else:
            other = None
        options = {"precision": "double"} if device == "cuda" else {}
        potential = EAM.zhou(["Cu", "Ni"], device=device, **options)
        with MolecularDynamics(system, potential, timestep=0.002) as md:
            md.velocities(300.0, seed=1)
            md.run(200, thermo=50, controls=Switch(other, name="s"))
            out.append((md.system, md.thermo))
    (a, ta), (b, tb) = out
    d = a["positions"] - b["positions"]
    d -= np.round(d @ np.linalg.inv(a.box.matrix)) @ a.box.matrix
    assert np.abs(d).max() < 1e-7
    np.testing.assert_allclose(a["velocities"], b["velocities"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(ta["s_difference"], tb["s_difference"], rtol=1e-8)
    np.testing.assert_allclose(
        ta["potential_energy"], tb["potential_energy"], rtol=1e-9
    )


@pytest.mark.parametrize("precision", ["mixed", "double"])
def test_the_kept_momentum(precision):
    """The noise keeps the momentum: to the rounding in double precision; in
    mixed precision the forces of single precision move it a little, far less
    than the noise does without it."""
    system = crystal()
    potential = EAM.zhou(["Cu", "Ni"], device="cuda", precision=precision)
    momenta = []
    for keep in (True, False):
        with MolecularDynamics(system, potential, timestep=0.002) as md:
            md.velocities(300.0, seed=1)
            md.run(
                500,
                ensemble="nvt",
                temperature=300.0,
                thermostat="langevin",
                keep_momentum=keep,
                seed=3,
            )
            end = md.system
        masses = mdapy.elements.atomic_masses(list(end["element"]))
        momenta.append(np.abs(masses @ end["velocities"]).max())
    kept, free = momenta
    assert kept < (1e-8 if precision == "double" else 1e-3 * free)


@pytest.mark.parametrize("halves", [False, True])
def test_the_kept_momentum_leaves_the_equilibrium(halves):
    """The noise of atoms of unequal masses keeps the covariance of their
    velocities at zero momentum, in one call and in the two that the processes
    of a split run make."""
    kept_momentum.check(kept_momentum.on_device(cuda, halves))


def test_the_free_energy_of_a_solid():
    """Frenkel-Ladd on the GPU: the solid of the processor, within the noise
    of short switchings."""
    from mdapy.properties.thermodynamics import free_energy

    system = build_crystal("fcc", 3.6, elements="Cu", repeat=(6, 6, 6))
    options = dict(
        pressure=None, timestep=0.002, equilibration=2.0, switching=10.0, seed=2
    )
    gpu = free_energy(
        system, EAM.zhou(["Cu"], device="cuda", precision="double"), 300.0, **options
    )
    cpu = free_energy(system, EAM.zhou(["Cu"]), 300.0, **options)
    assert gpu.free_energy[0] == pytest.approx(cpu.free_energy[0], abs=1e-3)
    assert abs(gpu.dissipation[0]) < 2e-3


def test_hnemd_as_on_the_processor():
    """The field of HNEMD on the GPU: the driven run and the heat flux of the
    processor in double precision; in mixed precision the work of the field
    is still the change of the energy."""
    from mdapy.simulation._controls import _HeatField

    system = crystal()
    field = np.array([0.01, -0.004, 0.002])
    out = []
    for potential in (
        EAM.zhou(["Cu", "Ni"], device="cuda", precision="double"),
        EAM.zhou(["Cu", "Ni"]),
    ):
        with MolecularDynamics(system, potential, timestep=0.002) as md:
            md.velocities(300.0, seed=1)
            md.run(200, thermo=20, controls=_HeatField(field))
            out.append((md.system, md.thermo))
    (a, ta), (b, tb) = out
    np.testing.assert_allclose(a["velocities"], b["velocities"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        np.stack(ta["heat_flux"]), np.stack(tb["heat_flux"]), rtol=1e-7, atol=1e-9
    )
    mixed = EAM.zhou(["Cu", "Ni"], device="cuda", precision="mixed")
    with MolecularDynamics(system, mixed, timestep=0.001) as md:
        md.velocities(300.0, seed=1)
        md.run(400, thermo=1, controls=_HeatField(field * 3))
        thermo = md.thermo
    energy = thermo["total_energy"].to_numpy()
    power = np.stack(thermo["heat_flux"].to_numpy()) @ (field * 3)
    work = np.concatenate([[0.0], np.cumsum(0.5 * (power[1:] + power[:-1]) * 0.001)])
    assert abs((energy - energy[0] - work)[-1]) < 0.05 * abs(energy[-1] - energy[0])


def test_hnemd_of_stillinger_weber_as_on_the_processor(tmp_path):
    """The field on the GPU with Stillinger-Weber, whose energies and virials
    of the heat flux are those of compute_heat: the driven run and the heat
    flux of the processor in double precision; in mixed precision the work of
    the field is still the change of the energy."""
    from mdapy.calculators import StillingerWeber
    from mdapy.simulation._controls import _HeatField

    from calculators.potential_files import write_sw

    path = write_sw(tmp_path / "Si.sw", ("Si",))
    system = build_crystal("diamond", 5.43, elements="Si", repeat=5)
    field = np.array([0.05, -0.025, 0.0125])
    out = []
    for potential in (
        StillingerWeber(path, device="cuda", precision="double"),
        StillingerWeber(path),
    ):
        with MolecularDynamics(system, potential, timestep=0.0005) as md:
            md.velocities(600.0, seed=1)
            md.run(400, thermo=20, controls=_HeatField(field))
            out.append((md.system, md.thermo))
    (a, ta), (b, tb) = out
    np.testing.assert_allclose(a["velocities"], b["velocities"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        np.stack(ta["heat_flux"]), np.stack(tb["heat_flux"]), rtol=1e-7, atol=1e-8
    )
    mixed = StillingerWeber(path, device="cuda", precision="mixed")
    with MolecularDynamics(system, mixed, timestep=0.0005) as md:
        md.velocities(600.0, seed=1)
        md.run(600, thermo=1, controls=_HeatField(field))
        thermo = md.thermo
    energy = thermo["total_energy"].to_numpy()
    power = np.stack(thermo["heat_flux"].to_numpy()) @ field
    work = np.concatenate([[0.0], np.cumsum(0.5 * (power[1:] + power[:-1]) * 0.0005)])
    assert abs((energy - energy[0] - work)[-1]) < 0.05 * abs(energy[-1] - energy[0])


def test_hnemd_with_the_energies_carried_as_on_the_processor():
    """The field with the energies each atom carries, in a hot argon fluid:
    on the GPU in double precision the run and the heat flux of the processor;
    in mixed precision the work of the field is still the change of the
    energy."""
    from mdapy.simulation._controls import _HeatField

    crystal = build_crystal("fcc", 5.6, elements="Ar", repeat=6)
    with MolecularDynamics(
        crystal, LennardJones({"Ar": (0.0104, 3.405)}, 8.5, shift=True), timestep=0.002
    ) as md:
        md.velocities(300.0, seed=1)
        md.run(1000, ensemble="nvt", temperature=150.0)
        system = md.system
    field = np.array([0.02, -0.01, 0.005])
    out = []
    for options in ({"device": "cuda", "precision": "double"}, {}):
        potential = LennardJones({"Ar": (0.0104, 3.405)}, 8.5, shift=True, **options)
        with MolecularDynamics(system, potential, timestep=0.002) as md:
            md.run(500, thermo=10, controls=_HeatField(field, convective=True))
            out.append((md.system, md.thermo))
    (a, ta), (b, tb) = out
    np.testing.assert_allclose(a["velocities"], b["velocities"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        np.stack(ta["heat_flux"]), np.stack(tb["heat_flux"]), rtol=1e-7, atol=1e-7
    )
    mixed = LennardJones(
        {"Ar": (0.0104, 3.405)}, 8.5, shift=True, device="cuda", precision="mixed"
    )
    with MolecularDynamics(system, mixed, timestep=0.002) as md:
        md.run(1000, thermo=1, controls=_HeatField(field, convective=True))
        thermo = md.thermo
    energy = thermo["total_energy"].to_numpy()
    power = np.stack(thermo["heat_flux"].to_numpy()) @ field
    work = np.concatenate([[0.0], np.cumsum(0.5 * (power[1:] + power[:-1]) * 0.002)])
    assert abs((energy - energy[0] - work)[-1]) < 0.02 * abs(energy[-1] - energy[0])


@pytest.mark.parametrize("precision", ["mixed", "double"])
def test_nemd(precision):
    """Two baths on the GPU drive heat through solid argon: its conductivity
    of the order of that of argon, the gradient set by the baths."""
    from mdapy.calculators import LennardJones
    from mdapy.properties.transport import nemd

    argon = LennardJones(
        {"Ar": (0.0104, 3.405)}, 8.5, shift=True, device="cuda", precision=precision
    )
    result = nemd(
        build_crystal("fcc", 5.28, elements="Ar", repeat=(4, 4, 16)),
        argon,
        40.0,
        difference=10.0,
        timestep=0.004,
        equilibration=2000,
        relaxation=10000,
        production=40000,
        every=50,
    )
    assert 0.2 < result.kappa < 2.0
    assert result.temperatures[10] > result.temperatures[0] + 5.0


@pytest.mark.parametrize("precision", ["mixed", "double"])
def test_walls(precision):
    """A crystal open along z thrown against a still wall, then pushed by a
    piston, on the GPU: the runs of the processor in double precision, the
    atoms kept on their side of the walls in both."""
    from mdapy.simulation.controls import Wall

    system = crystal()
    system = system.with_box(mdapy.Box(system.box.matrix, pbc=(True, True, False)))
    rng = np.random.default_rng(1)
    system = system.with_columns(
        velocities=rng.normal(0, 2.0, (len(system), 3)) + np.array([0.0, 0.0, -5.0])
    )
    top = float(system["positions"][:, 2].max())
    mirrors = [Wall(position=-0.5), Wall(side="high", position=top + 0.5)]
    out = []
    for potential in (
        EAM.zhou(["Cu", "Ni"], device="cuda", precision=precision),
        EAM.zhou(["Cu", "Ni"]),
    ):
        with MolecularDynamics(system, potential, timestep=0.002) as md:
            md.run(200, thermo=50, controls=mirrors)
            z = md.system["positions"][:, 2]
            assert z.min() > -0.5 and z.max() < top + 0.5
            md.run(200, thermo=50, controls=Wall(position=-1.0, velocity=10.0))
            assert md.system["positions"][:, 2].min() > 3.0
            out.append((md.system, md.thermo))
    if precision == "mixed":
        return
    (a, ta), (b, tb) = out
    d = a["positions"] - b["positions"]
    d[:, :2] -= (
        np.round(d[:, :2] / np.diag(a.box.matrix)[:2]) * np.diag(a.box.matrix)[:2]
    )
    assert np.abs(d).max() < 1e-7
    np.testing.assert_allclose(a["velocities"], b["velocities"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(ta["temperature"], tb["temperature"], rtol=1e-8)


@pytest.mark.parametrize("precision", ["mixed", "double"])
def test_nphug(precision):
    """The Hugoniostat along z on the GPU: the run of the processor in double
    precision; in mixed precision the box compressed to the pressure."""
    system = crystal()
    out = []
    for potential in (
        EAM.zhou(["Cu", "Ni"], device="cuda", precision=precision),
        EAM.zhou(["Cu", "Ni"]),
    ):
        with MolecularDynamics(system, potential, timestep=0.002) as md:
            md.velocities(300, seed=1)
            md.run(
                1000,
                ensemble="nphug",
                pressure=20.0,
                barostat="z",
                thermo=50,
                thermostat_damping=0.1,
                barostat_damping=0.5,
            )
            out.append((md.system, md.thermo))
    (a, ta), (b, tb) = out
    late = -np.stack(ta["stress"].to_numpy())[10:, 2]
    assert late.mean() == pytest.approx(20.0, abs=1.5)
    assert a.box.matrix[2, 2] < 0.97 * system.box.matrix[2, 2]
    if precision == "mixed":
        return
    np.testing.assert_allclose(a.box.matrix, b.box.matrix, rtol=0, atol=1e-9)
    d = a["positions"] - b["positions"]
    d -= np.round(d @ np.linalg.inv(a.box.matrix)) @ a.box.matrix
    assert np.abs(d).max() < 1e-7
    np.testing.assert_allclose(a["velocities"], b["velocities"], rtol=0, atol=1e-6)
    for column in ("hugoniot", "shock_velocity", "particle_velocity"):
        np.testing.assert_allclose(ta[column], tb[column], rtol=1e-7, atol=1e-6)


@pytest.mark.parametrize("precision", ["mixed", "double"])
def test_msst(precision):
    """The multiscale shock technique on the GPU: the run of the processor
    in double precision; in mixed precision the length of the box along the
    shock that of the processor's run, its chaos aside."""
    system = crystal()
    out = []
    for potential in (
        EAM.zhou(["Cu", "Ni"], device="cuda", precision=precision),
        EAM.zhou(["Cu", "Ni"]),
    ):
        with MolecularDynamics(system, potential, timestep=0.001) as md:
            md.velocities(600, seed=1)
            md.run(
                1000,
                ensemble="msst",
                barostat="z",
                shock_velocity=50.0,
                msst={"mu": 1.0},
                thermo=50,
            )
            out.append((md.system, md.thermo))
    (a, ta), (b, tb) = out
    assert abs(b.box.matrix[2, 2] - system.box.matrix[2, 2]) > 0.05  # it moves
    assert a.box.matrix[2, 2] == pytest.approx(b.box.matrix[2, 2], rel=0.02)
    if precision == "mixed":
        return
    np.testing.assert_allclose(a.box.matrix, b.box.matrix, rtol=0, atol=1e-9)
    d = a["positions"] - b["positions"]
    d -= np.round(d @ np.linalg.inv(a.box.matrix)) @ a.box.matrix
    assert np.abs(d).max() < 1e-7
    np.testing.assert_allclose(a["velocities"], b["velocities"], rtol=0, atol=1e-6)
    for column in ("hugoniot", "rayleigh", "particle_velocity", "msst_energy"):
        np.testing.assert_allclose(ta[column], tb[column], rtol=1e-7, atol=1e-6)


@pytest.mark.parametrize("precision", ["mixed", "double"])
def test_indenters(precision):
    """A sphere pressed into a crystal open along z, and a plane holding up
    its bottom, on the GPU: the run of the processor in double precision; in
    mixed precision the force on the sphere that of the processor's run, its
    chaos aside."""
    from mdapy.simulation.controls import Indenter

    system = crystal()
    system = system.with_box(mdapy.Box(system.box.matrix, pbc=(True, True, False)))
    top = float(system["positions"][:, 2].max())
    middle = system.box.matrix[0, 0] / 2
    controls = [
        Indenter(center=(middle, middle, top + 9.0), radius=10.0,
                 velocity=(0.0, 0.0, -2.0), name="tip"),
        Indenter("plane", axis="z", position=0.5, side="low", name="floor"),
    ]  # fmt: skip
    out = []
    for potential in (
        EAM.zhou(["Cu", "Ni"], device="cuda", precision=precision),
        EAM.zhou(["Cu", "Ni"]),
    ):
        with MolecularDynamics(system, potential, timestep=0.002) as md:
            md.velocities(300, seed=1)
            md.run(500, thermo=50, controls=controls)
            out.append((md.system, md.thermo))
    (a, ta), (b, tb) = out
    force = np.stack(tb["tip_force"].to_numpy())
    assert force[:, 2].max() > 1.0  # it presses
    np.testing.assert_allclose(
        np.stack(ta["tip_force"].to_numpy())[:, 2].max(), force[:, 2].max(), rtol=0.05
    )
    if precision == "mixed":
        return
    d = a["positions"] - b["positions"]
    d -= np.round(d @ np.linalg.inv(a.box.matrix)) * np.array([1, 1, 0]) @ a.box.matrix
    assert np.abs(d).max() < 1e-7
    np.testing.assert_allclose(a["velocities"], b["velocities"], rtol=0, atol=1e-6)
    for name in ("tip", "floor"):
        np.testing.assert_allclose(
            np.stack(ta[f"{name}_force"].to_numpy()),
            np.stack(tb[f"{name}_force"].to_numpy()),
            rtol=0,
            atol=1e-6,
        )


def test_the_noise_of_successive_steps_is_independent():
    """The random kicks of the Langevin thermostat, of its form that keeps
    the momentum and of a bath, at two successive steps: unit Gaussians, no
    component of one correlated with one of the other, as the canonical
    ensemble needs. A stream that moves on by fewer numbers than a step draws
    repeats a component of the step before in the next."""
    n = 50000
    atoms = cuda.Atoms(n)
    atoms.set_species(np.zeros(n, dtype=np.int32))
    atoms.set_positions(np.zeros((n, 3)))
    atoms.set_masses(np.ones(n))
    atoms.set_groups(np.ones(n, dtype=np.int32))

    def kicks(draw):
        out = []
        for counter in (0, 1):
            atoms.set_velocities(np.zeros((n, 3)))
            draw(counter)
            out.append(atoms.velocities())
        return out

    for draw in (
        lambda counter: atoms.langevin(0.0, 1.0, 1.0, 7, counter),
        lambda counter: atoms.langevin(0.0, 1.0, 1.0, 7, counter, True),
        lambda counter: atoms.bath(0, 0.0, 1.0, 1.0, 7, counter),
    ):
        first, second = kicks(draw)
        assert first.std() == pytest.approx(1.0, abs=0.01)
        correlations = np.corrcoef(first.T, second.T)[:3, 3:]
        assert np.abs(correlations).max() < 0.02


@pytest.mark.parametrize("keep_momentum", [False, True])
def test_the_noise_of_the_processor_and_the_gpu_is_the_same(keep_momentum):
    """Both draw the noise of each atom from its index and the step with the
    same counter-based generator (core/philox.h), whatever order the GPU keeps
    its atoms in: Langevin dynamics and Langevin baths run alike, in double
    precision to the rounding of their functions."""
    from mdapy.simulation.controls import Langevin

    system = crystal()
    cpu = EAM.zhou(["Cu", "Ni"])
    gpu = EAM.zhou(["Cu", "Ni"], device="cuda", precision="double")
    z = system["positions"][:, 2]
    bottom, top = z < z.min() + 4.0, z > z.max() - 4.0
    runs = []
    for potential in (gpu, cpu):
        with MolecularDynamics(system, potential, timestep=0.002) as md:
            md.velocities(400, seed=1)
            md.run(
                200, ensemble="nvt", temperature=400, thermostat="langevin", seed=7,
                keep_momentum=keep_momentum,
            )  # fmt: skip
            md.run(
                200, ensemble="nve",
                controls=[Langevin(bottom, 600.0, damping=0.1, seed=3),
                          Langevin(top, 100.0, damping=0.1, seed=4)],
            )  # fmt: skip
            runs.append(md.system)
    a, b = runs
    np.testing.assert_allclose(a["positions"], b["positions"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(a["velocities"], b["velocities"], rtol=0, atol=1e-8)


def parts_of_a_run(case):
    """The options of a part of a run with noise of seeds that are given."""
    from mdapy.simulation.controls import Langevin, TwoTemperature

    def options(system, part):
        third = np.arange(len(system)) % 3
        return {
            "langevin": {"ensemble": "nvt", "temperature": 400,
                         "thermostat": "langevin", "seed": 7},
            "langevin momentum": {"ensemble": "nvt", "temperature": 400,
                                  "thermostat": "langevin", "seed": 7,
                                  "keep_momentum": True},
            # two baths of one seed, each on its atoms, and one of another
            "baths": {"controls": [Langevin(third == 0, 600.0, damping=0.1, seed=3),
                                   Langevin(third == 1, 200.0, damping=0.1, seed=3),
                                   Langevin(third == 2, 400.0, damping=0.2, seed=4)]},
            # the grid of the first part goes on in the second
            "two-temperature": {"controls": [TwoTemperature(
                (2, 2, 2), 3e4, 50.0, 1e17, seed=11,
                temperature=None if part else 1500.0)]},
        }[case]  # fmt: skip

    return options


@pytest.mark.parametrize(
    "case", ["langevin", "langevin momentum", "baths", "two-temperature"]
)
def test_the_noise_of_a_seed_goes_on_over_the_runs(tmp_path, case):
    """The random numbers of a seed are one sequence over the runs: a run
    in two parts on the GPU is the run, and so is one whose second part
    stopped and was finished from its restart file, to the rounding of the
    forces of lists built again; the noise started again in the second part
    would leave them apart by the size of the velocities."""
    system = crystal()
    gpu = EAM.zhou(["Cu", "Ni"], device="cuda", precision="double")
    options = parts_of_a_run(case)

    def alike(md, whole):
        a = md.system
        d = (a["positions"] - whole["positions"]) @ np.linalg.inv(whole.box.matrix)
        d = (d - np.round(d)) @ whole.box.matrix
        assert np.abs(d).max() < 1e-8
        np.testing.assert_allclose(
            a["velocities"], whole["velocities"], rtol=0, atol=1e-8
        )

    with MolecularDynamics(system, gpu, timestep=0.002) as md:
        md.velocities(400, seed=1)
        md.run(100, **options(system, 0))
        whole, grid = md.system, md.electron_temperatures
    path = tmp_path / "gpu.restart"
    with MolecularDynamics(system, gpu, timestep=0.002) as md:
        md.velocities(400, seed=1)
        md.run(40, **options(system, 0))
        md.run(60, **options(system, 1))
        alike(md, whole)
        if grid is not None:
            np.testing.assert_allclose(md.electron_temperatures, grid, rtol=1e-9)
    with MolecularDynamics(system, gpu, timestep=0.002) as md:
        md.velocities(400, seed=1)
        md.run(40, **options(system, 0))
        frames = md.iterate(
            60, save_every=30, restart=path, restart_every=30, **options(system, 1)
        )
        for frame in frames:
            if frame.info["timestep"] == 100:
                break
        frames.close()
    again = MolecularDynamics.load(path, gpu)
    assert again.step == 70
    again.resume()
    alike(again, whole)
    # and the run of the processor in parts, of the same numbers
    with MolecularDynamics(system, EAM.zhou(["Cu", "Ni"]), timestep=0.002) as md:
        md.velocities(400, seed=1)
        md.run(40, **options(system, 0))
        md.run(60, **options(system, 1))
        d = (md.system["positions"] - whole["positions"]) @ np.linalg.inv(
            whole.box.matrix
        )
        assert np.abs((d - np.round(d)) @ whole.box.matrix).max() < 1e-7


def test_a_run_on_the_gpu_finished_from_its_restart(tmp_path):
    """The run that stopped and the run that did not, on the GPU, with a
    Langevin thermostat, then baths and a deformation: alike to the rounding
    of forces summed in other orders."""
    from mdapy.simulation.controls import Deform, Langevin

    system = crystal()
    gpu = EAM.zhou(["Cu", "Ni"], device="cuda", precision="double")
    z = system["positions"][:, 2]
    bath = z < z.min() + 4.0
    options = {
        "ensemble": "nve", "thermo": 20,
        "controls": [Langevin(bath, 600.0, damping=0.1, seed=3), Deform(xx=1e-3)],
    }  # fmt: skip
    with MolecularDynamics(system, gpu, timestep=0.002) as md:
        md.velocities(400, seed=1)
        md.run(100, **options)
        whole = md.system
    path = tmp_path / "gpu.restart"
    with MolecularDynamics(system, gpu, timestep=0.002) as md:
        md.velocities(400, seed=1)
        frames = md.iterate(
            100, save_every=50, restart=path, restart_every=50, **options
        )
        for frame in frames:
            if frame.info["timestep"] == 100:
                break
        frames.close()
    again = MolecularDynamics.load(path, gpu)
    assert again.step == 50
    again.resume()
    np.testing.assert_allclose(again.system["positions"], whole["positions"], atol=1e-8)
    # the boxes each atom crossed before the restart and after
    np.testing.assert_array_equal(again.system["image"], whole["image"])
    np.testing.assert_allclose(
        again.system["velocities"], whole["velocities"], atol=1e-8
    )
    np.testing.assert_allclose(again.system.box.matrix, whole.box.matrix, atol=1e-10)


@pytest.mark.parametrize("precision", ["double", "mixed"])
def test_electronic_stopping_as_on_the_processor(precision):
    """Atoms of a few hundred eV slowed by the electrons in a group with a
    Langevin bath and the watched forces of a moved layer on the GPU: in
    double precision the run of the processor, the energy lost to the
    electrons that of the processor in mixed precision too, to the chaos of
    a short cascade; the atom of a table too short stops the run."""
    from mdapy.simulation.controls import ElectronicStopping, Langevin, Move

    system = crystal(8)
    z = system["positions"][:, 2]
    bottom, top = z < z.min() + 2.0, z > z.max() - 2.0
    v = np.zeros((len(system), 3))
    v[[40, 900, 1500]] = [
        [250.0, 90.0, -40.0],
        [-120.0, 180.0, 70.0],
        [50.0, -60.0, 220.0],
    ]
    system = system.with_columns(velocities=v)
    energies = np.geomspace(1.0, 3000.0, 50)
    stopping = ElectronicStopping(
        {"Cu": (energies, 0.15 * np.sqrt(energies)),
         "Ni": (energies, 0.12 * np.sqrt(energies))},
        min_energy=10.0, mask=~bottom,
    )  # fmt: skip
    controls = [Move(bottom, (0.0, 0.0, 0.0), name="base"),
                Langevin(top, 300.0, damping=0.1, seed=3), stopping]  # fmt: skip
    out = []
    for potential in (
        EAM.zhou(["Cu", "Ni"], device="cuda", precision=precision),
        EAM.zhou(["Cu", "Ni"]),
    ):
        with MolecularDynamics(system, potential, timestep=0.0005) as md:
            md.run(200, thermo=50, controls=controls)
            out.append((md.system, md.thermo))
    (a, ta), (b, tb) = out
    lost = tb["electronic_loss"].to_numpy()
    assert lost[-1] > 1.0
    rtol = 1e-9 if precision == "double" else 1e-3
    np.testing.assert_allclose(ta["electronic_loss"].to_numpy(), lost, rtol=rtol)
    if precision == "double":
        d = (a["positions"] - b["positions"]) @ np.linalg.inv(a.box.matrix)
        d = (d - np.round(d)) @ a.box.matrix
        assert np.abs(d).max() < 1e-7
        np.testing.assert_allclose(a["velocities"], b["velocities"], rtol=0, atol=1e-6)
    short = ElectronicStopping({"Cu": (energies[:5], energies[:5]),
                                "Ni": (energies[:5], energies[:5])})  # fmt: skip
    with MolecularDynamics(system, EAM.zhou(["Cu", "Ni"], device="cuda"),
                           timestep=0.0005) as md:  # fmt: skip
        with pytest.raises(CalculationFailed, match="faster than the stopping table"):
            md.run(5, controls=[short])


@pytest.mark.parametrize("precision", ["double", "mixed"])
def test_two_temperature_as_on_the_processor(precision):
    """Copper-nickel heated in its upper half by hot electrons on a grid, a
    few fast atoms slowed into their cells, on the GPU: in double precision
    the run of the processor to the rounding, the grid to the fixed point of
    the device's sums; in mixed precision the grid of the processor to the
    rounding of the forces."""
    from mdapy.simulation.controls import ElectronicStopping

    system = crystal(8)
    v = np.zeros((len(system), 3))
    v[[40, 900, 1500]] = [
        [250.0, 90.0, -40.0],
        [-120.0, 180.0, 70.0],
        [50.0, -60.0, 220.0],
    ]
    system = system.with_columns(velocities=v)
    energies = np.geomspace(1.0, 3000.0, 50)
    stopping = ElectronicStopping(
        {"Cu": (energies, 0.15 * np.sqrt(energies)),
         "Ni": (energies, 0.12 * np.sqrt(energies))},
        min_energy=10.0,
    )  # fmt: skip
    upper = system["positions"][:, 2] > system.box.matrix[2, 2] / 2
    hot = np.where(np.indices((2, 2, 2))[2] >= 1, 3000.0, 600.0)
    electrons = TwoTemperature((2, 2, 2), 3e5, 100.0, 5e17, temperature=hot,
                               mask=upper, seed=11)  # fmt: skip
    out = []
    for potential in (
        EAM.zhou(["Cu", "Ni"], device="cuda", precision=precision),
        EAM.zhou(["Cu", "Ni"]),
    ):
        with MolecularDynamics(system, potential, timestep=0.0005) as md:
            md.run(200, thermo=50, controls=[stopping, electrons])
            out.append((md.system, md.thermo, md.electron_temperatures))
    (a, ta, ga), (b, tb, gb) = out
    assert tb["electronic_loss"][-1] > 1.0 and np.ptp(gb) < 0.1 * np.ptp(hot)
    if precision == "double":
        np.testing.assert_allclose(ga, gb, rtol=1e-9)
        for name in ("electron_energy", "electronic_loss", "total_energy"):
            np.testing.assert_allclose(
                ta[name].to_numpy(), tb[name].to_numpy(), rtol=1e-9
            )
        d = (a["positions"] - b["positions"]) @ np.linalg.inv(a.box.matrix)
        d = (d - np.round(d)) @ a.box.matrix
        assert np.abs(d).max() < 1e-7
        np.testing.assert_allclose(a["velocities"], b["velocities"], rtol=0, atol=1e-6)
    else:
        np.testing.assert_allclose(ga, gb, rtol=1e-4)


def test_two_temperature_with_a_table_of_the_coupling():
    """A coupling that changes with the temperature of the electrons, on the
    GPU: a flat table steps as its number bit for bit; with a coupling ten
    times larger at 3000 K than at 300 K, cells from 500 to 4000 K and no
    conduction, the run of the processor to the rounding, and the atoms and
    the electrons keep their energy together."""
    system = crystal(8)
    start = np.linspace(500.0, 4000.0, 8).reshape(2, 2, 2)
    steep = ([300.0, 3000.0], [2e16, 2e17])

    def run_with(coupling, device):
        electrons = TwoTemperature((2, 2, 2), 3e5, 0.0, coupling, temperature=start,
                                   seed=11)  # fmt: skip
        potential = EAM.zhou(["Cu", "Ni"], device=device, precision="double")
        with MolecularDynamics(system, potential, timestep=0.001) as md:
            md.velocities(300, seed=1)
            md.run(200, thermo=20, controls=[electrons])
            return md.system, md.thermo, md.electron_temperatures

    a, ta, ga = run_with(1e17, "cuda")
    b, tb, gb = run_with(([200.0, 900.0, 6000.0], [1e17] * 3), "cuda")
    np.testing.assert_array_equal(b["positions"], a["positions"])
    np.testing.assert_array_equal(b["velocities"], a["velocities"])
    np.testing.assert_array_equal(gb, ga)
    np.testing.assert_array_equal(
        tb["electron_energy"].to_numpy(), ta["electron_energy"].to_numpy()
    )
    a, ta, ga = run_with(steep, "cuda")
    b, tb, gb = run_with(steep, "cpu")
    assert np.ptp(gb) > 1000.0 and gb.mean() < start.mean() - 50.0
    np.testing.assert_allclose(ga, gb, rtol=1e-9)
    for name in ("electron_energy", "total_energy"):
        np.testing.assert_allclose(ta[name].to_numpy(), tb[name].to_numpy(), rtol=1e-9)
    d = (a["positions"] - b["positions"]) @ np.linalg.inv(a.box.matrix)
    d = (d - np.round(d)) @ a.box.matrix
    assert np.abs(d).max() < 1e-7
    np.testing.assert_allclose(a["velocities"], b["velocities"], rtol=0, atol=1e-6)
    # atoms that do not interact, whose energy changes by the electrons alone:
    # the two together keep their energy to the fixed point of the sums
    rng = np.random.default_rng(3)
    sites = np.stack(np.meshgrid(*[np.arange(8)] * 3, indexing="ij"), -1).reshape(-1, 3)
    gas = mdapy.System((sites + 0.5) * 10.0, mdapy.Box([80.0] * 3), elements="Ar")
    gas = gas.with_columns(velocities=rng.normal(size=(512, 3)) * 2.5)
    hot = np.array([400.0, 6000.0])[:, None, None] * np.ones((2, 2, 2))
    electrons = TwoTemperature((2, 2, 2), 3e4, 0.0, steep, temperature=hot, seed=4)
    argon = LennardJones({"Ar": (0.0, 3.405)}, 2.0, device="cuda")
    with MolecularDynamics(gas, argon, timestep=0.002) as md:
        md.run(200, controls=[electrons], thermo=10)
        t = md.thermo
    total = t["total_energy"].to_numpy() + t["electron_energy"].to_numpy()
    assert t["kinetic_energy"][-1] > 2 * t["kinetic_energy"][0]
    np.testing.assert_allclose(total, total[0], rtol=0, atol=1e-9)


@pytest.mark.parametrize("kind", ["numbers", "tables", "mask", "stopping"])
def test_two_temperature_in_a_filled_box_as_before(monkeypatch, kind):
    """Copper in every cell on the GPU: the run of the electrons of 2.4.0a1,
    bit for bit."""
    a, ga, ta = filled_run(kind, "cuda")
    monkeypatch.setattr(_electrons, "Electrons", Before)
    b, gb, tb = filled_run(kind, "cuda")
    np.testing.assert_array_equal(a["positions"], b["positions"])
    np.testing.assert_array_equal(a["velocities"], b["velocities"])
    np.testing.assert_array_equal(ga, gb)
    for name in ("electron_temperature", "electron_energy", "total_energy"):
        np.testing.assert_array_equal(ta[name].to_numpy(), tb[name].to_numpy())


def test_two_temperature_with_vacuum_keeps_the_energy():
    """Two slabs of gas that fly through each other on the GPU, cells that
    gain and lose their electrons many times: the same cells hold electrons
    as on the processor, those of a tenth of the atoms, with the same energy,
    and the atoms and the electrons keep theirs together."""
    held, counts, _, t = flying("cuda", 1e16)
    assert (held[1:] & ~held[:-1]).sum() >= 10 and (~held[1:] & held[:-1]).sum() >= 10
    np.testing.assert_array_equal(held, counts >= 10)
    electrons = t["electron_energy"].to_numpy()
    total = t["total_energy"].to_numpy() + electrons
    np.testing.assert_allclose(total, total[0], rtol=0, atol=1e-7)
    host, _, _, th = flying("cpu", 1e16)
    np.testing.assert_array_equal(held, host)
    np.testing.assert_allclose(electrons, th["electron_energy"].to_numpy(), rtol=1e-8)


@pytest.mark.parametrize("masked", [False, True])
def test_two_temperature_with_vacuum_in_parts_is_the_run(masked):
    """With one seed three runs on the GPU are the one run, cells gaining and
    losing their electrons on the way, and the run of the processor."""
    a, ga, _ = in_parts("cuda", masked, [200])
    b, gb, held = in_parts("cuda", masked, [70, 30, 100])
    changed = np.diff(np.array(held).astype(int), axis=0)
    assert (changed == 1).any() and (changed == -1).any()
    np.testing.assert_allclose(b["velocities"], a["velocities"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(gb, ga, rtol=1e-9)
    c, gc, _ = in_parts("cpu", masked, [200])
    np.testing.assert_allclose(c["velocities"], a["velocities"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(gc, ga, rtol=1e-8)


def test_two_temperature_of_a_part_of_a_film():
    """The atoms of a part of a film coupled on the GPU: the density of the
    material sets their rate, from the numbers of the atoms and of those of
    the group in each cell, and the run is that of the processor."""
    system, _ = slab(1000, (30.0, 30.0, 100.0), [(5.0, 45.0)], 300.0, seed=3)
    lower = system["positions"][:, 2] < 20.0
    out = []
    for device in ("cuda", "cpu"):
        argon = LennardJones({"Ar": (0.0, 3.405)}, 2.0, device=device)
        electrons = TwoTemperature((2, 1, 10), 4e5, 20.0, 2e17, temperature=3000.0,
                                   mask=lower, seed=5)  # fmt: skip
        with MolecularDynamics(system, argon, timestep=0.002) as md:
            md.run(200, controls=[electrons], thermo=20)
            out.append((md.system, md.thermo, md.electron_temperatures))
    (a, ta, ga), (b, tb, gb) = out
    assert (
        np.isnan(gb).any() and tb["kinetic_energy"][-1] > 1.2 * tb["kinetic_energy"][0]
    )
    np.testing.assert_allclose(ga, gb, rtol=1e-8)
    np.testing.assert_allclose(
        ta["electron_energy"].to_numpy(), tb["electron_energy"].to_numpy(), rtol=1e-9
    )
    np.testing.assert_allclose(a["velocities"], b["velocities"], rtol=0, atol=1e-6)


def test_overlay_as_on_the_processor():
    """EAM and ZBL added together on the GPU in a knock-on run: in double
    precision the run of the processor."""
    from mdapy.calculators import ZBL, Overlay

    system = crystal(8)
    v = np.zeros((len(system), 3))
    v[40] = [300.0, 120.0, -60.0]
    system = system.with_columns(velocities=v)
    out = []
    for device in ("cuda", "cpu"):
        overlay = Overlay([EAM.zhou(["Cu", "Ni"], device=device, precision="double"),
                           ZBL(["Cu", "Ni"], 1.0, 2.0, device=device,
                               precision="double")])  # fmt: skip
        with MolecularDynamics(system, overlay, timestep=0.0005) as md:
            md.run(200, thermo=50)
            out.append((md.system, md.thermo))
    (a, ta), (b, tb) = out
    d = (a["positions"] - b["positions"]) @ np.linalg.inv(a.box.matrix)
    d = (d - np.round(d)) @ a.box.matrix
    assert np.abs(d).max() < 1e-7
    np.testing.assert_allclose(
        ta["potential_energy"], tb["potential_energy"], rtol=1e-9
    )


def test_a_full_gpu_is_a_memory_error_that_says_so():
    # what is free is taken outside MDAPY, as by another program on the GPU
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError:
        pytest.skip("no driver of CUDA to take the memory with")
    system = crystal(40)
    potential = EAM.zhou(["Cu", "Ni"], device="cuda")
    run(crystal(), potential, 4, ensemble="nve")  # the device is in use
    held, size = [], 2**36
    try:
        while size >= 2**20:
            block = ctypes.c_uint64()
            if driver.cuMemAlloc_v2(ctypes.byref(block), ctypes.c_size_t(size)):
                size //= 2
            else:
                held.append(block)
        # with nothing left the kernels themselves fail, or the first array
        with pytest.raises(MemoryError, match=r"ran out of memory.* free.*Fewer atoms"):
            run(system, potential, 4, ensemble="nve")
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        while free.value < 2**25:  # enough for the kernels but not for the lists
            driver.cuMemFree_v2(held.pop())
            assert driver.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)) == 0
        said = r"ran out of memory: .* MiB were asked for, and .* are free.*Fewer atoms"
        with pytest.raises(MemoryError, match=said):
            run(system, potential, 4, ensemble="nve")
        with pytest.raises(MemoryError, match=said):
            potential.compute(system, ("forces",))
    finally:
        for block in held:
            driver.cuMemFree_v2(block)
    run(system, potential, 4, ensemble="nve")  # and with the memory back, it runs


def test_the_default_supercell_of_thermal_phonons_on_the_gpu():
    # that of the processor, a cube of 3 a, 10.8 Å: twice the cutoff thick,
    # thinner than twice the cutoff and the skin of the dynamics' list
    from mdapy.properties.phonons import primitive_cell, thermal_phonons

    potential = LennardJones({"Cu": (0.4, 2.3)}, 5.0, device="cuda")
    cell = primitive_cell(build_crystal("fcc", 3.615, elements="Cu"))
    result = thermal_phonons(cell, potential, 50.0, pressure=None, timestep=0.002,
                             equilibration=0.1, production=0.4, num_frames=8)  # fmt: skip
    s = np.asarray(result.supercell) @ cell.box.matrix
    areas = np.linalg.norm(np.cross(s[[1, 2, 0]], s[[2, 0, 1]]), axis=1)
    assert 2 * 5.0 < np.min(abs(np.linalg.det(s)) / areas) < 2 * (5.0 + 1.0)
    assert round(abs(np.linalg.det(result.supercell))) == 108
