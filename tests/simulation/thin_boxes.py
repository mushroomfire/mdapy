# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The dynamics on the GPU in boxes thinner than the cutoff and the skin, where
the potentials compute in a supercell on the device: what the tests ask of the
stand-in for the GPU (test_thin_box_dynamics.py) and of a GPU
(tests/cuda/test_thin_box_dynamics.py). The reference is the processor, whose
lists take any box."""

import numpy as np

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import (
    EAM,
    LennardJones,
    Morse,
    Overlay,
    SpinHamiltonian,
    Springs,
    UhlenbeckFord,
    _gpu,
)
from mdapy.simulation import MolecularDynamics
from mdapy.simulation._controls import _HeatField
from mdapy.simulation.controls import (
    AddForce,
    Deform,
    Deposit,
    ElectronicStopping,
    Hold,
    Langevin,
    Move,
    SpinLangevin,
    Switch,
    TwoTemperature,
)

ZHOU = ["Cu", "Ni"]


def cell(repeat=(1, 1, 1), tilt=0.0, a=3.6, pbc=(True, True, True), shake=0.05, seed=0):
    """fcc cells of copper and nickel, shaken, four atoms each: 3.6 Å thick
    each against the 6.7 Å and more of the potentials; an open side has room."""
    crystal = build_crystal("fcc", a, elements="Cu", repeat=repeat)
    matrix = crystal.box.matrix.copy()
    matrix[1, 0] += tilt * matrix[0, 0]
    matrix[2, 1] += 0.5 * tilt * matrix[1, 1]
    system = crystal.with_box(mdapy.Box(matrix), scale_positions=True)
    for k in range(3):
        if not pbc[k]:
            matrix[k] *= 1.0 + 8.0 / np.linalg.norm(matrix[k])
    rng = np.random.default_rng(seed)
    kinds = np.array(["Cu", "Ni"])[np.arange(len(system)) % 2]
    return system.with_box(mdapy.Box(matrix, pbc=pbc)).with_columns(
        positions=system["positions"] + rng.normal(0, shake, (len(system), 3)),
        element=list(rng.permutation(kinds)),
    )


def run(system, potential, steps, timestep=0.002, start=600.0, **options):
    """start: the temperature of the velocities drawn, None for those there are."""
    with MolecularDynamics(system, potential, timestep=timestep) as md:
        if start is not None:
            md.velocities(start, seed=1)
        md.run(steps, thermo=options.pop("thermo", steps // 4), **options)
        return md.system, md.thermo


def away(a, b):
    """The largest distance of an atom of a from that of b, through the box."""
    d = a["positions"] - b["positions"]
    s = d @ np.linalg.inv(b.box.matrix)
    return np.abs((s - np.round(s) * np.array(b.box.pbc)) @ b.box.matrix).max()


def same(one, other, atol=1e-7, columns=()):
    """The same run: the atoms, the box and the records."""
    (a, ta), (b, tb) = one, other
    np.testing.assert_allclose(a.box.matrix, b.box.matrix, rtol=0, atol=atol)
    assert away(a, b) < atol
    np.testing.assert_allclose(
        a["velocities"], b["velocities"], rtol=0, atol=10.0 * atol
    )
    for name in ("temperature", "potential_energy", "pressure", "volume", *columns):
        x, y = (np.stack(t[name].drop_nulls().to_numpy()) for t in (ta, tb))
        assert len(x) == len(y) > 0
        np.testing.assert_allclose(x, y, rtol=1e-7, atol=20.0 * atol, err_msg=name)


def both(system, on, steps, make=None, columns=(), atol=1e-7, **options):
    """The run on the device with the options on of its potential, and that
    of the processor, compared; the first given back."""
    make = make or (lambda **o: EAM.zhou(ZHOU, **o))
    first = run(system, make(**on), steps, **options)
    same(first, run(system, make(), steps, **options), atol, columns)
    return first


ENSEMBLES = {
    "nve": {"ensemble": "nve"},
    "nvt": {"ensemble": "nvt", "temperature": 300.0},
    "langevin": {
        "ensemble": "nvt",
        "temperature": 300.0,
        "thermostat": "langevin",
        "seed": 3,
    },
    "npt iso": {"ensemble": "npt", "temperature": 300.0, "pressure": 1.0},
    "npt aniso": {
        "ensemble": "npt",
        "temperature": 300.0,
        "pressure": (0.0, 2.0),
        "barostat": "aniso",
    },
    "npt tri": {
        "ensemble": "npt",
        "temperature": 300.0,
        "pressure": 1.0,
        "barostat": "tri",
    },
    "nph tri": {"ensemble": "nph", "pressure": 0.5, "barostat": "tri"},
}


def ensemble(on, name, steps):
    both(cell((1, 1, 2), tilt=0.2), on, steps, **ENSEMBLES[name])


def shock(on, name, steps):
    options = {
        "nphug": {"ensemble": "nphug", "pressure": 20.0, "barostat": "z",
                  "thermostat_damping": 0.1, "barostat_damping": 0.5},
        "msst": {"ensemble": "msst", "shock_velocity": 50.0,
                 "barostat": "z", "msst": {"mu": 1.0}},
    }[name]  # fmt: skip
    both(cell((1, 1, 2)), on, steps, timestep=0.001, **options)


def through_the_reach(on, steps):
    """A box that breathes about the cutoff and the skin: the potentials
    compute now with the atoms alone, now in a supercell, there and back."""
    system = cell((2, 2, 2), tilt=0.1, a=3.52, shake=0.0)
    reach = EAM.zhou(ZHOU).cutoff + _gpu.SKIN
    options = {"ensemble": "npt", "temperature": 300.0, "barostat": "tri",
               "pressure": 45.0, "barostat_damping": 0.1}  # fmt: skip
    out = []
    for potential in (EAM.zhou(ZHOU, **on), EAM.zhou(ZHOU)):
        with MolecularDynamics(system, potential, timestep=0.002) as md:
            md.velocities(600.0, seed=1)
            thin = [
                frame.box.thickness.min() <= reach
                for frame in md.iterate(steps, save_every=5, thermo=steps, **options)
            ]
            out.append((md.system, md.thermo))
    crossed = np.diff(np.array(thin, dtype=int))
    assert (crossed == 1).any() and (crossed == -1).any()
    same(*out)


def deformed(on, steps):
    """A box pulled until fewer copies do, pushed until more are needed."""
    for rate, a in ((0.8, 3.3), (-0.8, 3.5)):
        system = cell((1, 1, 2), a=a)
        copies = [
            _gpu.copies_for(box, EAM.zhou(ZHOU).cutoff + _gpu.SKIN)
            for box in (
                system.box,
                mdapy.Box(
                    system.box.matrix * (1.0 + rate * steps * 0.002 * np.eye(3)[0])
                ),
            )
        ]
        assert copies[0] != copies[1]
        both(system, on, steps, controls=[Deform(xx=rate)])


def partly_periodic(on, steps):
    for pbc in ((True, False, True), (False, False, True)):
        both(cell((1, 2, 1), pbc=pbc), on, steps, start=200.0)


def one_atom(on, steps):
    """One atom in its primitive cell, pulled and slanted."""
    near = 3.6 / np.sqrt(2.0)
    vectors = near * np.array([[1.0, 0.0, 0.0], [0.5, np.sqrt(0.75), 0.0],
                               [0.5, np.sqrt(1.0 / 12.0), np.sqrt(2.0 / 3.0)]])  # fmt: skip
    atom = mdapy.System(np.zeros((1, 3)), mdapy.Box(vectors)).with_columns(
        element=["Cu"], velocities=np.array([[3.0, -40.0, 5.0]])
    )
    a, _ = both(atom, on, steps, start=None, controls=[Deform(xx=0.3, xy=0.5)])
    assert a.box.volume > 1.02 * atom.box.volume


def controlled(on, steps):
    """Held, moved, pushed and bathed atoms."""
    system = cell((1, 1, 4))
    z = np.round(system["positions"][:, 2] / 1.8).astype(int)
    controls = [
        Hold(z == 0, directions="xz"),
        Move(z == 7, (0.4, -0.2, 0.1), name="top"),
        AddForce(z == 3, (0.0, 0.05, 0.02)),
        Langevin(z == 5, 600.0, damping=0.1, seed=3),
    ]
    both(system, on, steps, controls=controls)


def switched(on, target, steps):
    """A Switch to a potential of one kind of atom and a longer cutoff, to
    springs and to nothing."""
    system = cell((1, 1, 2))
    out = []
    for options in (on, {}):
        other = {
            "ufm": lambda: UhlenbeckFord((0.5, 1.5), 7.0, **options),
            "springs": lambda: Springs(system["positions"], 1.5),
            "gas": lambda: None,
        }[target]()
        potential = EAM.zhou(ZHOU, **options)
        out.append(run(system, potential, steps, controls=Switch(other, name="s")))
    same(*out, columns=("s_difference",))


def heat(on, steps):
    """The field of HNEMD and the heat flux, with the energies carried."""
    system = cell((1, 1, 3))
    for convective in (False, True):
        field = _HeatField(np.array([0.01, -0.004, 0.002]), convective=convective)
        both(system, on, steps, controls=field, columns=("heat_flux",))


def fast(system):
    """One atom of a few hundred eV."""
    v = np.zeros((len(system), 3))
    v[len(system) // 2] = [250.0, 90.0, -40.0]
    return system.with_columns(velocities=v)


def stopped(on, steps):
    """A fast atom slowed by the electrons where its neighbors are enough,
    and electrons on a grid that take what it loses."""
    energies = np.geomspace(1.0, 3000.0, 50)
    table = {e: (energies, k * np.sqrt(energies)) for e, k in (("Cu", 0.15), ("Ni", 0.12))}  # fmt: skip
    system = fast(cell((1, 2, 6)))
    z = system["positions"][:, 2]
    # 78 within the cutoff in the crystal, more than the box has atoms
    stopping = ElectronicStopping(
        table, min_energy=10.0, min_neighbors=60, mask=z > z.min() + 1.0
    )
    electrons = TwoTemperature((1, 1, 3), 3e5, 100.0, 5e17, temperature=1000.0, seed=11)
    for controls in ([stopping], [stopping, electrons]):
        a, thermo = both(system, on, steps, timestep=0.0002, start=None,
                         controls=controls, columns=("electronic_loss",))  # fmt: skip
        assert thermo["electronic_loss"][-1] > 1.0


def iron(repeat=(1, 1, 2), seed=0):
    """Two atoms of bcc iron with moments in each cell of 2.87 Å."""
    rng = np.random.default_rng(seed)
    crystal = build_crystal("bcc", 2.8665, elements="Fe", repeat=repeat)
    n = len(crystal)
    e = np.array([0.0, 0.0, 1.0]) + 0.6 * rng.normal(size=(n, 3))
    e /= np.linalg.norm(e, axis=1)[:, None]
    return crystal.with_columns(
        magmoms=2.2 * e,
        positions=crystal["positions"] + 0.7 + 0.02 * rng.normal(size=(n, 3)),
        velocities=rng.normal(size=(n, 3)),
    )


def magnetic(**options):
    spin = SpinHamiltonian(
        (0.01363, 0.2171, 1.841), 3.5, anisotropy=2e-3, axis=(1, 1, 0),
        field=(0.0, 3.0, 10.0), landau=(-0.02, 0.002), **options,
    )  # fmt: skip
    morse = Morse({"Fe": (0.4174, 1.3885, 2.845)}, 4.5, shift=True, **options)
    return Overlay([morse, spin])


# with the bath of the directions, moved one after the other, and with that of the
# sizes, all together
MOMENTS = {
    "nve": {"ensemble": "nve"},
    "npt": {"ensemble": "npt", "temperature": 300.0, "pressure": 1.0,
            "controls": [SpinLangevin(300.0, 0.1, seed=4)]},
    "sizes": {"controls": [SpinLangevin((200.0, 400.0), 0.1, longitudinal=100.0,
                                        seed=4)]},
}  # fmt: skip


def moments(on, name, steps):
    system = iron()
    options = {"timestep": 1e-3, "start": None, **MOMENTS[name]}
    out = [run(system, magnetic(**o), steps, **options) for o in (on, {})]
    same(*out, columns=("magnetization",))
    a, b = (s["magmoms"] for s, _ in out)
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-8)
    assert np.abs(a - system["magmoms"]).max() > 1e-3


def restarted(on, path, steps):
    """A run finished from its file, in a box that a barostat moves, with the
    baths of the atoms; the boxes the atoms crossed too."""
    system = cell((1, 1, 2), tilt=0.2)
    gpu = EAM.zhou(ZHOU, **on)
    options = {"thermo": steps // 4, "ensemble": "npt", "temperature": 900.0,
               "pressure": 1.0, "barostat": "tri", "thermostat": "langevin",
               "seed": 3}  # fmt: skip
    drift = np.array([20.0, 0.0, 0.0])  # so that atoms cross the box

    def dynamics():
        md = MolecularDynamics(system.with_columns(
            velocities=np.random.default_rng(1).normal(0, 3, (len(system), 3)) + drift
        ), gpu, timestep=0.002)  # fmt: skip
        return md

    with dynamics() as md:
        md.run(steps, **options)
        whole = md.system
    with dynamics() as md:
        frames = md.iterate(
            steps, save_every=steps // 2, restart=path, restart_every=steps // 2,
            **options,
        )  # fmt: skip
        for frame in frames:
            if frame.info["timestep"] == steps:
                break
        frames.close()
    again = MolecularDynamics.load(path, gpu)
    assert again.step == steps // 2
    again.resume()
    a = again.system
    np.testing.assert_allclose(a["positions"], whole["positions"], atol=1e-8)
    np.testing.assert_allclose(a["velocities"], whole["velocities"], atol=1e-7)
    np.testing.assert_allclose(a.box.matrix, whole.box.matrix, atol=1e-9)
    np.testing.assert_array_equal(a["image"], whole["image"])
    assert np.abs(whole["image"]).max() >= 1


def arrivals(on, steps):
    """Atoms that land on a film of one cell by one, and leave it."""
    film = cell((1, 1, 3), pbc=(True, True, False), shake=0.0)
    top = film["positions"][:, 2].max()
    matrix = film.box.matrix.copy()
    matrix[2, 2] = top + 30.0
    film = film.with_box(mdapy.Box(matrix, pbc=(True, True, False)))
    deposit = Deposit({"Cu": 0.5, "Ni": 0.5}, every=steps // 4, position=top + 9.0,
                      energy=20.0, seed=2)  # fmt: skip
    controls = [Hold(film["positions"][:, 2] < 1.0), deposit]
    out = [
        run(film, EAM.zhou(ZHOU, **o), steps, controls=controls, start=300.0)
        for o in (on, {})
    ]
    (a, _), (b, _) = out
    assert len(a) == len(b) > len(film)
    assert away(a, b) < 1e-7


def argon(**options):
    return LennardJones({"Ar": (0.0104, 3.405)}, 8.5, shift=True, **options)
