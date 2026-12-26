# Running LAMMPS from MDAPY

If your potential is one of LAMMPS, [`MolecularDynamics`](../simulation/running.md) runs
the MD in LAMMPS, from Python. The atoms come from a `System`, and LAMMPS moves them.
MDAPY records the thermodynamic state and the atoms during the run, in a form that its
analyses can use directly.

This page heats copper until it melts, and then stretches it at two temperatures. At the
end, it explains what this interface is not made for, and how to run LAMMPS on several
threads or on a GPU with Kokkos.

You need the Python module of LAMMPS, built with the styles of your potential, as the
[LAMMPS documentation](https://docs.lammps.org/Python_install.html) describes. The
potential is a [LAMMPS calculator](../simulation/potentials/lammps.md), which can be any
interaction that LAMMPS computes in metal units. This page uses the EAM potential of Zhou
et al. for copper, which MDAPY writes to a file for LAMMPS:

<!-- skip-test -->
```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM, LAMMPS
from mdapy.simulation import MolecularDynamics

EAM.zhou(["Cu"]).write("Cu_zhou.eam.alloy")
potential = LAMMPS(
    "pair_style eam/alloy\npair_coeff * * Cu_zhou.eam.alloy Cu", elements=["Cu"]
)
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 6))
```

## Heating until it melts

The run starts with 10 ps at 300 K and zero pressure. It then heats the crystal from 300
to 2200 K in 100 ps and records the atoms every 5 ps. The 55000 steps with 864 atoms take
about half a minute:

<!-- skip-test -->
```python
with MolecularDynamics(crystal, potential, timestep=0.002) as md:
    md.velocities(300, seed=1)
    md.run(5000, ensemble="npt", temperature=300, pressure=0.0)
    md.run(
        50000,
        ensemble="npt",
        temperature=(300, 2200),
        pressure=0.0,
        thermo=500,
        save_every=2500,
    )
    thermo, frames = md.thermo, md.frames
```

`thermo` is a polars table with the state at every 500 steps. `frames` is a list with the
atoms at every 2500 steps, each as a `System`. To tell the solid from the liquid, use the
order of the atoms, which follows from the [bonds of q6](../analysis/steinhardt.md):

<!-- skip-test -->
```python
from mdapy.analysis import SteinhardtParameters
from mdapy.visualization import plot


def thermostat(time):
    """The temperature of the thermostat at a time in ps."""
    return 300 + (2200 - 300) * (time - 10) / 100


q6 = SteinhardtParameters([6], num_neighbors=12, solid=True)
solid = [q6.compute(frame).solid.mean() for frame in frames]
heated = thermo.filter(thermo["time"] >= 10)
n = len(crystal)

with plot.style():
    fig, (a, b, c) = plot.figure("double", 55, nrows=1, ncols=3, sharex=True)
    a.plot(thermostat(heated["time"]), heated["potential_energy"] / n)
    a.set_ylabel("Potential energy (eV/atom)")
    b.plot(thermostat(heated["time"]), heated["volume"] / n)
    b.set_ylabel("Volume (Å³/atom)")
    c.plot([thermostat(f.info["time"]) for f in frames], solid, marker="o")
    c.set_ylabel("Solid fraction")
    for ax, label in zip((a, b, c), "abc"):
        ax.set_xlabel("Temperature of the thermostat (K)")
        plot.panel_label(ax, label)
    plot.save(fig, "images/md-melting", formats=("png",))
```

![Potential energy, volume and solid fraction of copper heated from 300 to 2200 K](images/md-melting.png)

*Copper heated from 300 to 2200 K. a, b: the potential energy and the volume rise steadily
with the temperature and jump where the crystal melts. c: the fraction of atoms in solid
surroundings, found from their bonds of q6.*

The crystal melts at about 1550 K, which is not its melting point. A crystal without a
surface, where melting could start, melts only well above its melting point. Heating at 19
K/ps also leaves it little time to melt. The melting point is the temperature at which the
solid and the liquid coexist, and [`melting_point`](../properties/melting-point.md) finds
it with a box that contains both.

## Stretching at constant temperature

To stretch the box during a run, pass a [`Deform`](../simulation/deformation.md) in the
`controls` of `run`. LAMMPS then uses its `fix deform`. The box first relaxes at zero
pressure and is then stretched along x by 0.1 % per ps, up to 10 %. This is done at 1 K
and at 300 K:

<!-- skip-test -->
```python
from mdapy.simulation.controls import Deform

curves = {}
for temperature in (1.0, 300.0):
    with MolecularDynamics(crystal, potential, timestep=0.002) as md:
        md.velocities(2 * temperature, seed=1)
        md.run(
            10000,
            ensemble="npt",
            temperature=temperature,
            pressure=0.0,
            barostat="aniso",
        )
        start = len(md.thermo)
        md.run(
            50000,
            ensemble="nvt",
            temperature=temperature,
            thermo=250,
            controls=Deform(xx=0.001),
        )
        stretched = md.thermo[start:]
    volume = stretched["volume"].to_numpy()
    stress = np.stack(stretched["stress"].to_numpy())
    curves[temperature] = (volume / volume[0] - 1, stress[:, 0])
```

For comparison, the next code computes the stress of the crystal at the same strains
without any motion of the atoms, and draws the curves:

<!-- skip-test -->
```python
import mdapy

strains = np.linspace(0, 0.1, 11)
static = []
for strain in strains:
    matrix = crystal.box.matrix * [[1 + strain], [1], [1]]
    strained = crystal.with_box(mdapy.Box(matrix), scale_positions=True)
    static.append(potential.compute(strained, ("energy", "virial")).stress[0, 0])

with plot.style():
    fig, ax = plot.figure("single")
    for temperature, (strain, stress) in curves.items():
        ax.plot(strain * 100, stress, label=f"{temperature:.0f} K")
    ax.plot(strains * 100, static, "o", color="black", label="0 K, static")
    ax.set_xlabel("Strain along x (%)")
    ax.set_ylabel("Stress along x (GPa)")
    ax.legend()
    plot.save(fig, "images/md-stretch", formats=("png",))
```

![Stress against strain of copper stretched along x at 1 K and 300 K, and at 0 K without dynamics](images/md-stretch.png)

*The stress of copper stretched along x, from MD at 1 K and 300 K (lines) and from the
static crystal (points).*

At 1 K, the stress in the MD follows that of the static crystal up to a strain of about 7
%. There the crystal gives way: its stress drops and then rises only slowly. The static
crystal cannot give way, because its atoms stay on the perfect lattice, so its stress
continues to rise. At 300 K the crystal is softer until it gives way. The curves bend from
the start, because the stiffness of copper falls as it is stretched. For this potential,
it is 168.5 GPa at zero strain.

The box keeps its size along y and z, so this is a uniaxial strain. For a uniaxial stress,
y and z have to be free. Combine the `Deform` with `ensemble="npt"`, `pressure=0.0` and
`barostat="aniso"`, which keep the stress along y and z at zero.

## What it does

| Task | How |
|---|---|
| Hold a temperature, a pressure, or both | `run(steps, ensemble="nvt", temperature=300)`, `"npt"` with `pressure=0.0`, `"nph"`, or `"nve"` |
| Heat, cool, compress | with a pair, `temperature=(300, 2200)` or `pressure=(0, 10)`, the value changes from the first to the second during the run |
| Let the box change shape | `barostat="aniso"` along each axis, `"tri"` in any way, `"xy"` in the plane of a [sheet](../properties/sheets.md) |
| Record the atoms for an analysis | `save_every=` fills `frames`, each frame a `System` for any analysis of MDAPY; `md.iterate(steps, save_every=...)` gives you the frames one at a time during the run, for a file or an analysis, and stores none |
| Continue from the end | `md.system` contains the atoms, with velocities and images, for [`minimize`](../simulation/minimize.md), an analysis or a file |
| Hold, move, push or heat groups of atoms, deform the box | `controls=` of `run`: `Hold`, `Move`, `AddForce`, `Langevin` and `Deform`, which become fixes of LAMMPS ([Groups and controls](../simulation/controls.md)) |
| Add a fix or a compute of LAMMPS | `md.command(...)` before `run`, and `unfix` after it |
| Read data from LAMMPS | `md.lammps`, the LAMMPS instance, for example `md.lammps.get_thermo("pe")` or `extract_compute` |

Several calculations of properties also run their MD in LAMMPS when you give them a LAMMPS
calculator: [elastic constants](../properties/md-elastic.md), [free
energies](../properties/free-energy.md), [melting points](../properties/melting-point.md),
[pressure–temperature diagrams](../properties/pressure-temperature.md), [stacking faults
at a temperature](../properties/stacking-fault-temperature.md) and [phonons at a
temperature](../properties/thermal-phonons.md).

## What it is not made for

| Not for | Because | Instead |
|---|---|---|
| Charges, bonds and molecules: ReaxFF with charge equilibration, water, polymers | LAMMPS stores the atoms as `atom_style atomic`: positions, velocities and types | an input script of LAMMPS; read its dump files with [`mdapy.io.read_trajectory`](../structures/trajectory.md) |
| Units other than metal | MDAPY uses the metal units: Å, eV, ps | a potential for metal units |
| An integrator of your own, such as `fix nvt/sllod` for a shear flow | each `run` adds its thermostat or barostat, and a second one would move the atoms twice | the fixes and `md.command("run 10000")`; `thermo` and `frames` record only `run`, but `md.system` reads the atoms afterwards |
| Many frames of a large system in `frames` | `frames` stay in memory | `mdapy.io.write(path, md.iterate(...))`, which writes them during the run ([Frames in files](../simulation/records.md#frames-in-files)), or `md.command("dump ...")`; read them with `mdapy.io.read_trajectory` |

A run on many processes or nodes is possible. Start the same script with `mpirun`, as
[LAMMPS on many processes with MPI](mpi.md) shows.

## Several threads and GPUs with Kokkos

If LAMMPS was built with the [KOKKOS package](https://docs.lammps.org/Speed_kokkos.html),
it can run its styles on several threads of the CPU or on a GPU. You switch this on with
the `cmdargs` of the calculator. The argument `-sf kk` selects the Kokkos version of each
style, here `eam/alloy/kk`:

<!-- skip-test -->
```python
threads = LAMMPS(
    "pair_style eam/alloy\npair_coeff * * Cu_zhou.eam.alloy Cu",
    elements=["Cu"],
    cmdargs=["-k", "on", "t", "4", "-sf", "kk"],
)
```

| Where | `cmdargs` | LAMMPS built with |
|---|---|---|
| 4 threads | `["-k", "on", "t", "4", "-sf", "kk"]` | KOKKOS with the Threads or OpenMP backend |
| 1 GPU | `["-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos", "newton", "on", "neigh", "half"]` | KOKKOS with CUDA, HIP or SYCL |

Everything else stays the same: you call `MolecularDynamics(crystal, threads)`, and the
results agree except for rounding. A style without a Kokkos version runs as before, on one
thread. To see which style runs where, keep the log of LAMMPS by adding `"-log", "md.log"`
to `cmdargs`, and look for `KOKKOS mode ... is enabled` and `pair eam/alloy/kk`.

Kokkos starts only once in a process. The settings of the first instance with Kokkos
therefore also apply to all later ones. MDAPY shuts Kokkos down when Python exits. The
[example of CrCoNi](crconi.md#from-molecular-dynamics) runs its MD on a GPU in this way,
with `pair_style nep/kk`.

## See also

- [The LAMMPS calculator](../simulation/potentials/lammps.md) and [Running molecular
  dynamics](../simulation/running.md).
- [Groups and controls](../simulation/controls.md) and
  [Deformation](../simulation/deformation.md).
- [Records and frames](../simulation/records.md) and [Steinhardt
  parameters](../analysis/steinhardt.md).

Next, in Properties: [Defect energies of copper](defect-energies.md).
