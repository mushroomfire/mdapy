<!-- needs: lammps -->

# Lattice dynamics of solid argon

Solid argon is the textbook crystal of lattice dynamics. It has one kind of atom on an fcc
lattice, held together by the Lennard-Jones potential. The atoms are light and the crystal
is soft, so the vibrations are large and strongly anharmonic. This page uses all the tools
of MDAPY for force constants on it, in this order:

1. the harmonic force constants and the phonons, with a file for phonopy;
2. the thermal displacements and the Grüneisen parameters;
3. the springs along the bonds;
4. the third-order force constants and the thermal conductivity of the phonons;
5. the thermal conductivity from MD, with the Green–Kubo relation.

The functions themselves are described in [Force
constants](../properties/force-constants.md), [Phonons](../properties/phonons.md), [Bond
stiffness](../properties/bond-stiffness.md), [Thermal
conductivity](../properties/thermal-conductivity.md) and [Green–Kubo
conductivity](../properties/green-kubo.md).

## The crystal

LAMMPS computes the Lennard-Jones potential of argon, with ε = 10.4 meV, σ = 3.405 Å and a
cutoff of 8.5 Å. The following code relaxes the cubic cell at zero pressure and takes its
primitive cell of one atom:

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import LAMMPS
from mdapy.properties.phonons import (
    bond_stiffness,
    displaced_supercells,
    force_constants,
    primitive_cell,
)
from mdapy.properties.transport import green_kubo, thermal_conductivity
from mdapy.simulation import minimize

EPSILON, SIGMA, CUTOFF = 0.0104, 3.405, 8.5
argon = LAMMPS(
    f"pair_style lj/cut {CUTOFF}\npair_coeff * * {EPSILON} {SIGMA}", elements=["Ar"]
)
crystal = minimize(
    build_crystal("fcc", 5.3, elements="Ar"), argon, cell="isotropic", max_stress=1e-6
).system
a = crystal.box.matrix[0, 0]  # 5.276 Å
cell = primitive_cell(crystal)


def with_forces(frames):
    """The frames with the forces of the potential."""
    return [f.with_columns(forces=argon.compute(f, ("forces",)).forces) for f in frames]
```

## Phonons

The harmonic force constants follow from the forces that appear when one atom is displaced
in a supercell. The supercell has 5 × 5 × 5 primitive cells, so that an atom is more than
twice the cutoff away from its own images. With the symmetry of fcc, a single supercell is
enough for all the free force constants.

```python
moved = displaced_supercells(cell, supercell=5)  # one supercell
harmonic = force_constants(cell, with_forces(moved))
harmonic.parameters  # 26 free force constants
phonons = harmonic.phonons()
bands = phonons.band_structure("fcc")
dos = phonons.dos(20)

harmonic.write("FORCE_CONSTANTS")  # for phonopy, its unit cell the primitive cell
```

```python
from mdapy.visualization import plot

with plot.style():
    fig, (left, right) = plot.figure(
        "single", ncols=2, sharey=True, width_ratios=[3, 1]
    )
    plot.band_structure(bands, ax=left)
    plot.phonon_dos(dos, ax=right)
    plot.save(fig, "images/argon-phonons", formats=("png",))
```

![Phonons of argon](images/argon-phonons.png)

*The phonon bands of solid argon and their density of states, with the Lennard-Jones
potential. The frequencies reach 2 THz.*

## How the atoms move

The atoms of argon move a long way even at 0 K, because of their zero-point motion, and
their mean square displacement ⟨u²⟩ grows with the temperature. The Debye–Waller factor is
B = 8π² ⟨u²⟩:

```python
u = phonons.thermal_displacements([0.0, 20.0, 40.0, 80.0], mesh=20)
displacement = u[:, 0, 0, 0]  # 0.0109, 0.0139, 0.0216, 0.0395 Å²
debye_waller = 8 * np.pi**2 * displacement  # 0.86, 1.10, 1.70, 3.12 Å²
```

The mode Grüneisen parameters tell you how much each vibration softens when the crystal
expands. They follow from the phonons at a volume 1 % smaller and one 1 % larger:

```python
def scaled(volume):
    """The cell scaled to a fraction of its volume."""
    s = volume ** (1 / 3)
    return cell.with_box(cell.box.matrix * s).with_columns(
        positions=cell["positions"] * s
    )


def phonons_at(volume):
    moved = displaced_supercells(scaled(volume), supercell=5)
    return force_constants(scaled(volume), with_forces(moved)).phonons()


q = np.stack(np.meshgrid(*[np.arange(8) / 8] * 3, indexing="ij"), -1).reshape(-1, 3)
gamma = phonons.gruneisen(q, smaller=phonons_at(0.99), larger=phonons_at(1.01))
frequencies = phonons.frequencies(q)
above = frequencies > 0.2
np.nanmean(gamma[above])  # 3.0
```

For the modes above 0.2 THz, the parameters lie between 2.7 and 3.4. The acoustic modes
nearest to Γ, which have the lowest frequencies, are left out. Their frequencies change
little in absolute terms, and the differences between the force constants at the three
volumes are too coarse to resolve this change.

## Springs along the bonds

A pair potential acts like a set of springs. For a bond of length r, the stiffness along
the bond is the second derivative φ″(r), and the stiffness across it is the first
derivative divided by the length, φ′(r)/r. `bond_stiffness` recovers these springs from
forces alone. Here it fits them to the forces in the crystal at three sizes, with one
polynomial for each of the five shells of neighbors within the cutoff:

```python
data = []
for volume in (0.97, 1.0, 1.03):
    moved = displaced_supercells(
        scaled(volume), supercell=5, method="random", count=1, seed=2
    )
    data.append((scaled(volume), with_forces(moved)))
springs = bond_stiffness(data, cutoff=(4.5, 5.8, 6.9, 7.9, 8.6), degree=2)

r = np.linspace(*springs.lengths[0], 50)  # the nearest neighbors fitted
along, across = springs.stiffness("Ar", "Ar", r)
x = SIGMA / r
second = 4 * EPSILON * (156 * x**12 - 42 * x**6) / r**2
first = 4 * EPSILON * (-12 * x**12 + 6 * x**6) / r

with plot.style():
    fig, (left, right) = plot.figure("single", ncols=2)
    left.plot(r, second, color="0.6", lw=3, label="φ″")
    left.plot(r, along, label="fitted")
    left.set(xlabel="Bond length (Å)", ylabel="Along the bond (eV/Å²)")
    right.plot(r, first / r, color="0.6", lw=3)
    right.plot(r, across)
    right.set(xlabel="Bond length (Å)", ylabel="Across the bond (eV/Å²)")
    left.legend(frameon=False)
    plot.save(fig, "images/argon-springs", formats=("png",))
```

![Springs of argon](images/argon-springs.png)

*The stiffness of the bond between nearest neighbors, along the bond (left) and across it
(right), over the bond lengths of the three sizes. The blue lines are fitted to the
forces, and the gray ones are the derivatives of the Lennard-Jones potential.*

The two agree to a few parts in a thousand. The difference comes from the anharmonic part
of the forces, and from describing the stiffness by a parabola over these lengths.

## Thermal conductivity

Scattering between three phonons limits the heat that the phonons carry. It needs the
third-order force constants. They are fitted together with the second-order ones, to
supercells in which every atom is displaced at random by 0.03 Å. The four supercells are
two such patterns, each with its opposite. With a cutoff of 6.5 Å, the third-order force
constants cover the first three shells of neighbors:

```python
moved = displaced_supercells(
    cell, supercell=5, method="random", displacement=0.03, count=2, seed=1
)
anharmonic = force_constants(cell, with_forces(moved), cutoff_third=6.5)
anharmonic.parameters_third, anharmonic.error  # 85, 0.24 % of the forces left

temperatures = np.array([20.0, 30.0, 40.0, 60.0, 80.0])
rta = thermal_conductivity(anharmonic, temperatures, mesh=11)
rta.kappa[:, 0, 0]  # 1.47, 1.04, 0.82, 0.57, 0.43 W/(m K)
```

MD includes every order of anharmonicity. It runs in a box of 256 atoms with the same
lattice constant, for 400 ps at constant energy at each temperature:

```python
md = [
    green_kubo(
        build_crystal("fcc", a, elements="Ar", repeat=4),
        argon,
        temperature,
        timestep=0.004,
        equilibration=5000,
        production=100000,
        every=5,
        correlation=10.0,
    )
    for temperature in (20.0, 40.0, 80.0)
]

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(temperatures, rta.kappa[:, 0, 0], marker="o", label="phonons, three-phonon")
    ax.errorbar(
        [r.temperature for r in md],
        [np.trace(r.kappa) / 3 for r in md],
        yerr=[np.sqrt(np.trace(r.errors**2) / 3) / np.sqrt(3) for r in md],
        marker="s",
        ls="none",
        capsize=3,
        label="Green–Kubo",
    )
    ax.set(xlabel="Temperature (K)", ylabel="κ (W/(m K))", ylim=(0, None))
    ax.legend(frameon=False)
    plot.save(fig, "images/argon-conductivity", formats=("png",))
```

![Thermal conductivity of argon](images/argon-conductivity.png)

*The thermal conductivity of solid argon, from phonons with three-phonon scattering (line)
and from MD with the Green–Kubo relation (squares with standard errors).*

Both results fall roughly as 1/T. The phonons give a somewhat larger conductivity, and
there are three differences between the methods:

- The phonon calculation leaves out the scattering of four and more phonons, which grows
  with the temperature.
- The occupations of the phonons are those of quantum oscillators, while the atoms in MD
  are classical.
- A box of 256 atoms contains no phonons with wavelengths longer than the box.

The two calculations answer different questions, and each checks the other. The phonons
give the conductivity mode by mode, with the frequencies, velocities and lifetimes. They
need only a few static forces, which DFT can compute. MD includes the full anharmonicity
of the potential, but it needs long runs, and its result has a statistical error, as the
error bars show.

## See also

- [phonopy](https://phonopy.github.io/phonopy/), which reads the `FORCE_CONSTANTS` written
  above, with the primitive cell as its unit cell.

Next: [Elastic constants of graphene](graphene-elastic.md).
