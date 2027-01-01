# Chemical potentials by insertion

<p class="runs-on" markdown>**Runs on** the processor with any calculator, and on the [GPU](../simulation/gpu.md) with an [EAM](../simulation/potentials/eam.md), a [NEP](../simulation/potentials/nep.md) or a [MIRAP](../simulation/potentials/mirap.md) potential</p>

How much hydrogen does a metal take up from the gas around it, or how much helium a liquid? The
answer is the number of atoms at which the gas and the material have the same chemical potential.
Two functions compute the two sides:

- `insertion_chemical_potential` computes the chemical potential of an element in a solid or a
  liquid. It tries one more atom at random places of configurations in equilibrium and averages
  over the changes of the energy. This is the method of [Widom
  (1963)](../reference/references.md#widom1963). The configurations stay as they are.
- `gas_chemical_potential` computes that of an atom in an ideal gas at a given temperature and
  pressure.

For more than a few dissolved atoms, or if random places rarely fit, let the atoms come and go
with [grand canonical Monte Carlo](../simulation/grand-canonical-monte-carlo.md), which uses the
same chemical potentials.

The example is helium in liquid argon at 110 K and 50 bar, with Lennard-Jones potentials. A crystal
of argon is melted first, and the liquid comes to equilibrium:

```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import LennardJones
from mdapy.properties.thermodynamics import (
    gas_chemical_potential,
    insertion_chemical_potential,
)
from mdapy.simulation import MolecularDynamics
from mdapy.units import BOLTZMANN

potential = LennardJones({"Ar": (0.0103, 3.40), "He": (0.00088, 2.56)}, cutoff=8.5)
crystal = build_crystal("fcc", 5.9, elements="Ar", repeat=(4, 4, 4))
run = dict(ensemble="npt", temperature=110.0, pressure=0.005)
md = MolecularDynamics(crystal, potential, timestep=0.004)
md.velocities(220.0, seed=1)
md.run(3000, ensemble="npt", temperature=(220.0, 110.0), pressure=0.005)  # melts
md.run(3000, **run)

result = insertion_chemical_potential(
    md.iterate(5000, save_every=100, **run),
    potential,
    "He",
    110.0,
    trials=500,
    min_distance=1.8,
    seed=1,
)
result.excess, result.error  # -0.032 and 0.0005 eV

mu = gas_chemical_potential("He", 110.0, 0.005, energy=0.0)  # -0.059 eV
ratio = np.exp((mu - result.excess) / (BOLTZMANN * 110.0))  # 0.056 He for each Ar
```

A few low energies determine the result. Plot all changes of the energy, and the same changes
with the weight that each has in the average:

```python
from mdapy.visualization import plot

changes = result.changes[result.changes < 0.15]
weights = np.exp(-changes / (BOLTZMANN * 110.0))
bins = np.linspace(-0.03, 0.15, 61)
with plot.style():
    fig, ax = plot.figure("single", 62)
    ax.hist(changes, bins, density=True, histtype="step", label="insertions")
    ax.hist(
        changes, bins, weights=weights, density=True, histtype="step",
        label="with their weight",
    )  # fmt: skip
    ax.set(xlabel="Change of the energy (eV)", ylabel="Density (1/eV)")
    ax.legend()
    plot.save(fig, "images/insertion", formats=("png",))
```

![Histograms of the changes of the energy](images/insertion.png)

*Changes of the energy by one helium atom in 51 configurations of 256 argon atoms. Changes above
0.15 eV are left out. Those around -0.015 eV carry the average.*

## From the chemical potential to the solubility

`chemical_potential` is the whole chemical potential for the number of atoms in the
configurations. `excess` leaves out the term that depends on this number. As long as the dissolved
atoms do not feel each other, $n$ of them among $N$ other atoms have the chemical potential

$$
\mu = \mu_\mathrm{excess} + k_\mathrm{B} T \ln \frac{n}{N} .
$$

Set it equal to that of the gas and solve for $n / N$, as in the example. At higher concentrations
the dissolved atoms attract or repel each other. Then either insert into configurations that
already contain some of them, or use [grand canonical Monte
Carlo](../simulation/grand-canonical-monte-carlo.md).

The energies have the zero of the potential. In an EAM potential with an embedding energy at zero
density, in a NEP or in a MIRAP, a single atom alone has an energy that is not zero. This energy is
part of `chemical_potential` and `excess`, so compare them only with values from the same
potential.

## The chemical potential of a gas { #gas }

`gas_chemical_potential` needs the energy of one molecule at rest, computed with the same potential:

<!-- skip-test -->
```python
import numpy as np

from mdapy import Box, System
from mdapy.calculators import NEP
from mdapy.properties.thermodynamics import gas_chemical_potential
from mdapy.simulation import minimize

potential = NEP("nep89_20250409.txt")
molecule = System(
    box=Box(np.eye(3) * 12.0), positions=[[5, 6, 6], [5.74, 6, 6]], elements=["H", "H"]
)
energy = potential.compute(minimize(molecule, potential).system).energy  # -6.445 eV
gas_chemical_potential("H2", 900.0, 1e-4, energy)  # -3.712 eV at 1 bar
```

The energy comes from your potential. The vibrations and rotations come from measured constants of
the molecule, [Huber and Herzberg (1979)](../reference/references.md#huber1979), so the potential
need not describe them well. For helium, neon and argon, `energy` is that of a single atom.

The gas is ideal, which is a good approximation up to some tens of bar. At higher pressures the
chemical potential of a real gas is different.

**Zero-point energy.** Half a hydrogen molecule has 0.135 eV of zero-point energy, which is included
by default. The atoms of a classical simulation have none, although a hydrogen atom in a metal
vibrates with about the same energy: 0.139 eV in an EAM model of nickel. Including it for the gas
only is still the better choice, because at the temperature of the simulation a classical vibration
has almost the free energy of the quantum one. In this model, with three vibrations of 0.0925 eV,
the quantum free energy is higher by only 0.038 eV at 300 K, 0.020 eV at 600 K and 0.014 eV at
900 K. Without the zero-point energy of the gas, the error would be -0.10 to -0.12 eV. To correct
the small rest too, compute the energies $\hbar\omega$ of the vibrations of the dissolved atom and
subtract this from the chemical potential of the gas:

$$
\sum_{i=1}^{3} \left[ \frac{\hbar\omega_i}{2}
+ k_\mathrm{B} T \ln\!\left(1 - e^{-\hbar\omega_i / k_\mathrm{B} T}\right)
- k_\mathrm{B} T \ln \frac{\hbar\omega_i}{k_\mathrm{B} T} \right] .
$$

Pass `zero_point=False` only to compare with energies that leave out all zero-point energies.

## When it is not converged

Widom's method needs configurations in which the material happens to have room for the atom. This is
the case for hydrogen in many metals and for small atoms in liquids. Larger atoms push their
neighbors away, and a host without them rarely offers such a place. The result can then be too high,
and its `error` does not show it.

With the public model NEP89 we compared insertion alone with the combination of insertion and
removal from a host that had relaxed around the atom:

| Atom | Temperature (K) | Insertion alone minus both ways (eV) | Insertions that carry the average |
|---|---|---|---|
| H in Ni | 600 | 0.000 | 91 |
| H in Pd | 600 | 0.001 | 205 |
| H in Fe | 600 | 0.012 | 44 |
| H in Fe | 300 | 0.029 | 8 |
| C in Ni | 1200 | -0.09 | 2 |
| C in Fe | 1000 | 0.26 | 2 |
| N in Fe | 1000 | 0.26 | 2 |
| O in Cu | 1000 | 0.28 | 2 |

The function warns when fewer than about 100 insertions carry the average. Then raise `trials` and use
more configurations. If the result keeps falling, use
[`ExchangeAtoms`](../simulation/grand-canonical-monte-carlo.md#in-molecular-dynamics) instead: give a
chemical potential and read the number of atoms. Atoms as large as those of the host cannot be
inserted in a dense solid by either method.

**Choosing `min_distance`.** Insertions closer than this to another atom count as impossible and cost
nothing. It must be smaller than the closest distance that a dissolved atom really has to its
neighbors. For hydrogen in metals 1.2 to 1.4 Å saves most of the work. It also keeps the atoms away from
distances that the training data of a machine-learned potential never contained, where it may return
energies that are far too low. If the largest weights in `changes` come from insertions at such short
distances, raise it.

## Parameters

`insertion_chemical_potential(frames, calculator, element, temperature, *, trials=None, min_distance=1.0, blocks=10, seed=0)`:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `frames` | iterable of `System` | | | configurations of one composition, in equilibrium at the temperature, with or without atoms of the element. They can come from `MolecularDynamics.iterate` or from a stored trajectory, at constant volume or constant pressure, and are read one after the other |
| `calculator` | `Calculator` | | | the potential that produced the configurations. With an EAM, a NEP or a MIRAP only the surroundings of the new atom are computed. With any other calculator every insertion costs the energy of the whole system |
| `element` | str | | | the element to insert, such as `"H"` |
| `temperature` | float64 | | K | the temperature of the configurations, positive |
| `trials` | int64 | `None` | | number of insertions in each configuration; by default the number of atoms, at least 100 |
| `min_distance` | float64 | 1.0 | Å | insertions closer than this to an atom [count as impossible](#when-it-is-not-converged); at most the cutoff of an EAM, a NEP or a MIRAP |
| `blocks` | int32 | 10 | | number of blocks of consecutive configurations from which the error is estimated, at least 2. With fewer configurations than blocks, each is a block |
| `seed` | int64 | 0 | | seed of the random places, not negative |

`gas_chemical_potential(gas, temperature, pressure, energy, *, zero_point=True)`:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `gas` | str | | | `"H2"`, `"N2"`, `"O2"`, `"He"`, `"Ne"` or `"Ar"` |
| `temperature` | float64 | | K | the temperature, positive |
| `pressure` | float64 | | GPa | the pressure, positive; 1 bar is 10⁻⁴ GPa |
| `energy` | float64 | | eV | the energy of one molecule at rest in its minimum, or of a single atom, in the potential of the simulation |
| `zero_point` | bool | `True` | | whether the [zero-point energy](#gas) of the molecule is included |

It returns the chemical potential in eV for each atom, which is half that of a molecule.

## Results

`insertion_chemical_potential` returns an `InsertionChemicalPotential`, whose arrays are read-only. F
is the number of configurations and T that of insertions in each.

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `element` | str | | the element inserted |
| `temperature` | float64 | K | the temperature |
| `atoms` | int64 | | the number of atoms of the element in the configurations, $n$ |
| `chemical_potential` | float64 | eV | the whole chemical potential, between $n$ and $n + 1$ atoms |
| `excess` | float64 or `None` | eV | `chemical_potential` minus $k_\mathrm{B} T \ln((n + 1) / N)$, where $N$ is the number of other atoms. `None` if there are none |
| `error` | float64 | eV | the standard error of both, NaN for a single configuration |
| `effective` | float64 | | about how many insertions carry the average |
| `changes` | (F, T) float64 | eV | the change of the energy by each insertion, infinite if it is closer than `min_distance` to an atom |

## Errors

`insertion_chemical_potential` raises `InvalidParameter` when

- the potential does not have the element, or has magnetic moments;
- there are no configurations, or their compositions differ;
- `frames` is a single `System` instead of a list;
- an option is out of range, for example `min_distance` above the cutoff of the potential.

It raises `MissingProperty` when a configuration has no `element` column, and `CalculationFailed` when
no insertion has a finite energy. `gas_chemical_potential` raises `InvalidParameter` for an unknown
gas and for values that are not positive or not finite; `energy` may be negative.

## The method

The whole chemical potential of an element with $n$ atoms in a volume $V$ is

$$
\mu = -k_\mathrm{B} T \ln \left[ \frac{1}{(n + 1) \Lambda^3}
\left\langle V e^{-\Delta U / k_\mathrm{B} T} \right\rangle \right],
\qquad \Lambda = \frac{h}{\sqrt{2 \pi m k_\mathrm{B} T}} ,
$$

where $\Delta U$ is the change of the energy by one more atom, $m$ its mass and $\langle \cdot
\rangle$ the mean over random places and configurations. Because $V$ is inside the mean, the
equation holds at constant volume and at constant pressure. The part of $\Lambda$ comes from the
momenta. It is included, as in [`free_energy`](free-energy.md) and
[`chemical_potential_difference`](chemical-potential.md). The mass is that of the `mass` column, if
the system has one.

The error comes from leaving out one block of configurations after the other.

For a gas of molecules of two atoms at the pressure $p$,

$$
\mu = \tfrac{1}{2} \left[ E + k_\mathrm{B} T \ln \frac{p \Lambda^3}{k_\mathrm{B} T}
- k_\mathrm{B} T \ln q \right] .
$$

$E$ is `energy` and $\Lambda$ belongs to the mass of the molecule. $q$ is the sum over its
electronic ground state, vibrations and rotations, including anharmonicity and the coupling of the
two. Its energies are measured from the minimum, so they contain the zero-point energy. The entropies at 298.15 K and 1 bar are 130.6 J/(mol K) for H<sub>2</sub>, 191.6 for
N<sub>2</sub> and 205.1 for O<sub>2</sub>, the tabulated values within 0.1. As in the tables, the
spin states of the nuclei themselves are left out.

!!! quote "Please cite"
    [Widom (1963)](../reference/references.md#widom1963) for the insertions, and [Huber and Herzberg
    (1979)](../reference/references.md#huber1979) for the constants of the molecules.
