# Shocks and warm dense matter

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#the-hugoniot-of-a-shock)</p>

Matter behind a strong shock, or deep in a planet, is as dense as several times that at
rest, and so hot that its electrons are excited with its atoms.
Molecular dynamics on `DFT(electron_temperature=T)` describes it: the electrons at the
temperature of the atoms, the forces and the pressure those of their free energy. A cell of
64 to 256 atoms holds no shock front, and needs none: a state behind a steady shock is an
equilibrium state, on the Hugoniot where its energy, volume and pressure satisfy
E − E₀ = ½(P + P₀)(V₀ − V). Runs at a volume and a few temperatures enclose it, and
[`shock_hugoniot`](../properties/shock-hugoniot.md) finds it.

Diamond, compressed to 8 g/cm³, 64 atoms at two temperatures:

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.thermodynamics import shock_hugoniot
from mdapy.simulation import MolecularDynamics


def lattice(density):  # Å, of diamond at a density in g/cm³
    return (8 * 12.011 / (density * 0.602214)) ** (1 / 3)


def state(density, temperature):
    """The thermo of 64 atoms with their electrons at a temperature."""
    dft = DFT(1000.0, kpoints=(2, 2, 2), electron_temperature=temperature,
              restart="second_order", symmetry=False)  # fmt: skip
    melt = DFT(1000.0, kpoints=(1, 1, 1), electron_temperature=1.5 * temperature,
               restart="second_order", symmetry=False)  # fmt: skip
    cell = build_crystal("diamond", lattice(density), elements="C", repeat=2)
    with MolecularDynamics(cell, melt, timestep=0.00025) as md:
        md.velocities(3 * temperature, seed=1)
        md.run(800, ensemble="nvt", temperature=1.5 * temperature,
               thermostat_damping=0.03)  # fmt: skip
        cell = md.system
    with MolecularDynamics(cell, dft, timestep=0.00025) as md:
        md.run(3000, ensemble="nvt", temperature=temperature, thermostat="langevin",
               thermostat_damping=0.05, seed=7, thermo=1,
               restart=f"{temperature:.0f}.restart", restart_every=25)  # fmt: skip
        return md.thermo[500:]


temperatures = [29000.0, 35000.0]
runs = [state(8.0, t) for t in temperatures]  # each a job of its own

crystal = build_crystal("diamond", lattice(3.515), elements="C", repeat=2)
e0 = 64 * -163.594  # eV, the crystal at rest: see below
shock = shock_hugoniot(crystal, (e0, crystal.box.volume, 0.0), temperatures, runs)
```

The states of carbon found so, but sampled at Γ and corrected as [below](#bands-cutoff-and-cell):

| Density (g/cm³) | Phase | T (K) | P (GPa) | U<sub>s</sub> (km/s) | u<sub>p</sub> (km/s) |
|---|---|---|---|---|---|
| 5.5 | diamond | 4570 ± 60 | 471.5 ± 0.2 | 19.28 | 6.96 |
| 7.5 | liquid | 16 750 ± 80 | 1366 ± 2 | 27.04 | 14.37 |
| 8.0 | liquid | 31 830 ± 90 | 1828 ± 8 | 30.46 | 17.07 |
| 8.5 | liquid | 50 830 ± 80 | 2419 ± 5 | 34.25 | 20.09 |

Two cautions go with these numbers. The state at 8.5 g/cm³ lies between runs whose closest atoms
overlap by up to 0.44 and 0.50, beyond the 0.38 to which this norm-conserving pseudopotential was
[measured](#pseudopotentials). And U<sub>s</sub> at u<sub>p</sub> = 17.07 km/s, the first liquid state
that can be compared, is 2.0 % above the measurements, about 2.5 of their errors, for a cause that is
not known.

![The Hugoniot of diamond: pressure against density, shock velocity against particle velocity, temperature against pressure](images/warm-dense-matter.png)

*Diamond shocked from 3.515 g/cm³: MDAPY (PBE), the measurements of
[Gregor et al. (2017)](../reference/references.md#gregor2017) along ⟨110⟩, and the state between two points of the tables of
[Militzer et al. (2021)](../reference/references.md#militzer2021) (FPEOS). The errors of MDAPY are those of the length of the runs alone;
[the others](verification.md#the-hugoniot-of-a-shock) are larger.*

**Where it melts.** At 6.46 g/cm³ neither phase has a state on the Hugoniot: at 10 000 K the solid, superheated,
is still below it, at 11 000 K it melts, and the liquid is above it at 8000 K already. The matter there is
a mixture of both, whose fractions a cell of one phase does not give. Give `phases`, look at both, and check with the
[mean squared displacement](../analysis/msd.md) that each run stayed what it was called.

## Free energy and internal energy

`compute` gives the free energy of the electrons, F = E − TS, whose derivatives the forces
and the virial are, and with it `entropy_term`, −TS in eV. The energy of the conservation
laws, in the Hugoniot and in a heat capacity, is the internal energy, `energy` less
`entropy_term`:

| Where | Name | Meaning |
|---|---|---|
| the result of `compute`, and the `info` of a label | `entropy_term` | −TS of the electrons (eV), part of `energy`; `None` without `electron_temperature`, as the entropy of a `smearing` is numerical |
| `thermo` of molecular dynamics | `internal_energy` | the internal energy with the kinetic energy of the atoms (eV): `total_energy` less `entropy_term` |

`potential_energy` and `total_energy` hold the free energy: `total_energy` is what a run of
`"nve"` keeps, `internal_energy` changes in it as the electrons, held at their temperature,
take up and give heat. Of carbon at 8 g/cm³ −TS is −1.3 eV per atom at 20 000 K and −4.0 eV at
35 000 K: with the free energy in place of the internal one, the state at 35 000 K would still lie below the
Hugoniot, which is at 31 800 K.

PBE and LDA are energies of cold electrons. With `functional="kdt16"` or `"lda_gdsmfb"` exchange and
correlation are a [free energy too](functionals.md#free-energies-for-hot-electrons), whose
entropy is part of `entropy_term`.

## The state before the shock

E₀ is the internal energy of the crystal at rest from the same calculation: the same
pseudopotentials, cutoff and functional, and k-points as converged for its cell. The volume V₀ is that of
the experiment, P₀ zero or the pressure of the experiment.

Its atoms vibrate as quantum oscillators, with a zero-point energy that is not small in light
and stiff crystals, while the hot atoms of the runs are classical. Both belong in the equation: a crystal
well above its Debye temperature has the classical energy 3k<sub>B</sub>T per atom
*including* the zero-point energy, so E₀ needs it too. The [phonons](dfpt.md) give it:

<!-- skip-test -->
```python
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell

primitive = primitive_cell(build_crystal("diamond", lattice(3.515), elements="C"))
cold = DFT(1000.0, kpoints=(8, 8, 8), smearing="fixed", tolerance=1e-10)
static = cold.compute(primitive).energy / 2  # eV per atom, at V0
vibrations = electronic_structure(primitive, cold).phonons(3)
e0 = static + vibrations.thermal([300.0]).energy[0]
```

For diamond at 3.515 g/cm³ this is 0.186 eV per atom at 300 K, of which 0.180 eV is there at 0 K:
the classical energy at 300 K, 0.078 eV, would leave out more than half of it. Without any
vibrations in E₀ the state at 8 g/cm³ above would come out 1500 K colder.

## Classical atoms

The atoms of the runs are classical. What this leaves out at a temperature T is the energy
of the quantum oscillators less 3k<sub>B</sub>T, about 3k<sub>B</sub>Θ²/(20 T) per atom of a
Debye temperature Θ, from the phonons at the density of the run: 23 meV per atom for
diamond at 6.46 g/cm³ and 6000 K, 14 meV at 10 000 K, against a 3k<sub>B</sub>T of 1.55 and
2.59 eV. These are sums over its phonons; the formula gives the same with Θ = 3270 K.
At lower temperatures [path integrals](../simulation/pimd.md), `beads=`, make the atoms quantum,
at the cost of a DFT for each bead.

## Pseudopotentials

**Overlapping cores.** A pseudopotential is that of the atom only beyond its core radius. In
compressed matter, and between the fast atoms of a hot liquid, two atoms come closer than the
sum of their radii. `last["core_overlap"]` tells how deep, 1 − d/(r₁ + r₂) of the closest
pair, with the radii where the projectors in the files end, and the calculator warns once above
0.35.

Measured on carbon, eight atoms off their sites at 4.2 to 8.5 g/cm³ and 10 000 K, against a
pseudopotential with all six electrons and a core radius of 0.7 bohr
([the numbers](verification.md#the-hugoniot-of-a-shock)): the forces of the norm-conserving file of PseudoDojo
(1.31 bohr) and of a PAW file (1.58 bohr) are within 1.1 % up to an overlap of 0.35, and
2.5 to 2.8 % off at 0.44 to 0.48 (PAW). The threshold is a sign to check, not a limit of the error: it was measured on carbon alone.

Prefer the file with the smallest radii, listed at the top of most files, and check the pressure and
the forces at the highest density with a harder one, or one with more electrons in the valence.

**Frozen cores.** The levels in the core stay filled. A level of energy ε is emptied as
exp(−(μ − ε)/k<sub>B</sub>T): it has to lie 12 k<sub>B</sub>T or more below the chemical potential
μ, where about 1e-5 of it is empty. At normal density the 1s level of carbon is 284 eV
deep and the 2p of aluminium 73 eV
([X-ray Data Booklet](https://xdb.lbl.gov/Section1/Table_1-1a.htm)), good to about
270 000 K and 70 000 K; compression moves both. Transition metals need their semicore
levels in the valence.

## Bands, cutoff and cell

- **Bands.** Leave `bands` out: the calculator takes those the temperature needs and
  adds some where the highest still holds electrons
  ([hot electrons](hot-electrons.md#the-calculator-with-hot-electrons)). 64 atoms of
  carbon at 6.46 g/cm³, 128 filled bands when cold, take 158 at 6000 K, 186 at 10 000 K and 240 at 20 000 K.
  From 3 eV on the electrons above them count as a [free gas](hot-electrons.md#electrons-above-the-bands).
- **Cutoff.** A warning tells when the bands reach half of `encut`. The pressure of a fixed cutoff
  lacks the Pulay stress; compare the pressure of one configuration at a higher `encut`.
- **k-points.** Γ alone is not enough for 64 atoms: of one configuration of liquid carbon at
  6.46 g/cm³ and 10 000 K, 3 × 3 × 3 k-points lower the internal energy by 0.15 eV per atom and
  the pressure by 4 GPa, and 2 × 2 × 2 are within 5 meV and 0.2 GPa of them. Run with
  2 × 2 × 2, or run with Γ and correct the means: compute some twenty frames of the run far
  apart in time with both, and add the mean difference to the columns of `thermo`. This is how the states above
  were made:

    <!-- skip-test -->
    ```python
    import numpy as np

    low = DFT(1000.0, kpoints=(1, 1, 1), electron_temperature=t, symmetry=False)
    high = DFT(1000.0, kpoints=(2, 2, 2), electron_temperature=t, symmetry=False)
    change = []
    for frame in frames:  # t and frames: the temperature and some configurations of a run
        a, b = (dft.compute(frame, ("energy", "forces", "virial")) for dft in (low, high))
        change.append((b.energy - b.entropy_term - a.energy + a.entropy_term,
                       (np.trace(a.stress) - np.trace(b.stress)) / 3))  # fmt: skip
    energy, pressure = np.mean(change, axis=0)  # eV and GPa
    run = run.with_columns(run["internal_energy"] + energy, run["pressure"] + pressure)
    ```

    Of 64 atoms it was −0.11 to −0.20 eV per atom and −5 to −9 GPa.
- **Size and time.** Pressures and energies converge fast with the size of the cell; the
  melting line does not: a small periodic crystal superheats by thousands of kelvin.

## With the Hugoniostat

[`ensemble="nphug"`](../simulation/hugoniostat.md) on a `DFT` with an `electron_temperature` drives
the internal energy to the Hugoniot, but the temperature of the electrons stays the one given while that of
the atoms is found by the run. The state is on the Hugoniot only where the two agree: run
again with the mean temperature of the last run until they do. It gives one state at a
pressure, where runs at constant volume are points of the equation of state that serve any reference.
