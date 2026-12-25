# Shocks and warm dense matter

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#the-hugoniot-of-a-shock)</p>

Behind a strong shock, or deep inside a planet, matter can be several times as dense as at
rest. It is also so hot that not only the atoms but also the electrons are excited. You
can simulate such matter by molecular dynamics with `DFT(electron_temperature=T)`. Set T
to the temperature of the atoms. The forces and the pressure then follow from the free
energy of the electrons at this temperature.

A cell of 64 to 256 atoms is too small to contain a shock front, but it does not need one.
The state behind a steady shock is an equilibrium state. It lies on the Hugoniot, where
its energy, volume and pressure satisfy E − E₀ = ½(P + P₀)(V₀ − V). You run a few
temperatures at the same volume, so that they enclose this state, and
[`shock_hugoniot`](../properties/shock-hugoniot.md) finds it between them.

The example compresses diamond to 8 g/cm³ and runs 64 atoms at two temperatures:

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

The table lists states of carbon found in this way. These runs used only Γ and were then
corrected as described [below](#bands-cutoff-and-cell):

| Density (g/cm³) | Phase | T (K) | P (GPa) | U<sub>s</sub> (km/s) | u<sub>p</sub> (km/s) |
|---|---|---|---|---|---|
| 5.5 | diamond | 4570 ± 60 | 471.5 ± 0.2 | 19.28 | 6.96 |
| 7.5 | liquid | 16 750 ± 80 | 1366 ± 2 | 27.04 | 14.37 |
| 8.0 | liquid | 31 830 ± 90 | 1828 ± 8 | 30.46 | 17.07 |
| 8.5 | liquid | 50 830 ± 80 | 2419 ± 5 | 34.25 | 20.09 |

Keep two cautions in mind when you use these numbers:

- **Overlapping cores.** The state at 8.5 g/cm³ lies between runs whose closest atoms
  overlap by up to 0.44 and 0.50. This norm-conserving pseudopotential was
  [measured](#pseudopotentials) only up to 0.38.
- **The shock velocity.** The first liquid state that can be compared with measurements
  has u<sub>p</sub> = 17.07 km/s. Its U<sub>s</sub> is 2.0 % above the measurements, about
  2.5 times their error. The cause is not known.

![The Hugoniot of diamond: pressure against density, shock velocity against particle velocity, temperature against pressure](images/warm-dense-matter.png)

*Diamond shocked from 3.515 g/cm³: the states of MDAPY (PBE), the measurements of [Gregor
et al. (2017)](../reference/references.md#gregor2017) along ⟨110⟩, and the state between
two points of the tables of [Militzer et al.
(2021)](../reference/references.md#militzer2021) (FPEOS). The error bars of MDAPY contain
only the error from the length of the runs; [the other
errors](verification.md#the-hugoniot-of-a-shock) are larger.*

**Where it melts.** At 6.46 g/cm³, neither phase has a state on the Hugoniot. The
superheated solid is still below the Hugoniot at 10 000 K and melts at 11 000 K, while the
liquid is already above it at 8000 K. The matter at this density is a mixture of both
phases. A cell with a single phase does not tell you their fractions. In this region, pass
`phases` to `shock_hugoniot` and look at both phases. Use the [mean squared
displacement](../analysis/msd.md) to check that each run stayed in the phase you named.

## Free energy and internal energy

`compute` returns the free energy of the electrons, F = E − TS. The forces and the virial
are its derivatives. The conservation laws of a shock, and also a heat capacity, need the
internal energy instead. It is `energy` minus `entropy_term`:

| Where | Name | Meaning |
|---|---|---|
| the result of `compute`, and the `info` of a label | `entropy_term` | −TS of the electrons (eV), which is part of `energy`; `None` without `electron_temperature`, because the entropy of a `smearing` is only numerical |
| `thermo` of molecular dynamics | `internal_energy` | the internal energy with the kinetic energy of the atoms (eV): `total_energy` minus `entropy_term` |

`potential_energy` and `total_energy` contain the free energy. In a run with `"nve"`,
`total_energy` is conserved. `internal_energy` is not, because the electrons are held at
their temperature and exchange heat.

The difference is large. For carbon at 8 g/cm³, −TS is −1.3 eV per atom at 20 000 K and
−4.0 eV at 35 000 K. If you used the free energy instead of the internal energy, the state
at 35 000 K would still lie below the Hugoniot, although the correct crossing is at 31 800
K.

PBE and LDA are functionals for cold electrons. With `functional="kdt16"` or
`"lda_gdsmfb"`, exchange and correlation are also a [free
energy](functionals.md#free-energies-for-hot-electrons), and their entropy is part of
`entropy_term`.

## The state before the shock

**The energy.** E₀ is the internal energy of the crystal at rest. Compute it with the same
pseudopotentials, cutoff and functional as the runs, and with k-points that are converged
for its own cell.

**The volume and the pressure.** V₀ is the volume in the experiment. P₀ is zero or the
pressure in the experiment.

**The vibrations.** The atoms of the crystal at rest vibrate as quantum oscillators. In
light and stiff crystals, their zero-point energy is not small. The hot atoms of the runs,
in contrast, are classical. Well above its Debye temperature, a crystal has the classical
energy 3k<sub>B</sub>T per atom, and this value *includes* the zero-point energy. E₀ must
therefore include it too. You can compute it from the [phonons](dfpt.md):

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

For diamond at 3.515 g/cm³, the vibrations add 0.186 eV per atom at 300 K, of which 0.180
eV are already present at 0 K. The classical energy at 300 K, 0.078 eV, would miss more
than half of this. Without any vibrations in E₀, the state at 8 g/cm³ above would be 1500
K colder.

## Classical atoms

The atoms of the runs are classical. The error at a temperature T is the energy of the
quantum oscillators minus 3k<sub>B</sub>T. Per atom, it is about 3k<sub>B</sub>Θ²/(20 T),
where the Debye temperature Θ follows from the phonons at the density of the run.

For diamond at 6.46 g/cm³, the sum over its phonons is 23 meV per atom at 6000 K and 14
meV at 10 000 K, and the formula with Θ = 3270 K agrees. For comparison, 3k<sub>B</sub>T
is 1.55 and 2.59 eV at these temperatures.

At lower temperatures, you can treat the atoms as quantum particles with [path
integrals](../simulation/pimd.md), `beads=`. This costs one DFT calculation for each bead.

## Pseudopotentials

**Overlapping cores.** A pseudopotential reproduces the atom only outside its core radius.
In compressed matter, and between the fast atoms of a hot liquid, two atoms can come
closer than the sum of their core radii. `last["core_overlap"]` tells you by how much: it
is 1 − d/(r₁ + r₂) for the closest pair, where the radii are those at which the projectors
in the files end. The calculator warns once when the overlap exceeds 0.35.

The effect was measured on carbon, with eight atoms displaced from their sites at 4.2 to
8.5 g/cm³ and 10 000 K. The reference was a pseudopotential with all six electrons and a
core radius of 0.7 bohr ([the numbers](verification.md#the-hugoniot-of-a-shock)). The
table shows the error of the forces for the norm-conserving file of PseudoDojo (1.31 bohr)
and a PAW file (1.58 bohr):

| Overlap | Error of the forces |
|---|---|
| up to 0.35, both files | at most 1.1 % |
| 0.38, norm-conserving | 0.8 % |
| 0.44 to 0.48, PAW | 2.5 to 2.8 % |

The threshold tells you when to check. It does not bound the error, because it was
measured on carbon alone. Prefer the pseudopotential with the smallest radii, which most
files list at the top. Check the pressure and the forces at the highest density with a
harder pseudopotential, or with one that has more valence electrons.

**Frozen cores.** The levels in the core stay filled in the calculation. In reality, a
level of energy ε is emptied as exp(−(μ − ε)/k<sub>B</sub>T). It must therefore lie at
least 12 k<sub>B</sub>T below the chemical potential μ, where about 1e-5 of it is empty.
At normal density, the 1s level of carbon is 284 eV deep and the 2p level of aluminium 73
eV ([X-ray Data Booklet](https://xdb.lbl.gov/Section1/Table_1-1a.htm)). This is enough up
to about 270 000 K and 70 000 K. Compression moves both levels. Transition metals need
their semicore levels in the valence.

## Bands, cutoff and cell

- **Bands.** Do not set `bands`. The calculator then chooses the number that the
  temperature needs, and adds more if the highest band still contains electrons ([hot
  electrons](hot-electrons.md#the-calculator-with-hot-electrons)). For example, 64 atoms
  of carbon at 6.46 g/cm³ have 128 filled bands when cold. They need 158 bands at 6000 K,
  186 at 10 000 K and 240 at 20 000 K. From an electron temperature of 3 eV on, the
  electrons above the bands are included as a [free
  gas](hot-electrons.md#electrons-above-the-bands).
- **Cutoff.** The calculator warns when the bands reach half of `encut`. At a fixed
  cutoff, the pressure also lacks the Pulay stress. Compare the pressure of one
  configuration with the pressure at a higher `encut`.
- **k-points.** Γ alone is not enough for 64 atoms. In one configuration of liquid carbon
  at 6.46 g/cm³ and 10 000 K, 3 × 3 × 3 k-points lower the internal energy by 0.15 eV per
  atom and the pressure by 4 GPa compared with Γ. A mesh of 2 × 2 × 2 agrees with
  3 × 3 × 3 within 5 meV and 0.2 GPa. You can therefore run with 2 × 2 × 2. Or you run
  with Γ and correct the means: compute about twenty frames of the run, far apart in time,
  with both meshes, and add the mean difference to the columns of `thermo`. The states in
  the table above were computed in this way:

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

    For 64 atoms, the correction was −0.11 to −0.20 eV per atom and −5 to −9 GPa.

- **Size and time.** Pressures and energies converge fast with the size of the cell. The
  melting line does not, because a small periodic crystal can be superheated by thousands
  of kelvin.

## With the Hugoniostat

You can also run [`ensemble="nphug"`](../simulation/hugoniostat.md) with a `DFT` that has
an `electron_temperature`. The run then drives the internal energy to the Hugoniot at a
given pressure and finds the temperature of the atoms. The temperature of the electrons,
however, stays at the value you set. The state lies on the Hugoniot only if the two
temperatures agree. Repeat the run with the mean temperature of the last run until they
do.

This method yields one state at one pressure. Runs at constant volume are more widely
useful: they are points of the equation of state, and you can use them with any state
before the shock.
