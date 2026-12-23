# Shocks and warm dense matter

<p class="runs-on" markdown>**Runs on** an NVIDIA GPU, or an AMD GPU with ROCm · [How it was checked](verification.md#the-hugoniot-of-a-shock)</p>

Matter behind a strong shock, or deep in a planet, is as dense as several times that at
rest, and so hot that its electrons are excited with its atoms.
Molecular dynamics on `DFT(electron_temperature=T)` describes it: the electrons at the
temperature of the atoms, the forces and the pressure those of their free energy. A cell of
64 to 256 atoms holds no shock front, and needs none: a state behind a steady shock is an
equilibrium state, on the Hugoniot where its energy, volume and pressure satisfy
E − E₀ = ½(P + P₀)(V₀ − V). Runs at a volume and a few temperatures enclose it, and
[`shock_hugoniot`](../properties/shock-hugoniot.md) finds it.

Diamond, compressed to @@RHO@@ g/cm³:

@@EXAMPLE@@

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
take up and give heat. Of carbon at 6.46 g/cm³ and 20 000 K −TS is @@TS@@ eV per atom: with the
free energy in its place the Hugoniot would be @@SHIFT@@.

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

cold = DFT(1000.0, kpoints=(8, 8, 8), smearing="fixed", tolerance=1e-10)
static = cold.compute(primitive).energy / 2  # eV per atom, at V0
vibrations = electronic_structure(primitive, cold).phonons(3)
e0 = static + vibrations.thermal([300.0]).energy[0]
```

For diamond at 3.515 g/cm³ this is 0.186 eV per atom at 300 K, of which 0.180 eV is there at 0 K:
the classical energy at 300 K, 0.078 eV, would leave out more than half of it.

## Classical atoms

The atoms of the runs are classical. What this leaves out at a temperature T is the energy
of the quantum oscillators less 3k<sub>B</sub>T, about k<sub>B</sub>Θ²/(20 T) per atom of a
Debye temperature Θ, from the phonons at the density of the run:
23 meV per atom for
diamond at 6.46 g/cm³ and 6000 K, 14 meV at 10 000 K, against a 3k<sub>B</sub>T of 1.55 and 2.59 eV.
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
(1.31 bohr) and of a PAW file (1.58 bohr) are within 1.1 % up to an overlap of 0.35, and 2.5 to 2.8 % off at 0.44 to 0.48. The
threshold is a sign to check, not a limit of the error: it was measured on carbon alone.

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
- **Cutoff.** A warning tells when the bands reach half of `encut`. The pressure of a fixed cutoff
  lacks the Pulay stress; compare the pressure of one configuration at a higher `encut`.
- **k-points.** Γ alone is not enough for 64 atoms: of one configuration of liquid carbon at
  6.46 g/cm³ and 10 000 K, 3 × 3 × 3 k-points lower the internal energy by 0.15 eV per atom and
  the pressure by 4 GPa, and 2 × 2 × 2 are within 5 meV and 0.2 GPa of them. Run with
  2 × 2 × 2, or run with Γ and correct the means: compute some twenty frames of the run far
  apart in time with both, and add the mean difference to the columns of `thermo`. @@KPOINTS@@
- **Size and time.** Pressures and energies converge fast with the size of the cell; the
  melting line does not: a small periodic crystal superheats by thousands of kelvin.

## With the Hugoniostat

[`ensemble="nphug"`](../simulation/hugoniostat.md) on a `DFT` with an `electron_temperature` drives
the internal energy to the Hugoniot, but the temperature of the electrons stays the one given while that of
the atoms is found by the run. The state is on the Hugoniot only where the two agree: run
again with the mean temperature of the last run until they do. It gives one state at a
pressure, where runs at constant volume are points of the equation of state that serve any reference.
