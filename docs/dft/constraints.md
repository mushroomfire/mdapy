# Constrained moments

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

With `constrain_moments`, the moment of each atom is held at its value in `magmoms`. The
energy, the forces and the virial are those of the cell with those moments, a state the
self-consistent field would leave without the hold: the energy of moments larger or
smaller than the ground state's, as in the longitudinal fluctuations of a magnet heated
toward its Curie point, or labels of moments, energies and forces for a model of both:

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# cell: a System of bcc iron, periodic along a, b and c
for m in (1.6, 2.0, 2.4, 2.8):
    dft = DFT(600.0, magmoms={"Fe": m}, constrain_moments=True, moment_radius=1.2)
    energy = dft.compute(cell).energy
    print(m, energy, dft.last["magnetic_moments"], dft.last["constraint_fields"])
```

The moment of atom I is M<sub>I</sub> = Σ w(|r − τ<sub>I</sub>|) m(r) dV over the grid, m
the magnetization density, w 1 within the inner radius of its sphere and 0 beyond the
outer one, 1.2 times longer, between them a cubic of zero slope at both ends. By default
the outer radius is 0.99 of half the distance from the atom's species to the nearest
atom, periodic images included, as Quantum ESPRESSO takes it, so that no two spheres meet;
`moment_radius` gives one for all atoms. The values are the moments of those spheres,
which depend on their radii. The energy of the constraint,
Σ μ0<sub>I</sub> (M<sub>I</sub> − m<sub>I</sub>) + λ (M<sub>I</sub> − m<sub>I</sub>)²
with λ the `constraint_strength`, puts the field
μ<sub>I</sub> = μ0<sub>I</sub> + 2λ (M<sub>I</sub> − m<sub>I</sub>) into the potential
of each sphere, w μ<sub>I</sub> added to that of spin up and taken from that of spin down.

- `True` or `"exact"`: the self-consistent field runs again from its last density, each
  μ0<sub>I</sub> raised by 2λ (M<sub>I</sub> − m<sub>I</sub>), until every moment is
  within 1e-4 Bohr magneton of its value; `last["constraint_steps"]` counts the runs. The
  energy of the constraint is then below 1e-5 eV, and the energy that of the held state.
  A larger λ reaches the values in fewer runs; after 50 the computation raises
  `CalculationFailed`.
- `"penalty"`: one self-consistent field with λ (M<sub>I</sub> − m<sub>I</sub>)² alone,
  Quantum ESPRESSO's `constrained_magnetization = "atomic"` with its `lambda`. The moments
  stop short of their values, the nearer the larger λ, and the energy holds that of the
  constraint.

In both, `last["constraint_fields"]` gives μ<sub>I</sub> in eV per Bohr magneton, minus
the derivative of the energy by the value m<sub>I</sub>: the force on the moment, as
the forces are on the atoms. The forces and the virial hold the terms of the spheres as
they move with the atoms and strain with the cell. Along a relaxation or molecular
dynamics give `moment_radius`: the default radius follows the shortest distance, and
the forces do not count its change.

Of [noncollinear spins](noncollinear.md#noncollinear-magnetism) and
[spin-orbit coupling](noncollinear.md#spin-orbit-coupling) the moments are vectors, each held at its
vector in `magmoms` (a number stands along z): **M**<sub>I</sub> the sphere's integral of
the magnetization **m**, the field **μ**<sub>I</sub> a vector added to the magnetic
potential **B**, and `last["magnetic_moments"]` and `last["constraint_fields"]` (N, 3).
A moment held in size and direction gives the energy of a canted or tilted state, or with
spin-orbit coupling that of a moment turned away from the easy axis:

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.properties.phonons import primitive_cell

iron = primitive_cell(build_crystal("bcc", 2.83, elements="Fe"))
dft = DFT(800.0, kpoints=(12, 12, 12), spin_orbit=True, pseudopotentials="pd-fr",
          magmoms={"Fe": (2.2, 0.0, 0.0)}, constrain_moments=True)  # fmt: skip
dft.compute(iron)  # its moment held along x
```

## Labels of the moments

`attach` writes the moments into the system as the column `magmoms` and the force on each,
−∂E/∂**m**, as `mforces`, which [extended XYZ](../reference/formats/extxyz.md) files keep:
numbers of collinear spins, vectors of noncollinear ones. A set of such frames labels a
model of both the atoms and their moments:

<!-- skip-test -->
```python
from mdapy.io import read, write

dft = DFT(600.0, magmoms={"Fe": 2.0}, constrain_moments=True, moment_radius=1.2)
frame = dft.compute(cell).attach(cell)
write("labels.xyz", frame)

frame = read("labels.xyz")
frame["magmoms"]  # Bohr magnetons
frame["mforces"]  # eV per Bohr magneton
frame.info["dft"]["constraint_radii"]  # {"Fe": 1.2}, in Å
```

- The `energy` of the frame is that of the held state, `mforces` minus its derivative by
  `magmoms`, and `forces` minus its derivative by the positions at these moments.
- `"penalty"` gives both columns too, at the moments its field reaches, in one
  self-consistent field. The `energy` of the frame is then that of the result less
  `constraint_energy`.
- [`rescue=True`](scf.md#rescuing-a-field) keeps the constraint in all it tries.
- Without `constrain_moments`, a computation with spin gives `magmoms` alone, the moments
  of spheres of `moment_radius` with a sharp edge.

The moments depend on the radius of the spheres, and the default one on the distances in
each cell: give one `moment_radius` for every label of a set.

Labels of collinear and of noncollinear spins belong in one set: parallel noncollinear
moments give the collinear energy, and with PBE the energy turns from it smoothly as the
moments tilt, at second order in the angle
([Noncollinear magnetism](noncollinear.md#noncollinear-magnetism)).

## Relaxing the moments of a field that does not converge

In alloys whose magnetic moments compete, such as CrCoNi expanded a few percent, the
energy hardly changes as the moments of some atoms turn or shrink, and the
self-consistent field can wander among such arrangements without converging. With
`relax_moments=True` a field of collinear spin that does not converge in `max_iterations`
relaxes its moments instead of failing:

1. the moment of each atom in its sphere, from the last density, becomes its target;
2. a field with each moment held near its target by a penalty λ (M − t)², first
   λ = 1 eV per Bohr magneton², converges readily, the soft arrangements held. It
   minimizes the energy plus the penalty: a step downhill of length 1/(2λ), stable however
   long, and its field μ<sub>I</sub> = 2λ (M<sub>I</sub> − t<sub>I</sub>) is minus the
   derivative of the energy by the moment;
3. its moments become the next targets and the held field runs again from its density.
   λ halves after a held field that converges in half of `max_iterations`, so that the
   steps along the soft arrangements grow, and doubles after one that does not, which runs
   again, between 0.01 and 8; below 0.05 eV per Bohr magneton the held fields converge a
   hundred times tighter. Until the largest field is below 0.002 eV per Bohr magneton, at
   most 40 held fields, or until one does not converge at the strongest hold, 8;
4. the free field runs from that density. Should it not converge although the held fields
   reached 0.002 eV per Bohr magneton, the last held field is the result, with a warning: its
   fields vanishing, it is a solution of the free equations. Its energy is that of the held
   field less the energy of the constraint, its moments off the free ones by the field over the stiffness of each
   (some 1e-3 Bohr magneton) and its energy by the square of that.

<!-- skip-test -->
```python
# alloy: a System of chromium, cobalt and nickel, periodic along a, b and c
dft = DFT(600.0, magmoms={"Cr": -1.0, "Co": 1.5, "Ni": 0.6}, preconditioner="ldos",
          relax_moments=True)  # fmt: skip
energy = dft.compute(alloy).energy
# the largest field, strength and steps of each held field, the steps of the free one
relaxed = dft.last["moment_relaxation"]
```

A field that converges is returned as it is, so `relax_moments` costs nothing where it is
not needed and can stay on through a whole set of cells. For the labels of a
machine-learned potential take [`rescue=True`](scf.md#rescuing-a-field), which tries two
cheaper remedies first and relaxes the moments last.

### When to use it

- **Collinear magnetic cells whose field does not converge**: alloys and compounds whose
  moments compete, such as CrCoNi expanded, whose chromium is frustrated. Take it with
  `preconditioner="ldos"`, which converges more of these cells in the first field.
- **For the lowest of several states, from several first moments.** Such cells hold many
  self-consistent arrangements of their moments a few meV per atom apart, and the field
  ends in one near its first moments: the relaxation gives a result, not the lowest.
  Start from several first moments, such as random signs for the moments of chromium,
  and keep the lowest energy:

<!-- skip-test -->
```python
import numpy as np

rng = np.random.default_rng(1)
symbols = alloy["element"].to_list()
lowest = np.inf
for _ in range(8):
    sign = iter(rng.choice([-1.0, 1.0], symbols.count("Cr")))
    first = [{"Co": 2.0, "Ni": 1.0}.get(s) or 2.0 * next(sign) for s in symbols]
    dft = DFT(600.0, magmoms=first, preconditioner="ldos", relax_moments=True)
    lowest = min(lowest, dft.compute(alloy).energy)
```

In CrCoNi of 27 atoms expanded by 8 and 12 %, where neither the defaults nor Quantum
ESPRESSO converge, every start gave a result; one random start ended on average 2.9 and
7.6 meV per atom above the lowest state found, the lowest of eight 0.2 and 1.4: see
[How it was checked](verification.md#moments-that-compete).
