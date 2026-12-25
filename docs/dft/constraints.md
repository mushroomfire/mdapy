# Constrained moments

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

A self-consistent calculation finds the magnetic moments of the ground state. With
`constrain_moments` you hold the moment of each atom at its value in `magmoms` instead,
and compute the energy, the forces and the virial of the cell with those moments. This is
useful

- for the energy at moments larger or smaller than those of the ground state, as in the
  longitudinal fluctuations of a magnet near its Curie temperature;
- for labels of a model that predicts energies and forces for given moments.

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# cell: a System of bcc iron, periodic along a, b and c
for m in (1.6, 2.0, 2.4, 2.8):
    dft = DFT(600.0, magmoms={"Fe": m}, constrain_moments=True, moment_radius=1.2)
    energy = dft.compute(cell).energy
    print(m, energy, dft.last["magnetic_moments"], dft.last["constraint_fields"])
```

## What is held

**The moment of an atom** is the integral of the magnetization density m(r) over a sphere
around the atom, M<sub>I</sub> = Σ w(|r − τ<sub>I</sub>|) m(r) dV over the grid. The
weight w is 1 within an inner radius and 0 beyond the outer radius, which is 1.2 times
larger. Between them w is a cubic polynomial whose slope is zero at both ends. The moments
therefore depend on the radii.

By default, the outer radius is 0.99 of half the distance from any atom of the species to
its nearest atom, periodic images included. No two spheres then overlap, and Quantum
ESPRESSO uses the same radius. `moment_radius` sets one outer radius for all atoms.

**The constraint** adds the energy Σ μ0<sub>I</sub> (M<sub>I</sub> − m<sub>I</sub>) + λ
(M<sub>I</sub> − m<sub>I</sub>)², where m<sub>I</sub> is the value in `magmoms` and λ is
the `constraint_strength`. It acts on the electrons in each sphere through the field
μ<sub>I</sub> = μ0<sub>I</sub> + 2λ (M<sub>I</sub> − m<sub>I</sub>): w μ<sub>I</sub> is
added to the potential of spin up and subtracted from the potential of spin down.

There are two ways to apply it:

- `True` or `"exact"` reaches the given moments. The self-consistent calculation runs
  again from its last density, each time with μ0<sub>I</sub> increased by 2λ
  (M<sub>I</sub> − m<sub>I</sub>), until every moment is within 1e-4 Bohr magneton of its
  value. The energy of the constraint is then below 1e-5 eV, so the energy is that of the
  held state. `last["constraint_steps"]` counts the runs. A larger λ needs fewer of them.
  If 50 runs are not enough, the calculator raises `CalculationFailed`.
- `"penalty"` runs one self-consistent calculation with λ (M<sub>I</sub> − m<sub>I</sub>)²
  alone, like Quantum ESPRESSO's `constrained_magnetization = "atomic"` with its `lambda`.
  The moments do not quite reach their values, but come closer with a larger λ. The energy
  includes the energy of the constraint.

With both, `last["constraint_fields"]` contains μ<sub>I</sub> in eV per Bohr magneton. It
is minus the derivative of the energy with respect to the value m<sub>I</sub>, that is,
the force on the moment in the same sense as the forces on the atoms.

The forces and the virial include the terms that arise because the spheres move with the
atoms and strain with the cell. For a relaxation or molecular dynamics, give
`moment_radius`. The default radius follows the shortest distance, and the forces do not
include its change.

## Noncollinear moments

With [noncollinear spins](noncollinear.md#noncollinear-magnetism) and [spin-orbit
coupling](noncollinear.md#spin-orbit-coupling), the moments are vectors. Each is held at
its vector in `magmoms`, and a number stands for a moment along z. **M**<sub>I</sub> is
then the integral of the magnetization **m** over the sphere, and the field
**μ**<sub>I</sub> is a vector added to the magnetic potential **B**.
`last["magnetic_moments"]` and `last["constraint_fields"]` have the shape (N, 3).

Holding both size and direction gives the energy of a canted or tilted state. With
spin-orbit coupling, it gives the energy of a moment turned away from the easy axis:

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

`attach` writes two columns into the system: the moments as `magmoms`, and the force on
each moment, −∂E/∂**m**, as `mforces`. They are numbers for collinear and vectors for
noncollinear spins, and [extended XYZ](../reference/formats/extxyz.md) files keep them. A
set of such frames contains the labels for a model of both the atoms and their moments:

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

- With `True` or `"exact"`, the `energy` of the frame is that of the held state. `mforces`
  is minus its derivative with respect to `magmoms`, and `forces` is minus its derivative
  with respect to the positions at these moments.
- With `"penalty"`, one self-consistent calculation gives both columns, at the moments
  that it reaches. The `energy` of the frame is then the energy of the result minus
  `constraint_energy`.
- [`rescue=True`](scf.md#rescuing-a-field) keeps the constraint in all its attempts.
- Without `constrain_moments`, a calculation with spin writes the column `magmoms` but no
  `mforces` (with `hessian=True` they are written as zero). The moments are
  integrated in spheres of `moment_radius` with a sharp edge.

**Use one `moment_radius` for every label of a set.** The moments depend on the radius of
the spheres, and the default radius depends on the distances in each cell.

Labels with collinear and with noncollinear spins can be combined in one set. Parallel
noncollinear moments give the collinear energy. With PBE, the energy departs from it
smoothly as the moments tilt, in second order of the angle ([Noncollinear
magnetism](noncollinear.md#noncollinear-magnetism)).

## Relaxing the moments of a field that does not converge

In some alloys the magnetic moments compete, for example in CrCoNi expanded by a few
percent. The energy then hardly changes when the moments of some atoms turn or shrink, and
the self-consistent calculation can wander among such arrangements without converging.
With `relax_moments=True`, a calculation with collinear spins that does not converge in
`max_iterations` relaxes its moments instead of failing:

1. The moment of each atom in its sphere, from the last density, becomes its target t.
2. A calculation runs with each moment held near its target by a penalty λ (M − t)², at
   first with λ = 1 eV per Bohr magneton². It converges easily because the penalty holds
   the soft arrangements. Because it minimizes the energy plus the penalty, it is a step
   downhill of length 1/(2λ), which is stable however long it is. Its field μ<sub>I</sub>
   = 2λ (M<sub>I</sub> − t<sub>I</sub>) is minus the derivative of the energy with respect
   to the moment.
3. The moments it reached become the next targets, and the held calculation runs again
   from its density. This repeats until the largest field is below 0.002 eV per Bohr
   magneton. It stops earlier after 40 held calculations, or when one does not converge at
   the strongest λ.
4. A free calculation, without the penalty, starts from the last density and gives the
   result.

The strength λ adapts between 0.01 and 8. It is halved after a held calculation that
converges within half of `max_iterations`, so that the steps along the soft arrangements
grow. It is doubled after one that does not converge, which then runs again. Once the
largest field is below 0.05 eV per Bohr magneton, the held calculations converge a hundred
times tighter.

Sometimes the free calculation does not converge although the fields have reached 0.002 eV
per Bohr magneton. The calculator then returns the last held calculation and warns. This
is justified because its fields nearly vanish, so that it solves the equations without a
penalty. Its energy is given without the energy of the constraint. Its moments differ from
the free ones by the field over the stiffness of each moment, some 1e-3 Bohr magneton, and
its energy differs by the square of that.

<!-- skip-test -->
```python
# alloy: a System of chromium, cobalt and nickel, periodic along a, b and c
dft = DFT(600.0, magmoms={"Cr": -1.0, "Co": 1.5, "Ni": 0.6}, preconditioner="ldos",
          relax_moments=True)  # fmt: skip
energy = dft.compute(alloy).energy
# the largest field, strength and steps of each held field, the steps of the free one
relaxed = dft.last["moment_relaxation"]
```

`relax_moments` changes nothing when a calculation converges, so you can leave it on for a
whole set of cells. For the labels of a machine-learned potential, use
[`rescue=True`](scf.md#rescuing-a-field) instead. It tries two cheaper remedies first and
relaxes the moments last.

### When to use it

- **For collinear magnetic cells that do not converge.** These are alloys and compounds
  whose moments compete, such as expanded CrCoNi, whose chromium is frustrated. Combine it
  with `preconditioner="ldos"`, with which more of these cells converge in the first
  attempt.
- **To search for the lowest of several states.** Such cells have many self-consistent
  arrangements of their moments, a few meV per atom apart, and the calculation ends in one
  near its starting moments. The relaxation therefore gives a solution, but not
  necessarily the lowest one. Start from several sets of moments, such as random signs for
  the moments of chromium, and keep the lowest energy:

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

We tested this on CrCoNi of 27 atoms expanded by 8 and 12 %, where neither the default
settings nor Quantum ESPRESSO converge. Every start gave a result. A single random start
ended on average 2.9 and 7.6 meV per atom above the lowest state found, and the lowest of
eight starts 0.2 and 1.4 meV. See [How it was
checked](verification.md#moments-that-compete).
