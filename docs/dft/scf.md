# When the self-consistent field does not converge

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

If a self-consistent field has not converged after `max_iterations` steps, MDAPY raises
[`CalculationFailed`](../reference/api/utilities.md#mdapy.errors.CalculationFailed), and
the message contains the last energies. Look at the [log](logs.md) first. In a healthy
calculation the change of the energy and the residual of the density fall by about a
factor of ten every step or two. Compare what you see with the table below, which says
what to change. The [map of the self-consistent field](index.md#a-self-consistent-field)
shows which parameter acts on which stage.

If you compute many labels, you need not do this by hand for each: with `rescue=True` the
calculator tries the usual changes by itself, as [Rescuing a field](#rescuing-a-field)
explains.

| What the log or `last` shows | What to change |
|---|---|
| the energy of a slab, a surface, a vacancy or another cell of metal and vacuum creeps or oscillates | `preconditioner="ldos"` |
| the moments of a concentrated magnetic alloy, such as CrCoNi, wander or fall | `preconditioner="ldos"`. Dilute alloys with PAW, such as FeNi, converge better with the default |
| even with `preconditioner="ldos"`, moments that compete, such as those of chromium in expanded CrCoNi, wander from one arrangement to another | `relax_moments=True`. Start from several sets of moments and keep the lowest energy, see [Relaxing the moments](constraints.md#relaxing-the-moments-of-a-field-that-does-not-converge) |
| a large bulk cell of a magnetic metal, such as 54 atoms of iron, converges slowly | `kerker=3.0`, which takes about half the steps. Do not use it for molecules and slabs: with vacuum in the cell it takes more steps |
| the change and the residual jump up and down from step to step | a smaller `mixing`, 0.2 or 0.3, and more `max_iterations` |
| the absolute magnetization is larger than the number of electrons | the steps ran away: use a smaller `mixing`, 0.2 or 0.3 |
| a magnet loses its moments (`last["moments_lost"]`) or ends in another state | `magmoms`, with the signs and sizes that you expect, see [Magnetic states](magnetism.md) |
| the cell is a metal and `smearing="fixed"` is set | use a smearing, such as `"marzari-vanderbilt"`, with `sigma` |
| a warning says that there are too few bands, which happens if you set `bands` or use HSE06 (`last["electrons_above"]`) | more `bands` |
| a warning says that the energies of the last input and output densities differ (`last["energy_difference"]`) | the state is close to changing into another, often one with another moment: try other starting `magmoms` or a larger `sigma` |
| in a relaxation or in molecular dynamics, every calculation starts far from its solution | `restart=True` or `"second_order"` |

## Examples

The defaults suit bulk cells, including magnetic ones. For surfaces, vacancies, random
packings and other cells of metal and vacuum, `preconditioner="ldos"` converges better,
because it screens the metal but not the vacuum. It also helps with concentrated magnetic
alloys such as CrCoNi, but not with dilute ones computed with PAW, such as FeNi. This
example uses it for a slab, and tries again with gentler steps if that is not enough:

<!-- skip-test -->
```python
from mdapy.calculators import DFT
from mdapy.errors import CalculationFailed

# slab: a System of a metal slab with vacuum, periodic along a, b and c
dft = DFT(600.0, preconditioner="ldos")
try:
    result = dft.compute(slab, ("energy", "forces", "virial"))
except CalculationFailed:  # not yet: a smaller share of the residual, more steps
    dft = DFT(600.0, preconditioner="ldos", mixing=0.2, max_iterations=200)
    result = dft.compute(slab, ("energy", "forces", "virial"))
print(dft.last["iterations"])
```

## Rescuing a field

A training set of a magnetic alloy contains hundreds of cells, and a few of them do not
converge with the settings that suit the others. With `rescue=True` the calculator starts
such a cell again with other settings, called remedies. It tries one remedy after another
until one converges:

<!-- skip-test -->
```python
from mdapy.calculators import DFT
from mdapy.errors import CalculationFailed
from mdapy.io import read_trajectory, write

dft = DFT(600.0, magmoms={"Cr": -1.0, "Co": 1.5, "Ni": 0.6}, rescue=True, log="dft.log")
labels = []
for frame in read_trajectory("cells.xyz"):
    try:
        result = dft.compute(frame, ("energy", "forces", "virial"))
    except CalculationFailed as error:  # every remedy failed
        print(error)
        continue
    labels.append(result.attach(frame))
write("labels.xyz", labels)
```

| Remedy | What it changes | Steps at most, at the defaults |
|---|---|---|
| | the first attempt, as without `rescue` | 100 |
| `"mixing"` | `mixing` 0.2, or that given where it is smaller; twice `max_iterations` | 200 |
| `"preconditioner"` | `"ldos"` in place of `"kerker"`, or the reverse, with the mixing given | 100 |
| `"moments"` | the [relaxation of the moments](constraints.md#relaxing-the-moments-of-a-field-that-does-not-converge), from the density of the first attempt, or, if that attempt ended with an impossible magnetization, from the first remedy that did not | 40 held fields of 100, the free one of 100 |

A cell that converges at the first attempt costs nothing more, and its result is the same
to the last bit. The remedies also run if a field converges to a larger absolute
magnetization than there are electrons, because no density can have that. The first two
remedies start from the density and moments of the first attempt. If that attempt began
from the previous calculation (`restart`), they start from the free atoms and `magmoms`
instead. The energy, the forces and the stress are always converged to the `tolerance` you
gave, never to a looser one. The [log](logs.md) says which attempt is running, and if
every remedy fails, `CalculationFailed` lists them.

**A rescue finds a self-consistent state, whose energy, forces and stress belong together.
This need not be the lowest state**, nor the one that `magmoms` describes, because a
magnetic cell has many states. If you need the lowest, start from several sets of moments
and compare the energies, as [Magnetic states](magnetism.md) shows.

### What to expect

We tried `rescue=True` on 17 small cells of magnetic Cr–Co–Ni and Fe–Ni alloys, with 2 to 31
atoms, that do not converge within 100 steps at the defaults:

| Outcome | Cells | The same cells with the defaults and `max_iterations=300` |
|---|---:|---|
| a label by `"mixing"` | 8 | all 8 converge |
| a label by `"preconditioner"` | 0 | |
| a label by `"moments"` | 7 | none converges |
| no label: every remedy failed | 2 | none converges |

- **More steps can replace `"mixing"`, but not `"moments"`.** Without `rescue`, a larger
  `max_iterations` gives the first eight cells a label too.
- **A label may be in a higher state.** One of the eight lies 4.9 meV per atom above the
  state that the defaults reach in 300 steps, and MDAPY warned about it. In another it is
  the defaults that end higher, by 2.2 meV per atom. MDAPY can only warn if the first
  attempt had passed through a state that is lower by more than 2 meV per atom.
- **The seven labels from `"moments"` could not be checked.** Nothing else converged for
  these cells, so there is no other state to compare with.
- **`"preconditioner"` helps slabs with much vacuum.** An Al(100) slab of 48 layers with
  100 Å of vacuum, and one of 72 layers with 60 Å, do not converge with `"kerker"`,
  neither at the defaults nor with the smaller mixing. With `"ldos"` they converge in 10
  and 14 steps. With 48 layers and 40 Å the defaults converge.
- **The two cells without a label are almost empty**: they have 411 and 1149 Å³ per atom.

### What stays held

If you asked the calculator to hold something, such as a total moment, no remedy lets it
go. A remedy that would have to is left out:

| What you set | `"mixing"` | `"preconditioner"` | `"moments"` |
|---|---|---|---|
| no spin | yes | yes | left out: no moments |
| `magmoms`, collinear | yes | yes | yes; left out where all are zero |
| `total_magnetization` | kept | kept | left out |
| `constrain_moments` | kept | kept | left out |
| `hubbard` | kept | kept | kept |
| `charge` | kept | kept | kept |
| `spin_orbit`, noncollinear moments, `spin_spiral` | kept | kept | left out: it needs collinear moments |

Some calculations use only a part of this, or refuse it:

- With `hessian=True` the relaxation of the moments is left out too, because it may end in a
  field that is still held.
- A response, such as the [dielectric tensor](dielectric.md) or [phonons](dfpt.md), first
  converges the field further. This step is not rescued, because the response belongs to the
  state it started from.
- With `electron_temperature`, a rescued field may turn out to need more bands. It then
  goes on from the rescued density with the settings of the remedy.
- `rescue` cannot be combined with `relax_moments`, which it already contains, nor with
  `excitation`, whose orbitals have to be followed from step to step.
  [Electronic stopping](electronic-stopping.md) refuses it too.

### What the label tells

For each rescued calculation MDAPY prints a warning of one line, and `last["rescue"]`
contains the details:

| Key | Meaning |
|---|---|
| `remedy`, `tried` | the remedy that converged, and all that ran |
| `steps` | the steps of the first attempt and of each remedy; 0 if a remedy ran out of GPU memory |
| `settings` | what the remedy changed |
| `returned` | `"free"`, or `"held"` if the relaxation of the moments ended in a state where small constraint fields still act on the moments |
| `turned`, `gone` | with `magmoms`, the number of atoms whose moment is now opposite to the starting one, and of those whose moment fell below 0.1 Bohr magneton |
| `above_first` | in eV per atom, how far the energy lies above the lowest one that the first attempt had while its residual was below 1e-3 eV per atom; `None` if the residual was never that small. The warning mentions it if it is above 0.002 |

`attach` writes the name of the remedy, or `"none"`, into the `info` of the frame as
`rescue`, and the whole record into `info["dft"]["rescue"]`.

### Labels far too high

A label in a state far above the others harms a training set more than a missing label
does. `above_first` can only find a state that lies above one the same calculation has
passed through. So compare the labels with each other as well, before training and after:

- **Before training**, plot the energy per atom against the volume per atom for the frames
  of one composition. They follow a curve. Look at the frames that lie far above it, the
  rescued ones first.
- **After training**, look at the frames whose energy the model misses by far more than
  the others. A model that sees only the positions predicts the same energy for similar
  structures, so a label in another magnetic state stands out.

<!-- skip-test -->
```python
import numpy as np
from mdapy.io import read_trajectory

frames = list(read_trajectory("labels.xyz"))  # of one composition
volume = np.array([f.box.volume / len(f) for f in frames])
energy = np.array([f.info["energy"] / len(f) for f in frames])
fit = np.polynomial.Polynomial.fit(volume, energy, 3)
above = energy - fit(volume)
for k in np.argsort(-above)[:10]:  # the highest, in eV per atom
    print(k, frames[k].info["rescue"], frames[k].info["magnetization"], above[k])

calm = [f for f in frames if f.info["rescue"] == "none"]  # without the rescued ones
```

Compute a suspicious frame again from other starting moments and keep the lower state, or
leave the frame out.

### In molecular dynamics and relaxations

With `restart=True` or `"second_order"` each calculation starts from the density of the
previous one. If it does not converge from there, MDAPY runs it again from the free atoms
and `magmoms`, and the remedies start from there as well. It may then end
in another magnetic state, and the energy jumps between two steps. If your molecular
dynamics must stay in one state, leave `rescue` off, or check `last["rescue"]` after each
step.
