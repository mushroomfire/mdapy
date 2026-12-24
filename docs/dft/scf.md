# When the self-consistent field does not converge

<p class="runs-on" markdown>**Runs on** an NVIDIA GPU, or an AMD GPU with ROCm · [How it was checked](verification.md)</p>

A self-consistent field that has not converged after `max_iterations` steps raises
[`CalculationFailed`](../reference/api/utilities.md#mdapy.errors.CalculationFailed) with
its last energies. Its [log](logs.md) shows why: the change of the energy and the
residual of the density should fall by about a factor of ten every step or two. The
[map of the field](index.md#a-self-consistent-field) shows which parameter acts on which
stage.

For a set of labels, `rescue=True` tries the usual changes by itself:
[Rescuing a field](#rescuing-a-field).

| What the log or `last` shows | What to change |
|---|---|
| a slab, a surface, a vacancy or a cell of metal and vacuum that creeps or oscillates | `preconditioner="ldos"` |
| a concentrated magnetic alloy, such as CrCoNi, whose moments wander or fall | `preconditioner="ldos"`; dilute ones with PAW, such as FeNi, converge better with the default |
| with `preconditioner="ldos"` still, moments that compete, such as those of chromium in CrCoNi expanded, and a field that wanders among their arrangements | `relax_moments=True`, from several first moments, the lowest energy kept: see [Relaxing the moments](constraints.md#relaxing-the-moments-of-a-field-that-does-not-converge) |
| a large bulk cell of a magnetic metal that converges slowly, such as iron of 54 atoms | `kerker=3.0`, about half the steps; not for molecules and slabs, whose vacuum then takes more |
| the change and the residual jump up and down from step to step | a smaller `mixing`, 0.2 or 0.3, and more `max_iterations` |
| more absolute magnetization than there are electrons | the steps ran away: a smaller `mixing`, 0.2 or 0.3 |
| a magnet that loses its moments (`last["moments_lost"]`) or ends in another state | first moments of the expected signs and sizes, `magmoms`: see [Magnetic states](magnetism.md) |
| a metal with `smearing="fixed"` | a smearing, such as `"marzari-vanderbilt"`, with `sigma` |
| `last["top_occupation"]` above about 1e-3 | more `bands` |
| the steps of a relaxation or of molecular dynamics each start far away | `restart=True` or `"second_order"` |

## Examples

The defaults suit bulk cells, magnetic ones included. Cells of metal and vacuum, surfaces,
vacancies, random packings and concentrated magnetic alloys such as CrCoNi converge
better with the preconditioner of the local density of states, which screens the metal and
not the vacuum; dilute magnetic alloys with PAW, such as FeNi, better with the default:

<!-- skip-test -->
```python
from mdapy.calculators import DFT
from mdapy.errors import CalculationFailed

# slab: a System of a metal slab with vacuum, periodic along a, b and c
dft = DFT(600.0, preconditioner="ldos")
try:
    result = dft.compute(slab, ("energy", "forces", "virial"))
except CalculationFailed:  # slower still: a smaller share of the residual, more steps
    dft = DFT(600.0, preconditioner="ldos", mixing=0.2, max_iterations=200)
    result = dft.compute(slab, ("energy", "forces", "virial"))
print(dft.last["iterations"])
```

## Rescuing a field

A training set of a magnetic alloy holds hundreds of cells, and the fields of a few do not
converge with the settings that suit the others. With `rescue=True` such a field is started
again with other settings, one remedy after another, until one converges:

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
| `"moments"` | the [relaxation of the moments](constraints.md#relaxing-the-moments-of-a-field-that-does-not-converge), from the field of the first attempt | 40 held fields of 100, the free one of 100 |

A field that converges costs nothing more and is the same to the last bit. The ladder also
runs where a field converges to more absolute magnetization than there are electrons, a
state no density can have. The first two remedies start from the density and the moments
that the first attempt started from. Every field, the forces and the stress are converged to the
`tolerance` given, never a looser one. The [log](logs.md) says which attempt is running.
When every remedy fails, `CalculationFailed` lists them.

**The aim is a self-consistent state whose energy, forces and stress belong together. It
need not be the lowest state**, nor the one `magmoms` describes. Magnetic cells hold many
states; for the lowest, compute several first moments and compare
([magnetic states](magnetism.md)).

### What to expect

Tried on 17 cells of magnetic Cr–Co–Ni and Fe–Ni alloys, of 2 to 31 atoms, whose fields fail
in 100 steps of the defaults:

| Outcome | Cells |
|---|---:|
| a label by `"mixing"`, all at the lowest state found | 8 |
| a label by `"moments"` | 6 |
| no label: every remedy failed | 3 |

- **Patience does much of it.** The 8 cells of `"mixing"`, and one of `"moments"`, also
  converge with the defaults and `max_iterations=300`.
- **One label is too high, and nothing says so.** One of the 14, by `"moments"`, lies 1.06 meV
  per atom above the lowest state found. Its warning does not mention it: the first attempt
  had not come near the lower state.
- **Five labels have no check.** In the other five cells of `"moments"` nothing but the
  relaxation converged, so there is no other state to compare with.
- **`"preconditioner"` is for cells with much vacuum.** It converged none of these 17
  after `"mixing"` had failed. An Al(100) slab of 48 layers with 100 Å of vacuum fails with
  `"kerker"`, at the defaults and at the smaller mixing, and converges in 10 steps with
  `"ldos"`. With 40 Å of vacuum the defaults converge.
- The three without a label are a very thin cell and two expanded ones, of 411 and 1149 Å³
  per atom.

### What stays held

No remedy lets go of what the calculator was asked to hold; one that would is left out:

| Held | `"mixing"` | `"preconditioner"` | `"moments"` |
|---|---|---|---|
| no spin | yes | yes | left out: no moments |
| `magmoms`, collinear | yes | yes | yes; left out where all are zero |
| `total_magnetization` | kept | kept | left out |
| `constrain_moments` | kept | kept | left out |
| `hubbard` | kept | kept | kept |
| `charge` | kept | kept | kept |
| `spin_orbit`, noncollinear moments, `spin_spiral` | kept | kept | left out: it takes collinear moments |

With `hessian=True` the relaxation is left out too, as its result may be a held field. The
field that goes on, tighter, before a response such as the [dielectric tensor](dielectric.md)
or [phonons](dfpt.md) is not rescued: the response belongs to the state it started from. With
`electron_temperature`, a field that needs more bands after a rescue goes on from the rescued
density with the settings of the remedy.

`rescue` is refused with `relax_moments`, which it holds already, and with `excitation`,
whose orbitals are followed from step to step, and by [electronic
stopping](electronic-stopping.md).

### What the label tells

Each rescued computation warns, in one line, and `last["rescue"]` keeps:

| Key | Meaning |
|---|---|
| `remedy`, `tried` | the remedy that converged, and all that ran |
| `steps` | the steps of the first attempt and of each remedy; 0 where the memory of the GPU did not suffice |
| `settings` | what the remedy changed |
| `returned` | `"free"`, or `"held"` where the relaxation of the moments ended in a field with small fields on them |
| `turned`, `gone` | with `magmoms`, the atoms whose moment is opposite to the first, and those whose moment fell below 0.1 Bohr magneton |
| `above_first` | the energy above the lowest that the first attempt had at a residual below 1e-3 eV per atom, in eV per atom; `None` where it had none. Above 0.005 the warning says so |

`attach` writes `rescue` into the `info` of the frame, `"none"` or the remedy, and the whole
record into `info["dft"]["rescue"]`.

### Labels far too high

A state far above the others harms a training set more than a missing label.
`above_first` finds only a state above one that the same field has passed. Compare also the
labels with each other, before training and after:

- **Before**: at one composition the energy per atom follows the volume per atom. Look at
  the frames that lie far above the others of their volume, the rescued ones first.
- **After**: look at the frames whose energy the model misses by far more than the others.
  A model of positions alone gives the energy of similar structures, and so shows a label in
  another magnetic state.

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

Compute a suspect again from other first moments and keep the lower state, or leave it out.

### In molecular dynamics and relaxations

With `restart=True` or `"second_order"` a computation starts from the density of the one
before. A rescue of it starts again from there, or from the free atoms and `magmoms` where the
one before failed, and may end in another magnetic state: the energy then
jumps between two steps. Leave `rescue` off in molecular dynamics that must stay in one state,
or look at `last["rescue"]` after each step.
