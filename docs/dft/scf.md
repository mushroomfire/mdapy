# When the self-consistent field does not converge

<p class="runs-on" markdown>**Runs on** an NVIDIA GPU, or an AMD GPU with ROCm · [How it was checked](verification.md)</p>

A self-consistent field that has not converged after `max_iterations` steps raises
[`CalculationFailed`](../reference/api/utilities.md#mdapy.errors.CalculationFailed) with
its last energies. Its [log](logs.md) shows why: the change of the energy and the
residual of the density should fall by about a factor of ten every step or two. The
[map of the field](index.md#a-self-consistent-field) shows which parameter acts on which
stage.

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
| a warning that the bands are too few, with `bands` given or HSE06 (`last["electrons_above"]`) | more `bands` |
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
