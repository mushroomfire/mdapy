# Overlaid potentials

<p class="runs-on" markdown>**Runs on** the processor, on many processes too for [most sums](#how-it-acts), and on the [GPU](../gpu.md) · LAMMPS has it as `pair_style hybrid/overlay`</p>

`Overlay(calculators)` adds several calculators. Its energy, forces and virials are the sums
of theirs, as with `pair_style hybrid/overlay` in LAMMPS.

You need this most often for cascades of radiation damage. In a cascade, atoms come much
closer to each other than in a solid, where most potentials are not fitted. The [ZBL
repulsion](pair-potentials.md#the-zbl-repulsion) describes the repulsion of nuclei at short
distances, so you add it to the potential of the solid.

The example brings two copper atoms together, once with the EAM of Zhou et al. alone and
once with a ZBL that is switched off between 1 and 2 Å:

```python
import numpy as np

import mdapy
from mdapy.calculators import EAM, ZBL, Overlay
from mdapy.visualization import plot

eam = EAM.zhou(["Cu"])
overlay = Overlay([eam, ZBL(["Cu"], 1.0, 2.0)])

distance = np.linspace(0.2, 3.0, 281)
box = mdapy.Box(30.0, pbc=False)
pairs = [mdapy.System([[0, 0, 0], [r, 0, 0]], box, elements="Cu") for r in distance]
energies = {
    name: np.array([p.compute(pair).energy for pair in pairs])
    for name, p in (("EAM", eam), ("EAM and ZBL", overlay))
}

with plot.style():
    fig, ax = plot.figure("single")
    for name, energy in energies.items():
        ax.plot(distance, energy, label=name)
    ax.set_yscale("symlog", linthresh=1.0)  # linear between -1 and 1 eV
    ax.set_yticks([-1, 0, 1, 10, 100, 1000, 10000],
                  ["−1", "0", "1", "10", "100", "1000", "10 000"])  # fmt: skip
    ax.set(xlabel="Distance (Å)", ylabel="Energy (eV)", ylim=(-2, 3e4))
    ax.axvspan(1.0, 2.0, color="0.9", zorder=0)
    ax.legend()
    plot.save(fig, "images/overlay", formats=("png",))
```

![The energy of two copper atoms against their distance, of the EAM of Zhou et al. alone and with a ZBL repulsion added](images/overlay.png)

*Energy of two copper atoms against their distance, with the EAM alone and with the ZBL
added. The scale is logarithmic above 1 eV and linear below. The ZBL is switched off across
the gray band.*

The EAM is fitted for distances near those in the crystal. At shorter distances its
repulsion is much too weak: the curve bends at 0.5 Å and reaches only 0.64 keV at 0.2 Å.
With the ZBL the energy there is 15 keV, as expected for two copper nuclei. From 2 Å on both
curves are the same, so the properties of the crystal do not change.

You can use the sum like any other potential. For a cascade in [molecular
dynamics](../running.md), combine it with an
[`ElectronicStopping`](../electronic-stopping.md):

<!-- skip-test -->
```python
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import AdaptiveTimestep

# crystal: copper with a fast atom; stopping: an ElectronicStopping of copper
with MolecularDynamics(crystal, overlay, timestep=0.0005) as md:
    md.run(4000, controls=[AdaptiveTimestep(0.05), stopping])
```

## Parameters

| Name | Type | Meaning |
|---|---|---|
| `calculators` | sequence of Calculator | two or more calculators, either all on the processor or all on the GPU |

| Attribute | Type | Meaning |
|---|---|---|
| `calculators` | tuple of Calculator | the calculators, in their order |
| `cutoff` | float64 | the largest of their cutoffs, in Å |
| `elements` | tuple of str or `None` | the elements of all calculators together, in the order in which they first appear; `None` if one of them accepts any element |
| `implemented` | frozenset of str | the properties that every calculator computes, and `mforces` if at least one of them is magnetic |
| `device` | str | the device of the calculators |

## How it acts

`compute` calls the calculators one after another and adds the results: the energies, the
forces and the virials, both the totals and the values of each atom. If one calculator does
not compute a property, the sum does not have it either. The field on magnetic moments,
`mforces`, is different. It is the sum over the calculators that compute it.

**Neighbors.** All calculators share one neighbor list with the largest of their cutoffs.
The potentials of MDAPY skip the pairs beyond their own cutoff, and other calculators
receive only the pairs within theirs.

**On the GPU.** The calculators must be potentials of MDAPY with `device="cuda"`, and they
must have the same elements in the same order. A [`SpinHamiltonian`](../spin-lattice.md) has
no elements and can be added to any of them. [D3](d3.md) needs `elements=` with the same
elements in the same order. It finds its pairs itself, so its cutoff does not make the
neighbor list longer. [Measured scattering](../structure-refinement.md) does the same, and it
takes the elements from the potential beside it. [MIRAP](mirap.md) cannot be part of a sum on the GPU.

**On many processes.** If all calculators are potentials of MDAPY with the same elements in
the same order, each is [split](../processes.md) as it would be alone, with ghosts within
the largest cutoff. Otherwise each process computes its atoms and their ghosts as a whole.
For a many-body potential the ghosts then reach twice the cutoff. Molecular dynamics with a
sum that contains [D3](d3.md), measured scattering, a `SpinHamiltonian`, `Springs`, or a calculator that is
neither a potential of MDAPY nor a [`Torch`](torch.md) model runs on one process only.

**In LAMMPS.** To use a sum in LAMMPS, write `pair_style hybrid/overlay` in a
[`LAMMPS`](lammps.md) calculator. An `Overlay` of `EAM` and `ZBL` has the same energies,
forces and virials as `hybrid/overlay eam/alloy zbl` for every atom, and a cascade is the
same step by step.

## Errors

`Overlay` raises `InvalidParameter` for:

- fewer than two calculators, or something that is not a calculator;
- calculators on different devices;
- on the GPU, a `MIRAP`, a calculator that is not a potential of MDAPY, or potentials with
  different elements or another order of them.

`compute` raises `InvalidParameter` for a property that the sum does not have, and for an
atom of an element that one of the calculators does not have.

## See also

- [`pair_style hybrid/overlay`](https://docs.lammps.org/pair_hybrid.html) of LAMMPS
- [Structures from measured scattering](../structure-refinement.md), where an `Overlay` adds
  measured data to a potential
