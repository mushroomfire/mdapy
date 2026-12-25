# Overlapping atoms

When you put two structures together, some atoms end up too close to each other.
`mdapy.neighbor.find_overlapping` finds them. By default it selects the atoms to delete:
as few as it can, so that no two of the remaining atoms are closer than the distance you
give. With `keep_one=False` it selects every atom that is too close to another one, which
shows you where the structures overlap.

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.neighbor import find_overlapping
from mdapy.transform import affine, combine

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(12, 12, 1))
center = crystal.box.matrix.sum(axis=0) / 2
inside = np.linalg.norm((crystal["positions"] - center)[:, :2], axis=1) < 14
c, s = np.cos(np.radians(25)), np.sin(np.radians(25))
rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
grain = affine(crystal.filter(inside), rotation, center - rotation @ center, box=False)
merged = combine(crystal.filter(~inside), grain)  # the grain turned by 25°

too_close = find_overlapping(merged, 2.0)  # 16 atoms of the grain
every = find_overlapping(merged, 2.0, keep_one=False)  # 36, of both
cleaned = merged.filter(~too_close)  # no two atoms closer than 2 Å
```

This draws the atoms of the grain that `find_overlapping` selects:

```python
from mdapy.visualization import assign_color, render

grain_atoms = np.arange(len(merged)) >= len(merged) - len(grain)
shown = assign_color(merged, "#9ecae1")
shown = assign_color(shown, "#fdae6b", atoms=grain_atoms)
shown = assign_color(shown, "#d62728", atoms=too_close)
render(shown, "images/overlapping.png", view="top", width=600, height=600)
```

![A turned grain in a crystal, its atoms too close to the crystal in red](images/overlapping.png)

*Copper seen along z: the crystal (blue), a grain turned by 25° inside it (orange), and
the atoms of the grain that are closer than 2 Å to an atom of the crystal (red).*

## Parameters

`find_overlapping(system, distance, *, keep_one=True, molecules=False, atoms=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the atoms and the box |
| `distance` | float64 | | Å | two atoms overlap when they are closer than this |
| `keep_one` | bool | `True` | | whether to select only the atoms to delete ([Results](#results)). With `False`, every atom that overlaps another is selected |
| `molecules` | bool | `False` | | whether to keep molecules whole. The atoms of one molecule, given by the `molecule` column, then do not overlap each other and are selected together. An atom with molecule 0 is treated on its own |
| `atoms` | (N,) bool or indices | all | | the atoms to look at; all others are ignored and never selected |

Distances are measured across periodic boundaries too, as in a [neighbor
list](neighbor.md). Two atoms at the same position also overlap.

## Results

The function returns a boolean mask with one value per atom.

**With `keep_one=True`**, no pair closer than `distance` is left after you delete the
selected atoms. Finding the very smallest number of atoms to delete takes too long for
large systems, so MDAPY uses a simple rule that comes close to it. It goes through the
atoms that overlap others, starting with those that have the fewest overlaps, and among
equals with the lowest index. Each atom that is still there is kept, and the atoms it
overlaps are deleted. An atom that overlaps its own periodic image is always deleted,
unless `molecules` is set.

Some examples:

- In a group of atoms that all overlap each other, such as several copies of one atom, the
  one with the lowest index is kept.
- If three atoms are in a row and only neighbors overlap, the middle one is deleted.
- If one atom overlaps four others that do not overlap each other, only that one is
  deleted.
- In a longer chain where only neighbors overlap, half of the atoms are deleted if they
  are numbered along the chain, and up to two thirds otherwise.

In a group of atoms that all overlap each other, OVITO keeps a random atom. It can
therefore select other atoms than MDAPY, but the same number of them. OVITO also never
counts an atom as overlapping its own periodic image.

## Errors

`find_overlapping` raises
[`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter) when
`atoms` is not a mask or indices of the system, or when
[`NeighborList.build`](neighbor.md#building) refuses the distance. It raises
[`MissingProperty`](../reference/api/utilities.md#mdapy.errors.MissingProperty) when
`molecules` is set and the system has no `molecule` column.

## See also

- OVITO's [find overlapping
  particles](https://docs.ovito.org/reference/pipelines/modifiers/find_overlapping_particles.html)
  is the corresponding modifier.
- [Expanding a selection](expand-selection.md) adds the neighbors of selected atoms, and
  [masks](selecting.md#masks) can be combined.
