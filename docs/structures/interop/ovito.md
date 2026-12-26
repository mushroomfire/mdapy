<!-- needs: ovito -->
# OVITO

`to_ovito` turns a `System` into a data collection of OVITO, and `from_ovito` turns a data
collection into a `System`. Both are in `mdapy.interop`. With them you can send a system
through the modifiers of an OVITO pipeline and get the results back as columns.

```python
from ovito.modifiers import CommonNeighborAnalysisModifier
from ovito.pipeline import Pipeline, StaticSource
from mdapy.build import build_crystal
from mdapy.interop import from_ovito, to_ovito

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(5, 5, 5))
pipeline = Pipeline(source=StaticSource(data=to_ovito(crystal)))
pipeline.modifiers.append(CommonNeighborAnalysisModifier())
analyzed = from_ovito(pipeline.compute())
analyzed.table["structure"]  # 1, fcc, for every atom
analyzed.info["CommonNeighborAnalysis.counts.FCC"]  # 500
```

In the same way, MDAPY can use any file that OVITO reads:

<!-- skip-test -->
```python
from ovito.io import import_file

system = from_ovito(import_file("run.dump").compute(10))  # frame 10
```

Both functions need OVITO, which `pip install ovito` installs.

## Parameters

| Function | Argument | Returns |
|---|---|---|
| `to_ovito(system)` | a `System` | a new `ovito.data.DataCollection` |
| `from_ovito(data)` | an `ovito.data.DataCollection`, such as `pipeline.compute()` | a new `System` |

The result is a new object, and changing it does not change the original.

## Results

| System | OVITO |
|---|---|
| `box` | simulation cell, with the box vectors as columns and the origin as the fourth column |
| `box.pbc` | periodic boundary conditions of the cell |
| `positions` | `Position` |
| `type`, `element`, `type_label` | `Particle Type`. The types are those of the `type` column. Without this column, the elements are numbered from 1 in the order in which they appear. The names of the types are the elements or the type labels |
| `velocities`, `forces`, `mass`, `charge` | `Velocity`, `Force`, `Mass`, `Charge` |
| `id`, `molecule`, `image` | `Particle Identifier`, `Molecule Identifier`, `Periodic Image` |
| `atomic_energies` | `Potential Energy` |
| a column of structure types, such as `cna_structure` | `Structure Type`, if the system has only one such column. Several keep their own names |
| `csp`, `coordination`, `cluster` | `Centrosymmetry`, `Coordination`, `Cluster` |
| `ptm_rmsd`, `ptm_interatomic_distance`, `ptm_orientation` | `RMSD`, `Interatomic Distance`, `Orientation` |
| `shear_strain`, `volumetric_strain`, `d2min` | `Shear Strain`, `Volumetric Strain`, `Nonaffine Squared Displacement` |
| `voronoi_volume` | `Atomic Volume` |
| other numeric columns | properties of the same name; `True` and `False`, as in `movable`, become 1 and 0, and tensors such as `atomic_virials` become 9 components, row by row |
| topology | bonds, angles, dihedrals and impropers, with their types and type labels. Each bond stores which periodic image of its second atom is nearest to the first |
| `info` | global attributes |

`from_ovito` reads this table from right to left, with these additions:

- **Types.** Particle types become the `type` column. If the name of every type is a
  chemical symbol, they also give the `element` column. If the types have other names, the
  names become `type_label`.
- **Structure types.** `Structure Type` always becomes the column `structure`, whatever
  the column was called before.
- **Other properties.** They become columns named in lowercase with underscores, such as
  `selection` for `Selection`. Properties made of strings are left out.
- **No cell.** Particles without a simulation cell get a box that encloses them and is not
  periodic.

OVITO does not assume any units, so all values stay in the units of MDAPY.

## Errors

`to_ovito` raises
[`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter) when a
number in the column `type` stands for two elements, because a type has only one name in
OVITO. Convert `system.drop("type")` instead: the elements are then numbered.

`to_ovito` raises `InvalidParameter` if a number in `type` stands for two elements, since OVITO
has one name for a type. `system.drop("type")` gives types by element.

## See also

- [OVITO's Python module](https://docs.ovito.org/python/).
- [MDAPY, OVITO and freud](../../performance/comparison.md): timings of the
  analyses they share.
