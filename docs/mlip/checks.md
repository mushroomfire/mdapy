# Checking frames

A few bad frames can spoil a model, and a training set that was collected from many
calculations often has some. Atoms may overlap after a failed relaxation or a wrong wrap
into the box. The forces of a calculation that did not converge may not sum to zero.
Sometimes a label is missing. `check_frames` finds such frames before you train.

In this example, three of forty frames of a CrCoNi alloy are spoiled on purpose:

<!-- files: ../examples/crconi -->
```python
import numpy as np
import polars as pl
from mdapy.calculators import EAM
from mdapy.io import read, write
from mdapy.mlip import check_frames
from mdapy.visualization import plot

# forty frames of the CrCoNi alloy, shaken and labeled by an EAM
eam = EAM.zhou(["Cr", "Co", "Ni"])
sqs = read("SQS.xyz")  # 108 atoms
rng = np.random.default_rng(2)
frames = []
for k in range(40):
    x = sqs["positions"] + rng.normal(0, 0.1, (len(sqs), 3))
    if k == 12:
        x[0] = x[1] + [0.6, 0, 0]  # an atom on top of another
    shaken = sqs.with_columns(positions=x)
    label = eam.compute(shaken, ("energy", "forces", "virial"))
    forces = label.forces + ([0.05, 0, 0] if k == 27 else 0)  # not converged
    virial = None if k == 33 else label.virial  # left out
    frames.append(
        shaken.with_columns(forces=forces).with_info(energy=label.energy, virial=virial)
    )

table = check_frames(frames)  # close=0.5 of the sum of the covalent radii
bad = table.filter(
    pl.col("too_close")
    | (pl.col("net_force") > 1e-3)
    | ~(pl.col("has_energy") & pl.col("has_forces") & pl.col("has_virial"))
)
bad["frame"].to_list()  # [12, 27, 33]
write("clean.xyz", [f for k, f in enumerate(frames) if k not in bad["frame"]])

with plot.style():
    fig, (left, right) = plot.figure("double", ncols=2)
    near = table["closest"].to_numpy()  # infinite when no pair is close
    left.bar(table["frame"], np.where(np.isfinite(near), near, 0))
    left.axhline(0.5, color="0.5", ls="--", lw=0.8)
    left.set_ylim(0, 0.6)
    left.set_xlabel("frame")
    left.set_ylabel("closest pair / sum of covalent radii")
    right.semilogy(table["frame"], table["net_force"], "o")
    right.set_xlabel("frame")
    right.set_ylabel("net force (eV/Å)")
    plot.save(fig, "images/checks", formats=("png",))
```

![Atoms too close and a net force](images/checks.png)

*Left: distance of the closest pair in frame 12, divided by the sum of the covalent radii.
The other frames have no pair below the limit of 0.5. Right: net force of each frame. In
frame 27 all forces were shifted by 0.05 eV/Å along x, which adds up to 5.4 eV/Å over its
108 atoms. In the other frames the net force is only rounding.*

## Parameters

`check_frames(frames, *, close=0.5)`

| Name | Type | Default | Meaning |
|---|---|---|---|
| `frames` | sequence of `System` | | the frames, with an `element` column. Their labels are the info `energy` and `virial` and the column `forces`, as in extended XYZ training sets |
| `close` | float64 | 0.5 | two atoms are too close when their distance is below this fraction of the sum of their covalent radii ([Cordero et al. 2008](../reference/references.md#cordero2008)) |

## Results

`check_frames` returns a [polars](https://pola.rs) DataFrame with one row for each frame:

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `frame` | int64 | | the index of the frame |
| `atoms` | int64 | | its number of atoms |
| `closest` | float64 | | the distance of the closest pair of atoms divided by the sum of their covalent radii, if it is below `close`, and infinity otherwise |
| `too_close` | bool | | whether `closest` is below `close` |
| `net_force` | float64 | eV/Å | the length of the sum of all forces, or NaN without forces |
| `has_energy`, `has_forces`, `has_virial` | bool | | whether the frame has these labels |

**How to read `net_force`.** In a crystal, or a cluster in vacuum, the forces must sum to
zero. If the sum is far above rounding, the calculation did not converge, or the forces
belong to another frame. A sum of zero does not prove that the calculation converged,
because MDAPY's DFT and some other codes subtract the net force from the forces. For VASP,
look at the info `converged` of the [frames that MDAPY reads](vasp.md).

MDAPY checks many frames at the same time, one on each
[thread](../structures/parallelism.md). The result does not depend on the number of threads.

## Errors

`check_frames` raises `InvalidParameter` when `close` is not positive, and `MissingProperty`
when a frame has no `element` column.

## See also

- [Errors of a model](errors.md) finds frames that a trained model describes badly. Their
  labels may be wrong too.
- [Uncertainty and novelty](uncertainty.md) finds frames that a model has not learned.
