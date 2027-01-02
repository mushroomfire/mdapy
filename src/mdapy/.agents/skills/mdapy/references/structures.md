# Systems, files and building

Read this before reading files, selecting atoms or building anything beyond a plain crystal.

## Files

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal
from mdapy.io import read, read_trajectory, write

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(4, 4, 4))
write("POSCAR", crystal)  # the format comes from the name
write("copper.data", crystal)  # LAMMPS data
frames = [crystal.with_info(timestep=100 * k) for k in range(5)]
write("run.dump.gz", frames)  # several frames, compressed

first = read("run.dump.gz")  # the FIRST frame; frame=-1 is the last
with read_trajectory("run.dump.gz") as trajectory:  # frames are read when used
    half = [frame for frame in trajectory[::2]]
    steps = [frame.info["timestep"] for frame in half]
```

- A name the format cannot be told from takes it as the second argument:
  `read("final.txt", "lammps-dump")`. `mdapy.io.formats()` lists formats and names. LAMMPS
  data is `.data`, `.lmp` or `data.*`; `.xyz` is extended XYZ; there is no `.cfg`.
- LAMMPS files often have numeric types only: `read(path, elements=["Cu", "Ni"])` gives type 1
  Cu and type 2 Ni. Ask which element is which if nothing says so.
- Atoms of a dump may change order between frames. Analyses that compare frames match them
  by the `id` column; for your own arithmetic take `frame.sort("id")` first.
- `info` holds what the file says of the frame, such as `timestep`, `energy`, `virial`.
- Written: `.cif` (P1, or `symmetry=True` for the space group), `.pdb` (bonds as CONECT). Read
  only: `OUTCAR`, `vasprun.xml`, `XDATCAR`, binary dumps `.bin` (pass `elements=`).
- Options of each format: `reference/formats/lammps-dump.md` and its neighbors.

## Selecting and changing

```python
z = crystal["positions.z"]
upper = crystal.filter(z > crystal.box.lengths[2] / 2)  # a mask
same = crystal.filter("positions.z > 7.23")  # an expression over the columns
two = crystal.filter("positions.z > 7.23", element="Cu")  # both conditions
mask = crystal.where("positions.z > 7.23")  # the mask itself
picked = crystal.gather(np.flatnonzero(mask)[:10])  # by index

moved = crystal["positions"].copy()  # columns are read-only: copy, change, put back
moved[mask] += [0.1, 0.0, 0.0]
sheared = crystal.with_columns(positions=moved, group=mask)
strained = crystal.with_box(crystal.box.matrix * 1.01, scale_positions=True)
slab_box = mp.Box(crystal.box.matrix, pbc=(True, True, False))
film = crystal.with_box(slab_box)  # without scale_positions the atoms stay in place
```

`system[mask]` does not work: `[]` takes a column or an expression only. In an expression,
write `and`, `or`, `not` and quote strings: `"positions.z > 10 and element == 'Cu'"`.

## Building

```python
from mdapy.build import (
    add_vacuum,
    build_polycrystal,
    random_alloy,
    slip,
    substitute,
)
from mdapy.transform import replicate

oriented = build_crystal(
    "fcc",
    3.615,
    elements="Cu",
    orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)],  # crystal directions along x, y, z
    repeat=(2, 3, 4),  # of the oriented cell, whose z holds three (111) layers
)
alloy = random_alloy(oriented, {"Cu": 0.7, "Ni": 0.3}, seed=1)  # exact numbers
slab = add_vacuum(oriented, 15.0)  # Å along z; the box stays periodic there
fault = slip(oriented, [3.615 / np.sqrt(6), 0, 0])  # upper half moved by a/6[11-2]

unit = build_crystal("fcc", 3.615, elements="Cu")  # one cell
grains = build_polycrystal(unit, mp.Box(60.0), 5, seed=1)
counts = grains.table.group_by("grain").len()  # atoms of each of the 5 grains
large = replicate(unit, (10, 10, 10))
```

- `build_crystal(structure, a)`: the structure comes first, the element is a keyword. Names
  are in `mdapy.build.STRUCTURES`; hcp takes `c=` too. A compound takes one element per
  sublattice: `build_crystal("rocksalt", 5.64, elements=["Na", "Cl"])`. Besides the simple
  ones there are L1_0, D0_3, L2_1, D0_19, D0_22, A15, C14, C15, C36, spinel, bct, omega and
  NiAs, with ideal internal positions.
- Any other crystal: `mdapy.build.build_from_space_group(227, "Si", (1/8,)*3, a=5.43)`
  takes the number or symbol, the elements and fractional positions of the inequivalent
  atoms and `a=`, `c=`, ... The standard setting has origin choice 2 (pymatgen takes 1 for
  Fd-3m); `setting="1"` or `"R"` chooses another.
- `orientation` holds three right-handed, mutually perpendicular directions of the crystal.
  Orientations of common slip systems and surfaces: `structures/build/slip-systems.md`.
- Atoms of a polycrystal at the boundaries are where the geometry put them. `minimize` before
  dynamics, or the run starts with a burst of heat.
- Grains must stay larger than twice the width of a boundary, some 1 nm: count the atoms
  that are not fcc before calling a small sample a polycrystal.
- Dislocations need the elastic constants and an orientation: `structures/build/dislocations.md`.
- `pack_molecules(slab, "water", density=1.0, seed=1)` keeps the atoms of `slab` and fills the
  free volume of its box. It only avoids overlaps: relax and equilibrate before measuring.
- A random structure needs `seed=` to be made again.
- All orderings or magnetic orders up to a size: `mdapy.build.ordered_structures`, `magnetic_orders`
  (an `Enumeration`; `structures/build/enumerate.md`). `len()` first: they grow very fast.

## More builders and transforms

| What | Function | Page |
|---|---|---|
| single-walled nanotubes (C, BN); multi-walled with `combine` | `build_nanotube(n, m)` | `structures/build/nanotubes.md` |
| bend or roll a sheet; twist a wire | `mdapy.transform.bend(system, angle)`, `twist(system, angle)` | `structures/build/bending.md` |
| bicrystals, coincidence and twin boundaries | `build_bicrystal`, `coincidence_boundaries`, `GrainBoundary`, `TwinBoundary` | `structures/build/grain-boundaries.md` |
| interface of two crystals, twisted bilayers (`angle=`, `max_atoms=`) | `match_lattices` or `commensurate_twists` return `LatticeMatch`es; `build_interface(match, (6, 3), vacuum=15.0)` takes lattice planes of each, and needs `gap=` for a sheet in vacuum | `structures/build/matched-interfaces.md` |
| lamellae of twins | `twin_lamellae` | `structures/build/polycrystals.md` |
| textured or graded grains; graphene on boundaries | `rotations_about`, `random_rotations`, `gradient_seeds`, `add_graphene` | `structures/build/polycrystals.md`, `structures/build/graphene.md` |
| nanoporous, bicontinuous solid (random field or TPMS) | `build_porous(system, 0.3, 50.0, seed=1)`, fraction kept and wavelength in Å | `structures/build/porous.md` |
| single dislocation (cylinder, or edge in a slab) | `Dislocation`, `DISLOCATIONS`, `dislocation_cylinder`, `edge_dislocation` | `structures/build/dislocations.md` |
| Wulff particles, nanowires, icosahedra (geometry only; core-shell by `substitute`) | `WulffShape`, `build_nanowire`, `build_icosahedron` | `structures/build/nanoparticles.md` |
| water, mixtures, solvent around a slab or solute | `pack_molecules`, `build_molecule`, `MOLECULES`; part of the box: `Sphere`, `Cylinder`, `Block` | `structures/build/molecules.md` |
| dislocation loops (sign of `burgers · normal`: interstitial > 0, vacancy < 0), stacking fault tetrahedra, precipitates, bubbles | `insert_dislocation_loop`, `insert_stacking_fault_tetrahedron`, `insert_particle`; a void is `filter` with a mask | `structures/build/loops-and-precipitates.md` |
| added atoms, vacancies | `add_interstitials`, `add_vacancies`, `substitute` | `structures/build/defects.md` |
| orthogonal box; affine map | `mdapy.transform.orthogonal_cell`; `mdapy.transform.affine` | `structures/build/orthogonal-cell.md`, `structures/build/affine.md` |
| atoms a slice keeps; join; bonds | `mdapy.transform.slice_mask`; `mdapy.transform.combine`; `mdapy.transform.create_bonds` | `structures/build/slice.md`, `structures/build/combine.md`, `structures/build/bonds.md` |
| trajectories | `mdapy.transform.unwrap`, `mdapy.transform.remove_drift` | `analysis/drift.md` |
| smooth; freeze the values of a frame | `mdapy.transform.smooth_trajectory`; `mdapy.transform.freeze` | `analysis/smooth-trajectory.md`, `analysis/freeze.md` |
| neighbors of a selection; overlapping atoms | `mdapy.neighbor.expand_selection`; `mdapy.neighbor.find_overlapping` | `structures/expand-selection.md`, `structures/overlapping.md` |

`mp.index_dtype` is the integer type of atom indices.
