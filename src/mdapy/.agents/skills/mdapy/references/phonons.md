# Phonons and heat transport

Read this before computing anything of lattice vibrations beyond harmonic frequencies, or a
thermal conductivity or viscosity. Start from the phonons of [properties.md](properties.md).
Functions of `mdapy.properties.phonons` and `mdapy.properties.transport`; they take any
calculator unless a row says otherwise.

| What | Function | Page |
|---|---|---|
| bands, DOS, irreducible representations, infrared, Grüneisen | `Phonons` from `phonons`: `.band_structure`, `.dos`, `.irreps`, `.gruneisen`; `BandStructure`, `PhononDOS`, `ThermalProperties` | `properties/phonons.md` |
| what moves in a mode | `Phonons.mode_parts`, giving `ModeParts` | `analysis/visualization/vibrations-and-moments.md` |
| alloy or defect cell on the path of the small cell | `Phonons.unfold`, giving `UnfoldedPhonons` | `properties/phonon-unfolding.md` |
| force constants to 4th order, forces from any program | `displaced_supercells`, `force_constants`; `ForceConstants`, `FourthOrder`, `read_force_constants`, `read_third_order`, `read_fourth_order` | `properties/force-constants.md` |
| springs fitted for large disordered cells | `bond_stiffness`, giving `BondStiffness` | `properties/bond-stiffness.md` |
| frequencies of a hot crystal from dynamics | `thermal_phonons`, `phonons_from_frames` | `properties/thermal-phonons.md` |
| with quantum statistics, unstable at rest | `self_consistent_phonons`, giving `SelfConsistentPhonons`; `read_band_structure` | `properties/self-consistent-phonons.md` |
| stability at a temperature | `SelfConsistentPhonons.curvature`, giving `FreeEnergyCurvature` | `properties/free-energy-curvature.md` |
| widths, shifts, spectral functions | `line_shapes`, giving `PhononLineShapes` | `properties/phonon-line-shapes.md` |
| lattice conductivity from phonons (NVIDIA, AMD with `device="cuda"`) | `thermal_conductivity`, giving `ThermalConductivity` | `properties/thermal-conductivity.md` |
| isotopes, alloys, boundaries, four phonons, direct solution, coherences | arguments of `thermal_conductivity` | `properties/heat-transport.md` |
| from molecular dynamics | `green_kubo`, `green_kubo_from_flux`, `GreenKubo` | `properties/green-kubo.md` |
| driven: homogeneous, or two heat baths | `hnemd`, `HNEMD`; `nemd`, `NEMD` | `properties/hnemd.md`, `properties/nemd.md` |
| viscosity of a liquid | `viscosity`, `viscosity_from_stress`, giving `Viscosity` | `properties/viscosity.md` |

- A sheet (periodic in x-y only) works with the same functions; its conductivity needs
  `thickness` in Å, and four phonons need not converge there: `properties/sheets.md`.
- Phonon conductivity leaves out the electrons, which carry most of the heat of a metal.
- `shift_bubble` of `line_shapes` is one of three parts of the shift: do not compare it alone.
- Real frequencies of `self_consistent_phonons` do not prove stability; compute the curvature.
- Four phonons and dense meshes cost far more; converge the mesh and estimate the time first.
- A viscosity of a slowly relaxing (cold) liquid is too small in a short run.

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.phonons import phonons, primitive_cell

potential = EAM.zhou(["Cu"])
cell = primitive_cell(build_crystal("fcc", 3.615, elements="Cu"))  # irreps need it
harmonic = phonons(cell, potential)
harmonic.irreps([0.0, 0.0, 0.0])
harmonic.mode_parts([0.5, 0.0, 0.5])
```
