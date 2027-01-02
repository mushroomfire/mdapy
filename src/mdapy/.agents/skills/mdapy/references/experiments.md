# Experiment images and scattering

Read this before simulating a microscope image, a diffraction pattern or a scattering spectrum
of a model, to compare it with an experiment.

An image is not a map of the atoms: electrons scatter many times and the lens shapes the
contrast, so focus, thickness, tilt and the voltage all belong to the result. State them.

## Electron microscopy

All in `mdapy.analysis.microscopy`, on the processor and on NVIDIA and AMD GPUs
(`device="cuda"`). `specimen(system, zone_axis, size)` cuts and turns a block for the beam;
the beam runs along z.

| What | Class | Page |
|---|---|---|
| high-resolution images (HRTEM), diffraction with multiple scattering | `TransmissionMicroscopy`, giving an `ExitWave`; `Lens`, `Micrograph`, `DiffractionPattern` | `analysis/electron-microscopy.md` |
| convergent beam patterns (CBED) | `ConvergentBeamDiffraction` | `analysis/electron-microscopy.md` |
| scanning images: ring detectors, iCOM, iDPC, 4D-STEM | `ScanningMicroscopy`, giving a `Scan`; `Detector` | `analysis/scanning-microscopy.md` |
| bright field, dark field and weak beam of dislocations, loops, faults, in millions of atoms | `DiffractionContrast`, giving a `ContrastWave` | `analysis/diffraction-contrast.md` |

```python
from mdapy.analysis.microscopy import Lens, TransmissionMicroscopy, specimen
from mdapy.build import build_crystal

gold = build_crystal("fcc", 4.08, elements="Au", repeat=(8, 8, 8))
block = specimen(gold, (0, 0, 1), (20.0, 20.0, 20.0))  # Å along x, y and the beam
wave = TransmissionMicroscopy(200.0).compute(block)  # kV
image = wave.image(Lens(defocus=400.0, spherical=1.0e7, aperture=25.0))
pattern = wave.diffraction()
```

These images take free atoms. For a few percent more in the first reflections of thin samples and
light elements, pass `bonding=electronic_structure(cell, dft).bonding_potential()`: the change of the
density by the bonds, as a `BondingPotential`, from a DFT calculation on a GPU. Its `structure_factors` show
first whether it matters. The sample must be whole cells of that crystal across the beam, without
vacancies or foreign atoms: take `replicate`, or `build_crystal` with the same `orientation`, not
`specimen`. `analysis/electron-microscopy.md`, "Bonds".

The units of the parameters of `Lens` are in its docstring; do not assume those of another program.
The cost grows with the area times `k_max` squared and with the number of slices, and a
scanning image repeats it at every probe position.

## Diffraction and scattering

In `mdapy.analysis`, of a periodic system. X-rays, neutrons and electrons weigh the elements
differently: say which radiation, and compare with an experiment of the same.

| What | Class | Page |
|---|---|---|
| total scattering S(q) and G(r) of glasses and liquids | `TotalScattering` | `analysis/total-scattering.md`; fit to a measurement: `refine_structure`, `simulation/structure-refinement.md` |
| diffuse scattering around a point of reciprocal space | `DiffuseScattering`, giving `PowderProfile` as its powder average | `analysis/diffuse-scattering.md` |
| powder pattern against 2θ | `PowderDiffraction` | `analysis/powder-diffraction.md` |
| selected area electron diffraction, one scattering only | `ElectronDiffraction` | `analysis/electron-diffraction.md` |
| S(q, ν) of a trajectory: phonons with widths, sound | `DynamicStructureFactor` with `WaveVectors` | `analysis/dynamic-structure-factor.md` |
| S(q, ν) of magnetic moments: magnons | `SpinStructureFactor` | `analysis/spin-structure-factor.md` |

The scattering factors are in `mdapy.elements`: `xray_form_factors`, `electron_form_factors`,
`neutron_scattering_lengths`.

## X-ray detector images

`DetectorDiffraction(beam, detector)` of `mdapy.analysis.xray` computes the picture of a flat
detector: Laue spots, powder rings, streaks of faults, as at a synchrotron or a free-electron laser,
on the processor and on NVIDIA and AMD GPUs. Unlike `PowderDiffraction`, it keeps the orientation of
the sample. `analysis/xray-detector.md`.

```python
from mdapy.analysis.xray import DetectorDiffraction, FlatDetector, XrayBeam

copper = build_crystal("fcc", 3.615, elements="Cu", repeat=(20, 20, 20))
beam = XrayBeam(energy=10.0, bandwidth=0.01)  # keV, relative; travels along z
detector = FlatDetector(100.0, 0.2, (512, 512))  # mm, mm, rows and columns
image = DetectorDiffraction(beam, detector).compute(copper)  # a DetectorImage
angle, intensity = image.profile()  # against 2θ in degrees
```

- `intensity[row, column]` is in electrons² per atom, seen from the sample with row 0 at the bottom
  (`origin="lower"`). `photons(fluence)` converts it. `detector.angles(beam)` returns the
  `DetectorAngles` without a sample.
- A narrow beam hits no reflection of a single crystal unless the crystal is turned for it: take a
  wide `spectrum` (Laue) or tilt the beam by `direction`. For a powder pass rotated systems, whose
  pictures are averaged.
- Along periodic directions the weight of the atoms fades out to the faces of the box
  (`taper=1`). This widens the spots and lowers the peaks, but keeps the integrated intensity.
  `taper=0` is the plain sum, with streaks from the faces.
- No absorption, multiple scattering or Compton background.

## EXAFS

`EXAFS(element, edge="K")` of `mdapy.analysis.xray` computes the fine structure of an X-ray absorption
edge from a structure or from frames of molecular dynamics, on the processor. `analysis/exafs.md`.

```python
from mdapy.analysis.xray import EXAFS

result = EXAFS("Cu", absorbers=100).compute(copper)  # an EXAFSResult: k, chi, partial
spectrum = result.transform(weight=2, window=(3, 14))  # an EXAFSTransform: r, chi_r
```

- Pass thermal frames: a perfect crystal oscillates far too strongly. No Debye-Waller factors. Well
  below the Debye temperature take `Phonons.thermal_supercells` or path integrals.
- Compare transforms with the same `weight` and `window`; peaks lie a few tenths of an Å below the
  distances. `amplitude` (S0², 0.7 to 1) and `energy_shift` come from a standard, not from MDAPY.
- Set `cutoff` when the nearest neighbor is much closer than the shells of interest, as oxygen in a
  complex: the farthest shell plus 1 Å, as paths fade out over the last Å.
- Not for XANES (k below 3 1/Å). Bonds below 1.5 Å are only qualitative.
- `plot.fine_structure` draws both.

## Positrons

`positron_lifetime(system)` of `mdapy.properties.defects` gives the lifetime in a crystal, a
vacancy or a void, for large cells too, from the electrons of free atoms, on the processor and
on NVIDIA and AMD GPUs; `positron_trapping` the spectrum with several kinds of traps. Not for
binding energies. `properties/positron-lifetimes.md`.

```python
from mdapy.build import add_vacancies
from mdapy.properties.defects import positron_lifetime

iron = build_crystal("bcc", 2.86, elements="Fe", repeat=(3, 3, 3))
perfect = positron_lifetime(iron)
defect = positron_lifetime(add_vacancies(iron, count=1, seed=1))
perfect.lifetime, defect.lifetime  # ps
```

## Atom probe tomography

`mdapy.analysis.atom_probe` (page `analysis/atom-probe.md`) turns a structure into what the
instrument would give. `evaporate` runs on the processor or, with `device="cuda"`, on NVIDIA
and AMD GPUs; the rest on the processor.

- `cut_tip`: a needle with its axis along a crystal direction, as the input of `evaporate`.
- `evaporate`: atoms leave one by one, in the order of field over evaporation field, and fly
  to the detector; `emission=Lateral(...)` or `RollUp(...)` starts them with an energy.
- `DetectorHits`: its result, or measured hits put in by hand; `.map()` counts them.
- `reconstruct`: hits back to positions. `degrade`: only the losses and the noise, on any
  structure, for the question whether order or clusters survive the measurement.
- Measured files: `mdapy.io.read("run.pos")` or `"run.epos"` gives the ions with
  `mass_to_charge` (Da), an ePOS file also `detector_x`, `detector_y` (mm), `voltage` and
  `pulse_voltage` (kV). They have no elements: `read_ranges("run.rrng")` (or `.rng`) and
  `Ranges.atoms(ions)` add them. Ions outside the ranges are left out, and the atoms of a
  molecular ion share one place, so drop duplicates before an analysis of distances.
  `write_ranges` writes such a file.

The voltage and the image compression are not predictions: they depend on the whole needle
and the electrode, which the model leaves out. Take the compression from the poles of the map.
The evaporation fields are the user's; MDAPY has no table.
