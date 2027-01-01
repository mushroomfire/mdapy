# DFT

Read this before using `mdapy.calculators.DFT`. It runs on an NVIDIA or AMD GPU only, with the
GPU part of MDAPY: `pip install "mdapy[cuda12]"` for NVIDIA, `"mdapy[rocm6]"` for AMD.
Without them it raises an error, and there is no slower way on the processor. Check first with
`python -c "import mdapy; mdapy.show_versions()"`.

It also needs pseudopotentials in UPF format (local ones also in psp8), one file for each element, in the folder
`$MDAPY_PSEUDO_DIR` or `pseudopotentials=`. MDAPY ships none: ask where they are, or say which
table to download (`dft/first.md`). Never mix functionals between files.

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.io import write

aluminium = build_crystal("fcc", 4.04, elements="Al")  # 4 atoms
dft = DFT(
    500.0,  # eV, the cutoff of the plane waves
    kspacing=0.12,  # 1/Å, with 2π, as VASP's KSPACING
    smearing="marzari-vanderbilt",  # "fixed" for an insulator
    sigma=0.2,  # eV
    log="al.log",
)
result = dft.compute(aluminium, ("energy", "forces", "virial"))
result.energy  # eV, of the cell
dft.last  # iterations, k-points, moments, Fermi level, ...
write("label.xyz", result.attach(aluminium))  # one labelled frame of a training set
```

## Which numbers to trust

- **Converge for the quantity wanted.** Raise `encut`, then make `kspacing` smaller, one at a
  time, until it stops changing; a script is in `dft/convergence.md`. Training labels: about
  1 meV/atom and 10 meV/Å. Stress and elastic constants need more of both.
- **Metals** need dense k-points. With the defaults (Gaussian 0.1 eV, `kspacing=0.25`)
  aluminium comes out unstable, C11 below C12; its elastic constants need about
  `kspacing=0.065` with a smearing of 0.25 to 0.5 eV.
- **The energy with a smearing is the free energy** of the electrons, the one that agrees with
  the forces. Compare only energies computed with the same `sigma`, `encut` and files.
- **Absolute energies mean nothing**, as they depend on the pseudopotential. Report differences.
- **Fit volumes at fixed `kpoints`**, not `kspacing`, which takes another mesh as the cell grows.
- **Magnets**: give first moments, `magmoms={"Fe": 2.5}`; without them there is no spin at all.
  Several starts can end in several states: take the lowest, and look at the moments in
  `dft.last`.
- **Isolated molecules, slabs, charged cells** interact with their images: `dft/slabs.md`,
  `dft/charged-cells.md`. A box may be open along a vector with at least 10 Å of vacuum.
- PBE overestimates lattice constants a little and underestimates band gaps by a third or more;
  that is the functional, not an error to fix. `functional="hse"` for gaps, at a high cost.

## The rest

A `DFT` is a calculator: `minimize`, `elastic_constants`, `phonons`, `neb` and
`vacancy_formation_energy` take it as they take an EAM. Keep cells below a few hundred atoms.
Bands and densities of states: `mdapy.properties.electronic.electronic_structure(cell, dft)`.
Orbital-free DFT, TDDFT, hot electrons, magnetism and analyses of the electrons:
[electrons.md](electrons.md). A field that does not converge: `dft/scf.md`, not a looser `tolerance`. Every topic, from
hybrids to magnetic anisotropy, is listed in `dft/index.md`.

In `mdapy.properties.electronic`, in real time on the GPU as every `DFT`:

- `kick_spectrum`: the optical spectrum with the response of the electrons to each other, from
  the current after a sudden kick of the field; a metal needs `damping`. `dft/laser-pulses.md`
- `KickSpectrum`: its result for one direction, `epsilon`, `energy_loss` and
  `plasma_frequency`, which is near 0 in an insulator if the mesh is dense enough.
  `dft/laser-pulses.md`

VASP instead: `mdapy.calculators.VASP` runs it, and `read_trajectory("OUTCAR")` reads finished
calculations with energies, forces and virials.
