# Fitting, pictures, exchange and errors

Read this before fitting curves, coloring or filming atoms, or passing data to another package.

```python
import numpy as np
from mdapy.fitting import exponential, fit_curve

time = np.linspace(0.0, 5.0, 50)
fit = fit_curve(exponential, time, 2.0 * np.exp(-time / 1.5))
fit.parameters
```

- Fitting (`mdapy.fitting`, `analysis/fitting/curve-fitting.md`): `fit_curve` with a `Model` such
  as `arrhenius`, `exponential`, `stretched_exponential`, `power_law`, `gaussian`,
  `lorentzian`, giving a `CurveFit`; `fit_polynomial` (`PolynomialFit`), `fit_surface`
  (`SurfaceFit`); `Spline` and `GridSpline` (`analysis/fitting/interpolation.md`); `fit_eos`
  (`EquationOfState`).
- Colors of atoms (`mdapy.visualization`, `analysis/visualization/colors.md`): `assign_color`,
  `color_by_type`, `color_coding`; `atom_colors`, `atom_names`, `atom_radii`, `element_colors`,
  `element_radii`, `colormap`.
- Scenes, movies: `Scene` (`analysis/visualization/rendering.md`), `covalent_bonds`,
  `voxel_faces`, `write_png`, `show_image`, `style_settings`, `gpu_available`; `write_movie`
  needs FFmpeg, give it a generator (`analysis/visualization/movies.md`).
- Exchange (`mdapy.interop`): `to_ase`, `from_ase`; `to_ovito`, `from_ovito`
  (`structures/interop/ovito.md`); `to_pymatgen`, `from_pymatgen`
  (`structures/interop/pymatgen.md`); `to_freud`, `from_freud` (`structures/interop/freud.md`;
  run freud apart from OVITO and LAMMPS); `from_ase_calculator`, `to_ase_calculator`.
- Files (`mdapy.io`): `read_trajectory` gives a `Trajectory`, whose frames through a function
  are a `Mapped`; `detect_format` tells the format of a name.
- Elements (`mdapy.elements`): `atomic_numbers`, `atomic_masses`, `mass_variances`,
  `element_from_mass`, `covalent_radii`, `vdw_radii`.
- Threads: `mp.set_num_threads`, `mp.get_num_threads`, `with mp.num_threads(4):`. A
  `mp.CancelToken` stops a long computation from another thread. `mp.show_versions()`.
  `mdapy.core.LammpsBox` holds a box as LAMMPS writes it; `structures/parallelism.md`.
- Errors (`mdapy.errors`), all an `MdapyError`: `InvalidParameter`, `MissingProperty`,
  `UnsupportedFormat`, `FileFormatError`, `Cancelled`, `CalculationFailed`.
