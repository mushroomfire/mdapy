# Elements

The module `mdapy.elements` contains the chemical symbols, the standard atomic weights, the
radii and the scattering data of the elements, which all of MDAPY uses. You can look them up
for your own scripts, or find the element that belongs to a mass.

```python
from mdapy import elements

elements.atomic_numbers(["Cu", "Ni"])  # array([29, 28])
elements.atomic_masses(["Cu", "Ni"])  # array([63.546 , 58.6934])
elements.element_from_mass(26.98)  # 'Al'
```

## Contents

| Name | Meaning |
|---|---|
| `SYMBOLS` | the 118 chemical symbols, indexed by atomic number. Index 0 is `"X"`, an unknown element |
| `ATOMIC_MASSES` | the standard atomic weights in amu, indexed by atomic number. The value for `"X"` is 0. Read-only |
| `COVALENT_RADII`, `VDW_RADII` | the covalent and van der Waals radii in Å, indexed by atomic number, NaN for an element without one. Read-only |
| `ELEMENT_DTYPE` | the polars type of the `element` column |
| `atomic_numbers(symbols)` | the atomic numbers of chemical symbols |
| `atomic_masses(elements)` | the atomic weights in amu of symbols or atomic numbers |
| `covalent_radii(elements)`, `vdw_radii(elements)` | the radii in Å of symbols or atomic numbers |
| `element_from_mass(mass, *, tolerance=0.01, candidates=None)` | the element whose atomic weight matches a mass in amu |
| `xray_form_factors(elements, q)` | the X-ray form factors of H to Cf in electrons, for scattering vectors `q` from 0 to 75.40 1/Å |
| `electron_form_factors(elements, q, *, parametrization="peng")` | the electron form factors in Å for scattering vectors `q` = 2π/d. `"peng"` contains H to Cf for `q` from 0 to 25.13 1/Å ([Peng et al. 1996](references.md#peng1996)), `"lobato"` H to Og for any `q` ([Lobato et al. 2026](references.md#lobato2026)) |
| `neutron_scattering_lengths(elements, mass_numbers=None)` | the coherent neutron scattering lengths in fm, of the natural elements or of isotopes |

The symbols are case-sensitive: `"Cu"` is copper, and `"CU"` raises
[`InvalidParameter`](api/utilities.md#mdapy.errors.InvalidParameter). The functions raise the
same error for an element without a value, such as the mass of `"X"` or a radius that the
tables lack.

The data come from these sources:

- **Atomic weights:** IUPAC ([Meija et al. (2016)](references.md#meija2016)). An element
  without a standard atomic weight has the mass of its longest-lived isotope.
- **Covalent radii:** [Cordero et al. (2008)](references.md#cordero2008), with the values for
  sp³ carbon and for low-spin manganese, iron and cobalt.
- **Van der Waals radii:** [Alvarez (2013)](references.md#alvarez2013).
- **X-ray form factors:** [Waasmaier and Kirfel (1995)](references.md#waasmaier1995).
- **Electron form factors:** [Peng et al. (1996)](references.md#peng1996).
- **Neutron scattering lengths:** [Rauch and Waschkowski (2003)](references.md#rauch2003).

## The `element` column

A system stores the chemical symbols of its atoms in the column `element`, whose polars type
is `ELEMENT_DTYPE`. This type is an enumeration of `SYMBOLS` in the order of the atomic
numbers. It needs one byte per atom, it refuses a symbol that does not exist, and the integer
behind each value is the atomic number:

```python
import polars as pl

s = pl.Series(["Cu", "Ni"], dtype=elements.ELEMENT_DTYPE)
s.to_physical()  # [29, 28]
```

## Identifying elements from masses

Some files, such as LAMMPS data files, contain masses but no chemical symbols.
`element_from_mass` finds the element whose atomic weight differs from the mass by at most
`tolerance`, 0.01 amu by default. When no element matches, or more than one, it raises
[`InvalidParameter`](api/utilities.md#mdapy.errors.InvalidParameter).

By default it considers only the elements with a standard atomic weight: H to Bi except Tc and
Pm, and Th, Pa and U. The atomic weights of any two of them differ by 0.13 amu or more, so
the match is unique. The other radioactive elements must be listed in `candidates`, because
their masses can be almost equal to that of another element. For example, ²⁰⁹Po and Bi differ by
0.002 amu, and ²⁴⁷Cm and ²⁴⁷Bk by 0.00004 amu.
