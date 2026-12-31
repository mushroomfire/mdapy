# POS and ePOS

These are the files in which atom probes hand over their data. A POS file contains the position and the
mass-to-charge ratio of each ion after the reconstruction. An ePOS file adds what the detector recorded.
`read` and `write` recognize the formats `pos` and `epos` by the extensions `.pos` and `.epos`.

```python
import numpy as np
import mdapy as mp
from mdapy.io import read, write

rng = np.random.default_rng(0)
places = rng.uniform(-200, 200, (1000, 3))  # Å
ions = mp.System(places, mp.Box.enclosing(places)).with_columns(
    mass_to_charge=rng.normal(26.98, 0.02, 1000)  # Da
)
write("ions.pos", ions)
same = read("ions.pos")
same["mass_to_charge"]
```

Neither format contains the elements. [Measured files](../../analysis/atom-probe.md#measured-files)
shows how they follow from a file of ranges, and how the hits of an ePOS file are reconstructed again.

## Columns { #columns }

Both files are a plain list of ions, without a header. Each number has four bytes with the most
significant byte first (big-endian). The first four numbers of an ion are in both formats, the others only
in ePOS files:

| Number | Type | Unit in the file | In MDAPY |
|---|---|---|---|
| x, y, z | float32 | nm | `positions` (Å) |
| mass / charge | float32 | Da | `mass_to_charge` |
| time of flight, not corrected | float32 | ns | `time_of_flight` |
| standing voltage | float32 | V or kV | `voltage` (kV) |
| voltage of the pulse, 0 for a laser | float32 | V or kV | `pulse_voltage` (kV) |
| x, y on the detector | float32 | mm | `detector_x`, `detector_y` |
| pulses since the last pulse that gave an ion | uint32 | | `pulses` |
| ions of the pulse | uint32 | | `ions_per_pulse` |

If a pulse gives several ions, only the first of them has the last two numbers. For the others both are
0. The box encloses the ions and is not periodic. MDAPY keeps the axes of the file and does not turn
them.

## Options { #options }

| Option | Applies to | Default | Meaning |
|---|---|---|---|
| `voltage_unit` | reading `epos` | None | `"V"` or `"kV"`. None decides by the values |
| `voltage_unit` | writing `epos` | `"V"` | the unit of both voltages in the file |

The descriptions of the format do not agree on the unit of the voltages. Atom probes run at about 0.5 to
15 kV, so MDAPY takes the numbers as kV if the largest standing voltage is below 50, and as V
otherwise.

`write` needs all the columns of the format. A simulated structure has no `mass_to_charge`, so add it
first: the mass of an ion over its charge. A file has about 7 significant digits. A file that is read and
written again has the same bytes, if the unit of the voltages is the same.

## Errors { #errors }

`read` raises [`FileFormatError`](../api/utilities.md#mdapy.errors.FileFormatError)

- when the file is empty, or its size is not a multiple of 16 bytes for POS or of 44 bytes for ePOS;
- when the numbers are little-endian;
- when a number is not finite, or so large or small that it cannot come from an atom probe. This
  happens for files of another kind.

`write` raises [`InvalidParameter`](../api/utilities.md#mdapy.errors.InvalidParameter) when a column is
missing or contains a value that does not fit into the file, and for a system without ions.

## See also

- [Atom probe tomography](../../analysis/atom-probe.md)
- [Reading and writing files](../../structures/io.md)
- Appendix A of [Larson et al. (2013)](../references.md#larson2013) describes the formats, also those of
  the files of ranges.
