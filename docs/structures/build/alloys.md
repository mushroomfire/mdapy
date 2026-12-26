# Random alloys

`random_alloy` turns a crystal into a random alloy, for example a high-entropy alloy. You
give the fraction of each element. The number of atoms of each element is then exact, and
only their places are random.

```python
from mdapy.build import build_crystal, random_alloy

sites = build_crystal("fcc", 3.6, repeat=(10, 10, 10))
cantor = random_alloy(sites, {"Co": 1, "Cr": 1, "Fe": 1, "Mn": 1, "Ni": 1}, seed=1)
steel = random_alloy(
    build_crystal("bcc", 2.87, repeat=(10, 10, 10)), {"Fe": 0.9, "Cr": 0.1}, seed=2
)
```

```python
import numpy as np
from mdapy.visualization import render, write_png

left = render(cantor, width=600, height=600, legend=True)
right = render(steel, width=600, height=600, legend=True)
write_png("images/alloys.png", np.hstack([left, right]))
```

![Random alloys](images/alloys.png)

*Left: the Cantor alloy CoCrFeMnNi on fcc sites, with one fifth of each element. Right:
Fe-10Cr on bcc sites, with chromium in blue.*

## Parameters

`random_alloy(system, fractions, *, seed=None)`

| Name | Type | Default | Meaning |
|---|---|---|---|
| `system` | `System` | | the sites of the atoms, such as a crystal from [`build_crystal`](crystals.md) |
| `fractions` | dict of str to float64 | | the fraction of each element, positive. The fractions need not sum to 1, because MDAPY normalizes them |
| `seed` | int64 or `numpy.random.Generator` | `None` | sets the random order; the same seed gives the same alloy |

## Results

`random_alloy` returns the system with a new `element` column. If the system has masses or
types, they change with the elements:

- **Masses.** An atom whose element changes gets the `mass` of the new element.
- **Types.** The `type` column is kept if the alloy only rearranges elements that the
  system already has, each with one type. Every atom then has the type of its element. If
  a new element comes in, or an element has several types, the column is removed, and a
  writer numbers the elements itself.

All other columns, the box and the global values do not change.

The numbers of atoms are rounded so that they add up. Each element first gets its fraction
of the atoms rounded down. The atoms that are left over go to the elements with the
largest remainders, and in a tie to the element you named first. For example, 500 atoms in
three equal fractions become 167, 167 and 166.

## Errors

`random_alloy` raises `InvalidParameter` when `fractions` is empty, an element is unknown
or a fraction is not positive.
