# Spatial correlation function

The spatial correlation function shows how a property of the atoms at one place is related
to a property at a distance r from it. It answers questions such as: how large are the
precipitates of an alloy, or over which distance do the velocities of the atoms agree? The
two properties can be the same, for example the copper content here and there, or
different ones.

In MDAPY it is the class `SpatialCorrelation`. It computes the function ⟨P₁(0) P₂(r)⟩ of
two properties P₁ and P₂ on a grid with fast Fourier transforms, up to half the box. A
grid cannot resolve the shells of neighbors, so you can also ask for a direct sum over the
pairs of atoms at short distances:

```python
import numpy as np
from mdapy.analysis import SpatialCorrelation
from mdapy.build import build_crystal
from mdapy.visualization import plot

# nickel with twelve spherical copper precipitates of radius 8 Å
nickel = build_crystal("fcc", 3.55, elements="Ni", repeat=(16, 16, 16))
box = nickel.box
centers = np.random.default_rng(3).random((12, 3))
step = box.to_fractional(nickel["positions"])[:, None, :] - centers
step -= np.round(step)
inside = (np.linalg.norm(step @ box.matrix, axis=-1) < 8).any(axis=1)
alloy = nickel.with_columns(
    element=np.where(inside, "Cu", "Ni"), copper=inside.astype(float)
)

result = SpatialCorrelation("copper", direct=True, cutoff=10.0, bins=40).compute(alloy)
result.r, result.correlation  # the grid, up to half the box
result.neighbor_r, result.neighbor_correlation  # the pairs closer than 10 Å

# normalized as OVITO's plot offers it: by the pair distribution, less the
# square of the mean, over the variance
mean = result.means[0]
variance = result.mean_squares[0] - mean**2
grid = (result.correlation / result.rdf - mean**2) / variance
shells = result.neighbor_rdf > 0  # the bins of the crystal's neighbor shells
pairs = result.neighbor_correlation[shells] / result.neighbor_rdf[shells]
pairs = (pairs - mean**2) / variance
with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(result.r, grid, "o-", label="grid of 3 Å")
    ax.plot(result.neighbor_r[shells], pairs, "s", label="neighbor shells")
    ax.axhline(0, color="0.6", lw=0.5)
    ax.set_xlabel("r (Å)")
    ax.set_ylabel("normalized correlation")
    ax.legend()
    plot.save(fig, "images/spatial-correlation", formats=("png",))
```

![Correlation of copper in nickel](images/spatial-correlation.png)

*The correlation of copper with copper in nickel that contains copper precipitates of 16 Å
diameter. It is 0.75 for nearest neighbors. It is not 1, because atoms at the surface of a
precipitate also have nickel neighbors. The correlation falls to 0.05 at 14 Å and to 0.03
at 17 Å, just beyond the diameter of the precipitates. The cells of the grid are about 3 Å
wide and blur the shortest distances, which the direct sum over the shells of neighbors
resolves.*

## Parameters

`SpatialCorrelation(first, second=None, *, grid_spacing=3.0, window=True, direct=False, cutoff=5.0, bins=50)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `first` | str | | | a column of one value per atom, a component such as `"velocities.x"`, or an expression over the columns |
| `second` | str | `first` | | the other property; by default the autocorrelation of the first |
| `grid_spacing` | float64 | 3.0 | Å | the approximate size of the cells of the grid: each box vector is cut into as many cells of at least this length as fit |
| `window` | bool | `True` | | weight the atoms by a Hann window along the box vectors that are not periodic, which removes the ripples that the edges of the box would cause |
| `direct` | bool | `False` | | also sum the correlation directly over the pairs of atoms closer than `cutoff` |
| `cutoff` | float64 | 5.0 | Å | the reach of the direct sum |
| `bins` | int32 | 50 | | the number of bins of the direct sum |

`compute(system)` takes the atoms in their box. Along a periodic box vector, an atom
outside the box counts in the cell into which it folds back, so the functions are the
same for every periodic image of an atom. Along the other box vectors, atoms outside the
box are left out. In OVITO an atom outside the box can count in another cell than its
image inside. Before you compare the two, wrap the atoms with
[`mdapy.transform.wrap`](../structures/build/transform.md).

## Results

`compute` returns a `SpatialCorrelationResult`:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `r` | (bins,) float64 | Å | the centers of the distance bins of the grid, each as wide as half the shortest distance between opposite faces of the box over their number |
| `correlation` | (bins,) float64 | | the correlation function from the grid; 0 in a bin without grid points |
| `rdf` | (bins,) float64 | | the radial distribution function of the same grid; 0 in a bin without grid points |
| `q` | (wavevectors,) float64 | 1/Å | the centers of the wavevector bins |
| `reciprocal` | (wavevectors,) float64 | | the correlation function in reciprocal space, in the units of the two properties times Å³; for two properties equal to 1, the structure factor divided by the number density |
| `means` | (2,) float64 | | the mean of each property over the atoms |
| `mean_squares` | (2,) float64 | | the mean of the square of each property |
| `mean_product` | float64 | | the mean over the atoms of the product of the two properties |
| `neighbor_r` | (bins,) float64 or `None` | Å | the centers of the bins of the direct sum, with `direct` |
| `neighbor_correlation` | (bins,) float64 or `None` | | the correlation function summed over the pairs of neighbors, with `direct` |
| `neighbor_rdf` | (bins,) float64 or `None` | | the radial distribution function of the pairs of neighbors, with `direct` |

**Normalization.** The correlation function still contains the radial distribution
function and the means of the two properties. Divide by the radial distribution function
first: `mean = correlation / rdf` is the mean product of the properties of two atoms at
the distance r. A bin without grid points gives NaN. Two more functions follow from
`mean`:

- the normalized correlation, `(mean - means.prod()) / (mean_product - means.prod())`,
  which is 0 where there is no correlation;
- the difference correlation, `mean_squares.sum() / 2 - mean`, which is half the mean
  square difference of the two properties.

The plots of OVITO offer the division by the radial distribution function, the division by
the covariance and the difference correlation.

The example above computes the normalized correlation. For a property with itself, it is 1
where the property is always the same at both places.

**The names in OVITO.** The arrays correspond to the tables `correlation-real-space`,
`correlation-real-space-rdf`, `correlation-reciprocal-space`, `correlation-neighbor` and
`correlation-neighbor-rdf` of OVITO. The means, the mean squares and the mean product
correspond to its attributes `mean1`, `mean2`, `variance1`, `variance2` and `covariance`.

**Missing values.** Atoms whose value is NaN are left out of the correlation on the grid,
but they still count in `rdf`. The means become NaN, and so do the bins of the direct sum
that contain such an atom.

## Errors

The constructor raises `InvalidParameter`

- when `grid_spacing` or `cutoff` is not positive;
- when `bins` is not a positive integer.

`compute` raises `InvalidParameter`

- when the system has no atoms;
- when a property is not one number per atom;
- when `grid_spacing` is larger than half the shortest distance between opposite faces of
  the box;
- when `grid_spacing` is so small that the grid would have more than 10<sup>12</sup>
  cells.

## Definition

**The grid.** The box is divided into $n_a \times n_b \times n_c$ cells along the box
vectors, where $n_a$ is the length of $\mathbf a$ divided by the grid spacing, rounded
down. The values of each property are summed over the atoms of each cell. The cell of an
atom is its fractional coordinates times $n$, rounded down. Along a periodic box vector,
an atom outside the box is first folded back into it. Along the other box vectors, it is
left out.

Let $\hat P_1$, $\hat P_2$ and $\hat\rho$ be the discrete Fourier transforms of the grids
of the two properties and of the number of atoms. The correlation functions are

$$
C(\mathbf q) = \frac{V}{N^2}\,\operatorname{Re}\,\hat P_1(\mathbf q)\,\hat P_2^*(\mathbf q),
\qquad
C(\mathbf r) = \frac{1}{N^2}\sum_{\mathbf q} \hat P_1(\mathbf q)\,\hat P_2^*(\mathbf q)\,e^{i\mathbf q\cdot\mathbf r},
$$

Here $\mathbf q$ are the wave vectors of the grid, $\mathbf r$ the vectors between its
points, $V$ the volume of the box, $N$ the number of atoms, $i$ the imaginary unit, $^*$
the complex conjugate and $\operatorname{Re}$ the real part. The second formula with
$|\hat\rho|^2$ gives the radial distribution function of the grid. Both functions are
averaged over the grid points in shells of $|\mathbf q|$ or $|\mathbf r|$, without the
origin.

**The direct sum.** MDAPY adds $P_1(i)\,P_2(j)$, the first property of atom $i$ times the
second property of atom $j$, over the ordered pairs of atoms closer than the cutoff, in
bins of their distance. It divides each bin by $N^2 / V$ times the volume of its shell, as
for the radial distribution function.

## See also

- The [radial distribution function](rdf.md) and the [structure
  factor](structure-factor.md) describe the positions of the atoms alone.
- The [bond-orientational correlation](bond-orientational-correlation.md) compares the
  orientations of the surroundings of two atoms.
- OVITO has the same analysis as [Spatial correlation
  function](https://docs.ovito.org/reference/pipelines/modifiers/correlation_function.html).
