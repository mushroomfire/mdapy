# Curve fitting

You often need the parameters of a curve that describes your data, such as the decay time
of a correlation, the width of a peak, or an activation energy. `mdapy.fitting` finds them
by least squares. It returns the parameters with their standard errors and covariance, and
the residuals. There are three functions:

- `fit_polynomial` fits a polynomial of one variable.
- `fit_surface` fits a polynomial of two variables.
- `fit_curve` fits any function with parameters.

The example fits a Gaussian to the first peak of a radial distribution function:

```python
import numpy as np
from mdapy.analysis import RadialDistributionFunction
from mdapy.build import build_crystal
from mdapy.fitting import fit_curve, gaussian

# copper with every atom shaken by a normal distribution of 0.1 Å
copper = build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 8))
rng = np.random.default_rng(0)
shaken = copper.with_columns(
    positions=copper["positions"] + rng.normal(0, 0.1, (len(copper), 3))
)
rdf = RadialDistributionFunction(cutoff=4.0, bins=200).compute(shaken)

first = (rdf.r > 2.0) & (rdf.r < 3.1)  # the first peak
peak = fit_curve(gaussian, rdf.r[first], rdf.g[first])
peak["center"]  # Å, 2.548
peak[
    "width"
]  # Å, 0.143: the distance of two atoms each shaken by 0.1 Å spreads by 0.1 √2
peak.errors  # the standard errors of amplitude, center and width
```

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(rdf.r, rdf.g, label="g(r)")
    ax.plot(rdf.r[first], peak(rdf.r[first]), "--", label="Gaussian fit")
    ax.set_xlabel("r (Å)")
    ax.set_ylabel("g(r)")
    ax.legend()
    plot.save(fig, "images/curve-fitting", formats=("png",))
```

![A Gaussian fitted to the first peak of the radial distribution function](images/curve-fitting.png)

*The radial distribution function of copper with random displacements of 0.1 Å, and the
Gaussian fitted to its first peak.*

## Polynomials and surfaces

Polynomials need no first guess. The example fits the volume of a crystal against the
temperature, and then a surface to values at random points:

```python
from mdapy.fitting import fit_polynomial, fit_surface

temperature = np.array([300.0, 500, 700, 900, 1100])  # K
volume = np.array([11.81, 11.90, 12.00, 12.11, 12.24])  # Å³ per atom
line = fit_polynomial(temperature, volume, 2)
line.coefficients  # of 1, T and T²
line.errors  # their standard errors
line(800.0), line(800.0, 1)  # the volume and its slope at 800 K

x, y = rng.random((2, 50))
z = 1 + 2 * x - y + 0.5 * x * y
surface = fit_surface(x, y, z, 2)  # every term x^i y^j with i + j up to 2
surface.powers  # (6, 2): the powers (i, j) of the terms
(
    surface(0.5, 0.5),
    surface(0.5, 0.5, dx=1),
)  # 1.625 and 2.25: the value, the slope along x
```

## Parameters

`fit_polynomial(x, y, degree, *, sigma=None, absolute_sigma=False)` and
`fit_surface(x, y, z, degree, *, sigma=None, absolute_sigma=False)`:

| Name | Type | Default | Meaning |
|---|---|---|---|
| `x`, `y` | (n,) float64 | | for `fit_polynomial`, the points and the values; for `fit_surface`, the two coordinates of the points, where `z` contains the values |
| `degree` | int32 | | the degree, or for a surface the total degree of its terms. There must not be more coefficients than points |
| `sigma` | (n,) float64 | `None` | the standard deviations σ of the values, which give each value the weight 1/σ; by default all values have the same weight |
| `absolute_sigma` | bool | `False` | `True`: use σ as the true standard deviations in the errors; `False`: scale the errors so that the residuals have unit variance |

`fit_curve(model, x, y, guess=None, *, sigma=None, absolute_sigma=False, max_steps=500, tolerance=1e-12)`:

| Name | Type | Default | Meaning |
|---|---|---|---|
| `model` | `Model` or callable | | one of `MODELS`, your own `Model`, or a function `f(x, *parameters)` |
| `x` | array | | the points as the function takes them: (n,) float64, or any array for a function of several variables |
| `y` | (n,) float64 | | the values |
| `guess` | (p,) float64 | `None` | a first guess of the parameters. The models have their own guess; a plain function needs one from you |
| `sigma`, `absolute_sigma` | | | as above |
| `max_steps` | int32 | 500 | the maximum number of steps |
| `tolerance` | float64 | 1e-12 | the fit has converged when a step changes the sum of squares by less than this fraction |

These are the models, with x along the curve and the parameters in the order of the
function:

| Model | Function | Parameters |
|---|---|---|
| `exponential` | A e<sup>−x/τ</sup> | `amplitude`, `time` |
| `stretched_exponential` | A e<sup>−(x/τ)<sup>β</sup></sup> | `amplitude`, `time`, `exponent` |
| `gaussian` | A e<sup>−(x−μ)²/2w²</sup> | `amplitude`, `center`, `width` |
| `lorentzian` | A w² / ((x−μ)² + w²) | `amplitude`, `center`, `width` |
| `arrhenius` | A e<sup>−E/k<sub>B</sub>T</sup>, with x the temperature T in K, E in eV and k<sub>B</sub> the Boltzmann constant | `prefactor`, `energy` |
| `power_law` | A x<sup>b</sup> | `prefactor`, `exponent` |

`Model(name, function, parameters, guess=None)` makes a model from your own function.
`parameters` contains the names of the parameters, in the order in which the function
takes them. The optional `guess(x, y)` is a function that guesses the parameters from the
data.

## Results

The functions return a `PolynomialFit`, a `SurfaceFit` and a `CurveFit`:

| Attribute or method | Type | Meaning |
|---|---|---|
| `coefficients` | (k,) float64 | `PolynomialFit`: the coefficients of 1, x, x², ...; `SurfaceFit`: those of the terms in `powers` |
| `powers` | (k, 2) int64 | `SurfaceFit`: the powers (i, j) of each term x<sup>i</sup> y<sup>j</sup> |
| `parameters` | (p,) float64 | `CurveFit`: the fitted parameters, which you can also read by name, as in `fit["width"]` |
| `model` | `Model` | `CurveFit`: the function and the names of its parameters |
| `errors` | float64 | the standard errors; NaN when there are as many parameters as values, because nothing is left to estimate them |
| `covariance` | float64 | the covariance of the coefficients or parameters |
| `residuals` | (n,) float64 | the values minus the fit |
| `r_squared` | float64 | the coefficient of determination, which is 1 for a perfect fit |
| `steps` | int32 | `CurveFit`: the number of steps of the fit |
| `fit(x)` | float64 | the fitted curve at the points x; for derivatives use `fit(x, derivative)` of a `PolynomialFit` and `fit(x, y, dx=, dy=)` of a `SurfaceFit` |

You can also create a polynomial or a surface from known coefficients, to compute its
values and derivatives at any point, with
`PolynomialFit(coefficients, covariance, residuals, r_squared)` and
`SurfaceFit(powers, coefficients, covariance, residuals, r_squared)`.

## Errors

The functions raise
[`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)

- when values are not finite or have the wrong shape;
- when the degree is out of range;
- when a σ is not positive;
- when a plain function has no guess, or a guess has the wrong length;
- when the function is not finite at the guess;
- when the fit does not converge within `max_steps`.

## Definition

The fit minimizes the sum of the squares of the weighted residuals,

$$
\chi^2 = \sum_{i=1}^{n} \frac{\left(y_i - f(x_i; \mathbf p)\right)^2}{\sigma_i^2},
$$

over the $n$ points $x_i$ with values $y_i$. Here $f$ is the polynomial, surface or
function with its $p$ parameters $\mathbf p$, and $\sigma_i$ is the uncertainty of $y_i$,
which is `sigma`, or 1 by default. Polynomials and surfaces are linear in their
coefficients and need no iteration. `fit_curve` uses the Levenberg–Marquardt method and
starts from the guess.

The covariance of the parameters is $(J^\mathsf{T} W J)^{-1}$. Here $J$ is the
$n \times p$ matrix of the derivatives of $f(x_i; \mathbf p)$ with respect to the
parameters, and $W$ is the diagonal matrix of the weights $1/\sigma_i^2$. Without
`absolute_sigma` it is multiplied by the variance of the residuals, $\chi^2/(n - p)$.

## See also

- [Interpolation](interpolation.md) draws a curve through every value.
- [Equations of state](equation-of-state.md) are fitted to energies at several volumes.
