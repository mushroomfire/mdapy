# Equations of state

An equation of state describes how the energy of a crystal depends on its volume. A fit to
a few computed energies yields the equilibrium volume, the bulk modulus and its derivative
with respect to the pressure. `mdapy.fitting.fit_eos` does this fit and computes the
standard errors. The result also returns the energy and the pressure at any volume.

The example fits the energies of copper at eleven lattice constants:

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.fitting import fit_eos

potential = EAM.zhou(["Cu"])
a = np.linspace(3.45, 3.80, 11)
cells = [build_crystal("fcc", s, elements="Cu") for s in a]
volumes = a**3 / 4  # Å³ per atom
energies = np.array([potential.compute(c, ("energy",)).energy / 4 for c in cells])

eos = fit_eos(volumes, energies)
eos.v0, eos.e0  # 11.80 Å³ and -3.540 eV per atom
eos.b0, eos.b0_prime  # 131.7 GPa and 4.7
eos.errors  # of e0, v0, b0 (GPa) and b0_prime
eos.pressure(11.0)  # GPa, under compression
vinet = fit_eos(volumes, energies, form="vinet")
```

```python
from mdapy.visualization import plot

fine = np.linspace(volumes.min(), volumes.max(), 200)
with plot.style():
    fig, (top, bottom) = plot.figure("single", 100, nrows=2, sharex=True)
    top.plot(volumes, energies, "o", label="EAM")
    top.plot(fine, eos.energy(fine), label="Birch–Murnaghan")
    top.set_ylabel("Energy (eV/atom)")
    top.legend()
    bottom.plot(fine, eos.pressure(fine))
    bottom.axhline(0, color="0.6", lw=0.8)
    bottom.set_ylabel("Pressure (GPa)")
    bottom.set_xlabel("Volume (Å³/atom)")
    plot.save(fig, "images/equation-of-state", formats=("png",))
```

![The energy and the pressure of copper against its volume](images/equation-of-state.png)

*The energies of copper from an EAM potential with the fitted Birch–Murnaghan curve (top),
and the pressure from the same fit (bottom).*

## Parameters

`fit_eos(volumes, energies, *, form="birch_murnaghan")`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `volumes` | (n,) float64 | | Å³ | five or more volumes, of a cell or per atom |
| `energies` | (n,) float64 | | eV | the energies at these volumes, for the same cell or per atom |
| `form` | str | `"birch_murnaghan"` | | one of `FORMS`: `"birch_murnaghan"` (third order), `"vinet"` or `"murnaghan"` |

## Results

`fit_eos` returns an `EquationOfState`:

| Attribute or method | Type | Unit | Meaning |
|---|---|---|---|
| `form` | str | | the form that was fitted |
| `e0` | float64 | eV | the energy at the minimum |
| `v0` | float64 | Å³ | the volume at the minimum |
| `b0` | float64 | GPa | the bulk modulus at the minimum |
| `b0_prime` | float64 | | the derivative of the bulk modulus with respect to the pressure |
| `covariance` | (4, 4) float64 | | the covariance of `e0`, `v0`, `b0` and `b0_prime`, in their units |
| `errors` | (4,) float64 | | the standard errors of `e0`, `v0`, `b0` and `b0_prime` |
| `residuals` | (n,) float64 | eV | the energies minus the fit |
| `r_squared` | float64 | | the coefficient of determination |
| `energy(volume)` | float64 | eV | the energy at the given volumes |
| `pressure(volume)` | float64 | GPa | the pressure −dE/dV at the given volumes |

You can also create an equation of state from known parameters, for example from a
publication, with `EquationOfState(form, parameters, covariance, residuals, r_squared)`.
`parameters` contains `e0`, `v0`, `b0` and `b0_prime` in the units above.

## Errors

`fit_eos` raises
[`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)

- when the form is unknown;
- when there are fewer than five volumes, or the numbers of volumes and energies differ;
- when a volume is not positive;
- when a value is not finite;
- when the energies have no minimum within the range of the volumes.

## Definition

Each of the three forms describes the energy $E$ at a volume $V$ with four parameters.
$E_0$ and $V_0$ are the energy and the volume at the minimum (`e0` and `v0`), $B_0$ is the
bulk modulus there (`b0`), and $B_0'$ is the derivative of the bulk modulus with respect
to the pressure (`b0_prime`). With $\eta = (V_0/V)^{2/3}$ and $x = (V/V_0)^{1/3}$, the
forms are

$$
E_\text{BM} = E_0 + \frac{9 V_0 B_0}{16}\left[(\eta - 1)^3 B_0' + (\eta - 1)^2 (6 - 4\eta)\right],
$$

$$
E_\text{Vinet} = E_0 + \frac{2 B_0 V_0}{(B_0' - 1)^2}\left[2 - \left(5 + 3B_0'(x - 1) - 3x\right) e^{-\frac{3}{2}(B_0' - 1)(x - 1)}\right],
$$

$$
E_\text{Murnaghan} = E_0 + \frac{B_0 V}{B_0'}\left[\frac{(V_0/V)^{B_0'}}{B_0' - 1} + 1\right] - \frac{V_0 B_0}{B_0' - 1}.
$$

The third-order Birch–Murnaghan energy is a cubic polynomial in $V^{-2/3}$, so its fit is
a linear problem. For the other forms, `fit_curve` starts from the parameters of this fit.

!!! quote "Please cite"
    [Birch (1947)](../../reference/references.md#birch1947) for the
    Birch–Murnaghan form, [Vinet et al. (1987)](../../reference/references.md#vinet1987)
    for the Vinet form and [Murnaghan (1944)](../../reference/references.md#murnaghan1944)
    for the Murnaghan form.

## See also

- [Curve fitting](curve-fitting.md) describes the method of the fit.
- [The quasi-harmonic approximation](../../properties/quasi-harmonic.md) fits the free
  energy at each temperature in the same way.
