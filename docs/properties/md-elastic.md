# Elastic constants from molecular dynamics

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](../simulation/gpu.md) with a potential there · [LAMMPS](../simulation/in-lammps.md)</p>

`md_elastic_constants` computes the isothermal elastic constants of a crystal at a
temperature, with standard errors. It runs [molecular dynamics](../simulation/running.md),
so it includes all anharmonic vibrations, which the [quasi-harmonic
approximation](thermal-elastic.md) leaves out.

There are two methods. By default the crystal is strained a little in each direction, and
the constants follow from the mean stress. This takes thirteen runs. With
`method="fluctuation"` they come from the [fluctuations of the
stress](#from-the-fluctuations-of-the-stress) in a single box, which takes two.

<!-- skip-test -->
```python
from mdapy.calculators import EAM
from mdapy.properties.elastic import md_elastic_constants
from mdapy.transform import replicate

potential = EAM("Cu_mishin1.eam.alloy")
crystal = replicate(cell, (6, 6, 6))  # large enough for small fluctuations
result = md_elastic_constants(crystal, potential, 600.0, timestep=0.002)
result.constants[0, 0], result.errors[0, 0]  # C11 and its standard error, GPa
result.bulk_modulus(), result.shear_modulus()
```

The dynamics run in MDAPY, or in LAMMPS if you give a [LAMMPS
calculator](../simulation/potentials/lammps.md).

## Parameters

`md_elastic_constants(system, potential, temperature, *, pressure=0.0, strain=0.01, timestep=0.001, equilibration=10000, production=20000, every=10, blocks=5, barostat="tri", seed=1, method=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the crystal, periodic in every direction, or a [sheet](sheets.md#elastic-constants-from-molecular-dynamics). It needs an `element` column |
| `potential` | `Calculator` | | | the interaction: any calculator that gives energies, forces and virials |
| `temperature` | float64 | | K | the temperature, above 0 |
| `pressure` | float64 | 0 | GPa | the pressure |
| `strain` | float64 | 0.01 | | the size $\delta$ of the strains |
| `timestep` | float64 | 0.001 | ps | the time step |
| `equilibration` | int32 | 10000 | | the number of steps before each average |
| `production` | int32 | 20000 | | the number of steps of each average |
| `every` | int32 | 10 | | the number of steps between two values of the stress |
| `blocks` | int32 | 5 | | the number of blocks into which each average is divided for its standard error |
| `barostat` | str | `"tri"` | | how the box may change while its mean shape is found: `"iso"`, `"aniso"` or `"tri"` |
| `seed` | int32 | 1 | | the seed of the first velocities and of the thermostat |
| `method` | str | `None` | | `"strain"` for the mean stress under strains, or `"fluctuation"` for the fluctuations of the stress. By default `"strain"` for a crystal and `"fluctuation"` for a [sheet](sheets.md#elastic-constants-from-molecular-dynamics), which wrinkles when a strain compresses it |

## Results

The function returns an `ElasticResult`, with the moduli and methods described in [Elastic
constants](elastic-constants.md#results). Its `errors` are the (6, 6) standard errors in
GPa.

The constants are those at constant temperature. Under a pressure, they are the
stress–strain coefficients.

## How the strain method works

1. The crystal runs at the temperature and pressure for `equilibration` steps, and then for
   `production` steps, with a Nosé–Hoover thermostat and barostat. Its box is averaged over
   50 moments of the second part. The atoms at the end, put into this mean box, are the
   reference.
2. The reference is strained by $+\delta$ and by $-\delta$ in each of the six components of
   the strain, in Voigt order. The shears are engineering strains, with half on each
   off-diagonal entry. The atoms move with the box and keep their velocities.
3. Each strained crystal runs `equilibration` steps at constant volume and temperature, and
   then `production` steps over which the stress is averaged.

The constants are

$$
C_{jk} = \frac{\bar\sigma_j(+\delta\,\mathbf e_k) - \bar\sigma_j(-\delta\,\mathbf e_k)}{2\delta},
$$

where $\delta$ is `strain`, $\mathbf e_k$ is the unit strain of the Voigt component $k$
alone (xx, yy, zz, yz, xz, xy), and $\bar\sigma_j$ is the mean of component $j$ of the
stress, positive under tension.

- **Thermostat.** The strained crystals use a Langevin thermostat. A Nosé–Hoover thermostat
  is deterministic, and after a strain it does not bring all vibrations of a crystal back to
  the temperature. With it, C11 of silicon (Tersoff, 300 K) came out 2 % too high. The two
  runs of a component get the same random forces, so part of the noise cancels in their
  difference.
- **Errors.** Each run is divided into `blocks` blocks, and the standard error follows from
  the means of the blocks. The errors of the two runs are added in quadrature.
- **Symmetry.** Each constant off the diagonal is the mean of its two estimates, $C_{jk}$
  and $C_{kj}$, so the matrix is symmetric.
- **Low temperatures.** When there is little thermal noise, you can see that a strain of 1 %
  is not small enough for a linear response. At 20 K, C11 of copper came out 0.2 % too high.
  Use a strain of 0.2 % and longer runs there.

## From the fluctuations of the stress

With `method="fluctuation"`, the crystal runs once more after its mean box is known:
`equilibration` steps and then `production` steps in the reference box, with a Langevin
thermostat. `strain` is not used.

<!-- skip-test -->
```python
fluctuating = md_elastic_constants(
    crystal, potential, 600.0, timestep=0.002, production=300000, method="fluctuation"
)
```

The constants are

$$
C_{ijkl} = \langle C^{\mathrm B}_{ijkl} \rangle
- \frac{V}{k_B T} \left( \langle \sigma_{ij} \sigma_{kl} \rangle
- \langle \sigma_{ij} \rangle \langle \sigma_{kl} \rangle \right)
+ \frac{N k_B T}{V} \left( \delta_{ik} \delta_{jl} + \delta_{il} \delta_{jk} \right),
$$

where $i$, $j$, $k$ and $l$ are the Cartesian directions x, y and z, and
$\langle \cdot \rangle$ is the mean over the production run. $V$ is the volume of the box,
$T$ the temperature, $N$ the number of atoms and $k_B$ the Boltzmann constant. The Kronecker
delta $\delta_{ik}$ is 1 for $i = k$ and 0 otherwise. The three terms are

- **the Born term** $C^{\mathrm B}$, the second derivatives of the energy with respect to
  strain when the atoms keep their fractional positions. MDAPY computes it for every tenth
  value of the stress, as `compute born/matrix numdiff` of LAMMPS does: from central
  differences of the virial under strains of $10^{-5}$, plus terms of the virial itself;
- **the fluctuations** of the virial stress $\sigma$, recorded every `every` steps. They
  account for the relaxation of the atoms under a strain;
- **the kinetic term**, from the momenta of all atoms. It includes the motion of the center
  of mass, because the Langevin thermostat brings that to the temperature too.

If the mean stress is not zero, MDAPY converts the constants to stress–strain coefficients,
which is what the strain method gives. Under a pressure $P$ they become $C_{11} - P$,
$C_{12} + P$ and $C_{44} - P$. The errors come from `blocks` blocks of the run.

## Which method to use

- Use the **fluctuations** for metals and other crystals whose atoms relax little within
  their cell, for small cells, at low temperatures, and for liquids.
- Use the **strains** for crystals with a strong internal relaxation, such as the shear of
  the diamond structure, and for large cells.

| | Strain | Fluctuation |
|---|---|---|
| number of runs | 13 | 2 |
| error for the same number of steps, copper at 300 K | 1 | 1/1.5 to 1/6 for C11 and C12, 1/4 to 1/25 for C44 |
| error for more atoms | falls as $1/\sqrt N$ | stays the same, so 256 atoms are enough |
| constants with a strong internal relaxation, such as C44 of silicon (92 GPa unrelaxed, 10 relaxed) | ±0.1 GPa | ±1.5 GPa, because the fluctuations must cancel most of the Born term |
| low temperature | a strain of 1 % is too large (+0.2 % for C11 of copper at 20 K) | gives the limit of small strains |
| liquids and glasses | the box cannot hold a liquid | gives the bulk modulus, and a shear modulus of zero within the error for a liquid |
| cost of one value of the stress | one step | one step, and for every tenth value the Born term with 13 evaluations of the forces. In MDAPY also one evaluation for each virial stress |

With the same number of steps per run, the fluctuations need one run where the strains need
twelve. The fluctuations with `production=300000` cost a little less than twice as much as
the strains with their defaults, because the run that finds the mean box also takes
`production` steps.

Where both methods apply, they agree within their errors. We compared them for copper (EAM
of Mishin) from 20 to 900 K, with 256 to 2048 atoms and also under 10 GPa, and for C11 and
C12 of silicon (Tersoff) at 10 and 300 K. For the alloy CrCoNi with a MIRAP model they agree
to 0.3 GPa at 300, 600 and 900 K, as shown in [A machine-learned potential for
CrCoNi](../examples/crconi.md#from-molecular-dynamics). They differ for a
[sheet](sheets.md#elastic-constants-from-molecular-dynamics), which wrinkles under
compression.

## Errors

`md_elastic_constants` raises `InvalidParameter` when

- `potential` is not a calculator;
- the box is neither periodic in every direction nor that of a sheet;
- the temperature, the strain or a number of steps is not positive;
- there are fewer than two blocks, or fewer values of the stress than blocks;
- `method` is not `"strain"` or `"fluctuation"`.

The errors of [`MolecularDynamics`](../simulation/running.md) can also occur. In LAMMPS, the
fluctuations need the package EXTRA-COMPUTE for `compute born/matrix`.
