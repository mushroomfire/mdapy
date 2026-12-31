# NEP

`NEP(path)` computes a neuroevolution potential, the machine-learned potential of the
program GPUMD. It reads the `nep.txt` file of a model of version 4, which may include a ZBL
repulsion between atoms that come very close (`nep4_zbl`) or not (`nep4`).

<!-- skip-test -->
```python
from mdapy.calculators import NEP

potential = NEP("nep.txt")
result = potential.compute(system, ("energy", "forces", "virial"))
descriptors = potential.descriptors(system)  # (N, dim)
```

| Parameter | Type | Meaning |
|---|---|---|
| `path` | str or path-like | the `nep.txt` file |
| `device` | str | `"cpu"` (the default) or `"cuda"` to compute energies, forces and virials on the [GPU](../gpu.md). The descriptors, and many frames at once, are always computed on the processor |
| `precision` | str or `None` | `"mixed"` (the default on the GPU) or `"double"`. The processor always computes in double precision |

| Attribute | Type | Meaning |
|---|---|---|
| `path` | str | the potential file |
| `elements` | tuple of str | the elements of the potential, in the order of the file |
| `cutoff` | float64 | the largest radial or angular cutoff in Å |

| Method | Returns |
|---|---|
| `compute(system, properties, *, neighbors=None, progress=None, cancel=None)` | the results of [every calculator](calculators.md#results). `progress` and `cancel` are explained in [Parallelism](../../structures/parallelism.md#progress-and-cancellation) |
| `descriptors(system, *, neighbors=None, progress=None, cancel=None)` | the (N, dim) descriptors of the atoms, scaled as the network uses them: the radial ones, then the angular ones by $l$ and $n$, then the four-body and five-body ones by $n$. Here $n$ numbers the radial functions and $l$ is the degree of the spherical harmonics |

## The model

The model is described in [Fan et al. (2022)](../../reference/references.md#fan2022), and
its version 4 in [Song et al. (2024)](../../reference/references.md#song2024). It describes
the surroundings of each atom $i$ by a list of numbers, the descriptors. The radial
descriptors are Chebyshev functions of the distances to the neighbors. The angular ones use
real spherical harmonics up to the degree $l_\text{max}$ of the file, and four-body and
five-body invariants can be added. Each descriptor is multiplied by its factor in the file.
A neural network then computes the energy $E_i$ of the atom from them. The network is
different for each element and has one hidden layer of $\tanh$ neurons.

The cutoff of a pair is the mean of the cutoffs of its two elements.

**Virials of the atoms.** The energy $E_i$ depends on the vector to each neighbor $j$. As in
GPUMD, MDAPY adds the virial from the derivative of $E_i$ with respect to this vector to
atom $j$. The virials of the atoms are therefore those of GPUMD. EAM instead divides the
virial of each pair equally between its two atoms, as LAMMPS does. The total virial does not
depend on this choice.

## With ZBL

With ZBL, each pair within the angular cutoff has in addition the screened Coulomb repulsion
of [Ziegler et al. (1985)](../../reference/references.md#ziegler1985), and half of it is
added to the energy of each atom:

$$
V(r) = \frac{k_e Z_i Z_j}{r}\,\phi(r/a)\, f_s(r).
$$

Here $r$ is the distance between atoms $i$ and $j$, $Z_i$ and $Z_j$ are their atomic
numbers, $k_e = 14.399645$ eV Å is the Coulomb constant and
$a = 0.46848\,\text{Å} / (Z_i^{0.23} + Z_j^{0.23})$ is the screening length. The switching
function $f_s$ is 1 below an inner cutoff and decreases as a cosine to 0 at an outer cutoff.
The `zbl` line of the file determines the two cutoffs and the screening function $\phi$:

| `zbl` line | screening $\phi$ | inner cutoff | outer cutoff |
|---|---|---|---|
| `zbl r1 r2` | universal ZBL | r1 | r2 |
| `zbl r1 r2 f` | universal ZBL | 0 | r2, or f times the sum of the two covalent radii that GPUMD uses if that is smaller |
| `zbl 0 0` | from a table at the end of the file, for each pair of elements | from the table | from the table |

## Errors

`NEP` raises
[`FileFormatError`](../../reference/api/utilities.md#mdapy.errors.FileFormatError) for a
malformed file and for other models of GPUMD: NEP3, NEP5, and the charge, dipole and
polarizability models. On the GPU it raises `InvalidParameter` for a model with more than 20
radial or 20 angular functions, or more than 20 Chebyshev polynomials of either kind. This
limit is the same as in GPUMD. It also raises `InvalidParameter` for a missing file, and this
error is also a `FileNotFoundError`.

`compute` raises `MissingProperty` when the system has no `element` column, and
`InvalidParameter` for an element that the potential does not have.

!!! quote "Please cite"
    [Fan et al. (2022)](../../reference/references.md#fan2022) and [Song et al.
    (2024)](../../reference/references.md#song2024); with ZBL, also [Ziegler et al.
    (1985)](../../reference/references.md#ziegler1985); and the paper of the potential.
