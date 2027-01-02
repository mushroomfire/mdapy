# 电子结构

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#the-electronic-structure-against-quantum-espresso)</p>

自洽计算收敛后，就可以求出任意波矢处的电子能量，进而得到能带、态密度等许多性质。`mdapy.properties.electronic.electronic_structure(system, calculator)` 用计算器 [`DFT`](dft.md) 做一次自洽计算，返回一个对象；其余的量都由这个对象的方法从这次计算得到。

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell
from mdapy.visualization import plot

silicon = primitive_cell(build_crystal("diamond", 5.431, elements="Si"))
dft = DFT(500.0, kspacing=0.2, smearing="fixed")  # eV, 1/Å
structure = electronic_structure(silicon, dft)

structure.energies([0.5, 0, 0])  # 相对费米能级的 eV，X 处
bands = structure.band_structure("fcc", bands=8)  # Γ–X–U|K–Γ–L–W–X
dos = structure.dos(14, bands=8)  # 晶胞每 eV 的态数，14 × 14 × 14 个波矢

with plot.style():
    fig, (left, right) = plot.figure(
        "single", ncols=2, sharey=True, width_ratios=[3, 1]
    )
    plot.electronic_bands(bands, ax=left)
    plot.electronic_dos(dos, ax=right)
    plot.save(fig, "images/electronic-silicon", formats=("png",))
```

![硅的电子结构](images/electronic-silicon.png)

*用 PBE 计算的硅沿 Γ–X–U|K–Γ–L–W–X 的能带，右侧是态密度。费米能级位于四条价带的顶部，即 Γ 点处。往上是带隙和四条导带。*

金属和磁性材料的用法相同。金属需要设置展宽，磁性材料还需要初始磁矩：

<!-- skip-test -->
```python
import numpy as np

aluminium = primitive_cell(build_crystal("fcc", 4.04, elements="Al"))
dft = DFT(500.0, kspacing=0.2, smearing="marzari-vanderbilt", sigma=0.1)
structure = electronic_structure(aluminium, dft)
bands = structure.band_structure("fcc", bands=8)
dos = structure.dos(18, bands=8)

iron = primitive_cell(build_crystal("bcc", 2.83, elements="Fe"))
dft = DFT(1200.0, kspacing=0.2, smearing="marzari-vanderbilt", sigma=0.1,
          magmoms={"Fe": 2.5})  # fmt: skip
structure = electronic_structure(iron, dft)
bands = structure.band_structure("bcc", bands=16)  # Γ–H–N–Γ–P–H|P–N
# 上、下自旋，(2, F)，从费米能级以下 8 eV 起：赝势的 3s 和 3p
# 半芯态位于低得多的能量处
dos = structure.dos(energies=np.linspace(-8.0, 6.0, 1401), bands=16)
```

![铝的电子结构](images/electronic-aluminium.png)

*铝的能带和态密度。铝的能带接近自由电子的能带，所以态密度从带底开始随能量的平方根上升。*

![铁的电子结构](images/electronic-iron.png)

*铁磁性铁的能带，磁矩为每原子 2.26 Bohr 磁子，自旋向上用实线，自旋向下用虚线。在 Γ 点，两种自旋的 d 带相距 2 到 3 eV。态密度图中，自旋向上画在右侧，自旋向下画在左侧。*

考虑自旋轨道耦合或使用非共线磁矩时，调用方法也一样。这时能带是旋量：不再是每种自旋一组能带，而是总共一组，每条能带容纳一个电子。因此 `energies` 的 S = 1，能带数是不考虑自旋时的两倍。

<!-- skip-test -->
```python
tungsten = primitive_cell(build_crystal("bcc", 3.17, elements="W"))
options = dict(kspacing=0.3, smearing="marzari-vanderbilt", sigma=0.1)
plain = electronic_structure(tungsten, DFT(1000.0, **options))
dft = DFT(1000.0, spin_orbit=True, pseudopotentials="pd-fr", **options)
coupled = electronic_structure(tungsten, dft)  # coupled.spinors 为 True

with plot.style():
    fig, ax = plot.figure("single")
    plot.electronic_bands(plain.band_structure("bcc", bands=10), ax=ax, color="0.65")
    plot.electronic_bands(coupled.band_structure("bcc", bands=20), ax=ax)  # (1, P, 20)
    plot.save(fig, "images/electronic-tungsten", formats=("png",))
```

![考虑自旋轨道耦合的钨的能带](images/electronic-tungsten.png)

*bcc 钨的能带，灰色不考虑自旋轨道耦合，蓝色考虑。在 Γ 点，费米能级以下 1.4 eV 处三重简并的 d 能级分裂为 −1.57 eV 处的四个态和 −1.06 eV 处的两个态。在 P 点，−3.1 eV 处的能级分裂为四个态和两个态，相距 0.6 eV。路径上原本相交的能带之间出现了带隙。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `system` | `System` | | 晶体，沿 a、b、c 都是周期性的，带有 `element` 列。最好使用[原胞](../properties/phonons.md)，因为它最小 |
| `calculator` | `DFT` | | 用来计算自洽密度的 [DFT](dft.md) 计算器。如果它带有多个进程的通信器，这些进程会分担各个波矢 |

自洽计算使用计算器的 k 点、展宽、对称性和其他全部设置，与 `DFT.compute` 完全相同。此后密度保持不变。计算其他波矢处的能量时，MDAPY 在这个密度的势中求解一次能带，直到每条能带的残差范数都低于 1e-6 hartree。Quantum ESPRESSO 把这种计算称为 `calculation = "bands"`。MDAPY 同时求解多个波矢，数量以占用约 1 GB 显存为限。

## 结果 { #results }

`electronic_structure` 返回 `ElectronicStructure`。下表列出它的方法，并链接到详细说明的页面。

波矢以晶胞的倒格矢为单位：$\mathbf k = (h, k, l)$ 表示 $h\mathbf b_1 + k\mathbf b_2 + l\mathbf b_3$，其中 $\mathbf a_i\cdot\mathbf b_j = 2\pi\delta_{ij}$。能量的单位是 eV，以自洽计算的费米能级为零点；如果占据数固定，则以最高占据能级为零点。

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `system` | `System` | 晶体 |
| `fermi` | float64 | 自洽计算的费米能级，单位 eV |
| `spins` | int32 | 共线自旋时为 2，否则为 1 |
| `spinors` | bool | 能带是不是旋量。考虑自旋轨道耦合或使用非共线 `magmoms` 时是旋量，每条能带容纳一个电子 |
| `bands` | int32 | 自洽计算的能带数 |
| `energies(k, *, bands=None)` | (S, K, B) 或 (S, B) float64 | K 个波矢或一个波矢处的能量，按升序排列；共线自旋时 S = 2，自旋向上在前（[详见](bands.md)） |
| `band_structure(path, *, points=51, bands=None)` | `ElectronicBandStructure` | 沿路径的能带（[详见](bands.md#band-structures)） |
| `dos(mesh=None, *, energies=None, sigma=None, bands=None)` | `ElectronicDOS` | 态密度（[详见](bands.md#densities-of-states)） |
| `thermal(temperatures, *, mesh=None)` | `ElectronicThermalProperties` | 越过费米能级激发的电子对每原子自由能、熵和热容的贡献（[详见](bands.md#electrons-at-a-temperature)） |
| `density()` | `VolumetricField` | 网格上的价电子密度，单位 e/Å³（[详见](fields.md)） |
| `magnetization(direction=None)` | `VolumetricField` | 有自旋时的磁化密度，单位 μB/Å³：自旋向上减自旋向下；非共线自旋时为沿 `direction` 的分量（[详见](fields.md)） |
| `electrostatic_potential()` | `VolumetricField` | 电子的静电势能，单位 eV（[详见](fields.md)） |
| `kinetic_energy_density()` | `VolumetricField` | 能带的动能密度 ½ Σ f \|∇ψ\|²，单位 eV/Å³（[详见](fields.md)） |
| `elf()` | `VolumetricField` | 电子局域化函数，取值 0 到 1（[详见](fields.md)） |
| `local_dos(low, high, *, mesh=None, sigma=None)` | `VolumetricField` | 局域态密度：两个能量之间的态的密度，单位 e/Å³（[详见](stm.md#the-local-density-of-states)） |
| `projected_dos(mesh=None, *, energies=None, sigma=None, bands=None)` | `ProjectedDOS` | 分配到各原子赝轨道的态密度（[详见](projections.md)） |
| `populations()` | `OrbitalPopulations` | 各原子每个赝轨道上的电子数，有自旋时还有磁矩（[详见](projections.md)） |
| `cohp(cutoff, mesh=None, *, energies=None, sigma=None, bands=None)` | `CrystalOrbitalPopulations` | 距离小于 `cutoff` Å 的原子对的 COHP 和 COOP 及其积分（[详见](bonding.md)） |
| `hyperfine(isotopes=None)` | [`HyperfineTensors`](hyperfine.md#results) | 带自旋的分子或缺陷中原子核的超精细张量，单位 MHz；需要 PAW 数据集 |
| `field_gradients(isotopes=None)` | [`FieldGradients`](field-gradients.md#results) | 每个原子核处的电场梯度，单位 V/Å²，以及四极耦合，单位 MHz；需要 PAW 数据集 |
| `zero_field_splitting()` | [`ZeroFieldSplitting`](zero-field-splitting.md#results) | 自旋为 1 或更大、只用 Γ 点计算时，由电子的偶极相互作用引起的零场分裂，单位 MHz |
| `unfold(primitive, path, *, points=51, bands=None)` | `UnfoldedBandStructure` | 把超胞的能带反折叠到原胞的一条路径上（[详见](unfolding.md)） |
| `bader()` | `BaderResult` | 每个原子的 Bader 电荷和体积，有自旋时还有磁矩（[详见](charges.md#bader-charges-of-a-ground-state)） |
| `work_function(axis=None)` | (2,) float64 | 平板模型上、下表面的功函数，单位 eV（[详见](slabs.md#work-functions)） |
| `stm(bias, *, side="upper", mesh=None, sigma=None, axis=None)` | [`TunnelingScan`](stm.md#results) | 平板模型的扫描隧道显微镜图像（[详见](stm.md)） |
| `dielectric(mesh=None)` | `DielectricResponse` | 绝缘体的高频介电张量和 Born 有效电荷（[详见](dielectric.md)） |
| `dielectric_function(energies=None, *, mesh=None, bands=None, sigma=None, damping=None, scissors=0.0)` | [`DielectricFunction`](dielectric-function.md#results) | 光频下的介电张量，由带间跃迁和自由载流子得到 |
| `energy_loss(q, energies=None, *, mesh=None, broadening=0.5, kernel="adiabatic", cutoff=80.0)` | [`EnergyLoss`](energy-loss.md#results) | 快电子和 X 射线在有限动量转移下的能量损失，考虑电子之间的相互响应 |
| `phonons(supercell, *, mesh=None, symmetry=None)` | [`Phonons`](../properties/phonons.md#results) | 在超胞对应的波矢上，用密度泛函微扰理论计算的简谐声子（[详见](dfpt.md)） |
| `hessian(supercell)` | `System` | 周期复制后的晶体，带有训练势函数用的标签：能量的二阶导数，共线自旋时还有磁矩的变化（[详见](hessian-labels.md#a-crystal-repeated)） |
| `electron_phonon(supercell, *, mesh=None, temperature=20000.0, sigma=None, symmetry=None)` | [`ElectronPhononCoupling`](electron-phonon.md#results) | 金属中电子与声子的耦合（[详见](electron-phonon.md)） |
| `rpa(mesh=None, *, exchange_mesh=None, cutoff=None, frequencies=16)` | [`RPAEnergy`](rpa.md#results) | 采用精确交换和无规相近似关联的能量，单位 eV |
| `gw(kpoints=None, bands=None, *, mesh=None, cutoff=None)` | [`QuasiparticleEnergies`](gw.md#results) | 有带隙的晶体失去和得到一个电子的能量，用 GW 近似计算 |
| `gw_band_structure(path, *, points=11, bands=None, mesh=None, cutoff=None)` | [`QuasiparticleBandStructure`](gw.md#bands-along-a-path) | 同样的能量，沿布里渊区中的一条路径 |
| `mesh_error(fold=2)` | `MeshError` | k 点网格引起的能量误差，单位 eV/原子（[详见](convergence.md#the-error-of-the-mesh)） |
| `magnetic_anisotropy(directions, *, mesh=None)` | [`MagneticAnisotropy`](magnetic-anisotropy.md#results) | 共线自旋时，由力定理得到的磁各向异性能 |

`bands` 从最低的能带数起。默认等于自洽计算的能带数，其中只有少数几条空带。如果要看更多的导带，就把它调大。

## 错误 { #errors }

如果计算器不是 `DFT`，`electronic_structure` 会抛出 `InvalidParameter`。此外，`DFT.compute` 对这个体系会抛出的错误，它也会抛出，例如自洽计算不收敛时的 `CalculationFailed`。各个方法抛出的错误如下：

| 方法 | 抛出 `InvalidParameter` 的参数或设置 | 抛出 `CalculationFailed` 的情况 |
|---|---|---|
| `energies` | `bands` 不是正数；波矢不是由三个数组成 | 有能带不收敛 |
| `band_structure` | `bands` 不是正数；声子计算也不接受的路径 | 有能带不收敛 |
| `dos` | `bands` 或 `sigma` 不是正数；网格不是一个或三个正整数 | 有能带不收敛 |
| `projected_dos` | 与 `dos` 相同 | 有能带不收敛 |
| `populations` | | 有能带不收敛 |
| `thermal` | 温度为负；网格的要求与 `dos` 相同；固定总磁矩，因为这时两种自旋各有自己的费米能级 | 有能带不收敛，或者试了六次，能带仍达不到化学势以上 20 kT |
| `unfold` | 盒子不是原胞的超胞；`band_structure` 不接受的参数。结果的 `spectral` 方法不接受非正的 `sigma` | 有能带不收敛 |
| `magnetization` | 计算中没有磁化强度；共线自旋时设置了 `direction`，或者设定的方向长度为零 | |
| `work_function` | 轴不是 0、1、2、x、y 或 z，或与偶极修正的轴不同；晶胞带电。标量场的 `planar_average` 对轴的名称有同样的要求 | |
| `mesh_error` | `fold` 不是大于等于 2 的整数；使用了 HSE06、固定总磁矩、约束磁矩或激发态 | 有能带不收敛 |
| `dielectric` | 网格的要求与 `dos` 相同；[响应计算](dielectric.md)尚不支持的设置，例如 HSE06 或 DFT+U；[带电晶胞](charged-cells.md#what-is-refused)或固定总磁矩 | 晶体是金属，能带没有全满或全空；自洽计算无法进一步收敛到响应计算所需的精度；有能带或响应不收敛 |
| `phonons` | 超胞或网格不是一个或三个正整数；盒子不是在每个方向都有周期性；有原子没有质量；金属使用了 `smearing="fixed"`；[响应计算](dfpt.md)尚不支持的设置；带电晶胞或固定总磁矩 | 自洽计算无法进一步收敛到响应计算所需的精度；有能带或响应不收敛 |

其他方法的错误列在各自的页面：[`cohp`](bonding.md#errors)、[`stm` 和 `local_dos`](stm.md#errors)、[`hyperfine`](hyperfine.md#errors)、[`field_gradients`](field-gradients.md#errors)、[`zero_field_splitting`](zero-field-splitting.md#errors)、[`dielectric_function`](dielectric-function.md#errors)、[`energy_loss`](energy-loss.md#errors)、[`hessian`](hessian-labels.md#errors)、[`electron_phonon`](electron-phonon.md#errors)、[`rpa`](rpa.md#errors)、[`gw`](gw.md#errors) 和 [`magnetic_anisotropy`](magnetic-anisotropy.md#errors)。多个进程共同计算时，所有进程都会抛出错误。

某些设置只能用于一部分方法，用在其他方法上时会抛出 `InvalidParameter`。每个方法的页面都列出了这些设置。下面两类计算的限制尤其多：

- **[约束磁矩](constraints.md)。** 目前还不能计算能带，因为在固定密度下求解能带时，会漏掉约束磁矩的那个场。因此 `energies`、`band_structure`、`dos` 和其他需要能带的方法都不能用。网格上的标量场、`bader`、`hyperfine`、`field_gradients` 和 `work_function` 仍然可用。
- **[HSE06](functionals.md#hse06-bands)。** `mesh_error`、`magnetic_anisotropy`、`dielectric`、`dielectric_function`、`phonons`、`hessian`、`electron_phonon`、`stm`、`rpa` 和 `gw` 都不能用。如果自洽计算的进程数超过 k 点数乘以自旋数，以致几个进程分担了同一个 k 点的能带，那么所有需要计算能带的方法也都不能用。

<!-- translated from 24dacba9efc7 -->
