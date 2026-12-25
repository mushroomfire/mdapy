# 电子结构 { #electronic-structure }

<p class="runs-on" markdown>**运行于** NVIDIA GPU，或配合 ROCm 的 AMD GPU · [验证方法](verification.md#the-electronic-structure-against-quantum-espresso)</p>

`mdapy.properties.electronic.electronic_structure(system, calculator)` 用计算器 [`DFT`](dft.md) 对晶体做一次自洽场，然后给出在该密度的势中任意波矢处的电子能量：沿布里渊区路径的能带结构和态密度；以及网格上的各种场：密度、磁化强度和静电势。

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

structure.energies([0.5, 0.5, 0.5])  # 相对费米能级的 eV，X 处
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

*PBE 下硅沿 Γ–X–U|K–Γ–L–W–X 的能带及旁边的态密度：费米能级（位于 Γ 处价带顶）以下的四条价带、其上的带隙和四条导带。*

金属和磁体用同样的调用，分别给展宽和初始磁矩：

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

*铝的能带（接近自由电子的能带）及其态密度，后者从能带底起随能量的平方根上升。*

![铁的电子结构](images/electronic-iron.png)

*铁磁铁的能带，每原子 2.26 个 Bohr 磁子，上自旋为实线、下自旋为虚线，两个自旋的 d 带在 Γ 处分开 2 到 3 eV；以及两个自旋的态密度，上自旋向右、下自旋向左。*

自旋轨道耦合和非共线磁矩用同样的调用。它们的能带是旋量，只有一套，每条容纳一个电子：`energies` 的 S = 1，能带数是无自旋场的两倍。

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

![含自旋轨道耦合的钨能带](images/electronic-tungsten.png)

*bcc 钨的能带，不含自旋轨道耦合为灰色，含则为蓝色。Γ 处三重简并的 d 能级（费米能级以下 1.4 eV）分裂为 −1.57 eV 处的四个态和 −1.06 eV 处的两个态；P 处 −3.1 eV 的能级分裂为相距 0.6 eV 的四个和两个；沿路径的交叉打开成带隙。*

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `system` | `System` | | 晶体，沿 a、b、c 周期性，带 `element` 列；最好是其[原胞](../properties/phonons.md) |
| `calculator` | `DFT` | | 由其自洽场给出密度的 [DFT](dft.md)；带多进程通信器时，各进程分担波矢（[见下文](#results)） |

自洽场在计算器的 k 点网格上运行，使用其展宽、对称性和其他所有设置，与 `DFT.compute` 一样。之后其密度保持固定：其他波矢处的能量来自能带在其势中的一步计算，每条能带收敛到残差范数 1e-6 hartree，即 Quantum ESPRESSO 的 `calculation = "bands"`。一次求解多少个波矢，取决于 GPU 显存的一部分能放下多少。

## 结果 { #results }

`electronic_structure` 返回 `ElectronicStructure`。每个方法都有自己的页面，表中给出链接。波矢以晶胞的倒格矢为单位：$\mathbf k = (h, k, l)$ 即 $h\mathbf b_1 + k\mathbf b_2 + l\mathbf b_3$，其中 $\mathbf a_i\cdot\mathbf b_j = 2\pi\delta_{ij}$。能量以 eV 为单位，相对自洽场的费米能级；固定占据时相对其最高占据能级。

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `system` | `System` | 晶体 |
| `fermi` | float64 | 自洽场的费米能级，eV |
| `spins` | int32 | 共线自旋时为 2，否则为 1 |
| `spinors` | bool | 能带是否为旋量（自旋轨道耦合或非共线 `magmoms`），每条容纳一个电子 |
| `bands` | int32 | 自洽场的能带数 |
| `energies(k, *, bands=None)` | (S, K, B) or (S, B) float64 | K 个波矢或一个波矢处的能量，升序；共线自旋时 S = 2，先上后下（[页面](bands.md)） |
| `band_structure(path, *, points=51, bands=None)` | `ElectronicBandStructure` | 沿路径的能量（[页面](bands.md#band-structures)） |
| `dos(mesh=None, *, energies=None, sigma=None, bands=None)` | `ElectronicDOS` | 态密度（[页面](bands.md#densities-of-states)） |
| `thermal(temperatures, *, mesh=None)` | `ElectronicThermalProperties` | 跨费米能级激发的电子的自由能、熵和热容，每原子（[页面](bands.md#electrons-at-a-temperature)） |
| `density()` | `VolumetricField` | 网格上的价电子密度，e/Å³（[页面](fields.md)） |
| `magnetization(direction=None)` | `VolumetricField` | 有自旋时的磁化密度，上自旋减下自旋；非共线自旋时为其沿 `direction` 的分量；μB/Å³（[页面](fields.md)） |
| `electrostatic_potential()` | `VolumetricField` | 电子的静电势能，eV（[页面](fields.md)） |
| `kinetic_energy_density()` | `VolumetricField` | 能带的动能密度 ½ Σ f \|∇ψ\|²，eV/Å³（[页面](fields.md)） |
| `elf()` | `VolumetricField` | 电子局域化函数，0 到 1（[页面](fields.md)） |
| `projected_dos(mesh=None, *, energies=None, sigma=None, bands=None)` | `ProjectedDOS` | 投影到原子赝轨道上的态密度（[页面](projections.md)） |
| `populations()` | `OrbitalPopulations` | 原子赝轨道上的电子数，有自旋时还有磁矩（[页面](projections.md)） |
| `cohp(cutoff, mesh=None, *, energies=None, sigma=None, bands=None)` | `CrystalOrbitalPopulations` | 距离小于 `cutoff` Å 的原子对的 COHP 和 COOP 及其积分（[页面](bonding.md)） |
| `hyperfine(isotopes=None)` | [`HyperfineTensors`](hyperfine.md#results) | 有自旋的分子或缺陷的原子核超精细张量，MHz，需 PAW 数据集 |
| `zero_field_splitting()` | [`ZeroFieldSplitting`](zero-field-splitting.md#results) | 自旋为 1 或更大、仅 Γ 点时，由电子偶极相互作用引起的零场分裂，MHz |
| `unfold(primitive, path, *, points=51, bands=None)` | `UnfoldedBandStructure` | 超胞能带反折叠到原胞的路径上（[页面](unfolding.md)） |
| `bader()` | `BaderResult` | 每个原子的 Bader 电荷、体积，有自旋时还有磁矩（[页面](charges.md#bader-charges-of-a-ground-state)） |
| `work_function(axis=None)` | (2,) float64 | 薄片模型上、下表面的功函数，eV（[页面](slabs.md#work-functions)） |
| `dielectric(mesh=None)` | `DielectricResponse` | 绝缘体的高频介电张量和 Born 有效电荷（[页面](dielectric.md)） |
| `dielectric_function(energies=None, *, mesh=None, bands=None, sigma=None, damping=None, scissors=0.0)` | [`DielectricFunction`](dielectric-function.md#results) | 光频下的介电张量，来自带间跃迁和自由载流子 |
| `phonons(supercell, *, mesh=None, symmetry=None)` | [`Phonons`](../properties/phonons.md#results) | 密度泛函微扰理论给出的简谐声子，在超胞的波矢上（[页面](dfpt.md)） |
| `hessian(supercell)` | `System` | 周期复制后的晶体，附带能量的二阶导数和磁矩的变化，可以作为训练势函数的标签（[页面](hessian-labels.md#a-crystal-repeated)） |
| `electron_phonon(supercell, *, mesh=None, temperature=20000.0, sigma=None, symmetry=None)` | [`ElectronPhononCoupling`](electron-phonon.md#results) | 金属电子与声子的耦合（[页面](electron-phonon.md)） |
| `mesh_error(fold=2)` | `MeshError` | 由波矢网格引起的自洽场能量误差，eV/原子（[页面](convergence.md#the-error-of-the-mesh)） |
| `magnetic_anisotropy(directions, *, mesh=None)` | [`MagneticAnisotropy`](magnetic-anisotropy.md#results) | 共线自旋下，力定理给出的磁各向异性能 |

`bands` 是从最低起的能带数，默认为自洽场的能带数，它在占据带之上保留少数空带：要看更多导带需请求更多。

## 错误 { #errors }

对不是 `DFT` 的计算器，`electronic_structure` 抛出 `InvalidParameter`，对体系抛出 `DFT.compute` 所抛出的异常；自洽场不收敛时抛出 `CalculationFailed`。`energies`、`band_structure` 和 `dos` 对不为正的 `bands` 抛出 `InvalidParameter`；`energies` 对每个波矢不是三个数时、`band_structure` 对声子会拒绝的路径、`dos` 对不是一个或三个正整数的网格或不为正的 `sigma` 同样如此；某条能带不收敛时三者都在通信器的每个进程上抛出 `CalculationFailed`。[约束磁矩](constraints.md)的能带尚未计算，因为在该密度上的单步计算会漏掉固定磁矩的场：这三个方法以及 `unfold`、`projected_dos`、`populations`、`thermal`、`mesh_error`、`magnetic_anisotropy` 和 `zero_field_splitting` 对它们抛出 `InvalidParameter`，而网格上的场、`bader` 和 `work_function` 照常给出。使用 [HSE06](functionals.md#hse06-bands) 时，`mesh_error` 和 `magnetic_anisotropy` 总是抛出该异常；若自洽场所用的进程数多于 k 点数乘以自旋数，即几个进程分担同一 k 点的能带，所有计算能带的方法也都抛出它。`thermal` 对负温度和固定总磁矩（两种自旋各有自己的费米能级）抛出 `InvalidParameter`，对网格的要求与 `dos` 相同；某条能带不收敛，或六次尝试后能带仍达不到化学势以上 20 kT 时抛出 `CalculationFailed`。`magnetization` 对没有磁化的场、给了 `direction` 的共线自旋以及长度为零的 `direction` 抛出 `InvalidParameter`；`projected_dos` 抛出 `dos` 所抛出的异常，它和 `populations` 在某条能带不收敛时抛出 `CalculationFailed`；`cohp`、`hyperfine` 和 `zero_field_splitting` 抛出各自页面列出的异常（[成键](bonding.md#errors)、[超精细张量](hyperfine.md#errors)、[零场分裂](zero-field-splitting.md#errors)），`hessian` 也是如此（[其页面](hessian-labels.md#errors)）。`unfold` 对不是原胞超胞的盒子抛出 `InvalidParameter`，并抛出 `band_structure` 所抛出的异常；其结果的 `spectral` 方法对不为正的 `sigma` 抛出 `InvalidParameter`。`work_function` 对不是 0、1、2、x、y 或 z 的轴，或与偶极修正轴不同的轴抛出 `InvalidParameter`；`planar_average` 对不在其中的轴抛出该异常。`dielectric` 对网格的要求与 `dos` 相同，对响应计算尚不支持的设置（[其页面](dielectric.md)列出）也抛出 `InvalidParameter`；对金属（其能带并非全满或全空），以及某条能带或响应不收敛时抛出 `CalculationFailed`；`dielectric_function` 抛出其[页面](dielectric-function.md#errors)列出的异常。`phonons` 对不是一个或三个正整数的超胞或网格、不是各方向都周期的盒子、没有质量的原子、响应计算尚不支持的设置（[其页面](dfpt.md)列出）以及 `smearing="fixed"` 的金属抛出 `InvalidParameter`，某条能带或响应不收敛时抛出 `CalculationFailed`；`electron_phonon` 抛出其[页面](electron-phonon.md#errors)列出的异常。`mesh_error` 对不是 2 或更大整数的 `fold`、HSE06、固定总磁矩、约束磁矩和激发态抛出 `InvalidParameter`。`dielectric` 和 `phonons` 还拒绝[带电晶胞](charged-cells.md#what-is-refused)和固定总磁矩。

<!-- translated from e6e6003bf984 -->
