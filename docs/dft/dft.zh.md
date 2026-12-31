# DFT 计算器

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

`DFT` 在 GPU 上用平面波的 Kohn–Sham 密度泛函理论（DFT）计算周期性晶胞的能量、力和维里。它与 MDAPY 的势函数一样，是一种[计算器](../simulation/potentials/calculators.md)，所以计算训练集、弛豫、分子动力学和各种性质时，用法与 EAM 或 NEP 完全相同。它适合几百个原子以内的晶胞，特别是还没有势函数，或者没有可信的势函数的时候。

如果你还没有用过，请先看[第一个计算](first.md)，那里从安装讲起。本页是参考手册，列出全部参数、结果和错误。下面的例子为训练集计算一个文件夹中所有结构的标签：

<!-- skip-test -->
```python
from pathlib import Path

from mdapy.calculators import DFT
from mdapy.io import read, write

dft = DFT(
    600.0,  # eV，平面波截断能
    pseudopotentials="pseudo-dojo/nc-sr-04_pbe_standard",  # Al.upf, Ni.upf, ...
    kspacing=0.2,  # 1/Å
    smearing="marzari-vanderbilt",
    sigma=0.1,  # eV
    magmoms={"Ni": 0.6},
)
frames = []
for path in sorted(Path("structures").glob("*.xyz")):
    system = read(path)
    frames.append(dft.compute(system, ("energy", "forces", "virial")).attach(system))
write("train.xyz", frames)  # 每个构型的能量、维里、力和参数
```

要计算晶体的能带和态密度，就把计算器传给 [`electronic_structure`](electronic-structure.md)。DFT 需要 MDAPY 的 GPU 部分，NVIDIA 和 AMD GPU 的安装方法见[安装](../getting-started/installation.md#on-a-gpu)。如果没有安装，`DFT` 会抛出错误，并说明该装什么。

## 参数 { #parameters }

```text
DFT(encut, *, ecutrho=None, pseudopotentials=None, kpoints=None, kspacing=0.25,
    smearing="gaussian", sigma=0.1, electron_temperature=None, charge=0.0,
    magmoms=None, total_magnetization=None, excitation=None, hubbard=None,
    spin_orbit=False, spin_spiral=None, functional=None, tolerance=1e-6,
    max_iterations=100, mixing=None, magnetic_mixing=1.0, kerker=1.5,
    preconditioner="kerker", bands=None, seed=0, gpu=None,
    restart=False, symmetry=None, moment_radius=None, hirshfeld=False, bader=False,
    hessian=False,
    basis_correction=False, constrain_moments=False, relax_moments=False,
    rescue=False, constraint_strength=1.0, dipole_correction=None, precision="double",
    kernels="mdapy", bands_on_host=False, comm=None, log=None, start=None)
```

### 基组与 k 点 { #the-basis-and-the-sampling }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `encut` | float64 | | eV | 平面波的动能截断，相当于 VASP 的 ENCUT |
| `ecutrho` | float64 | 4 倍 `encut`，超软或 PAW 赝势为 8 倍 | eV | 密度的截断能，相当于 Quantum ESPRESSO 的 `ecutrho` |
| `pseudopotentials` | 字典或路径 | `$MDAPY_PSEUDO_DIR` | | 每种元素对应的 UPF 文件或[局域 psp8 文件](functionals.md#local-pseudopotentials)；或者一个文件夹，每种元素一个文件，命名为 `{element}.upf`、`{element}_*.upf`、`{element}.*.upf` 或 `{element}-*.upf`，大小写均可 |
| `kpoints` | (3,) int32 | `None` | | 以 Γ 为中心的 k 点网格 |
| `kspacing` | float64 | 0.25 | 1/Å | 没有设置 `kpoints` 时使用：网格的最大间距，含 2π，相当于 VASP 的 KSPACING |
| `smearing` | str | `"gaussian"` | | `"gaussian"`、`"fermi-dirac"`、`"methfessel-paxton"`（一阶；不能与 `functional="hse"` 同时使用）、`"marzari-vanderbilt"`，绝缘体用 `"fixed"` |
| `sigma` | float64 | 0.1 | eV | 展宽的宽度 |
| `electron_temperature` | float64 | `None` | K | 电子温度。设置后，占据数按宽度为 k<sub>B</sub>T 的费米-狄拉克分布计算，能带数按需要自动确定，`smearing` 和 `sigma` 不起作用（[热电子](hot-electrons.md)） |
| `charge` | float64 | `0.0` | e | 晶胞的电荷，拿走电子时为正。均匀背景电荷使晶胞保持电中性。能量没有做晶胞尺寸修正（[带电晶胞](charged-cells.md)） |
| `bands` | int32 | `None` | | 每个 k 点、每种自旋的能带数。占据数固定时，默认为占据能带数再加 10%，至少多加四条。其他情况下，对 N 个电子取 1.2 N/2 和 N/2 + 4 中较大的一个；`magmoms` 为共线初始磁矩时，还至少为较多一种自旋的电子数加 4。除 HSE06 外，如果有电子应当占据更高的能带（`electrons_above`），例如展宽很大时，MDAPY 会自动增加能带 |
| `symmetry` | bool | `None` | | 是否利用晶体的对称性，由 [spglib](https://spglib.readthedocs.io) 确定。利用对称性时，MDAPY 只求解不可约 k 点，并对密度、投影子的占据数、力和应力做对称化。非共线磁矩或自旋轨道耦合时使用磁群。默认值 `None` 相当于 `True` |
| `basis_correction` | bool 或 float64 | `False` | eV/原子 | 在维里中加入 Pulay 应力，它由 dE/dln(`encut`) 得到。设为 `True` 时，每次计算都用截断能略高和略低的两次额外自洽计算来估算这个导数；设为数值时直接使用该值（[Pulay 应力](convergence.md#the-pulay-stress)） |

### 泛函、自旋与修正 { #the-functional-the-spins-and-the-corrections }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `functional` | str | 赝势所用的泛函，与 Quantum ESPRESSO 相同 | | `"pbe"`、`"pbe_pw"`、`"pbesol"`、`"pbesol_pw"`、`"lda_pw"`、`"lda_pw_mod"`、`"r2scan"`（[r2SCAN meta-GGA](functionals.md#the-r2scan-meta-gga)）、`"hse"`（[HSE06 杂化泛函](functionals.md#the-hse06-hybrid)）；设置了 `electron_temperature` 时还可以用 `"lda_gdsmfb"` 或 `"kdt16"`（[热电子的自由能泛函](functionals.md#free-energies-for-hot-electrons)） |
| `magmoms` | 字典、(N,) float64 或 (N, 3) float64 | `None` | Bohr 磁子 | 初始磁矩，按元素给出，或每个原子一个。数值表示共线自旋，矢量表示非共线自旋（[非共线磁性](noncollinear.md#noncollinear-magnetism)）。最初几步磁化强度固定在这些磁矩上，等密度趋于稳定（[初始磁矩与磁态](magnetism.md#the-first-moments-and-the-magnetic-state)） |
| `total_magnetization` | float64 | `None` | Bohr 磁子 | 把晶胞的总磁矩 M 固定为该值。N 个电子中，(N + M) / 2 个自旋向上，(N − M) / 2 个自旋向下，自旋共线，每种自旋有自己的费米能级。初始磁矩仍由 `magmoms` 设定。默认不固定总磁矩（[固定总磁矩](fixed-moment.md)） |
| `excitation` | 从 (str, int32) 到 float64 的字典 | `None` | 电子 | 改变某些轨道的占据数，计算激发态。每个轨道用自旋和序号表示，序号从该自旋的最高占据能带数起，例如 `{("down", 0): -1, ("down", 1): 1}`。需要 `smearing="fixed"`、`total_magnetization` 和 `kpoints=(1, 1, 1)`（[缺陷的激发态](excited-states.md)） |
| `spin_orbit` | bool | `False` | | 考虑自旋轨道耦合，需要全相对论赝势；这时能带是旋量（[自旋轨道耦合](noncollinear.md#spin-orbit-coupling)） |
| `spin_spiral` | (3,) float64 | `None` | | 自旋螺旋的波矢 **q**，以倒格矢的分数表示。晶胞中的磁矩由 `magmoms` 以矢量形式给出，在位于 **R** 的晶胞中绕 z 轴转过 2π **q** · **R**（[自旋螺旋](spin-spirals.md)） |
| `hubbard` | 从 str 到 (str, float64) 的字典 | `None` | eV | DFT+U：为每种元素指定一个赝轨道的名称（例如 `"3d"`）和 U 值（[DFT+U](functionals.md#dftu)） |
| `dipole_correction` | int32 或 str | `None` | `0`、`1`、`2`、`"x"`、`"y"`、`"z"` | 用于沿这个晶胞矢量有真空的平板模型或分子：加入一个锯齿势，抵消偶极的周期镜像产生的电场（[平板模型与偶极修正](slabs.md#slabs-and-the-dipole-correction)） |

### 自洽计算 { #the-self-consistent-field }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `tolerance` | float64 | 1e-6 | eV | 自洽计算何时停止。能量的变化和密度变化的 Hartree 能都必须小于该值，输入密度与输出密度的能量之差（`energy_difference`）也必须在该值以内。力和维里会对剩下的微小密度变化做修正 |
| `max_iterations` | int32 | 100 | | 自洽迭代的最多步数；到这时仍未收敛，`compute` 就抛出 `CalculationFailed` |
| `mixing` | float64 | None | | 每一步加入密度残差的比例。None 表示不考虑自旋时取 0.7（与 Quantum ESPRESSO 相同），考虑自旋时取 0.4 |
| `magnetic_mixing` | float64 | 1.0 | | 考虑自旋时，每一步加入磁化强度残差的比例，相当于 VASP 的 AMIX_MAG |
| `kerker` | float64 | 1.5 | 1/Å | 混合所用 Kerker 预条件子的波矢，0 表示不用。取 3.0 时，磁性金属的大晶胞收敛所需步数更少（54 个铁原子只需一半），但分子和平板模型因为有真空，反而需要更多步 |
| `preconditioner` | str | `"kerker"` | `"kerker"`、`"ldos"` | 混合总密度所用的预条件子。`"ldos"` 在每一步使用费米能级处的局域态密度（[Herbst 和 Levitt 2021](../reference/references.md#herbst2021)），所以只对晶胞中的金属做屏蔽，不对真空或绝缘体做屏蔽。它适合平板模型和表面，也适合用 `"kerker"` 时磁矩飘忽不定或逐渐减小的磁性合金 |
| `seed` | int32 | 0 | | 初始能带所用随机数的种子 |
| `restart` | bool 或 str | `False` | `True`、`"atomic"`、`"second_order"` | 每次计算都从上一次的能带和密度开始，适合弛豫或分子动力学中的连续各步。`"second_order"` 用最近三次计算外推密度（[Arias 等 1992](../reference/references.md#arias1992)），可以减少分子动力学中的迭代次数。计算训练集的标签时不要开启 |
| `start` | 路径 | `None` | | `save` 写出的文件；第一次计算从其中的基态开始（[保存基态的文件](logs.md#the-ground-state-in-a-file)） |

### 原子的磁矩与电荷 { #moments-and-charges-of-the-atoms }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `moment_radius` | float64 | `None` | Å | 考虑自旋时，在每个原子周围以此为半径的球内积分得到原子的磁矩。默认为最短原子间距（计入周期镜像）的一半。所有原子用同一个半径，所以球互不重叠。设置 `constrain_moments` 时，这是约束所用球的外半径 |
| `constrain_moments` | bool 或 str | `False` | `True`、`"exact"`、`"penalty"` | 把每个原子在球内积分得到的磁矩 M 固定为 `magmoms` 给定的值 m。`True` 或 `"exact"` 的误差在 1e-4 Bohr 磁子以内。`"penalty"` 只加上能量 `constraint_strength` (M − m)²，因此 M 达不到 m，与 Quantum ESPRESSO 的 `constrained_magnetization = "atomic"` 相同。非共线自旋或自旋轨道耦合时，固定的是整个矢量（[约束磁矩](constraints.md)） |
| `constraint_strength` | float64 | 1.0 | eV/Bohr 磁子² | 约束的强度 λ |
| `relax_moments` | bool | `False` | | `magmoms` 为共线磁矩的自洽计算不收敛时，弛豫磁矩（[计算不收敛时弛豫磁矩](constraints.md#relaxing-the-moments-of-a-field-that-does-not-converge)） |
| `rescue` | bool | `False` | | 自洽计算不收敛时，依次换用其他设置重新计算，直到有一个收敛。在默认设置下，最多需要 400 步而不是 100 步；如果共线磁矩没有被固定，最多 4500 步（[补救不收敛的计算](scf.md#rescuing-a-field)） |
| `hirshfeld` | bool | `False` | | 同时计算每个原子的 Hirshfeld 电荷，考虑自旋时还计算磁矩，非共线时磁矩为矢量。结果写入 `hirshfeld_charge` 和 `hirshfeld_moment` 两列（[原子的电荷与磁矩](charges.md#charges-and-moments-of-the-atoms)） |
| `bader` | bool | `False` | | 同时计算每个原子的 Bader 电荷和体积，考虑自旋时还计算磁矩，非共线时磁矩为矢量。结果写入 `bader_charge`、`bader_volume` 和 `bader_moment` 三列（[原子的电荷与磁矩](charges.md#charges-and-moments-of-the-atoms)） |
| `hessian` | bool | `False` | | 同时计算能量对原子坐标的二阶导数；`magmoms` 为共线磁矩时，还计算每个磁矩随原子坐标的变化。结果写入 `info` 的 `hessian` 和 `moment_response`。考虑自旋时必须设置 `moment_radius`（[Hessian 标签](hessian-labels.md)） |

### GPU、进程与日志 { #the-gpu-the-processes-and-the-log }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `gpu` | int32 | `None` | | 要用的 GPU 的编号，在本进程能看到的 GPU 中计数；默认用第一块 |
| `precision` | str | `"double"` | `"double"`、`"mixed"`、`"auto"` | `"mixed"` 用单精度计算前面的步，适合双精度较慢的 GPU。`"auto"` 根据你的 GPU 选择（[精度与计算内核](gpus.md#precision-and-kernels)） |
| `kernels` | str | `"mdapy"` | `"mdapy"`、`"vendor"` | 使用 MDAPY 自己的计算内核，还是 GPU 厂商的库。两者的结果在舍入误差内一致（[精度与计算内核](gpus.md#precision-and-kernels)） |
| `bands_on_host` | bool | `False` | | 把所有 k 点的能带放在主机内存中，只在求解时才复制到 GPU。k 点很多、显存放不下能带时使用。结果相同，只是复制需要一些时间。不能与 `"hse"` 或能带组同时使用（[把能带放在主机内存中](gpus.md#bands-on-the-host)） |
| `comm` | mpi4py 通信器 | `None` | | 共同计算每个构型的进程，每个进程用一块 GPU（[使用多块 GPU](gpus.md#many-gpus)）。它们分担 k 点和自旋；进程数更多时，还分担能带的平面波。每个进程都用同一个体系调用 `compute`，并得到完整的结果。没有设置 `gpu` 时，每个进程按自己在本机上的序号选用 GPU |
| `log` | 路径或输出流 | `None` | | 把每次自洽计算的各步以及计算参数写到这里（[日志与每次计算的参数](logs.md#the-log-and-the-parameters-of-each-computation)） |

## 结果 { #results }

| 属性或方法 | 含义 |
|---|---|
| `cutoff` | 0，因为这个计算器不需要近邻列表 |
| `compute(system, properties, *, neighbors=None)` | 自由能（eV）和力（eV/Å），需要时还有维里（eV）；`neighbors` 不起作用 |
| `last` | 描述上一次计算的字典，见下表 |
| `log`、`start` | 你传入的日志和基态 |
| `save(path)` | 把上一次计算的基态写入文件（[保存基态的文件](logs.md#the-ground-state-in-a-file)） |

`last` 的键：

| 键 | 类型 | 单位 | 含义 |
|---|---|---|---|
| **总是包含** | | | |
| `iterations` | int32 | | 自洽计算的步数 |
| `davidson` | int32 | | 本征求解器的迭代次数，对各步、k 点和自旋求和 |
| `restarted` | bool | | 是否从上一次计算开始 |
| `operations` | int32 | | 使用的对称操作数，不用对称性时为 1 |
| `fermi` | float64 | eV | 费米能级；设置 `total_magnetization` 时为两种自旋费米能级的平均值，`smearing="fixed"` 时则为较高的一个 |
| `charge` | float64 | e | 晶胞的电荷（[带电晶胞](charged-cells.md)） |
| `electrons` | float64 | | 晶胞中的电子数：所有原子的价电子数减去电荷 |
| `top_occupation` | float64 | | 最高一条能带在所有 k 点中的最大占据数，以占满时为 1。判断能带是否太少，看 `electrons_above` 更可靠 |
| `electrons_above` | float64 | | 有多少电子本应占据比已计算的最高能带更高的能带。这些电子被放在较低的能带里，每个电子会使能量偏高约 `sigma`，也可能是几倍。如果 MDAPY 没有检查更高的能带，该值为 NaN，包括非共线磁矩、自旋轨道耦合、HSE06，以及多个进程分担平面波的情况。这时 `top_occupation` 超过约 1e-3 就说明能带可能太少 |
| `energy_difference` | float64 | eV | 最后一步输出密度的能量减去输入密度的能量。如果其他条件都已满足 `tolerance`，计算会再走最多 15 步，使这个差也降到该值以下；但不会用到 `max_iterations` 的最后 15 步，而 HSE06 的每一步都要计算精确交换，所以完全不加步。如果差值仍然偏大，结果会保留，并发出警告说明差值，每个计算器只警告一次。这时能量的误差可能是差值的几倍 |
| `bands` | int32 | | 每个 k 点、每种自旋的能带数；旋量时为每个 k 点的能带数 |
| `entropy` | float64 | eV | 占据数的 −TS，即 `compute` 返回的自由能减去内能（[热电子](hot-electrons.md)） |
| `xc_entropy` | float64 | eV | 使用[依赖温度的泛函](functionals.md#free-energies-for-hot-electrons)时，`entropy` 中来自交换关联的部分；否则为 0 |
| `core_overlap` | float64 | | 两个原子的芯区重叠程度：1 − d/(r₁ + r₂)，其中 d 是原子间距，r₁ 和 r₂ 是两个赝势的投影子截止的半径，取重叠最大的一对；没有重叠时为 0（[冲击与温稠密物质](warm-dense-matter.md#pseudopotentials)） |
| `net_force` | (3,) float64 | eV/Å | 所有原子受力的平均值，MDAPY 已从力中减去 |
| `kpoints` | (3,) int32 | | k 点网格 |
| `grid` | (3,) int32 | | 密度网格沿 a、b、c 的点数 |
| `gpu_memory` | float64 的字典 | MiB | [显存](gpus.md#memory-of-the-gpu)的峰值：`in_use`、`reserved` 和 `device` |
| `provenance` | dict | | 两个标签必须在哪些设置上相同，才能相互比较，见下文 |
| `calculation` | int32 | | 这次计算的编号，从该计算器的第一次计算数起 |
| `parameters` | dict | | 使用的全部参数（[日志与每次计算的参数](logs.md#the-log-and-the-parameters-of-each-computation)） |
| `single_steps` | int32 | | `precision="mixed"` 时，单精度的步数 |
| `basis_derivative` | float64 | eV/原子 | 设置 `basis_correction` 时的 dE/dln(`encut`)（[Pulay 应力](convergence.md#the-pulay-stress)） |
| `basis_correction` | (3, 3) float64 | eV | 设置 `basis_correction` 时，加到维里上的修正 |
| `hybrid_steps` | int32 | | `functional="hse"` 时，构建精确交换的次数（[HSE06 杂化泛函](functionals.md#the-hse06-hybrid)） |
| `exchange_energy` | float64 | eV | `functional="hse"` 时，能量中精确交换的部分 |
| **考虑自旋时** | | | |
| `magnetization`、`absolute_magnetization` | float64；非共线时 `magnetization` 为 (3,) float64 | Bohr 磁子 | 磁化强度及其绝对值在整个晶胞中的积分 |
| `magnetic_moments` | (N,) float64；非共线时 (N, 3) float64 | Bohr 磁子 | 每个原子的磁矩：磁化密度（自旋向上减自旋向下）在半径为 `moment_radius` 的球内的积分 |
| `moment_radius` | float64 | Å | 实际使用的半径 |
| `sphere_moments` | (N,) float64；非共线时 (N, 3) float64 | Bohr 磁子 | 半径为 `moment_radius` 的球内的磁矩。设置 `constrain_moments` 或 `hessian` 时，`magnetic_moments` 使用另外的球，两者因此不同 |
| `held_steps` | int32 | | 开始时有多少步把磁化强度固定为 `magmoms` |
| `moments_lost` | bool | | 初始磁矩是否已经消失（[初始磁矩与磁态](magnetism.md#the-first-moments-and-the-magnetic-state)） |
| **设置 `electron_temperature` 时** | | | （[热电子](hot-electrons.md#electrons-above-the-bands)） |
| `free_gas` | dict | | 能带以上的电子对能量、熵和压强的贡献；没有计入时为 `None` |
| **设置 `spin_spiral` 时** | | | （[自旋螺旋](spin-spirals.md)） |
| `spin_spiral` | (3,) float64 | | 波矢 |
| **设置 `total_magnetization` 时** | | | （[固定总磁矩](fixed-moment.md)） |
| `total_magnetization` | float64 | Bohr 磁子 | 固定的总磁矩 |
| `fermi_levels` | (2,) float64 | eV | 自旋向上和向下的费米能级；某种自旋没有电子时为 NaN |
| **设置 `excitation` 时** | | | （[激发态](excited-states.md#how-an-orbital-is-followed)） |
| `excitation` | dict 的列表 | | 每个轨道的 `spin`、`orbital`、`change`、`occupation`、`band`、`energy`（eV）和 `overlap` |
| `ground_energy`、`excitation_energy` | float64 | eV | 相同原子坐标下基态的能量，以及激发态比基态高多少；只有也计算了基态时才有 |
| **设置 `constrain_moments` 时** | | | （[约束磁矩](constraints.md)） |
| `magnetic_moments` | | Bohr 磁子 | 约束所用球内的磁矩 |
| `constraint_radii` | (N,) float64 | Å | 球的外半径 |
| `constraint_energy` | float64 | eV | 约束的能量 |
| `constraint_fields` | (N,) float64；非共线时 (N, 3) float64 | eV/Bohr 磁子 | 固定磁矩所需的场 |
| `constraint_steps` | int32 | | 达到给定磁矩用了几次自洽计算；`"penalty"` 时为 1 |
| **设置 `relax_moments` 并做了弛豫时** | | | |
| `moment_relaxation` | dict | | 弛豫过程的记录。对每次固定磁矩的计算，记录最大的约束场（eV/Bohr 磁子）、约束强度（eV/Bohr 磁子²）和步数；最后记录放开磁矩的那次计算的步数 |
| **设置 `rescue` 并经过补救时** | | | （[补救不收敛的计算](scf.md#what-the-label-tells)） |
| `rescue` | dict | | 成功的补救办法、每次尝试的步数、补救办法改了什么，以及磁矩的变化 |
| **设置 `hirshfeld` 或 `bader` 时** | | | |
| `hirshfeld_charges`、`bader_charges` | (N,) float64 | 元电荷 | 每个原子的电荷 |
| `hirshfeld_moments`、`bader_moments` | (N,) float64；非共线时 (N, 3) float64 | Bohr 磁子 | 考虑自旋时，每个原子的磁矩 |
| `bader_volumes` | (N,) float64 | Å³ | 每个原子的体积 |
| **设置 `dipole_correction` 时** | | | |
| `dipole` | float64 | e·Å | 晶胞沿真空方向的偶极矩，离子电荷取正 |
| **设置 `hubbard` 时** | | | （[DFT+U](functionals.md#dftu)） |
| `hubbard_energy` | float64 | eV | U 的能量 |
| `hubbard_occupations` | (S, 2l + 1, 2l + 1) float64 的列表 | | 每个带 U 的原子在每个自旋通道中的轨道占据数；非共线自旋时为 (2, 2, 2l + 1, 2l + 1) complex128，每对自旋一个矩阵块 |

体系必须带有 `element` 列。平面波让盒子在各个方向都重复。因此，对于薄片、平板或分子，沿盒子不周期的矢量，原子必须留出至少 10 Å 的真空，这个方向只用一个 k 点。返回的能量是包含展宽的自由能，相当于 VASP 的 TOTEN。

训练集的标签只有用同样的方式计算，才能相互比较。`provenance` 列出了它们应当相同的内容：每个赝势的 SHA-256、截断能、网格、展宽方法和宽度、泛函、U、自旋、密度网格和能带数。其中也有 `kernels`，但它对结果的影响只有舍入误差（[精度与计算内核](gpus.md#precision-and-kernels)）。

磁矩由网格上的平滑密度得到。超软和 PAW 赝势的密度包含缀加电荷，但不包含 PAW 的单中心修正。磁矩的数值与球的半径有关。这些球没有填满晶胞，所以各原子磁矩之和不等于 `magnetization`，后者统计整个晶胞。只有 `moment_radius` 相同时，才能比较不同标签的磁矩。

## 写入体系的结果 { #the-results-in-the-system }

`attach` 把结果写入体系，与各种[分析](../analysis/index.md)的做法相同。每个原子一个的量成为表格的一列，整个晶胞一个的量成为 `info` 的一项。把体系写成[扩展 XYZ](../reference/formats/extxyz.md) 或 [MDAPY](../reference/formats/mdapy.md) 文件时，两者都会保存：

<!-- skip-test -->
```python
dft = DFT(600.0, magmoms={"Fe": 2.5}, hirshfeld=True)
frame = dft.compute(cell, ("energy", "forces", "virial")).attach(cell)
frame.table  # element、positions、forces、hirshfeld_charge、hirshfeld_moment、magmoms
frame.info["energy"], frame.info["fermi"], frame.info["magnetization"]
```

| 列 | 类型 | 单位 | 何时有 |
|---|---|---|---|
| `forces` | (3,) float64 | eV/Å | 总是 |
| `magmoms` | float64；非共线时 (3,) float64 | Bohr 磁子 | 考虑自旋时：`last` 的 `magnetic_moments` |
| `mforces` | float64；非共线时 (3,) float64 | eV/Bohr 磁子 | 作用在每个磁矩上的力：设置 `constrain_moments` 时有，设置 `hessian` 时为零（[磁矩的标签](constraints.md#labels-of-the-moments)） |
| `sphere_moment` | float64；非共线时 (3,) float64 | Bohr 磁子 | 考虑自旋时：`last` 的 `sphere_moments`。没有设置 `constrain_moments` 或 `hessian` 时与 `magmoms` 相同 |
| `hirshfeld_charge`、`hirshfeld_moment` | float64；旋量的磁矩为 (3,) float64 | 元电荷、Bohr 磁子 | 设置 `hirshfeld` 时；磁矩只在考虑自旋时有 |
| `bader_charge`、`bader_volume`、`bader_moment` | float64；旋量的磁矩为 (3,) float64 | 元电荷、Å³、Bohr 磁子 | 设置 `bader` 时；磁矩只在考虑自旋时有 |

| `info` 的项 | 单位 | 何时有 |
|---|---|---|
| `energy` | eV | 总是；`constrain_moments="penalty"` 时已减去 `constraint_energy` |
| `virial` | eV | 要求计算时 |
| `entropy_term` | eV | 设置 `electron_temperature` 时：电子的 −TS，即 `last` 的 `entropy` |
| `charge` | 元电荷 | 总是：晶胞的电荷，电中性时为 0 |
| `fermi` | eV | 总是 |
| `fermi_levels` | eV | 设置 `total_magnetization` 时 |
| `magnetization`、`absolute_magnetization` | Bohr 磁子 | 考虑自旋时 |
| `constraint_energy` | eV | 设置 `constrain_moments` 时 |
| `hubbard_energy` | eV | 设置 `hubbard` 时 |
| `exchange_energy` | eV | `functional="hse"` 时 |
| `dipole` | e·Å | 设置 `dipole_correction` 时 |
| `hessian`、`hessian_projected`、`moment_response` | eV/Å²、—、Bohr 磁子/Å | 设置 `hessian` 时；最后一项只在考虑自旋时有（[Hessian 标签](hessian-labels.md#results)） |
| `rescue` | | 设置 `rescue=True` 时：计算自行收敛则为 `"none"`，否则为所用的补救办法，即 `"mixing"`、`"preconditioner"` 或 `"moments"`（[标签记录了什么](scf.md#what-the-label-tells)） |
| `dft` | | 总是：[计算的全部参数](logs.md#what-each-label-keeps)、收敛情况，以及磁矩的定义 |

步数、显存用量等只与运行过程有关、与晶胞无关的量，只保存在 `last` 中。体系原有的列和条目，如果这次计算没有算到，就保持不变。`ElectronicStructure` 的 [Bader 电荷](charges.md#bader-charges-of-a-ground-state)、[布居](projections.md)和 [Born 有效电荷](dielectric.md)也可以写入体系，方法是 `system.with_columns(result)`。

## 错误 { #errors }

| 由谁抛出 | 错误 | 何时抛出 |
|---|---|---|
| `DFT` | `InvalidParameter` | 截断能、宽度、收敛容差或网格不是正数；未知的展宽方法，或者 `"methfessel-paxton"` 与 `functional="hse"` 同时使用；文件夹不存在 |
| `compute` | `InvalidParameter` | 沿不周期的矢量真空不到 10 Å，或者 `kpoints` 在这个方向上多于一个点；有元素没有赝势；磁矩列表的长度不等于原子数 |
| | `ValueError` | 赝势中没有 `hubbard` 指定的轨道 |
| | `MissingProperty` | 体系没有 `element` 列 |
| | `MemoryError` | 显存不足。错误消息说明能带最多占多少、计算停止后还剩多少、其他进程占用多少，并说明解决办法：增大 `kspacing`、降低 `encut`、用 `comm` 让几块 GPU 分担 k 点，或者减少同一块 GPU 上同时进行的计算 |
| | [`CalculationFailed`](../reference/api/utilities.md#mdapy.errors.CalculationFailed) | 自洽计算不收敛，消息中列出最后几步的能量。考虑自旋时，如果迭代发散，绝对磁化强度超过了电子数，也会抛出，因为没有哪种密度能做到这一点。用 pslibrary 含半芯态的镍数据集和默认混合比例计算几个原子的晶胞时出现过这种情况，`mixing` 取 0.2 或 0.3 可以避免。设置 `rescue=True` 后，会先尝试[其他设置](scf.md#rescuing-a-field)，都不行才抛出错误 |

## 已移走的章节 { #sections-that-moved }

DFT 的全部文档曾经都在这一页。如果你是从旧链接来到这里，原来的章节现在在下面这些页面：

- [与 Quantum ESPRESSO 的比较](verification.md#the-calculator-against-quantum-espresso){#how-the-results-compare-with-quantum-espresso}
- [计算的是什么](functionals.md#definition){#what-it-computes}
- [r2SCAN meta-GGA](functionals.md#the-r2scan-meta-gga){#the-r2scan-meta-gga}
- [HSE06 杂化泛函](functionals.md#the-hse06-hybrid){#the-hse06-hybrid}
- [Pulay 应力](convergence.md#the-pulay-stress){#the-pulay-stress}
- [自洽迭代不收敛怎么办](scf.md){#when-the-self-consistent-field-does-not-converge}
- [日志与每次计算的参数](logs.md#the-log-and-the-parameters-of-each-computation){#the-log-and-the-parameters-of-each-computation}
- [每个标签保存了什么](logs.md#what-each-label-keeps){#what-each-label-keeps}
- [保存基态的文件](logs.md#the-ground-state-in-a-file){#the-ground-state-in-a-file}
- [用于分子动力学](logs.md#in-molecular-dynamics){#in-molecular-dynamics}
- [使用多块 GPU](gpus.md#many-gpus){#many-gpus}
- [GPU 的显存](gpus.md#memory-of-the-gpu){#memory-of-the-gpu}
- [初始磁矩与磁态](magnetism.md#the-first-moments-and-the-magnetic-state){#the-first-moments-and-the-magnetic-state}
- [约束磁矩](constraints.md){#moments-held-by-a-constraint}
- [固定总磁矩](fixed-moment.md){#a-fixed-total-moment}
- [缺陷的激发态](excited-states.md){#excited-states-of-defects}
- [计算不收敛时弛豫磁矩](constraints.md#relaxing-the-moments-of-a-field-that-does-not-converge){#relaxing-the-moments-of-a-field-that-does-not-converge}
- [非共线磁性](noncollinear.md#noncollinear-magnetism){#noncollinear-magnetism}
- [自旋轨道耦合](noncollinear.md#spin-orbit-coupling){#spin-orbit-coupling}
- [原子的电荷与磁矩](charges.md){#charges-and-moments-of-the-atoms}
- [平板模型与偶极修正](slabs.md#slabs-and-the-dipole-correction){#slabs-and-the-dipole-correction}

<!-- translated from 0643a2e6b4cf -->
