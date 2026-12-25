# DFT 计算器 { #the-dft-calculator }

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

`DFT` 在 GPU 上用平面波 Kohn–Sham 密度泛函理论计算周期晶胞的能量、力和维里。它是一个[计算器](../simulation/potentials/calculators.md)，和 MDAPY 的势函数一样：训练集标注、弛豫、分子动力学和性质计算使用它的方式与使用 EAM 或 NEP 相同。对没有已知或可信势函数、原子数不超过几百的晶胞可使用它。[第一个计算](first.md)从安装开始；本页列出它接受什么、给出什么。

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

晶体任意波矢处的能带及其态密度由它的自洽场得出，即[电子结构](electronic-structure.md)。DFT 需要 MDAPY 的 GPU 部分，在 NVIDIA GPU 上用 `pip install "mdapy[cuda12]"` 安装：AMD GPU 和 NVIDIA 库见[安装](../getting-started/installation.md#on-a-gpu)。没有它时，`DFT` 抛出错误，说明需要安装什么。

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

### 基组与采样 { #the-basis-and-the-sampling }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `encut` | float64 | | eV | 平面波的动能截断能，即 VASP 的 ENCUT |
| `ecutrho` | float64 | 4 `encut`，超软或 PAW 赝势时 8 | eV | 密度截断能，即 QE 的 ecutrho |
| `pseudopotentials` | 映射或路径 | `$MDAPY_PSEUDO_DIR` | | 按元素给出的 UPF 文件，或每个元素有一个 `{element}.upf` 或 `{element}_*.upf` 的文件夹 |
| `kpoints` | (3,) int32 | `None` | | 以 Gamma 为中心的 k 点网格 |
| `kspacing` | float64 | 0.25 | 1/Å | 不给 `kpoints` 时网格的最大间距，含 2π，即 VASP 的 KSPACING |
| `smearing` | str | `"gaussian"` | | `"gaussian"`、`"fermi-dirac"`、`"methfessel-paxton"`（一阶；不能与 `functional="hse"` 一起）、`"marzari-vanderbilt"`，绝缘体用 `"fixed"` |
| `sigma` | float64 | 0.1 | eV | 展宽宽度 |
| `electron_temperature` | float64 | `None` | K | 电子温度：宽度 k<sub>B</sub>T 的 Fermi-Dirac 占据，带其所需的能带；不给 `smearing` 和 `sigma`（[热电子](hot-electrons.md)） |
| `charge` | float64 | `0.0` | e | 晶胞电荷，移走电子为正：价电子数减去电荷，置于使晶胞呈电中性的均匀背景中；能量是晶胞本身的能量，不做尺寸修正（[带电晶胞](charged-cells.md)） |
| `bands` | int32 | `None` | | 每个 k 点和自旋的能带数；默认对固定占据为占据能带数再多 10 %，至少多四条；否则对 N 个电子取 1.2 N/2 与 N/2 + 4 中较大者，有共线自旋的初始 `magmoms` 时，至少为电子较多那一自旋的电子数加 4，当有电子应处于其上方时（`electrons_above`，如展宽很大时）更多（HSE06 不如此） |
| `symmetry` | bool | `None` | | 由 [spglib](https://spglib.readthedocs.io) 找到的晶体对称性：只算不可约 k 点，密度、投影子占据数、力和应力做对称化；矢量磁矩或自旋轨道耦合时为磁群的对称性；默认值 `None` 表示 `True` |
| `basis_correction` | bool 或 float64 | `False` | eV per atom | 把 Pulay 应力加到维里上：`True` 在每次计算时由截断能略高和略低的两个额外自洽场估计 dE/dln(`encut`)，给数值则直接使用（[Pulay 应力](convergence.md#the-pulay-stress)） |

### 泛函、自旋与修正 { #the-functional-the-spins-and-the-corrections }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `functional` | str | 赝势的泛函，做法同 Quantum ESPRESSO | | `"pbe"`、`"pbe_pw"`、`"pbesol"`、`"pbesol_pw"`、`"lda_pw"`、`"lda_pw_mod"`、`"r2scan"`（[r2SCAN meta-GGA](functionals.md#the-r2scan-meta-gga)）、`"hse"`（[HSE06 杂化泛函](functionals.md#the-hse06-hybrid)），或配合 `electron_temperature` 的 `"lda_gdsmfb"` 或 `"kdt16"`（[热电子自由能](functionals.md#free-energies-for-hot-electrons)） |
| `magmoms` | 映射、(N,) float64 或 (N, 3) float64 | `None` | Bohr magneton | 初始磁矩，按元素或每原子给出；给数时为共线自旋，给矢量时为非共线（[非共线磁性](noncollinear.md#noncollinear-magnetism)）；在密度稳定下来的最初几步中，磁化强度保持为这些值（[初始磁矩与磁态](magnetism.md#the-first-moments-and-the-magnetic-state)） |
| `total_magnetization` | float64 | `None` | Bohr magneton | 把晶胞磁矩固定在此值：共线自旋，N 个电子中 (N + M) / 2 个上自旋、(N − M) / 2 个下自旋，每个自旋有自己的费米能级；`magmoms` 仍给出初始磁矩；默认磁矩自由（[固定总磁矩](fixed-moment.md)） |
| `excitation` | (str, int32) 到 float64 的映射 | `None` | electrons | 激发态：轨道占据数的变化，每个轨道为一个自旋和从该自旋最高占据带数起的位置，如 `{("down", 0): -1, ("down", 1): 1}`；需 `smearing="fixed"`、`total_magnetization` 和 `kpoints=(1, 1, 1)`（[缺陷的激发态](excited-states.md)） |
| `spin_orbit` | bool | `False` | | 旋量上的自旋轨道耦合，用全相对论赝势（[自旋轨道耦合](noncollinear.md#spin-orbit-coupling)） |
| `spin_spiral` | (3,) float64 | `None` | | 自旋螺旋的波矢 **q**，以倒格矢的分数表示：晶胞中的磁矩（矢量 `magmoms`）在位于 **R** 的晶胞中绕 z 转过 2π **q** · **R**（[自旋螺旋](spin-spirals.md)） |
| `hubbard` | str 到 (str, float64) 的映射 | `None` | eV | DFT+U：给元素指定其一个赝轨道的标签（如 `"3d"`）和 U |
| `dipole_correction` | int32 或 str | `None` | `0`, `1`, `2`, `"x"`, `"y"`, `"z"` | 对沿该晶胞矢量有真空的平板模型或分子：用锯齿势抵消其周期镜像偶极子的电场（[平板模型与偶极修正](slabs.md#slabs-and-the-dipole-correction)） |

### 自洽场 { #the-self-consistent-field }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `tolerance` | float64 | 1e-6 | eV | 当能量变化小于它、密度变化的 Hartree 能低于它、且输入与输出密度的能量之差在它以内（`energy_difference`）时，自洽场停止；力和维里按剩余变化做修正 |
| `max_iterations` | int32 | 100 | | 自洽场失败前的步数 |
| `mixing` | float64 | None | | 每步取密度残差的比例；None 表示无自旋时 0.7（同 Quantum ESPRESSO），有自旋时 0.4 |
| `magnetic_mixing` | float64 | 1.0 | | 有自旋时每步取磁化强度残差的比例，即 VASP 的 AMIX_MAG |
| `kerker` | float64 | 1.5 | 1/Å | 混合中 Kerker 预条件子的波矢，0 为不用；3.0 使大的磁性金属晶胞用更少步收敛（54 个铁原子减半），带真空的分子和平板模型则用更多步 |
| `preconditioner` | str | `"kerker"` | `"kerker"`, `"ldos"` | 总密度混合的预条件子：`"ldos"` 取每步费米能级处的局域态密度（[Herbst and Levitt 2021](../reference/references.md#herbst2021)），它屏蔽金属，而不屏蔽晶胞中的真空或绝缘体部分：适合平板模型、表面，以及在 Kerker 下磁矩游移或丢失的磁性合金 |
| `seed` | int32 | 0 | | 随机初始能带的种子 |
| `restart` | bool 或 str | `False` | `True`, `"atomic"`, `"second_order"` | 每次计算从上一次的能带和密度出发，如弛豫或分子动力学的各步；`"second_order"` 由前三次计算外推密度（[Arias et al. 1992](../reference/references.md#arias1992)），沿分子动力学迭代更少；训练集标注应冷启动 |
| `start` | 路径 | `None` | | 由 `save` 写出的基态，首次计算从它出发（[文件中的基态](logs.md#the-ground-state-in-a-file)） |

### 原子的磁矩与电荷 { #moments-and-charges-of-the-atoms }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `moment_radius` | float64 | `None` | Å | 有自旋时，对每个原子磁矩积分所用球的半径；默认是晶胞中两原子最短距离（含周期镜像）的一半，各原子相同，使球不重叠；与 `constrain_moments` 一起时为约束球的外半径 |
| `constrain_moments` | bool 或 str | `False` | `True`, `"exact"`, `"penalty"` | 配合 `magmoms`，把每个原子（其周围球内）的磁矩固定在 `magmoms` 中的值：`True` 或 `"exact"` 精确到 1e-4 Bohr 磁子，`"penalty"` 仅用能量 `constraint_strength` (M − m)²，使 M 达不到 m，即 Quantum ESPRESSO 的 `constrained_magnetization = "atomic"`；非共线自旋和自旋轨道耦合时约束矢量（[约束磁矩](constraints.md)） |
| `constraint_strength` | float64 | 1.0 | eV per Bohr magneton² | λ，约束强度 |
| `relax_moments` | bool | `False` | | 配合共线自旋的 `magmoms`，弛豫不收敛的场的磁矩（[弛豫不收敛场的磁矩](constraints.md#relaxing-the-moments-of-a-field-that-does-not-converge)） |
| `rescue` | bool | `False` | | 场不收敛时，依次换其他设置重新开始直到某个收敛：默认设置下步数上限为 400 而非 100，对没有任何东西固定的共线磁矩上限为 4500（[补救自洽场](scf.md#rescuing-a-field)） |
| `hirshfeld` | bool | `False` | | 同时给出每个原子的 Hirshfeld 电荷，有自旋时给出磁矩（磁化旋量时为矢量），作为结果的 `hirshfeld_charge` 和 `hirshfeld_moment` 列（[原子的电荷与磁矩](charges.md#charges-and-moments-of-the-atoms)） |
| `bader` | bool | `False` | | 同时给出每个原子的 Bader 电荷、体积，有自旋时给出磁矩（磁化旋量时为矢量），作为结果的 `bader_charge`、`bader_volume` 和 `bader_moment` 列（[原子的电荷与磁矩](charges.md#charges-and-moments-of-the-atoms)） |
| `hessian` | bool | `False` | | 同时给出能量对原子位置的二阶导数，对共线 `magmoms` 还有各磁矩随之的变化，作为 `info` 的 `hessian` 和 `moment_response` 条目；有自旋时需要 `moment_radius`（[Hessian 标签](hessian-labels.md)） |

### GPU、进程与日志 { #the-gpu-the-processes-and-the-log }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `gpu` | int32 | `None` | | 本进程使用的 GPU，按它看到的 GPU 编号；默认第一块 |
| `precision` | str | `"double"` | `"double"`, `"mixed"`, `"auto"` | `"mixed"` 前几步用单精度，用于双精度能力弱的 GPU；`"auto"` 按 GPU 选择（[精度与计算核](gpus.md#precision-and-kernels)） |
| `kernels` | str | `"mdapy"` | `"mdapy"`, `"vendor"` | 在 GPU 上运行谁的计算核：MDAPY 自己的或厂商库；结果在舍入范围内一致（[精度与计算核](gpus.md#precision-and-kernels)） |
| `bands_on_host` | bool | `False` | | 把每个 k 点的能带保存在主机内存，求解时复制到 GPU：用于能带放不进 GPU 的大量 k 点；结果相同，代价是复制开销；不能与 `"hse"` 或能带组一起（[能带放在主机上](gpus.md#bands-on-the-host)） |
| `comm` | mpi4py 通信器 | `None` | | 共同计算每个构型的进程，每个一块 GPU，分担其 k 点和自旋，进程数多于 k 点与自旋的组合数时，还分担每个组合能带的平面波（[多 GPU](gpus.md#many-gpus)）；每个进程以同一体系调用 `compute` 并得到完整结果；不给 `gpu` 时各进程取其在本机上的秩对应的 GPU |
| `log` | 路径或流 | `None` | | 每次计算自洽场的每一步及其采用的参数写入之处（[日志与每次计算的参数](logs.md#the-log-and-the-parameters-of-each-computation)） |

## 结果 { #results }

| 属性或方法 | 含义 |
|---|---|
| `cutoff` | 0：计算器不需要近邻列表 |
| `compute(system, properties, *, neighbors=None)` | 以 eV 为单位的自由能，eV/Å 的力，要求时给出 eV 的维里；`neighbors` 不使用 |
| `last` | 描述上一次计算的字典：见下 |
| `log`, `start` | 给定的日志和基态 |
| `save(path)` | 写出上一次计算的基态（[文件中的基态](logs.md#the-ground-state-in-a-file)） |

`last` 的键：

| 键 | 类型 | 单位 | 含义 |
|---|---|---|---|
| **总有** | | | |
| `iterations` | int32 | | 自洽场步数 |
| `davidson` | int32 | | 本征求解器迭代次数，对各步、k 点和自旋求和 |
| `restarted` | bool | | 是否从上一次计算出发 |
| `fermi` | float64 | eV | 费米能级；有 `total_magnetization` 时为两个能级的平均，`smearing="fixed"` 时为两者中较高的 |
| `charge` | float64 | e | 晶胞电荷（[带电晶胞](charged-cells.md)） |
| `electrons` | float64 | | 晶胞的电子数，即原子价电子数减去电荷 |
| `top_occupation` | float64 | | 任一 k 点最高能带的最大占据数，以满带为 1；能带是否太少看 `electrons_above` |
| `electrons_above` | float64 | | 晶胞中应处于最高能带之上能带的电子数：它们被压在其下，能量因此偏高，每个约 `sigma` 或其数倍；未查看那些能带时为 NaN（矢量磁矩、自旋轨道耦合、HSE06、分担平面波的进程），这时最高能带占据超过约 1e-3 说明能带数可能太少 |
| `energy_difference` | float64 | eV | 最后一步输出密度的能量减去其输入密度的能量。若只有这一项未满足 `tolerance`，自洽场最多再走 15 步，且不进入 `max_iterations` 的最后 15 步（HSE06 每次都要重算精确交换，因此不再多走）；两者若仍相差更多，结果照常给出，并有一条警告说明差值（每个计算器只警告一次），能量的误差可能是该差值的几倍 |
| `bands` | int32 | | 每个 k 点和自旋的能带数；旋量时为每个 k 点 |
| `entropy` | float64 | eV | 占据数的 −TS：`compute` 给出的自由能减去能量（[热电子](hot-electrons.md)） |
| `core_overlap` | float64 | | 最近两原子的芯重叠有多深，为 1 − d/(r₁ + r₂)，由其距离和赝势投影子终止处的半径得到；无重叠时为 0（[冲击与温稠密物质](warm-dense-matter.md#pseudopotentials)） |
| `net_force` | (3,) float64 | eV/Å | 原子上的平均力，给出的力已扣除它 |
| `kpoints` | (3,) int32 | | k 点网格 |
| `grid` | (3,) int32 | | 密度网格沿 a、b、c 的点数 |
| `gpu_memory` | float64 的 dict | MiB | 峰值时的 [GPU 显存](gpus.md#memory-of-the-gpu)：`in_use`、`reserved` 和 `device` |
| `provenance` | dict | | 使标注可比较的信息，见下 |
| `calculation` | int32 | | 它在计算器各次计算中的序号 |
| `parameters` | dict | | 它采用的所有参数（[日志与每次计算的参数](logs.md#the-log-and-the-parameters-of-each-computation)） |
| `single_steps` | int32 | | `precision="mixed"` 时单精度步数 |
| `basis_derivative` | float64 | eV per atom | 有 `basis_correction` 时的 dE/dln(`encut`)（[Pulay 应力](convergence.md#the-pulay-stress)） |
| `basis_correction` | (3, 3) float64 | eV | 有 `basis_correction` 时加上的维里 |
| `hybrid_steps` | int32 | | `functional="hse"` 时构造精确交换的次数（[HSE06 杂化泛函](functionals.md#the-hse06-hybrid)） |
| `exchange_energy` | float64 | eV | `functional="hse"` 时精确交换的部分 |
| **有自旋时** | | | |
| `magnetization`, `absolute_magnetization` | float64; noncollinear, `magnetization` (3,) float64 | Bohr magneton | 整个晶胞的 |
| `magnetic_moments` | (N,) float64; noncollinear (N, 3) float64 | Bohr magneton | 每个原子周围半径 `moment_radius` 球内的磁化强度密度（上自旋减下自旋），按原子顺序 |
| `moment_radius` | float64 | Å | 所用半径 |
| `sphere_moments` | (N,) float64; noncollinear (N, 3) float64 | Bohr magneton | `moment_radius` 球内的磁矩，有 `constrain_moments` 时也给，此时 `magnetic_moments` 是约束自身球内的磁矩 |
| `held_steps` | int32 | | 磁化强度保持为 `magmoms` 的最初步数 |
| `moments_lost` | bool | | 起始磁矩是否已消失（[初始磁矩与磁态](magnetism.md#the-first-moments-and-the-magnetic-state)） |
| **有 `spin_spiral` 时** | | | （[自旋螺旋](spin-spirals.md)） |
| `spin_spiral` | (3,) float64 | | 波矢 |
| **有 `total_magnetization` 时** | | | （[固定总磁矩](fixed-moment.md)） |
| `total_magnetization` | float64 | Bohr magneton | 固定的磁矩 |
| `fermi_levels` | (2,) float64 | eV | 上、下自旋的费米能级；无电子的自旋为 NaN |
| **有 `excitation` 时** | | | （[激发态](excited-states.md#how-an-orbital-is-followed)） |
| `excitation` | dict 列表 | | 每个轨道的 `spin`、`orbital`、`change`、`occupation`、`band`、`energy`（eV）和 `overlap` |
| `ground_energy`, `excitation_energy` | float64 | eV | 同一位置处的基态能量，以及激发态高出它的能量，在基态也计算过时给出 |
| **有 `constrain_moments` 时** | | | （[约束磁矩](constraints.md)） |
| `magnetic_moments` | | Bohr magneton | 约束球内的磁矩 |
| `constraint_radii` | (N,) float64 | Å | 球的外半径 |
| `constraint_energy` | float64 | eV | 约束能 |
| `constraint_fields` | (N,) float64; noncollinear (N, 3) float64 | eV per Bohr magneton | 固定磁矩的场 |
| `constraint_steps` | int32 | | 直到磁矩固定为止运行的自洽场次数，`"penalty"` 时为 1 |
| **有 `relax_moments` 时**，弛豫之后 | | | |
| `moment_relaxation` | dict | | 每次固定磁矩自洽场中的最大约束场（eV per Bohr magneton）、约束强度（eV per Bohr magneton²）、步数，以及自由自洽场的步数 |
| **有 `rescue` 时**，补救之后 | | | （[补救自洽场](scf.md#what-the-label-tells)） |
| `rescue` | dict | | 补救办法、每次尝试的步数、补救改变了什么以及磁矩的结果 |
| **有 `hirshfeld` 或 `bader` 时** | | | |
| `hirshfeld_charges`, `bader_charges` | (N,) float64 | elementary charge | 每个原子的电荷 |
| `hirshfeld_moments`, `bader_moments` | (N,) float64; noncollinear (N, 3) float64 | Bohr magneton | 有自旋时每个原子的磁矩 |
| `bader_volumes` | (N,) float64 | Å³ | 每个原子的体积 |
| **有 `dipole_correction` 时** | | | |
| `dipole` | float64 | e·Å | 晶胞跨真空的偶极矩，离子为正 |
| **有 `hubbard` 时** | | | （[DFT+U](functionals.md#dftu)） |
| `hubbard_energy` | float64 | eV | U 的能量 |
| `hubbard_occupations` | (S, 2l + 1, 2l + 1) float64 列表 | | 每个带 U 原子的轨道占据矩阵，每个自旋通道一个；非共线自旋时为 (2, 2, 2l + 1, 2l + 1) complex128，即每对自旋的块 |

体系必须沿 a、b、c 周期性并带 `element` 列。能量是展宽的自由能，即 VASP 的 TOTEN。`provenance` 保存使一套标注可比较的信息：每个赝势的 SHA-256、截断能、网格、展宽及其宽度、泛函、自旋、密度网格和能带数。同一套标注应当一致。它还记录 `kernels`，它仅在舍入误差上改变结果（[精度与计算核](gpus.md#precision-and-kernels)）。

磁矩是网格上光滑密度在互不重叠的球内的积分，含超软和 PAW 赝势的缀加电荷，但不含 PAW 的单中心修正：它们依赖半径，其和小于计整个晶胞的 `magnetization`。只有使用同一 `moment_radius` 时才能在一套标注之间比较。

## 写入体系的结果 { #the-results-in-the-system }

`attach` 把结果写入体系，与[分析](../analysis/index.md)结果写入方式相同：每个原子的量成为其表格的一列，晶胞的量成为 `info` 的一个条目。[扩展 XYZ](../reference/formats/extxyz.md) 和 [MDAPY](../reference/formats/mdapy.md) 文件两者都保留：

<!-- skip-test -->
```python
dft = DFT(600.0, magmoms={"Fe": 2.5}, hirshfeld=True)
frame = dft.compute(cell, ("energy", "forces", "virial")).attach(cell)
frame.table  # element、positions、forces、hirshfeld_charge、hirshfeld_moment、magmoms
frame.info["energy"], frame.info["fermi"], frame.info["magnetization"]
```

| 列 | 类型 | 单位 | 何时计算 |
|---|---|---|---|
| `forces` | (3,) float64 | eV/Å | 总是 |
| `magmoms` | float64; noncollinear (3,) float64 | Bohr magneton | 有自旋时：`last` 的 `magnetic_moments` |
| `mforces` | float64; noncollinear (3,) float64 | eV per Bohr magneton | 有 `constrain_moments` 时给出，有 `hessian` 时也给出（值为零）：每个磁矩上的力（[磁矩标签](constraints.md#labels-of-the-moments)） |
| `sphere_moment` | float64; noncollinear (3,) float64 | Bohr magneton | 有自旋时：`last` 的 `sphere_moments`，没有 `constrain_moments` 时与 `magmoms` 相同 |
| `hirshfeld_charge`, `hirshfeld_moment` | float64; the moments of spinors (3,) float64 | elementary charge, Bohr magneton | 有 `hirshfeld` 时，磁矩需有自旋 |
| `bader_charge`, `bader_volume`, `bader_moment` | float64; the moments of spinors (3,) float64 | elementary charge, Å³, Bohr magneton | 有 `bader` 时，磁矩需有自旋 |

| `info` 条目 | 单位 | 何时计算 |
|---|---|---|
| `energy` | eV | 总是；有 `constrain_moments="penalty"` 时减去 `constraint_energy` |
| `virial` | eV | 要求时 |
| `charge` | elementary charge | 总是：晶胞的电荷，中性时为 0 |
| `fermi` | eV | 总是 |
| `fermi_levels` | eV | 有 `total_magnetization` 时 |
| `magnetization`, `absolute_magnetization` | Bohr magneton | 有自旋时 |
| `constraint_energy` | eV | 有 `constrain_moments` 时 |
| `hubbard_energy` | eV | 有 `hubbard` 时 |
| `exchange_energy` | eV | 有 `functional="hse"` 时 |
| `dipole` | e·Å | 有 `dipole_correction` 时 |
| `hessian`, `hessian_projected`, `moment_response` | eV/Å², —, Bohr magneton/Å | 有 `hessian` 时，最后一项需有自旋（[Hessian 标签](hessian-labels.md#results)） |
| `rescue` | | 有 `rescue=True` 时：场自行收敛时为 `"none"`，否则为补救办法 `"mixing"`、`"preconditioner"` 或 `"moments"`（[标签说明](scf.md#what-the-label-tells)） |
| `dft` | | 总是：[该计算的所有参数](logs.md#what-each-label-keeps)、其场如何结束以及其磁矩是什么 |

描述运行过程而非晶胞的量（如步数和 GPU 显存）只在 `last` 中。体系原有而本次计算未给出的列和条目保持原样。`ElectronicStructure` 的 [Bader 电荷](charges.md#bader-charges-of-a-ground-state)、[布居](projections.md)和 [Born 电荷](dielectric.md)以同样方式写入体系，用 `system.with_columns(result)`。

## 错误 { #errors }

| 抛出者 | 错误 | 触发条件 |
|---|---|---|
| `DFT` | `InvalidParameter` | 截断能、宽度、容差或网格不为正；未知的展宽，或 `"methfessel-paxton"` 配 `functional="hse"`；文件夹不存在 |
| `compute` | `InvalidParameter` | 盒子不沿 a、b、c 周期性；某元素没有赝势；每原子磁矩的个数不对 |
| | `ValueError` | 文件中没有该 Hubbard 轨道 |
| | `MissingProperty` | 没有 `element` 列 |
| | `MemoryError` | GPU 显存耗尽；信息给出每个 k 点和自旋的能带最多占用的显存、运行停止后设备的空闲显存和 GPU 上其他进程占用的显存，以及降低它的办法：更大的 `kspacing`、更低的 `encut`、通过 `comm` 用多块 GPU 分担 k 点，或减少共用 GPU 的计算 |
| | [`CalculationFailed`](../reference/api/utilities.md#mdapy.errors.CalculationFailed) | 自洽场不收敛，信息附最后能量；或有自旋时收敛到的绝对磁化强度超过电子数（任何密度都不可能有的状态），说明迭代发散了（见于 pslibrary 带半芯的镍数据集、几个原子的晶胞、默认混合下；取 0.2 和 0.3 可避免）；`rescue=True` 在报错前尝试[其他设置](scf.md#rescuing-a-field) |

## 已移动的章节 { #sections-that-moved }

本页曾包含整个 DFT，直到文档拆分为多个部分。其各节现在各有页面：

- [结果与 Quantum ESPRESSO 的比较](verification.md#the-calculator-against-quantum-espresso){#how-the-results-compare-with-quantum-espresso}
- [它计算什么](functionals.md#definition){#what-it-computes}
- [r2SCAN meta-GGA](functionals.md#the-r2scan-meta-gga){#the-r2scan-meta-gga}
- [HSE06 杂化泛函](functionals.md#the-hse06-hybrid){#the-hse06-hybrid}
- [Pulay 应力](convergence.md#the-pulay-stress){#the-pulay-stress}
- [自洽迭代不收敛怎么办](scf.md){#when-the-self-consistent-field-does-not-converge}
- [日志与每次计算的参数](logs.md#the-log-and-the-parameters-of-each-computation){#the-log-and-the-parameters-of-each-computation}
- [每个标签保存什么](logs.md#what-each-label-keeps){#what-each-label-keeps}
- [文件中的基态](logs.md#the-ground-state-in-a-file){#the-ground-state-in-a-file}
- [在分子动力学中](logs.md#in-molecular-dynamics){#in-molecular-dynamics}
- [多 GPU](gpus.md#many-gpus){#many-gpus}
- [GPU 显存](gpus.md#memory-of-the-gpu){#memory-of-the-gpu}
- [初始磁矩与磁态](magnetism.md#the-first-moments-and-the-magnetic-state){#the-first-moments-and-the-magnetic-state}
- [由约束固定的磁矩](constraints.md){#moments-held-by-a-constraint}
- [固定总磁矩](fixed-moment.md){#a-fixed-total-moment}
- [缺陷的激发态](excited-states.md){#excited-states-of-defects}
- [弛豫不收敛场的磁矩](constraints.md#relaxing-the-moments-of-a-field-that-does-not-converge){#relaxing-the-moments-of-a-field-that-does-not-converge}
- [非共线磁性](noncollinear.md#noncollinear-magnetism){#noncollinear-magnetism}
- [自旋轨道耦合](noncollinear.md#spin-orbit-coupling){#spin-orbit-coupling}
- [原子的电荷与磁矩](charges.md){#charges-and-moments-of-the-atoms}
- [平板模型与偶极修正](slabs.md#slabs-and-the-dipole-correction){#slabs-and-the-dipole-correction}

<!-- translated from c2756c1de08f -->
