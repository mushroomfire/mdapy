# 自旋-晶格动力学

<p class="runs-on" markdown>**运行环境** CPU · [GPU](gpu.md)，要求原子的势函数也在 GPU 上 · 单个进程 · 不支持 LAMMPS</p>

!!! tip "使用 LAMMPS 势函数时"
    LAMMPS 引擎不移动磁矩。把磁矩的能量加到 LAMMPS 势函数上：`Overlay([LAMMPS(...), SpinHamiltonian(...)])`：`Overlay` 在 MDAPY 动力学中运行（带或不带 `engine="mdapy"`），原子的力由 LAMMPS 计算，磁矩按本页方式运动。

使用能给出磁矩所受有效场的势函数时，[分子动力学](running.md)让原子磁矩与原子一起运动。`SpinHamiltonian` 就是这样一种势函数：每个磁矩绕近邻交换、易轴和外磁场产生的场进动，而随原子对距离变化的交换作用推动原子：磁矩与晶格交换能量。`SpinLangevin` 是一个[控制项](controls.md)，为磁矩的热浴，如同恒温器之于原子。磁矩是经典矢量，大小固定，除非热浴给了 `longitudinal`：那时[它们的大小也改变](#moments-of-free-sizes)。

只要体系有 `magmoms` 列且势函数给出 `mforces`（磁矩所受的场），磁矩就运动：没有开关。`SpinHamiltonian`（单独或在 `Overlay` 中）给出它，任何 `implemented` 中列出 `mforces` 的计算器也一样，例如原子与磁矩的机器学习势。

磁矩是体系的 `magmoms` 列，单位为 Bohr 磁子。铁的磁矩对齐，由原子上的恒温器和磁矩上的热浴在相同温度下加热：

```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import EAM, Overlay, SpinHamiltonian
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import SpinLangevin

iron = build_crystal("bcc", 2.8665, elements="Fe", repeat=(4, 4, 4))  # 128 个原子
iron = iron.with_columns(magmoms=np.tile([0.0, 0.0, 2.2], (len(iron), 1)))
exchange = SpinHamiltonian(
    (0.01363, 0.2171, 1.841), 3.5
)  # J(r) 的 a (eV)、b 和 d (Å)；截断半径 (Å)
potential = Overlay([EAM.zhou(["Fe"]), exchange])

runs = {}
for temperature in (200, 500, 800):  # K
    with MolecularDynamics(iron, potential, timestep=0.001) as md:
        md.velocities(2 * temperature, seed=1)
        md.run(
            1200,
            ensemble="nvt",
            temperature=temperature,
            thermo=10,
            controls=[SpinLangevin(temperature, 0.1, seed=2)],
        )
        runs[temperature] = md.thermo
```

`thermo` 除原子量外还记录平均磁矩、磁矩能量和磁矩温度：

```python
from mdapy.visualization import plot

with plot.style():
    fig, (a, b) = plot.figure("double", 60, nrows=1, ncols=2)
    for temperature, thermo in runs.items():
        mean = np.linalg.norm(np.array(thermo["magnetization"].to_list()), axis=1)
        a.plot(thermo["time"], mean, label=f"{temperature} K")
    a.set(xlabel="Time (ps)", ylabel="Mean moment ($\\mu_B$)", ylim=(0, 2.3))
    a.legend()
    thermo = runs[500]
    b.plot(thermo["time"], thermo["spin_temperature"], label="Moments")
    b.plot(thermo["time"], thermo["temperature"], label="Atoms")
    b.set(xlabel="Time (ps)", ylabel="Temperature (K)")
    b.legend()
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/spin-lattice", formats=("png",))
```

![三个温度下铁的平均磁矩随时间变化，以及 500 K 下磁矩和原子的温度](images/spin-lattice.png)

*a：热浴使磁矩转动，原子的平均磁矩从全部同向时的 2.2 μ<sub>B</sub> 下降，温度越高降得越多。b：500 K 下，磁矩（起初同向排列，即处于 0 K）和原子分别达到各自热浴的温度。*

`md.system` 和运行的帧在 `magmoms` 中保存当前磁矩。

## 大小可变的磁矩 { #moments-of-free-sizes }

金属变热时，原子磁矩的大小与方向都改变。`landau` 给每个磁矩一个关于大小的能量，热浴的 `longitudinal` 让磁矩大小在该温度下于这一能量中变化：

```python
well = (-0.2, 0.02)  # A m² + B m⁴ 的 A (eV/μB²) 和 B (eV/μB⁴)，最低点在 2.24 μB
soft = SpinHamiltonian((0.01363, 0.2171, 1.841), 3.5, landau=well)
potential = Overlay([EAM.zhou(["Fe"]), soft])

sizes = []
with MolecularDynamics(iron, potential, timestep=0.001) as md:
    md.velocities(2000, seed=1)
    bath = SpinLangevin(1000, 0.0, longitudinal=100.0, seed=2)  # μB²/(eV ps)
    for _ in range(40):
        md.run(50, ensemble="nvt", temperature=1000, thermo=10, controls=[bath])
        sizes.append(np.linalg.norm(md.system["magmoms"], axis=1))
    free = md.thermo
```

`SpinHamiltonian` 的交换只约束磁矩方向，因此磁矩大小的分布就是势阱中单个磁矩的分布，其密度为 m² exp(−(A m² + B m⁴) / k<sub>B</sub>T)：

```python
m = np.linspace(1.2, 3.2, 400)  # μB
weight = m**2 * np.exp(-(well[0] * m**2 + well[1] * m**4) / (8.617333e-5 * 1000))
weight /= weight.sum() * (m[1] - m[0])

with plot.style():
    fig, (a, b) = plot.figure("double", 60, nrows=1, ncols=2)
    a.hist(np.concatenate(sizes[10:]), bins=40, density=True, label="Run")
    a.plot(m, weight, label="One moment in the well")
    a.set(xlabel="Size of a moment ($\\mu_B$)", ylabel="Density (1/$\\mu_B$)")
    a.legend()
    b.plot(free["time"], free["spin_temperature"], label="Moments")
    b.plot(free["time"], free["temperature"], label="Atoms")
    b.set(xlabel="Time (ps)", ylabel="Temperature (K)")
    b.legend()
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/spin-lattice-sizes", formats=("png",))
```

![1000 K 下铁磁矩大小与单个磁矩在其阱中的大小对比，以及磁矩和原子的温度](images/spin-lattice-sizes.png)

*a：最后 1.5 ps 的磁矩大小与 1000 K 下阱中单个磁矩的密度。b：磁矩温度（磁矩起初同向排列，且小于能量最低时的大小）和原子温度；仅 128 个磁矩的温度有明显涨落。*

## 不进动的平均 { #averages-without-precession }

!!! warning "这里磁矩的时间没有意义"
    `SpinLangevin(..., precession=False)` 用于某温度下磁矩的平均：磁化强度、Curie 温度、磁矩大小。仅由热浴移动磁矩，移到该温度下会出现的位置，而不是按时间运动：没有自旋波、没有弛豫时间，任何随时间发生的现象都不代表该磁体。原子照常运动，但周围的磁矩并不按时间运动：对晶格同样只能取平均值。

进动不改变磁矩在某温度下出现的位置，而跟随它需要在由最快转动限定的时间步内做四次势函数计算。没有它，一步只需一次计算（力的计算）和原子的时间步长：

```python
bath = SpinLangevin(1000, 0.0, longitudinal=100.0, precession=False, seed=2)
with MolecularDynamics(iron, potential, timestep=0.001) as md:
    md.velocities(2000, seed=1)
    md.run(500, ensemble="nvt", temperature=1000, thermo=10, controls=[bath])
    still = md.thermo
```

用 `longitudinal` 时磁矩作为矢量运动、大小改变，阻尼为 0；不用时仅 Gilbert 阻尼让每个磁矩在其球面上移动，大小保持。

`thermo` 增加 `mean_moment`，即磁矩的平均大小。用 `"npt"` 时盒子跟随原子与磁矩合起来的压强，给出磁体在某温度下的晶格常数；用 [`Hold`](controls.md) 固定全部原子时磁矩在静止晶格上运动。

## 参数 { #parameters }

`mdapy.calculators` 的 `SpinHamiltonian(exchange, cutoff, *, offset=True, anisotropy=0.0, axis=(0, 0, 1),
field=(0, 0, 0), landau=None, device="cpu", precision=None)` 是一个计算器：单独使用时是原子上磁矩的能量，`Overlay([potential, spins])` 把它加到原子势函数上。

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `exchange` | (3,) float64，或两个 (S,) float64 | | eV, Å | 一对原子在距离 r 处的交换 J：`(a, b, d)`，曲线 J(r) = 4a (r/d)² (1 − b (r/d)²) exp(−(r/d)²)，a 单位 eV，d 单位 Å；或 `(distances, couplings)`，近邻壳层在其距离（Å）处的 J（eV），用于不移动的原子 |
| `cutoff` | float64 | | Å | 相互作用原子对的最大距离 |
| `offset` | bool | `True` | | 原子对交换能从对齐磁矩起算，−J (e<sub>i</sub>·e<sub>j</sub> − 1) |
| `anisotropy` | float64 | `0.0` | eV | 易轴的 K，每个原子能量 −K (e·n)²；负值为易面 |
| `axis` | (3,) float64 | `(0, 0, 1)` | | 轴 n，长度任意 |
| `field` | (3,) float64 | `(0, 0, 0)` | T | 磁场 B |
| `landau` | (2,) 或 (3,) float64 | `None` | eV/μ<sub>B</sub>², eV/μ<sub>B</sub>⁴, eV/μ<sub>B</sub>⁶ | 每个磁矩大小 m 的能量 A m² + B m⁴ + C m⁶ 中的 A、B，三个时含 C；最后一个非 0 的须为正。`None` 为无此能量 |
| `device` | str | `"cpu"` | | `"cuda"`：分子动力学在 [GPU](gpu.md) 上转动磁矩，与 `Overlay` 中在那里的势函数一起；`compute` 本身总在 CPU 上运行 |
| `precision` | str | `None` | | 同 GPU 上其他计算器，`Overlay` 取相同值；两种下磁矩都以双精度计算 |

`mdapy.simulation.controls` 的 `SpinLangevin(temperature, damping, *, longitudinal=None, precession=True, seed=None)`，通过 `controls` 传给 `run` 或 `iterate`，一次运行一个。

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `temperature` | float64 或 (2,) float64 | | K | 热浴温度，0 或更大，或运行开始和结束时的值 |
| `damping` | float64 | | | Gilbert 阻尼 α，须为正，或配 `longitudinal` 时为 0；金属磁矩取 0.01 到 0.1 |
| `longitudinal` | float64 | `None` | μ<sub>B</sub>²/(eV ps) | Ma 和 Dudarev 热浴对每个磁矩整个矢量的常数 γ，须为正：磁矩按 γ 乘其场移动，并带该温度的随机运动。沿磁矩的分量改变大小；垂直分量像 Gilbert 阻尼 γ ħ / (g m) 那样阻尼转动，100 μ<sub>B</sub>²/(eV ps) 和 2.2 μ<sub>B</sub> 时为 0.015。`None` 时大小不变 |
| `precession` | bool | `True` | | 磁矩是否绕其场进动；`False`：仅热浴移动它们，用于[平均](#averages-without-precession)，一步只做一次势函数计算，且配 `longitudinal` 时阻尼为 0 |
| `seed` | int32 | `None` | | 随机场的种子，须为正；`None` 时随机；带种子的运行抽取[同一个序列](ensembles.md#seeds-over-several-runs) |

## 结果 { #results }

| `thermo` 的列 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `magnetization` | (3,) float64 | μ<sub>B</sub> | 有磁矩原子的平均磁矩 |
| `mean_moment` | float64 | μ<sub>B</sub> | 这些磁矩的平均大小 |
| `magnetic_energy` | float64 | eV | `SpinHamiltonian` 的能量，`potential_energy` 的一部分；另一计算器也给出场时为 null |
| `spin_temperature` | float64 | K | 磁矩当前的温度：大小不变时为方向的，改变时为矢量的；固定大小磁矩处在其他计算器的场中时为 null |

在没有运动磁矩的运行中它们为 null。`SpinHamiltonian` 的 `compute` 在要求时与能量、力和维里一起给出 `mforces`：(N, 3) float64，即能量对每个原子磁矩导数的负值（eV/Bohr 磁子），使磁矩转动的场。

## 如何起作用 { #how-it-acts }

### 能量 { #the-energy }

- 设 e<sub>i</sub> 为原子 i 磁矩的方向、m<sub>i</sub> 为其大小，能量为
  $E = -\sum_{i \ne j} J(r_{ij})\,(\mathbf e_i \cdot \mathbf e_j - 1)
  - K \sum_i (\mathbf e_i \cdot \mathbf n)^2 - \mu_B \sum_i m_i\, \mathbf e_i \cdot \mathbf B
  + \sum_i (A m_i^2 + B m_i^4 + C m_i^6)$，
  每对计两次，与从自旋螺旋给出壳层交换的方式一致；不带 `offset` 时去掉 −1，最后一个求和即 `landau` 的能量。磁矩为零的原子不参与。
- 用壳层交换时磁矩不产生力，每个原子必须由 [`Hold`](controls.md) 固定：动力学仅为磁矩的动力学。
- 盒子第一个矢量需沿 x、第二个在 xy 平面内，使轴和磁场是体系的轴和场。
- 磁矩是经典的：低温下它们比真实磁体的磁矩更快失序，后者的自旋波服从 Bose 和 Einstein 统计。

### 运动与时间步长 { #the-motion-and-the-time-step }

- 磁矩按
  $d\mathbf e_i / dt = \boldsymbol\omega_i \times \mathbf e_i$ 转动，其中
  $\boldsymbol\omega_i = -(g / \hbar)\, \partial E / \partial \mathbf m_i$，g = 2：即 Larmor 进动，1 T 场中为 27.99 GHz，与磁矩大小无关。铁磁体中波矢 q 的自旋波以 4 (J(0) − J(q)) / (m ħ) 转动，J(q) 为近邻上 J cos(q·r) 之和。
- **时间步长**：交换场在几飞秒内使铁的磁矩转一弧度；0.1 到 1 fs 可跟随。使用其他计算器的场或 `longitudinal` 时，在 Curie 温度附近取 0.5 fs。
- **用 `SpinHamiltonian`** 且磁矩大小固定时，磁矩一个接一个转动，各绕当时其他磁矩的场，位于原子步的中间 [(Omelyan, Mryglod and Folk 2001)](../reference/references.md#omelyan2001)，同 LAMMPS 的 `fix nve/spin` [(Tranchida et al. 2018)](../reference/references.md#tranchida2018)。GPU 按格子逐个处理原子，顺序不同：动力学与精度相同，但轨迹与 CPU 或续算后的不同。
- **用其他计算器的场或 `longitudinal`** 时，所有磁矩一起绕其转动中点处的场转动 [(Mentink et al. 2010)](../reference/references.md#mentink2010)，该场由一步中力计算之外的两到六次场计算求得，按 [Anderson (1965)](../reference/references.md#anderson1965) 混合。20 次内未求得时发出警告。
- **守恒量**：一次转动保持磁矩大小。原子与磁矩的总能量，以及仅有交换时的磁矩总和，在时间步长二阶精度内守恒。交换在磁矩与原子间传递能量但不改变磁矩总和：磁矩只能通过热浴或易轴失去有序。
- 原子的恒温器、恒压器和控制项像没有磁矩时一样起作用。

### 热浴 { #the-bath }

- **`damping`** 使每个磁矩绕
  $(\boldsymbol\omega - \alpha\, \boldsymbol\omega \times \mathbf e + \boldsymbol\eta) / (1 + \alpha^2)$ 转动：朝向其场，并带随机场 η，其在一次转动时间内方差为 2α (1 + α²) k<sub>B</sub>T g / (m ħ)，使磁矩保持在温度 T [(Brown 1963)](../reference/references.md#brown1963)。0 K 时只有阻尼，磁矩落入低能态。
- **`longitudinal`** 在转动之外使每个磁矩按
  $d\mathbf m_i / dt = \gamma\, \mathbf h_i + \boldsymbol\xi_i$ 运动，其中
  $\mathbf h_i = -\partial E / \partial \mathbf m_i$，随机运动 ξ 沿每个方向单位时间内方差 2γ k<sub>B</sub>T [(Ma and Dudarev 2012)](../reference/references.md#ma2012)。此时磁矩在其矢量空间中按 exp(−E / k<sub>B</sub>T) 分布，大小 m 带有球壳权重 m²。平均不依赖 γ，γ 决定大小与方向弛豫的快慢；对铁，Ma 和 Dudarev 按激光脉冲后薄膜磁化强度的损失拟合出 59 μ<sub>B</sub>²/(eV ps)。
- **不带 `precession`** 时仅热浴移动磁矩，一步做一次势函数计算。配 `longitudinal` 时平均在时间步长二阶精度内正确；γ = 600 μ<sub>B</sub>²/(eV ps) 时，4 fs 下磁矩温度偏高 1.5 %。配 `damping` 时磁矩偏冷约 α g k<sub>B</sub>T Δt / (2 ħ m)，α = 0.1、1 fs、2 μ<sub>B</sub>、300 K 时为 0.2 %。
- 对于一起转动的磁矩的**平均**（如某温度下的磁化强度），用 `longitudinal`，单独或配小的 `damping`：阻尼使结果按 α 和时间步长成比例偏移，α = 0.1、1 fs 时磁矩能量偏 1 到 2 %。大小固定的 `SpinHamiltonian` 磁矩没有这种偏移。

### 磁矩的温度 { #the-temperature-of-the-moments }

- **固定大小**：`spin_temperature` 是力矩均方除以能量在磁矩球面上的平均曲率 [(Nurdin and Schotte 2000)](../reference/references.md#nurdin2000)。在无磁有序的小体系中，单帧值有涨落且平均偏高：由许多原子的平均力矩和平均曲率给出。
- **自由大小**：它是 $\mathbf m_i \cdot \partial E / \partial \mathbf m_i$ 的平均除以 3 k<sub>B</sub>，需要能量随大小上升，如 `landau` 的能量。

### 与 LAMMPS 比较 { #against-lammps }

LAMMPS 的 SPIN 包每对计一次，因此其 `spin/exchange` 的 a 是这里的两倍；`offset` 即其 `offset yes`。它转动角动量为 ħ 的单位自旋，即 2 μ<sub>B</sub> 的磁矩：用这种磁矩且没有易轴和阻尼时，其运行与 MDAPY 逐步一致。它在每次转动起点取易轴的力矩和阻尼，能量损失与时间步长成正比；MDAPY 在转动中点取它们，能量守恒。

## 错误 { #errors }

| 抛出 | 何时 |
|---|---|
| `MissingProperty` | 体系没有 `magmoms` 列而势函数给出磁矩场 |
| `InvalidParameter` | 交换不是两种形式之一，某数非有限，`d` 或截断半径不为正，壳层距离不为正或不互异，轴为零，`landau` 不是最后一个非 0 项为正的两个或三个数 |
| `InvalidParameter` | 阻尼为负，或没有 `longitudinal` 时为 0；`longitudinal` 不为正；温度为负；`precession` 不是 bool，或为 `False` 而带 `longitudinal` 和非 0 阻尼 |
| `InvalidParameter` | 势函数不给磁矩场的运行中用 `SpinLangevin`、与 LAMMPS 引擎并用，或一次运行两个 |
| `InvalidParameter` | `Overlay` 中两个 `SpinHamiltonian`；壳层交换下原子移动；盒子偏离 x 和 xy 平面 |
| `InvalidParameter` | 磁矩与 `beads`、多进程、`"msst"`、[`Switch`](switching.md) 或用热场计算热导率并用 |

## 另见 { #see-also }

- [自旋结构因子](../analysis/spin-structure-factor.md)：一次运行的自旋波。
- LAMMPS 的 [`fix nve/spin`](https://docs.lammps.org/fix_nve_spin.html)、[`pair_style spin/exchange`](https://docs.lammps.org/pair_spin_exchange.html) 和 [`fix langevin/spin`](https://docs.lammps.org/fix_langevin_spin.html)
- [Omelyan, Mryglod and Folk (2001)](../reference/references.md#omelyan2001)：磁矩与原子步的分裂。
- [Tranchida et al. (2018)](../reference/references.md#tranchida2018)：LAMMPS 中的相同做法（MDAPY 沿用其扫描）以及交换曲线。
- [Ma, Woo and Dudarev (2008)](../reference/references.md#ma2008)：铁的自旋-晶格动力学，交换从对齐磁矩起算。
- [Brown (1963)](../reference/references.md#brown1963)：温度下磁矩的随机场。
- [Ma and Dudarev (2012)](../reference/references.md#ma2012)：大小可变磁矩的热浴。
- [Mentink et al. (2010)](../reference/references.md#mentink2010)：所有磁矩绕转动中点处的场一起转动。
- [Leimkuhler and Matthews (2013)](../reference/references.md#leimkuhler2013)：一步的随机运动分给两个半步。
- [Nurdin and Schotte (2000)](../reference/references.md#nurdin2000)：磁矩构型的温度。

<!-- translated from 7b65e2bb3175 -->
