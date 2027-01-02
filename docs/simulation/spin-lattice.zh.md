# 自旋-晶格 MD

<p class="runs-on" markdown>**运行环境** CPU · [GPU](gpu.md)，要求原子的势函数也在 GPU 上 · 单个进程 · 不能在 LAMMPS 中运行</p>

!!! tip "使用 LAMMPS 势函数时"
    LAMMPS 引擎不移动磁矩。请把磁矩的能量加到 LAMMPS 的势函数上：`Overlay([LAMMPS(...), SpinHamiltonian(...)])`。无论是否设 `engine="mdapy"`，`Overlay` 总是使用 MDAPY 自带的分子动力学。这时 LAMMPS 计算原子受的力，磁矩按本页的方法运动。

在磁性金属中，原子的磁矩与晶格的振动互相影响。自旋-晶格（spin-lattice）MD 同时模拟这两者，它就是[分子动力学](running.md)，只是所用的势函数除了力，还计算作用在磁矩上的场。

`SpinHamiltonian` 就是这样的势函数。每个磁矩绕自己的场进动，这个场来自与近邻的交换作用、易轴和外磁场。交换作用随原子对的距离变化，所以也对原子产生力，磁矩和晶格就这样交换能量。

`SpinLangevin` 是一个[控制项](controls.md)，它是磁矩的热浴，作用相当于原子的恒温器。磁矩是大小固定的经典矢量；如果给热浴设了 `longitudinal`，[磁矩的大小也会变化](#moments-of-free-sizes)。

磁矩的运动不需要另外打开。只要势函数计算 `mforces`，也就是磁矩受的场，磁矩就会运动，这时体系必须有 `magmoms` 列，以 Bohr 磁子为单位保存磁矩。`SpinHamiltonian` 计算 `mforces`，单独使用或放在 `Overlay` 里都可以。任何在 `implemented` 中列出 `mforces` 的计算器也一样，例如同时描述原子和磁矩的机器学习势。

第一个例子从磁矩全部同向的铁开始。恒温器给原子加热，热浴给磁矩加热，两者的温度相同：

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

除了原子的各个量，`thermo` 还记录平均磁矩、磁矩的能量和磁矩的温度：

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

![三个温度下铁的平均磁矩随时间的变化，以及 500 K 时磁矩和原子的温度](images/spin-lattice.png)

*a：三个温度下原子的平均磁矩随时间的变化。热浴让磁矩转向，平均磁矩从全部同向时的 2.2 μ<sub>B</sub> 下降，温度越高，降得越多。b：500 K 时磁矩和原子的温度。磁矩开始时全部同向，相当于 0 K。两者都达到了各自热浴的温度。*

`md.system` 和模拟的各帧在 `magmoms` 中保存当前的磁矩。你可以[把它们画成箭头](../analysis/visualization/vibrations-and-moments.md#magnetic-structures)，也可以用 `spiral_supercell` 设置[自旋螺旋或自旋波](../analysis/visualization/vibrations-and-moments.md#spin-waves)作为初始状态。

## 大小可变的磁矩 { #moments-of-free-sizes }

金属升温时，原子的磁矩不仅方向会变，大小也会变。要模拟这一点，用 `landau` 给 `SpinHamiltonian` 加上与磁矩大小有关的能量，再用 `longitudinal` 让热浴改变磁矩的大小：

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

`SpinHamiltonian` 的交换作用只取决于磁矩的方向。所以磁矩大小的分布应当与势阱中单个磁矩的分布相同，概率密度为 m² exp(−(A m² + B m⁴) / k<sub>B</sub>T)：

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

![1000 K 时铁的磁矩大小与势阱中单个磁矩的比较，以及磁矩和原子的温度](images/spin-lattice-sizes.png)

*a：最后 1.5 ps 内磁矩的大小，以及 1000 K 时势阱中单个磁矩的概率密度。b：磁矩和原子的温度。磁矩开始时全部同向，而且比能量最低时的大小要小。磁矩只有 128 个，所以它们的温度涨落很大。*

## 不计进动求平均值 { #averages-without-precession }

!!! warning "这时磁矩的时间演化没有意义"
    `SpinLangevin(..., precession=False)` 只能用来求某个温度下的平均值，例如磁化强度、居里温度或磁矩的大小。这时只有热浴让磁矩运动。它使磁矩达到这个温度下的分布，但过程与磁矩真实的时间演化不同，所以自旋波、弛豫时间和其他一切与时间有关的结果，都不是这个磁体的。原子照常运动，但周围磁矩的运动并不真实，所以晶格也只能使用平均值。

进动不改变磁矩在某个温度下的分布。但如果所有磁矩一起转动，跟踪进动就很费时，使用 `longitudinal` 或其他计算器的场时就是这样。以 1 fs 的时间步长模拟 bcc 铁时，每一步要多算大约五到六次磁矩的场，时间步长还受最快的进动限制。没有进动时，每一步只需要计算力的那一次，时间步长也可以用原子的：

```python
bath = SpinLangevin(1000, 0.0, longitudinal=100.0, precession=False, seed=2)
with MolecularDynamics(iron, potential, timestep=0.001) as md:
    md.velocities(2000, seed=1)
    md.run(500, ensemble="nvt", temperature=1000, thermo=10, controls=[bath])
    still = md.thermo
```

同时设 `precession=False` 和 `longitudinal` 时，热浴把磁矩作为矢量移动，所以磁矩的大小会变，`damping` 必须为 0。只设 `precession=False` 时，Gilbert 阻尼让每个磁矩在球面上移动，大小不变。

`thermo` 的 `mean_moment` 列记录磁矩的平均大小。使用 `"npt"` 时，盒子随原子和磁矩的总压强变化，所以可以得到磁体在某个温度下的晶格常数。对静止晶格上大小不变的磁矩，[`spin_monte_carlo`](spin-monte-carlo.md) 直接计算这些平均值。如果要在这里模拟它们，请用 [`Hold`](controls.md) 固定所有原子。

## 参数 { #parameters }

`SpinHamiltonian(exchange, cutoff, *, offset=True, dmi=None, anisotropy=0.0, axis=(0, 0, 1), field=(0, 0, 0), landau=None, device="cpu", precision=None)` 是 `mdapy.calculators` 中的计算器。单独使用时，它计算原子上磁矩的能量；`Overlay([potential, spins])` 把这个能量加到原子的势函数上。

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `exchange` | (3,) float64、两个 (S,) float64、键的列表或 `Exchange` | | eV, Å | 距离为 r 的原子对的交换作用 J。`(a, b, d)` 表示曲线 J(r) = 4a (r/d)² (1 − b (r/d)²) exp(−(r/d)²)，a 的单位是 eV，d 的单位是 Å。`(distances, couplings)` 逐个列出近邻壳层的距离（Å）和 J（eV），用于不移动的原子。[键的列表](#bond-by-bond)为每个矢量给出 J；DFT 算出的 [`Exchange`](../dft/exchange.md) 或 [`PairExchange`](../dft/pair-exchange.md) 可以直接传入 |
| `cutoff` | float64 | | Å | 有相互作用的原子对的最大距离 |
| `offset` | bool | `True` | | 原子对的交换能是否以磁矩同向时为零点，即 −J (e<sub>i</sub>·e<sub>j</sub> − 1) |
| `dmi` | 键的列表 | `None` | eV, Å | Dzyaloshinskii–Moriya 相互作用的矢量 **D**，[逐键给出](#bond-by-bond) |
| `anisotropy` | float64 或 (S,) float64 | `0.0` | eV | 易轴的常数 K，每个原子的能量是 −K (e·n)²；负值表示易面。(S,) 个值依次属于 `type` 1 到 S |
| `axis` | (3,) 或 (S, 3) float64 | `(0, 0, 1)` | | 轴 n，长度任意；也可以每个 `type` 一个 |
| `field` | (3,) float64 | `(0, 0, 0)` | T | 磁场 B |
| `landau` | (2,) 或 (3,) float64 | `None` | eV/μ<sub>B</sub>², eV/μ<sub>B</sub>⁴, eV/μ<sub>B</sub>⁶ | 每个磁矩的大小 m 对应的能量 A m² + B m⁴ + C m⁶ 的系数 A、B 和可选的 C。最后一个不为 0 的系数必须为正。`None` 表示没有这项能量 |
| `device` | str | `"cpu"` | | `"cuda"` 时，分子动力学在 [GPU](gpu.md) 上转动磁矩，与 `Overlay` 中也在 GPU 上的势函数一起计算。`compute` 本身总是在 CPU 上运行 |
| `precision` | str | `None` | | 与 GPU 上其他计算器的相同，一个 `Overlay` 中的各部分必须一致。磁矩总是用双精度计算 |

### 逐键给出 { #bond-by-bond }

原子不移动时，`exchange` 和 `dmi` 也接受键的列表，写成数组 `(vectors, values)` 或 `(vectors, values, types)`：

| 数组 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `vectors` | (B, 3) float64 | Å | 从一个原子到近邻的矢量。原子对的矢量与某个键的矢量相差不到 0.1 Å 时取这个键；没有相符的键时没有相互作用 |
| `exchange` 的 `values` | (B,) 或 (B, 3, 3) float64 | eV | 键的 J，可以是一个数，也可以是张量 |
| `dmi` 的 `values` | (B, 3) float64 | eV | 键的矢量 **D** |
| `types` | (B, 2) int32 | | 原子和近邻的 `type`，不小于 1。不给时，这些键适用于所有原子 |

这些键的能量是

$$
E = -\sum_{i \ne j} \mathbf e_i \cdot J_{ij}\, \mathbf e_j
  - \sum_{i \ne j} \mathbf D_{ij} \cdot (\mathbf e_i \times \mathbf e_j) .
$$

一个键可以只从其中一个原子给出，也可以从两个原子各给一次。从另一个原子看，矢量反向，J 转置，**D** 变号。没有给出的反向键由 MDAPY 补上。键必须与晶体相符，即晶格常数和取向都相同；没有任何原子对具有的键会被拒绝。设 `offset` 时，−1 与 J 相乘；J 是张量时，取对角元的平均值。

!!! note "从其他程序换算"
    求和时每对原子计两次。如果某个程序每对只计一次，它的 J 是 MDAPY 的两倍。如果它把能量写成 $+\mathbf D_{ij} \cdot (\mathbf e_i \times \mathbf e_j)$，它的 **D** 符号相反。两者都成立时，$\mathbf D_\mathrm{MDAPY} = -\mathbf D / 2$。

在分子动力学中，请用 [`Hold`](controls.md) 固定所有原子，使原子对的矢量始终与键相符。这时只有磁矩运动，下面是一个有 Dzyaloshinskii–Moriya 相互作用的磁体：

```python
from mdapy.build import build_crystal
from mdapy.simulation.controls import Hold

a = 3.0  # Å
magnet = build_crystal("sc", a, elements="Fe", repeat=(8, 4, 4))
magnet = magnet.with_columns(magmoms=np.tile([0.6, 0.0, 2.1], (len(magnet), 1)))
bonds = a * np.eye(3)  # along x, y and z
chiral = SpinHamiltonian(
    (bonds, [0.010, 0.010, 0.010]), 3.1, dmi=(bonds, 0.002 * np.eye(3)), anisotropy=5e-4
)
still = Hold(np.ones(len(magnet), dtype=bool))
with MolecularDynamics(magnet, chiral, timestep=0.001) as md:
    md.run(200, thermo=50, controls=[still, SpinLangevin(50, 0.05, seed=1)])
```

交换作用是曲线时，按类型给的 `anisotropy` 和 `axis` 也可以用于移动的原子。使用键的列表或 `dmi` 时，盒子必须足够厚，不能让原子通过张量成为自己的近邻。

### 磁矩的热浴 { #the-bath-of-the-moments }

`mdapy.simulation.controls` 中的 `SpinLangevin(temperature, damping, *, longitudinal=None, precession=True, seed=None)` 通过 `controls` 传给 `run` 或 `iterate`，一段模拟只能有一个。

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `temperature` | float64 或 (2,) float64 | | K | 热浴的温度，不能为负，或者它在模拟开始和结束时的值 |
| `damping` | float64 | | | Gilbert 阻尼 α，必须为正；设了 `longitudinal` 时可以为 0。金属磁矩的值是 0.01 到 0.1 |
| `longitudinal` | float64 | `None` | μ<sub>B</sub>²/(eV ps) | Ma 和 Dudarev 的热浴的常数 γ，必须为正。这种热浴作用在每个磁矩的整个矢量上，磁矩以 γ 乘以场的速率移动，同时有与温度对应的随机运动。沿磁矩的部分改变它的大小；垂直的部分阻尼进动，相当于大小为 γ ħ / (g m) 的 Gilbert 阻尼，在 100 μ<sub>B</sub>²/(eV ps) 和 2.2 μ<sub>B</sub> 时是 0.015。`None` 表示磁矩大小固定 |
| `precession` | bool | `True` | | 磁矩是否绕场进动。`False` 时只有热浴让它们运动，用来求[平均值](#averages-without-precession)，每一步只计算一次势函数。这时如果设了 `longitudinal`，`damping` 必须为 0 |
| `seed` | int32 | `None` | | 随机场的种子，必须为正；`None` 表示随机选取。几段模拟用同一个种子时，会延续[同一个随机数序列](ensembles.md#seeds-over-several-runs) |

## 结果 { #results }

磁矩参与运动时，`thermo` 多出下面几列：

| `thermo` 的列 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `magnetization` | (3,) float64 | μ<sub>B</sub> | 有磁矩的原子的平均磁矩，是一个矢量 |
| `mean_moment` | float64 | μ<sub>B</sub> | 这些磁矩的平均大小 |
| `magnetic_energy` | float64 | eV | `SpinHamiltonian` 的能量，是 `potential_energy` 的一部分；如果还有别的计算器计算磁矩的场，则为空值（null） |
| `spin_temperature` | float64 | K | 这一步磁矩的温度，[大小固定时由方向计算，大小可变时由矢量计算](#the-temperature-of-the-moments)；如果磁矩大小固定，而场由别的计算器计算，则为空值 |

没有参与运动的磁矩时，`thermo` 没有这些列。

除能量、力和维里外，`SpinHamiltonian` 的 `compute` 还可以按需要返回 `mforces`。它是 (N, 3) float64 数组，等于能量对每个原子磁矩的导数的负值，单位是 eV 每 Bohr 磁子。让磁矩转动的场就是它。

## 怎样起作用 { #how-it-acts }

### 能量 { #the-energy }

设 e<sub>i</sub> 是原子 i 的磁矩方向，m<sub>i</sub> 是磁矩的大小。能量是

$$
E = -\sum_{i \ne j} J(r_{ij})\,(\mathbf e_i \cdot \mathbf e_j - 1)
- K \sum_i (\mathbf e_i \cdot \mathbf n)^2 - \mu_B \sum_i m_i\, \mathbf e_i \cdot \mathbf B
+ \sum_i (A m_i^2 + B m_i^4 + C m_i^6).
$$

- 求和时每个原子对算两次，由自旋螺旋得到的各壳层交换作用通常就是这样定义的。`offset=False` 时去掉 −1。最后一个求和是 `landau` 的能量。磁矩为零的原子不参与。
- 按壳层给的交换作用和逐键给出的各项都不对原子产生力。这时每个原子都必须用 [`Hold`](controls.md) 固定，只有磁矩运动。
- 盒子的第一个矢量必须沿 x，第二个必须在 xy 平面内，这样易轴和磁场才沿你给的方向。
- 磁矩是经典的。低温时，它们失去有序的速度比真实磁体快，因为真实磁体的自旋波遵循 Bose–Einstein 统计。

### 运动与时间步长 { #the-motion-and-the-time-step }

磁矩按 $d\mathbf e_i / dt = \boldsymbol\omega_i \times \mathbf e_i$ 转动，其中 $\boldsymbol\omega_i = -(g / \hbar)\, \partial E / \partial \mathbf m_i$，g = 2。这就是 Larmor 进动，在 1 特斯拉的磁场中，无论磁矩多大，频率都是 27.99 GHz。在铁磁体中，波矢为 q 的自旋波的角频率是 4 (J(0) − J(q)) / (m ħ)，其中 J(q) 是 J cos(q·r) 对近邻的求和。

- **时间步长。** 铁中的交换场在几飞秒内就能让磁矩转过一弧度，0.1 到 1 fs 的时间步长可以跟上。使用其他计算器的场或 `longitudinal` 时，在居里温度附近请用 0.5 fs。
- **使用 `SpinHamiltonian`** 且磁矩大小固定时，磁矩逐个转动。每个磁矩在原子这一步的中间，绕其他磁矩当时产生的场转动（[Omelyan、Mryglod 和 Folk 2001](../reference/references.md#omelyan2001)）。LAMMPS 的 `fix nve/spin` 也是这样做的（[Tranchida 等 2018](../reference/references.md#tranchida2018)）。GPU 按另一种顺序，逐个格子转动磁矩。动力学和精度相同，但轨迹与 CPU 上的不同，在 GPU 上续算后的轨迹也会不同。
- **使用其他计算器的场或 `longitudinal` 时**，所有磁矩一起转动，绕的是转动中点处的场（[Mentink 等 2010](../reference/references.md#mentink2010)）。MDAPY 用 [Anderson (1965)](../reference/references.md#anderson1965) 的混合方法迭代求出这个场。对 bcc 铁，除了算力的那一次，时间步长为 1 fs 时每一步还要计算大约五到六次场，为 0.1 fs 时两到三次。如果 20 次仍不够，MDAPY 会发出警告。
- **守恒量。** 转动不改变磁矩的大小。原子和磁矩的总能量守恒，误差是时间步长的二阶；如果只有交换作用，磁矩之和也同样守恒。所以交换作用可以在磁矩和原子之间传递能量，但不能改变磁矩之和。全部同向的磁矩，只有通过热浴或易轴才会失去有序。

原子的恒温器、恒压器和控制项，作用与没有磁矩时相同。

### 热浴 { #the-bath }

- **`damping`** 让每个磁矩绕 $(\boldsymbol\omega - \alpha\, \boldsymbol\omega \times \mathbf e + \boldsymbol\eta) / (1 + \alpha^2)$ 转动，因而逐渐转向自己的场。随机场 η 在一次转动时间内的方差是 2α (1 + α²) k<sub>B</sub>T g / (m ħ)，它使磁矩保持温度 T（[Brown 1963](../reference/references.md#brown1963)）。0 K 时，热浴只有阻尼作用，磁矩稳定在低能量的状态。
- **`longitudinal`** 让每个磁矩在转动之外，还按 $d\mathbf m_i / dt = \gamma\, \mathbf h_i + \boldsymbol\xi_i$ 移动。其中 $\mathbf h_i = -\partial E / \partial \mathbf m_i$，ξ 是随机运动，单位时间内沿每个方向的方差是 2γ k<sub>B</sub>T（[Ma 和 Dudarev 2012](../reference/references.md#ma2012)）。这时磁矩矢量的概率密度是 exp(−E / k<sub>B</sub>T)，因此大小 m 的分布带有球壳的权重 m²。平均值与 γ 无关，γ 只决定大小和方向多快稳定下来。对铁，Ma 和 Dudarev 用薄膜受激光脉冲照射后磁化强度的下降，拟合出 59 μ<sub>B</sub>²/(eV ps)。
- **没有 `precession` 时**，只有热浴让磁矩运动，每一步计算一次势函数。用 `longitudinal` 时，平均值的误差是时间步长的二阶：γ = 600 μ<sub>B</sub>²/(eV ps)、时间步长 4 fs 时，磁矩的温度偏高 1.5 %。用 `damping` 时，磁矩的温度偏低，相对偏差约为 α g k<sub>B</sub>T Δt / (2 ħ m)，在 α = 0.1、1 fs、2 μ<sub>B</sub> 和 300 K 时是 0.2 %。
- **磁矩一起转动而要求平均值时**，例如某个温度下的磁化强度，请只用 `longitudinal`，或再加上很小的 `damping`。阻尼会使这些平均值偏移，偏移量与 α 和时间步长成正比；α = 0.1、时间步长 1 fs 时，为磁矩能量的 1 到 2 %。使用磁矩大小固定的 `SpinHamiltonian` 时，没有这种偏移。

### 磁矩的温度 { #the-temperature-of-the-moments }

- **大小固定时**，`spin_temperature` 等于力矩的均方值除以能量在磁矩球面上的平均曲率（[Nurdin 和 Schotte 2000](../reference/references.md#nurdin2000)）。没有磁有序时，单步的值在温度附近涨落很大，甚至可能为负。在 1500 K 的铁中，128 个原子时标准差是 5200 K，1024 个时是 190 K，8192 个时是 77 K。体系很小时，对整段模拟取平均也不能消除这个问题，请用更大的体系。
- **大小可变时**，它等于 $\mathbf m_i \cdot \partial E / \partial \mathbf m_i$ 的平均值除以 3 k<sub>B</sub>。这要求能量随磁矩增大而上升，例如设了 `landau`。

### 与 LAMMPS 比较 { #against-lammps }

LAMMPS 的 SPIN 包对每个原子对只算一次，所以它的 `spin/exchange` 中的 a 是这里的 a 的两倍。`offset` 对应它的 `offset yes`。

LAMMPS 转动的是角动量为 ħ 的单位自旋，相当于 2 μ<sub>B</sub> 的磁矩。使用这样的磁矩，而且没有易轴和阻尼时，它的模拟与 MDAPY 逐步一致。

LAMMPS 在每次转动开始时计算易轴的力矩和阻尼，会损失能量，损失的大小与时间步长成正比。MDAPY 在转动的中点计算它们，能量守恒。

## 错误 { #errors }

| 抛出 | 何时 |
|---|---|
| `MissingProperty` | 势函数计算磁矩的场，但体系没有 `magmoms` 列 |
| `InvalidParameter` | `SpinHamiltonian` 的参数无效：`exchange` 不是上述形式之一，有的数值不是有限数，`d` 或截断半径不为正，壳层的距离不为正或有重复，键重复给出、与反向的键不一致或没有原子对与之相符，轴为零，或者 `landau` 不是两个或三个数，或其中最后一个不为 0 的数不为正 |
| `InvalidParameter` | `SpinLangevin` 的参数无效：`damping` 为负，或者没有 `longitudinal` 时为 0；`longitudinal` 不为正；温度为负；`precession` 不是 bool，或者在设了 `longitudinal` 且阻尼不为 0 时取了 `False` |
| `InvalidParameter` | 使用了 `SpinLangevin`，而势函数不计算磁矩的场，或者模拟在 LAMMPS 引擎中运行，或者用了两个 |
| `InvalidParameter` | `Overlay` 中有两个 `SpinHamiltonian`，使用按壳层给的交换作用、键的列表或 `dmi` 时原子或盒子在变动，盒子太薄使原子通过张量成为自己的近邻，或者盒子的第一个矢量不沿 x 或第二个不在 xy 平面内 |
| `InvalidParameter` | 磁矩与 `beads`、多个进程、`"msst"`、[`Switch`](switching.md)、[`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics)、[`Deposit`](deposition.md) 或计算热导率的热场一起使用 |

## 另见 { #see-also }

- [自旋蒙特卡洛](spin-monte-carlo.md)计算静止原子上的磁矩在某一温度下的平均值。
- [自旋结构因子](../analysis/spin-structure-factor.md)计算一段模拟中的自旋波。
- LAMMPS 有 [`fix nve/spin`](https://docs.lammps.org/fix_nve_spin.html)、[`pair_style spin/exchange`](https://docs.lammps.org/pair_spin_exchange.html) 和 [`fix langevin/spin`](https://docs.lammps.org/fix_langevin_spin.html)。
- [Omelyan、Mryglod 和 Folk (2001)](../reference/references.md#omelyan2001) 把一步拆成磁矩的运动和原子的运动。
- [Tranchida 等 (2018)](../reference/references.md#tranchida2018) 描述了 LAMMPS 中同样的拆分和交换作用的曲线，MDAPY 采用它的转动顺序。
- [Ma、Woo 和 Dudarev (2008)](../reference/references.md#ma2008) 模拟了铁的自旋-晶格动力学，交换能以磁矩同向时为零点。
- [Brown (1963)](../reference/references.md#brown1963) 推导了某个温度下磁矩受到的随机场。
- [Ma 和 Dudarev (2012)](../reference/references.md#ma2012) 提出了让磁矩大小变化的热浴。
- [Mentink 等 (2010)](../reference/references.md#mentink2010) 让所有磁矩绕转动中点处的场一起转动。
- [Leimkuhler 和 Matthews (2013)](../reference/references.md#leimkuhler2013) 把一步的随机运动分到相邻两步。
- [Nurdin 和 Schotte (2000)](../reference/references.md#nurdin2000) 推导了怎样由磁矩的构型计算温度。

<!-- translated from f8e09600be23 -->
