# 自旋蒙特卡洛

<p class="runs-on" markdown>**运行环境** CPU 和 [GPU](gpu.md)（NVIDIA 或 AMD），使用 [`SpinHamiltonian`](spin-lattice.md#parameters)</p>

磁体在什么温度下失去磁有序？在这之前，它的各向异性怎样减弱？`spin_monte_carlo` 根据交换相互作用回答这些问题。原子静止不动，只有磁矩的方向在变：随机的移动使它们达到某一温度下的平衡。你得到平均磁矩、磁化率、热容和 Binder 累积量，各带误差。给出 `direction` 时，总磁矩保持沿这个方向，由它受到的力矩可以得到该温度下的各向异性。

下面的例子是 bcc 铁，交换相互作用取自文献，即 [Pajda 等 (2001)](../reference/references.md#pajda2001)给出的最近六个近邻壳层。为求居里温度，让两个大小不同的盒子降温：

```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import SpinHamiltonian
from mdapy.properties.magnetism import binder_crossing
from mdapy.simulation.monte_carlo import spin_monte_carlo

a = 2.8665  # Å
distances = a * np.sqrt([0.75, 1.0, 2.0, 2.75, 3.0, 4.0])
couplings = [0.01948, 0.01109, -0.00022, -0.00171, -0.00199, 0.00084]  # eV
spins = SpinHamiltonian((distances, couplings), 5.8)


def iron(size):
    atoms = build_crystal("bcc", a, elements="Fe", repeat=(size, size, size))
    return atoms.with_columns(magmoms=np.tile([0.0, 0.0, 2.2], (len(atoms), 1)))


runs, samples = {}, {}
for size in (6, 10):  # 432 和 2000 个原子
    runs[size] = run = spin_monte_carlo(
        iron(size),
        spins,
        temperatures=np.arange(950, 700, -25),
        sweeps=2000,
        seed=1,
    )
    for temperature, moments in zip(run.averages["temperature"], run.magnetization):
        samples[size, temperature] = moments

curie = binder_crossing(samples, atoms={6: 432, 10: 2000}, skip=0.0, seed=1)
curie.crossing[0], curie.crossing_error[0]  # 806 和 5 K
```

在小盒子里，平均磁矩在居里温度处并不为零，只看它的曲线无法确定转变在哪里。Binder 累积量可以：转变温度以下，大盒子的值更大；转变温度以上，大盒子的值更小；两条曲线在居里温度附近相交。

```python
from mdapy.visualization import plot

with plot.style():
    fig, (left, right) = plot.figure("double", 60, nrows=1, ncols=2)
    for size, run in runs.items():
        t, label = run.averages, f"{2 * size**3} atoms"
        for ax, name in ((left, "magnetization"), (right, "binder")):
            ax.errorbar(
                t["temperature"], t[name], t[f"{name}_error"], fmt="o-", label=label
            )
    left.set(xlabel="Temperature (K)", ylabel="Mean moment ($\\mu_B$)", ylim=(0, None))
    right.set(xlabel="Temperature (K)", ylabel="Binder cumulant")
    right.axvline(curie.crossing[0], color="0.6", lw=0.8)
    left.legend()
    for ax, label in zip((left, right), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/spin-monte-carlo", formats=("png",))
```

![两个盒子中铁的平均磁矩和 Binder 累积量随温度的变化](images/spin-monte-carlo.png)

*a：每个原子的平均磁矩。在转变温度以上，小盒子剩余的磁矩更多。b：Binder 累积量。灰线是两条曲线相交的温度，806 K。*

六个壳层不足以作出预测。用论文中全部十个壳层时，交点移到约 1050 K。论文用平均场得到 1414 K，用无规相近似得到 950 K；铁的实验值是 1043 K。

要用自己计算的交换相互作用，直接传入 [`exchange`](../dft/exchange.md) 或 [`pair_exchange`](../dft/pair-exchange.md) 的结果：`SpinHamiltonian(result, cutoff)`。

## 某一温度下的各向异性 { #anisotropy-at-a-temperature }

有易轴的磁体会抵抗磁矩偏离易轴。0 K 时，每个原子的能量是 $-K \cos^2\theta$，θ 是磁矩与易轴的夹角。温度升高后，各个磁矩散布在平均方向周围，剩下的各向异性 $K(T)$ 变小。要测量它，用 `direction` 让总磁矩保持在与易轴成 45° 的方向，再读出力矩：

```python
K = 1e-4  # 每个原子，eV
easy = SpinHamiltonian((distances, couplings), 5.8, anisotropy=K, axis=(0, 0, 1))
held = spin_monte_carlo(
    iron(8),
    easy,
    temperatures=[100, 200, 300, 400, 500, 600, 700],
    sweeps=2000,
    direction=(1, 0, 1),
    seed=1,
)
turn = np.array([0.0, 1.0, 0.0])  # z 轴绕它转到所给方向
torque = held.averages["torque"].to_numpy() @ turn  # 每个原子，eV
remaining = -torque / np.sin(2 * np.pi / 4)  # 45° 处的 K(T)
m = held.averages["magnetization"].to_numpy() / 2.2

with plot.style():
    fig, ax = plot.figure("single", 60)
    ax.plot(held.averages["temperature"], remaining / K, "o", label="K(T) / K(0)")
    ax.plot(held.averages["temperature"], m**3, "-", label="(M(T) / M(0))³")
    ax.set(xlabel="Temperature (K)", ylabel="Relative to 0 K", ylim=(0, 1))
    ax.legend()
    plot.save(fig, "images/spin-monte-carlo-anisotropy", formats=("png",))
```

![铁的各向异性随温度下降，与磁矩的三次方一致](images/spin-monte-carlo-anisotropy.png)

*各温度下剩下的各向异性（点）和平均磁矩的三次方（线）。本例的 K 是随意取的值，不是铁的值；铁的各向异性是立方的。*

如果易轴只作用于单个原子，[Callen 和 Callen (1966)](../reference/references.md#callen1966)预言，低温下 $K(T)$ 按磁矩的三次方下降。这次运行直到 700 K 都符合。

**任意角度，任意能量。** 如果各向异性是别的形式，例如有几种原子，就让磁矩依次保持在几个角度。自由能的变化是

$$
F(\theta) - F(0) = -\int_0^\theta \langle \mathbf T \rangle \cdot \mathbf u \, d\theta' ,
$$

其中 **T** 是所有磁矩受到的力矩，**u** 是方向转动所绕的轴。单靠交换作用不会对总磁矩产生力矩，磁场和 Dzyaloshinskii–Moriya 相互作用会。

!!! warning "只用于居里温度以下"
    必须有磁矩可以保持。在居里温度以上，以及在反铁磁体中，总磁矩只是噪声。这时 `averages` 的 `effective_share` 列远小于 1；低于一半时 MDAPY 发出警告。不要从这样的运行中读取各向异性。

## 反铁磁体、亚铁磁体和螺旋 { #antiferromagnets-ferrimagnets-and-helices }

反铁磁体的总磁矩是零，它的有序体现在子晶格的磁矩上。用 `sublattices` 给每个原子一个子晶格的标号：

```python
chromium = build_crystal("bcc", 2.88, elements="Cr", repeat=(6, 6, 6))
corner = np.rint(chromium["positions"][:, 0] / 1.44).astype(int) % 2
up = np.where(corner == 0, 1.0, -1.0)
chromium = chromium.with_columns(magmoms=up[:, None] * [0.0, 0.0, 1.0])
run = spin_monte_carlo(
    chromium,
    SpinHamiltonian(([2.494], [-0.01]), 2.7),
    temperatures=[600, 400, 200],
    sweeps=500,
    sublattices=corner,
)
run.averages["magnetization"]  # 所有原子：每个温度下都很小
run.averages["magnetization_0"]  # 子晶格 0：降温时增大
run.averages["binder_0"]  # 它的累积量，用于求奈尔温度
```

在没有反演对称的晶体中，Dzyaloshinskii–Moriya 相互作用使相邻的磁矩转过一个小角度，形成螺旋。用 `dmi` 给出各个键的矢量 **D**。盒子必须容纳整数圈螺旋：

```python
J, turns_in = 0.01, 12  # eV，转一圈的晶胞数
D = np.sqrt(3) * J * np.tan(2 * np.pi / turns_in)
bond = 3.0 * np.eye(3)  # Å，沿 x、y、z 的键
helix = SpinHamiltonian(([3.0], [J]), 3.1, dmi=(bond, D * np.eye(3)))
magnet = build_crystal("sc", 3.0, elements="Fe", repeat=(turns_in,) * 3)
magnet = magnet.with_columns(magmoms=np.tile([0.0, 0.0, 1.0], (len(magnet), 1)))
run = spin_monte_carlo(
    magnet, helix, temperatures=[250, 200, 150, 100, 50], sweeps=500, equilibration=500
)
run.systems[-1]  # 沿立方体对角线的螺旋
```

可以[把磁矩画成箭头](../analysis/visualization/vibrations-and-moments.md#magnetic-structures)来查看，也可以计算[自旋结构因子](../analysis/spin-structure-factor.md)。

## 参数 { #parameters }

`spin_monte_carlo(system, hamiltonian, *, temperatures, sweeps, equilibration=None, over_relaxation=None, direction=None, sublattices=None, record_every=1, blocks=8, seed=0, log=None, progress=None, cancel=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | System | | | 原子，磁矩在 `magmoms` 列（μ<sub>B</sub>）。运行从这些方向开始，磁矩大小不变。磁矩为零的原子不参与 |
| `hamiltonian` | SpinHamiltonian | | | 磁矩的能量。设 `device="cuda"` 时，磁矩在 GPU 上移动 |
| `temperatures` | float64 或序列 | | K | 各个温度，为正数。每个温度从前一个温度结束时的磁矩开始，所以应从高到低 |
| `sweeps` | int64 | | | 每个温度下参与测量的扫描次数 |
| `equilibration` | int64 | `sweeps` 的四分之一 | | 每个温度下在此之前的扫描次数，不参与测量 |
| `over_relaxation` | int32 | `2` | | 每次扫描中每个磁矩绕其场转动的次数，见[下文](#the-moves)。不能与 `direction` 同用 |
| `direction` | (3,) float64 | `None` | | 总磁矩保持的方向，长度任意。开始时所有磁矩一起转动，使总磁矩沿这个方向 |
| `sublattices` | (N,) int64 | `None` | | 每个原子的标号；每个标号的磁矩也一并测量 |
| `record_every` | int64 | `1` | | 两次测量之间的扫描次数 |
| `blocks` | int32 | `8` | | 计算误差时把测量值分成的块数，至少为 2 |
| `seed` | int64 | `0` | | 随机数种子。种子相同，磁矩就相同，与线程数无关 |
| `log` | str、路径或流 | `None` | | 每次测量写一行，写到哪里；包括每种移动被接受的比例 |
| `progress`、`cancel` | | `None` | | 与[其他运行](running.md)相同 |

`SpinHamiltonian` 的键、张量、**D** 矢量和各向异性见[它的参数](spin-lattice.md#parameters)。

### 怎样选择 { #choosing-them }

- **温度。** 从转变温度以上开始，逐步降温。在高温下从有序状态开始，有序很快消失；在低温下从无序状态开始，可能形成磁畴，并一直保留。
- **扫描次数。** 在转变温度附近，磁矩变化很慢。把 `sweeps` 加倍再比较：如果误差没有缩小到约 1/1.4，说明块太短，误差估计得太小。
- **大小。** 用交点求居里温度时，几千个磁矩的盒子就够了。对螺旋，盒子必须容纳整数圈，否则螺旋会受到应变。
- **反铁磁体加 `direction`**，只有像亚铁磁体那样有总磁矩时才可以。完全抵消的磁矩无法保持。

## 结果 { #results }

`spin_monte_carlo` 返回 `SpinMonteCarloResult`。`averages` 中每个温度一行，顺序与给出的相同。每个平均值都有标准误差，列名以 `_error` 结尾。

| `averages` 的列 | 单位 | 含义 |
|---|---|---|
| `temperature` | K | 温度 |
| `energy` | eV | 每个磁矩的平均能量 |
| `heat_capacity` | k<sub>B</sub> | 仅磁矩部分的热容，每个磁矩 |
| `magnetization` | μ<sub>B</sub> | 平均磁矩大小的平均值；给出 `direction` 时，是平均磁矩沿它的分量 |
| `susceptibility` | μ<sub>B</sub>²/eV | 磁化率 N (⟨M²⟩ − ⟨M⟩²) / k<sub>B</sub>T，M 是平均磁矩的大小，N 是磁矩数 |
| `binder` | | Binder 累积量 1 − ⟨M⁴⟩ / (3 ⟨M²⟩²)：完全有序时为 2/3，无序时约为 4/9 |
| `torque` | eV | (3,) float64，仅在给出 `direction` 时有：能量对磁矩的平均力矩，每个磁矩 |
| `effective_share` | | 仅在给出 `direction` 时有：这次运行相当于多少个等权样本，再除以样本数 |
| `acceptance` | | 被接受的移动所占的比例 |
| `magnetization_L`、`susceptibility_L`、`binder_L` | | 每个标号 L 的原子的同样的量；给出 `direction` 时只有第一个 |

给出 `direction` 时，没有 `heat_capacity`、`susceptibility` 和 `binder`。

| 名称 | 类型 | 含义 |
|---|---|---|
| `records` | polars.DataFrame | 每次测量一行：`temperature`、`sweep`、`energy`（eV，整个体系）、`magnetization`（(3,) float64，每个磁矩的 μ<sub>B</sub>）、`magnetization_L`，给出 `direction` 时还有 `torque` |
| `magnetization` | (F, 3) float64 的元组 | 每个温度的 `magnetization` 列，供 `binder_crossing` 使用 |
| `systems` | System 的元组 | 每个温度结束时的原子和磁矩 |

`mdapy.properties.magnetism` 的 `binder_crossing(samples, *, atoms=None, skip=0.5, blocks=8, resamples=1000, seed=None)` 接受一个字典，键是 `(size, temperature)`，值是各次运行的磁矩数组。它返回 [`BinderCrossing`](../reference/api/properties/magnetism.md)，其中的 `crossing` 和 `crossing_error` 对应每个大小和下一个大小。请设 `skip=0.0`，因为 `spin_monte_carlo` 已经去掉了平衡阶段。它也接受[自旋-晶格动力学](spin-lattice.md)记录的磁矩；`sample_magnetization` 可以为此同时运行许多模拟。

## 在 GPU 上 { #on-the-gpu }

每秒百万次移动，每次扫描两次过弛豫，没有各向异性：

| 晶体 | 磁矩数 | 1 个线程 | 4 个线程 | NVIDIA V100 |
|---|---:|---:|---:|---:|
| 简单立方，6 个近邻，2 种颜色 | 4,096 | 9.7 | 34 | 430 |
| | 32,768 | 9.7 | 34 | 2763 |
| | 262,144 | 9.6 | 35 | 3292 |
| | 2,097,152 | 9.5 | 34 | 3848 |
| bcc，50 个近邻，8 种颜色 | 3,456 | 6.3 | 17 | 32 |
| | 27,648 | 6.2 | 21 | 136 |
| | 221,184 | 5.9 | 21 | 522 |

线程是 Intel Xeon E5-2698 v4 的线程。

- **盒子小而近邻多时**，用 CPU 更合适。GPU 上同时移动的只有同一种颜色的磁矩（见[下文](#the-moves)）；截断半径长时颜色很多，每种颜色的磁矩很少。有 50 个近邻时，3,456 个磁矩的 GPU 速度只是 4 个线程的两倍，27,648 个磁矩时是 6 倍。
- **各向异性**多一轮移动，并使每次移动慢 15 到 20 %。
- **给出 `direction` 时**，一次扫描更慢。262,144 个磁矩的简单立方晶体，在 Intel Xeon Gold 6134 的 4 个线程上一次扫描是 13 ms，在 V100 上是 0.5 ms。3,456 个磁矩的 bcc 用 CPU 更快，0.5 ms 对 1.1 ms。

## 没有包括的内容 { #what-is-missing }

- 磁矩大小不变。如果大小随温度改变，用带 `longitudinal` 的[自旋-晶格动力学](spin-lattice.md#moments-of-free-sizes)。
- 磁矩是经典的。低温下真实的磁体服从量子统计，失去有序更慢。
- 没有偶极-偶极相互作用，各向异性只沿一个轴，不支持立方各向异性。
- 原子不移动，也没有时间。需要这两者时，用[自旋-晶格动力学](spin-lattice.md)。

## 错误 { #errors }

| 抛出 | 条件 |
|---|---|
| `MissingProperty` | 体系没有 `magmoms` 列，或者哈密顿量按类型给出而体系没有 `type` |
| `InvalidParameter` | 参数超出范围，计算器不是 `SpinHamiltonian`，没有原子有磁矩，测量次数少于 `blocks`，或者 `over_relaxation` 与 `direction` 同时给出 |
| `InvalidParameter` | 没有原子对具有哈密顿量中的某个键，或者盒子太薄，使原子通过张量成为自己的近邻 |
| `InvalidParameter` | 给出 `direction` 时：只有一个磁矩，或者开始时所有磁矩之和为零 |
| `CalculationFailed` | 能量不是有限数 |
| `UserWarning` | 给出 `direction` 时：`effective_share` 低于一半 |

## 工作原理 { #the-moves }

**能量**就是 [`SpinHamiltonian`](spin-lattice.md#the-energy) 的能量。磁矩 *i* 的场是 $\mathbf h_i = 2 \sum_j J_{ij} \mathbf e_j + \mu_B m_i \mathbf B$；只转动这个磁矩时，能量的变化是 $-\mathbf h_i \cdot \Delta \mathbf e_i$ 加上它的各向异性部分。一次扫描对每个磁矩做这些移动：

- **热浴法。** 不管原来的方向如何，按磁矩在其场中的平衡分布抽取新方向（[Miyatake 等 1986](../reference/references.md#miyatake1986)）。
- **过弛豫。** 磁矩绕其场转半圈。能量不变，而变化能在晶体中传得很远（[Creutz 1987](../reference/references.md#creutz1987)）。
- **Metropolis**，仅在有各向异性时：转动一小步，或者取关于垂直于易轴的平面的镜像。

有各向异性时，前两种移动按各向异性所要求的概率接受；没有时总是接受。每种移动都保持平衡分布。

**许多磁矩同时移动。** MDAPY 给磁矩着色，使有键相连的两个磁矩颜色不同。同一种颜色的磁矩互不作用，因而可以同时移动。只有最近邻的简单立方晶体需要两种颜色。

**保持总磁矩。** 给出 `direction` 时，每次同时移动两个磁矩。第一个转动一小步，第二个抵消总磁矩在垂直方向上的变化。配对既在同一种颜色之内，也在不同颜色之间；互相作用的两对不同时移动。这个想法来自 [Asselin 等 (2010)](../reference/references.md#asselin2010)。他们把因子 M² 放进接受概率，使每次移动都与整个磁体耦合。MDAPY 把它放进平均：每次测量按 M² 加权。平均值相同，而各对可以并行移动。`effective_share` 表示权重的不均匀程度。没有磁场时，磁矩与所给方向相反的测量翻转后计入；有磁场时，它的权重为零。

**误差**的求法是：依次去掉一块，重新计算每个平均值。

!!! quote "请引用"
    热浴法请引用 [Miyatake 等 (1986)](../reference/references.md#miyatake1986)，过弛豫请引用 [Creutz (1987)](../reference/references.md#creutz1987)，给出 `direction` 时请引用 [Asselin 等 (2010)](../reference/references.md#asselin2010)。

<!-- translated from bcd0b6282d6d -->
