# 由实测散射数据得到结构

<p class="runs-on" markdown>**运行环境** CPU · [GPU](gpu.md)，单进程 · 不支持 [LAMMPS](in-lammps.md)</p>

X 射线或中子散射能测出玻璃或液体的结构因子，却不能告诉我们原子在哪里。模拟知道原子的位置，但势函数可能不准，而且模拟的冷却速度比真实样品快得多。`refine_structure` 把两者结合起来：它用势函数做分子动力学，并附加一项能量，原子的散射与实测曲线差得越远，这项能量就越高。最后得到一组结构，它们既符合测量，能量也低。

这些结构就是**混合反向蒙特卡洛**（hybrid reverse Monte Carlo）所采样的结构。混合反向蒙特卡洛每次移动一个原子，并按同样的能量之和决定是否接受。MDAPY 则用力来采样，这种做法由 [Tóth 和 Baranyai (2001)](../reference/references.md#toth2001) 提出，[Zarrouk 和 Caro (2025)](../reference/references.md#zarrouk2025) 把它用于机器学习势函数。

## 示例 { #an-example }

这个例子没有真实的测量数据。我们先用 EAM 势函数模拟一块 Zr–Cu 玻璃，再计算它的散射曲线，并把这些曲线当作测量结果：

```python
import numpy as np
from mdapy.analysis import TotalScattering
from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import EAM, LennardJones, MeasuredScattering, ScatteringData
from mdapy.simulation import MolecularDynamics, refine_structure
from mdapy.visualization import plot


def quench(potential, seed):
    # 3000 K 的液体，以及淬火后 300 K 下的十帧
    crystal = build_crystal("fcc", 4.16, elements="Cu", repeat=(5, 5, 5))
    alloy = random_alloy(crystal, {"Zr": 0.5, "Cu": 0.5}, seed=seed)  # 500 个原子
    md = MolecularDynamics(alloy, potential, timestep=0.002)
    md.velocities(3000.0, seed=seed)
    options = {"ensemble": "nvt", "thermostat": "langevin", "seed": seed}
    md.run(1500, temperature=3000.0, **options)
    liquid = md.system
    md.run(4000, temperature=(2000.0, 300.0), **options)
    md.run(900, temperature=300.0, save_every=100, **options)
    return liquid, md.frames


def curve(frames, radiation):
    # 各帧结构因子的平均值，从 0.5 1/Å 开始，作为数据
    total = TotalScattering(radiation, 15.0, 300, method="debye", cutoff=40.0)
    found = [total.compute(frame) for frame in frames]
    s = np.mean([f.s for f in found], axis=0)
    return ScatteringData(found[0].q[10:], s[10:], radiation=radiation, error=0.01)


_, sample = quench(EAM.zhou(["Zr", "Cu"]), seed=1)
xray, neutron = curve(sample, "xray"), curve(sample, "neutron")
```

如果用自己的测量数据，只需要最后一步，例如 `ScatteringData(*np.loadtxt("xray.dat").T, radiation="xray", error=0.02)`。

现在假设手头只有一个很差的势函数：一个 Lennard-Jones 势，原子大小也不对。先用它得到作为起点的液体，然后 `refine_structure` 在两条曲线的约束下把这个液体冷却三次：

```python
poor = LennardJones({"Zr": (0.35, 2.80), "Cu": (0.35, 2.55)}, 6.5, shift=True)
liquid, without = quench(poor, seed=2)

result = refine_structure(
    liquid,
    poor,
    [xray, neutron],
    weight=0.1,  # eV/atom
    temperature=(2000.0, 300.0),
    steps=3000,
    cutoff=10.0,  # 不超过盒子的一半
    models=3,
)
result.systems  # 三个结构
result.comparison.misfit  # 小于 1：平均而言，差别在误差以内
result.comparison.sets[0].model  # 三个结构的平均 S(q)，X 射线
```

`MeasuredScattering.compare` 还能算出任意一个结构与数据相差多远。这里用它来看，只用这个差的势函数会得到什么。没有数据时，液体甚至会结晶：

```python
measured = MeasuredScattering([xray, neutron], weight=0.1, cutoff=10.0)
measured.compare(without).misfit  # 约 1000
```

下面的图比较散射曲线和 Zr 原子之间的距离，并用更小的权重重复这个过程：

```python
from mdapy.analysis import RadialDistributionFunction


def zirconium(frames):
    rdf = RadialDistributionFunction(8.0, 100)
    found = [rdf.compute(frame) for frame in frames]
    return found[0].r, np.mean([f.pair("Zr", "Zr") for f in found], axis=0)


energies, misfits = [], []
for weight in (0.001, 0.003, 0.01, 0.03, 0.1):
    scan = refine_structure(
        liquid, poor, [xray, neutron], weight=weight, temperature=(2000.0, 300.0),
        steps=2000, cutoff=10.0, models=1,
    )
    last = scan.records.tail(5)  # 接近 300 K
    energies.append(last["energy"].mean() / len(liquid))
    misfits.append(last["misfit"].mean())

with plot.style():
    fig, axes = plot.figure("double", 60, ncols=3)
    plot.scattering_fit(result.comparison.sets[0], ax=axes[0])
    alone = measured.compare(without).sets[0]
    axes[0].plot(alone.q, alone.model, "--", color="#0072b2", label="potential alone")
    axes[0].set_xlim(1, 10)
    axes[0].legend()
    axes[1].plot(*zirconium(sample), color="#000000", label="sample")
    axes[1].plot(*zirconium(result.systems), color="#d55e00", label="with the data")
    axes[1].plot(*zirconium(without), "--", color="#0072b2", label="potential alone")
    axes[1].set_xlabel("r (Å)")
    axes[1].set_ylabel("g(r) of Zr–Zr")
    axes[1].legend()
    axes[2].semilogx(misfits, energies, "o-", color="#d55e00")
    axes[2].set_xlabel("Misfit")
    axes[2].set_ylabel("Energy of the potential (eV/atom)")
    plot.save(fig, "images/structure-refinement", formats=("png",))
```

![X 射线 S(q)、Zr–Zr 的 g(r)，以及能量随失配度的变化](images/structure-refinement.png)

*左：X 射线结构因子，包括样品（点，以及按[下文](#the-box-and-the-cutoff)方式平滑后的曲线）、用数据得到的结构，以及只用势函数得到的结构。中：Zr 原子之间的距离。数据中并没有这些距离，但得到的结果与样品接近，而只用势函数会出现晶体的尖锐峰。右：势函数能量随失配度的变化，每个权重运行一次，从右边的每原子 0.001 eV 到左边的 0.1 eV。*

## 测量数据 { #the-measured-data }

`ScatteringData` 接受总结构因子 S(q)，采用 Faber–Ziman 归一化，在 q 很大时趋于 1。[全散射](../analysis/total-scattering.md)一页给出它的定义，也能对任意结构计算它。数据需要满足以下几点：

- **给出误差**：可以是一个数，也可以每个点一个数。它表示你对这条曲线有多大把握，除了计数的统计误差，还要包括各种修正和归一化的误差。对 S(q) 来说，通常为 0.01 到 0.03。每个点、每条曲线占多大分量，也由误差决定。
- **包含小波矢**：曲线应当在第一个峰之前很远就开始。在第一个点以下，MDAPY 用前三个点的平均值延续曲线。如果 S(q) 在那里已经开始变化，MDAPY 会发出警告，并舍去曲线开头的 2π/`cutoff`。对于主峰在 2.65 1/Å 的金属玻璃，数据从大约 1.95 1/Å 以上开始时就会这样。
- **点足够密**：间距不超过 π/`cutoff`，截断半径为 15 Å 时就是 0.21 1/Å。

**多条曲线。** 如果 X 射线和中子数据都有，就一起使用，因为它们对各元素的敏感程度不同。失配度是所有曲线全部数据点的平均值。因此，点数多一倍的曲线分量也大一倍，而把一条曲线拆成两条不会改变结果。

**归一化不可靠时。** 设置 `scale=True` 和 `offset=True` 后，MDAPY 用 a S(q) + b 与数据比较，并在每一步求出最佳的 a 和 b。如果你信任自己的数据，两者都不要打开，因为模拟盒子的密度不对时，看起来也像是比例系数不对。a 与 1 相差超过 5 % 时，`compare` 会发出警告。

**对分布函数。** 如果只有 G(r)，可以使用 `ScatteringData.from_pdf`，并说明它是怎样得到的。MDAPY 会对结构做同样的变换，比较的范围到 `cutoff` 以下 1 Å 为止：

```python
r = np.arange(2.0, 9.0, 0.02)
total = TotalScattering("xray", 15.0, 300, method="debye", cutoff=40.0)
g = np.mean([total.compute(f).transform(r, lorch=True) for f in sample], axis=0)

pdf = ScatteringData.from_pdf(
    r, g, radiation="xray", q_range=(0.0, 15.0), lorch=True, error=0.05
)
MeasuredScattering(pdf, weight=0.1, cutoff=10.0).compare(sample).misfit  # 小于 1
```

如果仪器的 q 分辨率有限，r 较大处的峰会衰减。用 `q_damp` 给出分辨率的宽度，模型就会以同样的方式衰减。

## 盒子和截断半径 { #the-box-and-the-cutoff }

盒子在每个方向上都必须是周期性的，密度要与样品相同，宽度至少为 `cutoff` 的两倍。密度始终保持不变，因为 S(q) 对密度的约束很弱。

`cutoff` 是计算散射时所考虑的两个原子间的最大距离。距离有限，S(q) 的尖峰就会变宽。为了公平比较，MDAPY 对测量曲线做完全相同的平滑。因此在结果中，应当用 `smoothed` 而不是 `measured` 与模型比较。某个 Zr–Cu–Al 玻璃的第一个峰高 3.84，只考虑 10、15 和 20 Å 以内的原子对时，峰高分别为 2.44、2.92 和 3.21。超出 `cutoff` 的结构完全由势函数决定。计算时间随 `cutoff` 的三次方增长。

测得的 S(q) 中最后的 2π/`cutoff` 不参与比较，因为平滑这些点需要用到曲线末端以外的数据。

## 选择权重 { #choosing-the-weight }

只有 `weight` 这个参数没有天然的取值。它表示为了更好地符合数据，每个原子允许让势函数的能量升高多少 eV。请试几个权重，每次增大到十倍，并像上面那样画出能量随失配度的变化。合适的权重应当使失配度接近 1，或者位于这样的位置：再增大权重，失配度几乎不再下降，能量却继续上升。超过这一点，结构拟合的就是数据中的噪声。

下表是对一种金属玻璃所做的权重扫描。“测量”曲线来自一个模拟得到的 Zr<sub>50</sub>Cu<sub>45</sub>Al<sub>5</sub> 玻璃，共 2048 个原子。所用的势函数是有意弄错的：它把铜当作镍。每一行只运行了一次，用 8 ps 从 1500 K 降到 300 K，截断半径为 12 Å，误差为 0.02，结果对 8 帧取平均。各行之间几个 meV 和 0.01 的差别可能只是偶然。

| 势函数 | `weight` (eV) | 能量 (eV/atom) | S(q)，X 射线 | S(q)，中子 | Zr–Zr | Zr–Cu | Cu–Cu | Zr–Al | Cu–Al |
|---|---|---|---|---|---|---|---|---|---|
| 错误 | 无数据 | −5.7463 | 0.045 | 0.043 | 0.113 | 0.133 | 0.113 | 0.108 | 0.111 |
| 错误 | 0.001 | −5.7510 | 0.030 | 0.029 | 0.108 | 0.105 | 0.092 | 0.102 | 0.121 |
| 错误 | 0.01 | −5.7474 | 0.009 | 0.009 | 0.055 | 0.066 | 0.076 | 0.101 | 0.104 |
| 错误 | 0.1 | −5.7442 | 0.0025 | 0.0018 | 0.042 | 0.050 | 0.073 | 0.118 | 0.121 |
| 错误 | 1 | −5.7402 | 0.0006 | 0.0008 | 0.040 | 0.045 | 0.065 | 0.105 | 0.104 |
| 错误，仅 X 射线 | 0.01 | −5.7469 | 0.009 | 0.010 | 0.047 | 0.060 | 0.077 | 0.094 | 0.093 |
| 正确 | 无数据 | | 0.018 | 0.018 | 0.044 | 0.061 | 0.055 | 0.088 | 0.107 |

*S(q) 以及五种元素对的 g(r) 与样品的均方根差。*

加入数据后，Zr 和 Cu 原子之间的距离与样品的接近程度不亚于使用正确的势函数，而每个原子的能量最多只升高几个 meV。对含 Al 的原子对则没有帮助，因为 Al 含量少、质量轻，几乎不散射。**拟合得好，并不说明每种距离都是对的。**

如果起始结构与数据相差很远，权重又很大，最初几步的力就会过强，使模拟崩溃。这时 `refine_structure` 抛出 `CalculationFailed`。请先用较小的权重，再从所得结果开始下一次计算。

在有关混合反向蒙特卡洛的论文中，是否接受一次移动取决于能量除以 $k_\mathrm{B} T$ 与 χ² 的一半之和。这相当于 `weight` = $k_\mathrm{B} T M / N$，其中 $M$ 是数据点数，$N$ 是原子数。温度为 1500 K，有 222 个点和 2048 个原子时，它等于 0.014 eV。

## 这些结构有多可信 { #how-far-to-trust-the-structures }

许多不同的结构都有相同的 S(q)，所以单独一个结构说明不了什么。

- 从用势函数得到的液体开始，绝不要从随机放置的原子开始。
- 做多个模型，默认是五个，并对每个模型都计算你关心的量。各模型之间不一致的地方，就是数据没有确定下来的地方。
- 同一个液体，在没有数据时也冷却一次。没有变化的部分来自势函数。
- 最后只用势函数再运行一小段时间。如果结构逐渐偏离数据，说明势函数与数据互相矛盾。
- 如果有两种测量，可以用其中一种拟合，再预测另一种。

## 用于自己的模拟 { #in-your-own-simulation }

`refine_structure` 只是一个简短的循环，其中的 `MeasuredScattering` 和其他计算器一样使用。用 [`Overlay`](potentials/overlay.md) 把它加到势函数上，就能用于其他系综、[控制项](controls.md)或[能量最小化](minimize.md)：

```python
from mdapy.calculators import Overlay
from mdapy.simulation import minimize

both = Overlay([poor, MeasuredScattering([xray, neutron], weight=0.1, cutoff=10.0)])
md = MolecularDynamics(result.systems[0], both, timestep=0.002)
md.run(200, ensemble="nvt", temperature=300.0)
relaxed = minimize(md.system, both, max_force=0.05).system
```

维里是完整的，所以也可以使用[恒压器](ensembles.md)。LAMMPS 引擎和[多进程模拟](processes.md)都不支持测量数据。

## 在 GPU 上 { #on-the-gpu }

给 `refine_structure` 一个设了 `device="cuda"` 的势函数，整个模拟就在 NVIDIA 或 AMD GPU 上运行，散射的计算也在其中。如果自己写 `Overlay`，两部分都要放在 GPU 上：

<!-- skip-test -->
```python
potential = EAM.zhou(["Zr", "Cu"], device="cuda")
measured = MeasuredScattering([xray, neutron], weight=0.1, device="cuda")
both = Overlay([potential, measured])
```

势函数必须是 [`Overlay` 在 GPU 上能够叠加的](potentials/overlay.md#how-it-acts)，而且要写明元素：`LennardJones({"Cu": (0.4, 2.3)}, 4.0)` 可以，`LennardJones((0.4, 2.3), 4.0)` 不行。MIRAP 目前还不能在这里使用。

下表是 Zr-Cu-Al 玻璃每一步的时间，单位是 ms。势函数为 EAM，数据是两条各 291 个点的曲线，截断半径为 15 Å。处理器用的是 Xeon E5-2698 v4 的 6 个线程，GPU 是 NVIDIA V100，用混合精度。加上数据后，V100 用双精度的时间大约是混合精度的 1.1 到 1.2 倍。

| 原子数 | 处理器，只有 EAM | 处理器，加上数据 | V100，只有 EAM | V100，加上数据 |
|---|---|---|---|---|
| 10,976 | 18.4 | 86.4 | 0.44 | 2.56 |
| 87,808 | 157 | 720 | 0.88 | 15.8 |
| 351,232 | | | 3.57 | 63.3 |

## 参数 { #parameters }

`refine_structure(system, potential, data, *, weight, temperature, steps, timestep=0.002, cutoff=15.0, models=5, record_every=100, seed=0, log=None, progress=None, cancel=None)`：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 起始结构，含 `element` 列 |
| `potential` | `Calculator` | | | 势函数，在 CPU 或 [GPU](#on-the-gpu) 上计算 |
| `data` | `ScatteringData` 或其序列 | | | 测量曲线 |
| `weight` | float64 | | eV/atom | 数据的[权重](#choosing-the-weight)，必须为正 |
| `temperature` | float64 或 (float64, float64) | | K | 一个温度，或者起始温度和最终温度：先在起始温度运行十分之一的步数，其余步数均匀降温 |
| `steps` | int64 | | | 每个模型的步数，至少 10 |
| `timestep` | float64 | 0.002 | ps | 时间步长 |
| `cutoff` | float64 | 15.0 | Å | 计算散射时所考虑的最大距离 |
| `models` | int32 | 5 | | 模型的个数，各自从不同的速度开始 |
| `record_every` | int64 | 100 | | 两次记录之间的步数 |
| `seed` | int64 | 0 | | 初始速度和 Langevin 恒温器的随机种子 |
| `log` | str、路径或流 | `None` | | 同时把记录写到这里；已有的文件会被覆盖 |
| `progress`、`cancel` | | `None` | | 见[进度与取消](../structures/parallelism.md) |

`MeasuredScattering(data, weight, cutoff=15.0, *, device="cpu", precision=None)` 有同样的三个参数。这里 `weight` 可以为 0，表示只做比较。`device` 和 `precision` 的含义见[GPU 上的势函数](gpu.md#potentials)。

`ScatteringData(q, s, *, radiation, error, weights=None, scale=False, offset=False, q_damp=None)`：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `q` | (M,) float64 | | 1/Å | 波矢，从小到大排列；X 射线不超过 75.4 |
| `s` | (M,) float64 | | | 总结构因子 |
| `radiation` | str | | | `"xray"` 或 `"neutron"` |
| `error` | float64 或 (M,) float64 | | | `s` 的标准误差 |
| `weights` | dict | `None` | | 替换某些元素的散射长度或形状因子，用法与[全散射](../analysis/total-scattering.md)相同 |
| `scale`、`offset` | bool | `False` | | 是否拟合比例系数和常数项 |
| `q_damp` | float64 | `None` | 1/Å | 仪器分辨率的宽度：距离为 r 的原子对乘以 exp(−(r `q_damp`)²/2) |

`ScatteringData.from_pdf(r, g, *, radiation, q_range, error, lorch=False, weights=None, scale=False, q_damp=None)` 接受单位为 1/Å² 的 G(r) = 4πρr(g(r) − 1)，以及单位为 Å 的距离。`q_range` 是得到它的变换所用的最小和最大 q，`lorch` 说明该变换是否使用了 Lorch 函数。

## 结果 { #results }

`refine_structure` 返回 `StructureRefinementResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `systems` | `System` 的元组 | 各模型运行结束时的结构 |
| `comparison` | `ScatteringComparison` | 数据与各模型平均值的比较 |
| `records` | `polars.DataFrame` | 每个模型每隔 `record_every` 步的记录：`model`、`step`、`temperature`（K）、只含势函数的能量 `energy`（eV）、`misfit`，以及每条曲线的 `misfit_0`、`misfit_1` 等 |

`MeasuredScattering.compare` 接受一个或多个结构，返回 `ScatteringComparison`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `misfit` | float64 | 失配度：数据与平均结构之差的平方除以误差的平方，再对所有点取平均 |
| `energies` | (frames,) float64 | 数据给每个结构附加的能量，单位 eV |
| `sets` | 元组 | 每条曲线一个 `FittedScattering` |

每个 `FittedScattering` 只包含参与比较的点：

| 属性 | 类型 | 含义 |
|---|---|---|
| `q` 或 `r` | (M,) float64 | S(q) 的波矢，单位 1/Å，或 G(r) 的距离，单位 Å；另一个为 `None` |
| `measured` | (M,) float64 | 给定的数据 |
| `smoothed` | (M,) float64 | 与模型比较时所用的数据 |
| `model` | (M,) float64 | 各结构的平均值，乘以 `scale` 再加 `offset` |
| `scatter` | (M,) float64 | 各结构之间的标准差 |
| `scale`、`offset` | float64 | 拟合得到的比例系数和常数项，不拟合时为 1 和 0 |
| `misfit` | float64 | 这条曲线的失配度 |

`mdapy.visualization.plot.scattering_fit` 可以画出其中一条曲线。

## 错误 { #errors }

以下情况抛出 `InvalidParameter`：参数超出范围；盒子不是每个方向都有周期性，或宽度小于 `cutoff` 的两倍；S(q) 的点太稀疏；可比较的点少于 10 个；GPU 上的势函数不能与数据叠加。体系没有元素时抛出 `MissingProperty`。拟合得到的比例系数不为正时抛出 `CalculationFailed`，这说明结构与数据毫无相似之处；模拟崩溃时也会抛出它。

## 方法 { #the-method }

**能量。** 设有 $N$ 个原子，所有曲线共有 $M$ 个点 $D_i$，误差为 $\sigma_i$，`weight` 为 $w$，则

$$
U = \frac{w N}{2 M} \sum_{i=1}^{M} \frac{\left( a S_i + b - D_i \right)^2}{\sigma_i^2} .
$$

$U$ 与原子数成正比，所以换成更大的盒子时不必改变权重。在温度 $T$ 下，模拟以概率 $\exp(-(E + U) / k_\mathrm{B} T)$ 访问各个结构，其中 $E$ 是势函数的能量。

**结构因子**是对距离小于截断半径 $R$ 的原子对求和，$w_i$ 为各元素的散射能力：

$$
S(q) = 1 + \frac{2}{N \langle w \rangle^2} \sum_{i<j} w_i w_j \, j(q, r_{ij})
- 4 \pi \rho \int_0^R r^2 j(q, r) \, \mathrm{d}r , \qquad
j(q, r) = \frac{\sin qr}{qr} \, \frac{\sin(\pi r / R)}{\pi r / R} .
$$

这就是[全散射](../analysis/total-scattering.md)中的 Debye 方法。$j$ 的最后一个因子消除在 $R$ 处截断所产生的波纹。测量曲线也乘以同样的因子：先变换为距离的函数，乘以这个因子，再变换回去。对于 G(r)，距离在 $R$ − 1 Å 以内的原子对全部计入，从那里到 $R$ 逐渐减小到零。

**力。** $U$ 对一对原子间距离的导数只取决于这个距离和两个原子的元素。因此，数据的作用相当于一个对势，MDAPY 在每一步都重新计算它。原子对用三次 B 样条计数，力也由同样的样条得到，所以力就是 $U$ 的精确导数。最佳的 $a$ 和 $b$ 使 $U$ 取最小值，因此对力没有贡献。

!!! quote "请引用"
    [Tóth 和 Baranyai (2001)](../reference/references.md#toth2001) 与 [Zarrouk 和 Caro (2025)](../reference/references.md#zarrouk2025)。

<!-- translated from 1db07a990935 -->
