# 巨正则蒙特卡洛

<p class="runs-on" markdown>**运行环境** CPU 和 [GPU](gpu.md)（NVIDIA 或 AMD），单个进程，使用 [EAM](potentials/eam.md)、[NEP](potentials/nep.md) 或 [MIRAP](potentials/mirap.md) 势函数；`grand_canonical_monte_carlo` 也能用其他任何计算器</p>

在给定的压强下，表面能吸附多少气体原子？含有缺陷的金属能溶解多少氢？这时原子数是要求的答案。巨正则蒙特卡洛（grand canonical Monte Carlo）让你改为设定一种元素的化学势：这种元素的原子在随机位置出现，又会消失，直到原子数与具有这个化学势的原子库（例如一种气体）达到平衡。

- `grand_canonical_monte_carlo` 中，原子出现和消失，其他原子都留在原位。它适合刚性的基体，例如表面或多孔晶体。
- `ExchangeAtoms` 在[分子动力学中](#in-molecular-dynamics)做同样的事，基体会在新原子周围弛豫。

下面的例子是 90 K 时铜表面上的氩，用 Lennard-Jones 势描述。每个压强下氩的化学势由 [`gas_chemical_potential`](../properties/insertion.md#gas) 计算：

```python
import numpy as np

from mdapy import Box, System
from mdapy.build import build_crystal
from mdapy.calculators import LennardJones
from mdapy.properties.thermodynamics import gas_chemical_potential
from mdapy.simulation.monte_carlo import grand_canonical_monte_carlo
from mdapy.visualization import plot, render

potential = LennardJones({"Ar": (0.0103, 3.40), "Cu": (0.0155, 2.34)}, cutoff=8.5)
copper = build_crystal(
    "fcc", 3.615, elements="Cu", repeat=(7, 4, 1),
    orientation=[[1, -1, 0], [1, 1, -2], [1, 1, 1]],
)  # fmt: skip
x, y, z = np.diag(copper.box.matrix)
surface = System(
    box=Box(np.diag([x, y, z + 20.0]), pbc=[True, True, False]),
    positions=copper["positions"] + [0, 0, 1.0],
    elements=copper["element"],
)

pressures = np.geomspace(1e-7, 1e-4, 7)  # GPa
found = []
for pressure in pressures:
    mu = gas_chemical_potential("Ar", 90.0, pressure, energy=0.0)
    result = grand_canonical_monte_carlo(
        surface,
        potential,
        element="Ar",
        chemical_potential=mu,
        temperature=90.0,
        rounds=100,
        equilibration=30,
        trials=100,
        min_distance=2.5,
        seed=1,
    )
    found.append(result.atoms)
result.atoms, result.atoms_error  # 1 bar 时：20.6 和 0.5
result.system  # 结束时的原子

with plot.style():
    fig, ax = plot.figure("single", 62)
    ax.semilogx(pressures * 1e4, found, "o-")
    ax.set_xlabel("Pressure of argon (bar)")
    ax.set_ylabel("Number of argon atoms")
    plot.save(fig, "images/grand-canonical", formats=("png",))
argon = (result.system["element"] == "Ar")[:, None]
colors = np.where(argon, (0.36, 0.55, 0.72), (0.75, 0.54, 0.35))
render(result.system, "images/grand-canonical-argon.png", color=colors,
       view=(0.4, 1.0, -0.7), width=900, height=640)  # fmt: skip
```

![氩原子数随压强的变化](images/grand-canonical.png)

*90 K 时 168 个铜原子上的氩原子数随压强的变化。在 0.02 bar 附近形成一层氩。接近 1 bar 时开始形成第二层，氩在这个压强下大约就在这个温度凝结。*

![铜表面上的氩原子](images/grand-canonical-argon.png)

*1 bar 下模拟结束时的原子：蓝色是氩，棕色是铜。*

## 化学势 { #chemical-potential }

`chemical_potential` 是一个原子的完整化学势，包含动量的贡献，单位 eV。数值越大，原子越多。它可以用三种方法得到：

- **从气体得到**，用 [`gas_chemical_potential`](../properties/insertion.md#gas)。那里还说明了怎样处理氢的零点能。
- **从组分已知的材料得到**，用 [`insertion_chemical_potential`](../properties/insertion.md)。它的 `chemical_potential` 可以直接用在这里。
- **试出来**，适合想要某个原子数的情况。溶解的原子之间没有相互作用时，化学势升高 $k_\mathrm{B} T \ln 10$，原子数就增加到十倍。

能量零点就是势函数的零点。如果 EAM 势在零密度处的嵌入能不为零，或者使用 NEP、MIRAP，单独一个原子也有能量，这部分能量包含在化学势里。所以一个化学势的数值只对计算它的那个势函数有效。LAMMPS 的 `fix gcmc` 对 `mu` 的定义与此相同，不需要换算。

## 尝试次数与最近距离 { #trials-and-the-closest-distance }

每一轮中，MDAPY 在大约 `trials` 个随机位置尝试放入新原子，并对这种元素的每个原子尝试移除一次。

- **`trials`。** 尝试次数越多，一轮交换的原子越多，直到几乎全部原子都被交换。`removal_acceptance` 是一轮中被交换的原子所占的比例，如果只有百分之几，就增大 `trials`。一轮的用时随尝试次数增加，所以当相当一部分原子已能在一轮中交换时，再增大就没有多少好处了。
- **`min_distance`。** 与另一个原子的距离小于这个值的原子，既不会出现，也不会消失。这样的位置几乎不花时间，所以把这个值取大一些，每一轮会更快。但它必须小于平衡时原子之间会出现的距离：例子中是 2.5 Å，金属中的氢可取 1.2 到 1.4 Å。它还能让机器学习势避开训练时没有见过的近距离，在那里势函数可能返回低得离谱的能量。

不论这两个参数取什么值，最终的平均值都相同，改变的只是需要多长时间。

## 在分子动力学中 { #in-molecular-dynamics }

`ExchangeAtoms` 是一个[控制项](controls.md)，在[分子动力学](running.md)中每隔若干步做一轮。在两轮之间，溶解的原子会扩散，其他原子在它们周围弛豫；使用恒压器时，盒子也会膨胀。它适合研究金属中的氢，以及溶解的原子在晶界、位错或表面的偏聚。

下面的例子是 900 K 下与 0.01 bar 氢气接触的镍，用公开的 NEP89 模型（[Liang 等 (2026)](../reference/references.md#liang2026)）。这段代码不随文档运行：

<!-- skip-test -->
```python
import numpy as np

from mdapy import Box, System
from mdapy.build import build_crystal
from mdapy.calculators import NEP
from mdapy.properties.thermodynamics import gas_chemical_potential
from mdapy.simulation import MolecularDynamics, minimize
from mdapy.simulation.controls import ExchangeAtoms
from mdapy.visualization import plot

potential = NEP("nep89_20250409.txt")
molecule = System(
    box=Box(np.eye(3) * 12.0), positions=[[5, 6, 6], [5.74, 6, 6]], elements=["H", "H"]
)
energy = potential.compute(minimize(molecule, potential).system).energy
mu = gas_chemical_potential("H2", 900.0, 1e-6, energy)  # -3.891 eV

nickel = build_crystal("fcc", 3.57, elements="Ni", repeat=(6, 6, 6))
hydrogen = ExchangeAtoms(
    "H",
    every=20,
    chemical_potential=mu,
    trials=2000,
    min_distance=1.2,
    seed=1,
    name="h",
)
with MolecularDynamics(nickel, potential, timestep=0.0005) as md:
    md.velocities(900, seed=1)
    md.run(
        20000,
        ensemble="npt",
        temperature=900,
        pressure=0.0,
        thermo=20,
        controls=hydrogen,
    )
    late = md.thermo.filter(md.thermo["step"] > 5000)
late["h_n"].mean()  # 864 个镍原子中有 18.6 个氢原子

with plot.style():
    fig, ax = plot.figure("single", 62)
    ax.plot(md.thermo["step"] * 0.0005, md.thermo["h_n"])
    ax.set_xlabel("Time (ps)")
    ax.set_ylabel("Number of hydrogen atoms")
    plot.save(fig, "images/grand-canonical-hydrogen", formats=("png",))
```

![氢原子数随时间的变化](images/grand-canonical-hydrogen.png)

*900 K 时 864 个镍原子中的氢原子数，从纯镍开始，一皮秒内达到平衡，之后上下涨落。*

如果氢原子之间没有相互作用，那么在这个化学势下，由[向纯镍中插入原子](../properties/insertion.md)预测的原子数是 17.0。

!!! warning "这些数值属于这个模型"
    在 NEP89 中，氢原子离开分子、进入弛豫后的镍，能量会降低 0.15 eV。而在真实的镍中能量要升高，所以这个模型溶解的氢远多于真实的镍。开始研究之前，先用 DFT 或实验检验你的势函数给出的溶解能和分子能量。

`ExchangeAtoms(element, *, every, chemical_potential, trials=None, min_distance=1.0, temperature=None, seed=None, name=None)`：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `element` | str | | | 原子出现和消失的元素，例如 `"H"`。体系开始时可以没有这种元素，势函数必须有 |
| `every` | int32 | | | 两轮之间的步数，每轮在一步结束时进行 |
| `chemical_potential` | float64 | | eV | 这种元素的[化学势](#chemical-potential) |
| `trials` | float64 | `None` | | 一轮中尝试的随机位置的平均数；默认是这段模拟开始时的原子数 |
| `min_distance` | float64 | 1.0 | Å | 与另一个原子的距离小于这个值的原子[既不出现也不消失](#trials-and-the-closest-distance)；不能超过势函数的截断半径 |
| `temperature` | float64 或 (float64, float64) | `None` | K | 各轮的温度，或者它在这段模拟开始和结束时的值。默认是 `"nvt"` 或 `"npt"` 恒温器的温度，升降温时也随之变化；`"nve"` 和 `"nph"` 必须给出 |
| `seed` | int32 | `None` | | 随机数种子，正整数；`None` 表示不可预测的种子。用同一个种子的几段模拟接着使用[同一个序列](ensembles.md#seeds-over-several-runs) |
| `name` | str | `None` | | 设了名称后，`thermo` 记录 `<name>_n`（int64），即这种元素的原子数，`<name>_inserted` 和 `<name>_removed`（int64），即这段模拟开始以来出现和消失的原子数，以及 `<name>_energy`（float64，eV），即它们增加的势能 |

`thermo` 中还有一列 `atoms`（int64），是全部原子的数目。

- **原子。** 新原子的 `id` 从未有原子用过，质量是标准质量，或者体系中这种元素的质量。`md.system` 的行会变，所以要用 `id` 跟踪原子。新原子不属于这段模拟的任何原子组。被固定的、被移动的，以及在某个方向上不能自由运动的原子不会被移除。
- **列。** 体系只能有 `positions`、`element`、`type`、`mass`、`id`、`velocities`、`image` 和 `movable` 这些列。新原子没有其他列的值，所以要先去掉其他列。
- **速度。** 新原子按温度随机取得速度。总动量原来是零，就保持为零；恒温器也按新的原子数调整。
- **每轮的代价。** 一轮中只要有原子出现或消失，之后就要重新计算一次力。
- **没有恒温器时。** 使用 `"nve"` 或 `"nph"` 时，每一轮都会与原子交换热量。给一组原子加上 [`Langevin`](controls.md) 控制项，或者改用 `"nvt"`、`"npt"`。

**不能一起使用的功能。** `ExchangeAtoms` 需要 MDAPY 自带的分子动力学和 EAM、NEP 或 MIRAP 势函数，只能在一个进程、最多一块 GPU 上运行。与下列功能一起使用时，`run` 和 `iterate` 会报错：

- `Switch`、`Wall`、`Indenter`、`ElectronicStopping`、`TwoTemperature`、`SpinLangevin` 或 `Deposit`；
- 改变同一种元素的 `ChangeElements`，或者第二个 `ExchangeAtoms`；
- `beads`、磁矩、`"nphug"` 和 `"msst"`；
- [副本交换](parallel-tempering.md)，以及 [`thermal_conductivity`](../properties/thermal-conductivity.md) 的热场。

`Hold`、`Move`、`AddForce`、`Langevin`、`Deform`、`AdaptiveTimestep`、`SwapAtoms` 和 `ForceBias` 可以在同一段模拟中使用。在 LAMMPS 中，用 `md.command` 定义它自己的 `fix gcmc`，见[在 LAMMPS 中运行](in-lammps.md)。

## 使用机器学习势 { #with-a-machine-learned-potential }

[`NEP`](potentials/nep.md) 和 [`MIRAP`](potentials/mirap.md) 的用法相同。在分子动力学中，MIRAP 模型不能有消息层，尺寸 S、M 和 L 就是这样的模型；也不能有[成分专家](potentials/mirap.md#the-model-of-a-system)，因为有了它们，一个新原子会改变远处原子的能量。`grand_canonical_monte_carlo` 也接受这样的模型，但每次尝试都要计算整个体系的能量。EAM、NEP 和 MIRAP 以外的计算器也是这样，所以体系要小。

## 在 GPU 上 { #on-the-gpu }

势函数在 GPU 上时，例如 `NEP("nep.txt", device="cuda")`，各次尝试的能量也在 GPU 上计算。用尺寸 S 的 MIRAP，16 384 个原子，尝试次数与原子数相同时，NVIDIA V100 上一轮用 0.55 s，同一台机器的 8 个 CPU 线程用 4.2 s。用 NEP，32 000 个原子，分别是 0.18 s 和 0.40 s。用 EAM 时，原子数超过一万左右 GPU 才更快，而且只快四分之一。

每一轮都要在 CPU 上建立原子和尝试位置的近邻列表，最多占去一半的用时。在分子动力学中，轮数要少，每轮的尝试要多，例如每 50 到 100 步一轮。

**精度。** 使用 EAM 或 NEP 时，能量变化始终用双精度计算。使用 MIRAP 时，精度与势函数相同，在 GPU 上是混合精度，除非设置 `precision="double"`。

**同一个种子**产生的变化与 CPU 上相同，只有能量变化的舍入误差恰好影响结果时才会不同。

## 参数 { #parameters }

`grand_canonical_monte_carlo(system, calculator, *, element, chemical_potential, temperature, rounds, trials=None, min_distance=1.0, equilibration=0, record_every=1, seed=0, log=None, progress=None, cancel=None)`：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 原子，要有 `element` 列。如果给出 `trials`，可以没有原子 |
| `calculator` | `Calculator` | | | 势函数。EAM、NEP 和 MIRAP 同时计算许多次尝试，其他计算器每次尝试都计算整个体系的能量 |
| `element` | str | | | 原子出现和消失的元素，例如 `"H"` |
| `chemical_potential` | float64 | | eV | 这种元素的[化学势](#chemical-potential) |
| `temperature` | float64 | | K | 温度，正数 |
| `rounds` | int64 | | | 轮数 |
| `trials` | float64 | `None` | | 一轮中尝试的随机位置的平均数；默认是开始时的原子数 |
| `min_distance` | float64 | 1.0 | Å | 与另一个原子的距离小于这个值的原子[既不出现也不消失](#trials-and-the-closest-distance)；使用 EAM、NEP 或 MIRAP 时不能超过截断半径 |
| `equilibration` | int64 | 0 | | 开始时不计入平均值的轮数 |
| `record_every` | int64 | 1 | | 两次记录之间的轮数 |
| `seed` | int64 | 0 | | 随机数种子，不能为负。同一个种子在任意线程数下结果相同。从 `result.system` 继续时要换一个种子，否则会再次尝试同样的位置 |
| `log` | str、路径或流 | `None` | | 写入每条记录的文件或流；已有的文件会被覆盖 |
| `progress` | 可调用对象 | `None` | | 以 `progress(done, total)` 的形式调用，数值是轮数 |
| `cancel` | `CancelToken` | `None` | | 停止计算，这时抛出 `Cancelled` |

## 结果 { #results }

`grand_canonical_monte_carlo` 返回 `GrandCanonicalMonteCarloResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `system` | `System` | 最后一轮之后的原子，`info` 中有它们的 `energy`。新原子在最后几行 |
| `records` | `polars.DataFrame` | 第一行是开始时的状态，之后每 `record_every` 轮一行：`round`，`n`（这种元素的原子数），`inserted` 和 `removed`（到这时为止出现和消失的原子数，均为 int64），以及 `energy`（float64，eV） |
| `element` | str | 元素 |
| `temperature` | float64 | 温度，单位 K |
| `chemical_potential` | float64 | 你设定的化学势，单位 eV |
| `atoms` | float64 | `equilibration` 之后这种元素的平均原子数 |
| `atoms_error` | float64 | 它的标准误差，由十段连续的记录估计；记录少于十条时为 NaN |
| `insertion_acceptance` | float64 | 出现的原子数除以尝试的位置数 |
| `removal_acceptance` | float64 | 消失的原子数除以尝试移除的原子数；没有这种原子时为 NaN |

## 错误 { #errors }

`grand_canonical_monte_carlo` 在下列情况下抛出 `InvalidParameter`：

- 某个选项超出范围，例如 `min_distance` 大于势函数的截断半径；
- 势函数没有这种元素，或者带有磁矩；
- 体系中有新原子没有值的列；
- 这种元素的原子有几种质量或类型。

体系没有元素时抛出 `MissingProperty`，体系的能量不是有限值时抛出 `CalculationFailed`，取消时抛出 `Cancelled`。

`ExchangeAtoms` 的选项超出范围时抛出 `InvalidParameter`。遇到上面几种情况，或者与[不能一起使用的功能](#in-molecular-dynamics)同时使用时，`run` 和 `iterate` 也抛出它。如果体系的最后一个原子消失，抛出的是 `CalculationFailed`。

## 方法 { #the-method }

**系综。** 这种元素的 $n$ 个原子处在位置 $x_1 \ldots x_n$ 的概率密度是

$$
p \propto \frac{\zeta^n}{n!}\, e^{-U / k_\mathrm{B} T},
\qquad \zeta = \frac{e^{\mu / k_\mathrm{B} T}}{\Lambda^3},
\qquad \Lambda = \frac{h}{\sqrt{2 \pi m k_\mathrm{B} T}},
$$

其中 $U$ 是全部原子的势能，$m$ 是这种元素一个原子的质量。[Norman 和 Filinov (1969)](../reference/references.md#norman1969) 为它提出了蒙特卡洛步骤，每次放入或移除一个原子。

**一轮包含许多次尝试。** MDAPY 的做法不同：先一次抽取这一轮的全部尝试位置。位置的个数是平均值为 `trials` 的 Poisson 分布随机数，由累积分布函数求逆得到，所以位置的密度是 $\rho$ = `trials` / $V$。然后逐个决定每个位置和这种元素的每个原子。设那一刻的能量变化是 $\Delta U$，原子出现和消失的概率分别是

$$
\min\!\left(1, \frac{\zeta}{\rho}\, e^{-\Delta U / k_\mathrm{B} T}\right)
, \qquad
\min\!\left(1, \frac{\rho}{\zeta}\, e^{-\Delta U / k_\mathrm{B} T}\right) .
$$

最后舍去空着的位置。这两个概率中没有原子数，所以相距很远的决定互不影响。

这样做严格保持原来的分布。与任何原子都没有相互作用的独立随机位置，不改变原子的分布。全部位置给定之后，每个决定都满足细致平衡。决定的先后只取决于位置和随机数，与哪些位置上有原子无关。出于同样的理由，离某个原子比 `min_distance` 还近的位置，不论上面有没有原子都会跳过。

**并行。** 盒子中相距较远的区域在同一步里做决定。许多位置的能量变化同时计算；如果某个位置的周围在此期间变了，就重新计算它的能量变化。不论用多少线程，结果都与逐个决定相同。

**在分子动力学中。** 新原子的速度服从 Maxwell 分布。为了让总动量保持为零，MDAPY 把所有 $\sqrt{m_i}\, v_i$ 组成的矢量做一次最小的旋转，使变化之前整体平动的方向转到变化之后的方向。平衡时，旋转不改变速度的分布。如果有原子被固定，动量本来就不守恒，速度就保持原样。

!!! quote "请引用"
    [Norman 和 Filinov (1969)](../reference/references.md#norman1969)。

<!-- translated from 0259b730a839 -->
