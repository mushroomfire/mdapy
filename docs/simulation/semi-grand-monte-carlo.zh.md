# 蒙特卡洛改变元素

<p class="runs-on" markdown>**运行环境** CPU 和 [GPU](gpu.md)（NVIDIA 或 AMD），使用 [EAM](potentials/eam.md)、[NEP](potentials/nep.md) 或 [MIRAP](potentials/mirap.md) 势函数</p>

一种金属能溶解多少另一种金属？合金在什么条件下分成两相？这时组分是要求的答案，而不是事先设定的量。`semi_grand_monte_carlo` 让你改为设定各元素的化学势：原子逐个改变元素，组分自行调整，直到平衡。原子总数保持不变。这就是半巨正则系综（semi-grand canonical ensemble）。

在混溶隙内，组分会从一相直接跳到另一相。对原子分数加上约束，就能达到两者之间的组分，并测量那里的化学势。

下面的例子是 fcc 晶体位置上的铜和钴，温度为 250 K。按这个势函数，两者在该温度下几乎不互溶。在给定的化学势下，铜能溶解多少钴？

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation.monte_carlo import semi_grand_monte_carlo
from mdapy.visualization import plot

potential = EAM.zhou(["Cu", "Co"])
copper = build_crystal("fcc", 3.58, elements="Cu", repeat=(8, 8, 8))
cobalt = copper.with_columns(element="Co")

result = semi_grand_monte_carlo(
    copper, potential, temperature=250.0, changes=500_000, equilibration=100_000,
    chemical_potentials={"Cu": 0.0, "Co": -0.87}, seed=1,
)
result.system  # 结束时的原子
result.fractions["Co"], result.fraction_errors["Co"]  # 0.0231 和 0.0007
result.acceptance  # 0.046
```

起作用的只有两个化学势之差。它接近两种纯晶体中每个原子的能量之差，可以用这个差作为初始猜测。

现在改变钴的化学势，一次从铜开始，一次从钴开始。再做一组计算，把钴的原子分数依次固定在 5 % 到 95 % 之间：

```python
options = {
    "temperature": 250.0, "changes": 500_000, "equilibration": 100_000, "seed": 1,
}
given = np.linspace(-0.885, -0.840, 10)
free = {
    name: [
        semi_grand_monte_carlo(
            start, potential, chemical_potentials={"Cu": 0.0, "Co": mu}, **options
        ).fractions["Co"]
        for mu in given
    ]
    for name, start in (("copper", copper), ("cobalt", cobalt))
}

measured, found, system = [], [], copper
for target in np.linspace(0.05, 0.95, 13):
    held = semi_grand_monte_carlo(
        system, potential, chemical_potentials={"Cu": 0.0, "Co": -0.86},
        fractions={"Co": target}, stiffness=1.0, **options,
    )
    system = held.system  # 下一个组分从这里开始
    found.append(held.fractions["Co"])
    measured.append(held.measured_chemical_potentials["Co"])

with plot.style():
    fig, ax = plot.figure("single", 70)
    ax.plot(given, free["copper"], "o-", label="from copper")
    ax.plot(given, free["cobalt"], "s-", label="from cobalt")
    ax.plot(measured, found, "^--", label="fraction held")
    ax.set_xlabel("Chemical potential of Co minus Cu (eV)")
    ax.set_ylabel("Fraction of cobalt")
    ax.legend()
    plot.save(fig, "images/semi-grand", formats=("png",))
```

![钴的原子分数随化学势发生跳变](images/semi-grand.png)

*250 K 时 2048 个原子中钴的原子分数随化学势的变化。没有约束时，它跳过混溶隙；有约束时，每个组分都能达到。*

没有约束时，原子分数从约 5 % 跳到约 85 到 90 %。在跳变附近，两种起点的结果不同，因为模拟太短，来不及从一相变到另一相。有约束时，两相同时存在于盒子中，化学势几乎不随组分变化。曲线上的小回环来自两相之间的界面，盒子越大，回环越小。

这个混溶隙属于这个势函数，而且原子的位置既不振动也不弛豫，所以不能当作对真实合金的预测。要让原子弛豫，请使用[分子动力学](#changes-in-molecular-dynamics)。

!!! warning "抽取的次数和尝试的次数"
    MDAPY 成批抽取改变。如果一次改变离同一批中更早的某次改变太近，就丢弃它。在大体系中，大约一半会被丢弃。`attempted` 是余下的次数。

## 化学势 { #chemical-potentials }

- **符号。** 化学势越大，这种元素的原子越多。
- **包含什么。** 这里用的是完整的化学势，包括来自原子质量的部分 $\tfrac{3}{2} k_\mathrm{B} T \ln m$。因此可以直接与 [`free_energy`](../properties/free-energy.md) 的自由能比较，也可以与 [`chemical_potential_difference`](../properties/chemical-potential.md) 比较：后者的 `excess` 加上 $k_\mathrm{B} T \ln(x / (1 - x))$ 就是同一个数。如果体系有 `mass` 列，就使用其中的质量。
- **换算到 LAMMPS。** LAMMPS 不包含质量的部分。对元素 1 和 2，设 MDAPY 中的差为 $\Delta\mu = \mu_2 - \mu_1$，则带 `semi-grand yes` 的 `fix atom/swap` 需要 $\Delta\mu + \tfrac{3}{2} k_\mathrm{B} T \ln(m_2 / m_1)$，而 `fix sgcmc` 需要这个数的相反数，它的 `variance` 中的 `kappa` 是 MDAPY 的 `stiffness` 的一半。

## 固定原子分数 { #holding-the-fraction }

设了 `fractions` 和 `stiffness` 时，MDAPY 为 `fractions` 中的每种元素加上能量 $N \kappa (x - x_0)^2$。$N$ 是可以改变的原子数，$x$ 是这种元素的原子分数，$x_0$ 是它的目标。这个方差约束系综（variance-constrained ensemble）由 [Sadigh 等 (2012)](../reference/references.md#sadigh2012) 提出。

- **得到的原子分数不等于目标。** 原子分数会偏离目标，直到约束与化学势平衡。如果猜测的化学势差了 $\delta$，偏离约为 $\delta / 2\kappa$。猜得更准，或者 `stiffness` 更大，就更接近目标。
- **测量的是什么。** `measured_chemical_potentials` 对应的是*得到*的原子分数 `fractions`，不是目标。对大体系，无论猜测值是多少，它都是准确的。对小体系，它有一个与 $1/N$ 成正比的偏差，在稀合金中需要注意。在 500 个原子的理想溶体中，原子分数为 0.25 到 0.6 时偏差小于 0.2 meV，这种元素只有 10 个原子时为 2.4 meV。
- **怎样选 `stiffness`。** 它没有默认值。可以像这里的例子一样从 1 到 5 eV 开始。如果原子分数在混溶隙内仍然跳变，就把它加大。它应当远小于 $N k_\mathrm{B} T$，否则多一个或少一个原子的代价就超过 $k_\mathrm{B} T$，很少有改变被接受。

## 分子动力学中的改变 { #changes-in-molecular-dynamics }

`ChangeElements` 是一个[控制项](controls.md)，它在[分子动力学](running.md)中每隔一定步数做一轮同样的改变。两轮之间，原子在新的近邻中弛豫和振动，如果用了恒压器，盒子的大小也会改变。对于尺寸不同的元素，结果会因此有很大变化。银的晶格常数比铜大 13 %：

```python
from mdapy.build import random_alloy
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import ChangeElements

potential = EAM.zhou(["Cu", "Ag"])
alloy = random_alloy(
    build_crystal("fcc", 3.84, repeat=(5, 5, 5)), {"Cu": 0.8, "Ag": 0.2}, seed=1
)
held = {
    "chemical_potentials": {"Cu": 0.0, "Ag": 0.55}, "fractions": {"Ag": 0.2},
    "stiffness": 5.0, "seed": 1,
}
changes = ChangeElements(every=10, changes=100, name="mc", **held)

with MolecularDynamics(alloy, potential, timestep=0.002) as md:
    md.velocities(1000, seed=1)
    md.run(8000, ensemble="npt", temperature=1000, pressure=0.0, controls=[changes])
    late = md.thermo.filter(md.thermo["step"] > 2000)
late["mc_n_Ag"].mean() / 500, late["mc_mu_Ag"].mean()  # 0.20 和 0.56 eV

fixed = semi_grand_monte_carlo(
    alloy, potential, temperature=1000.0, changes=200_000, equilibration=50_000, **held
)
fixed.fractions["Ag"], fixed.measured_chemical_potentials["Ag"]  # 0.22 和 0.39 eV
```

位置固定时，原子分数几乎相同，银的化学势却低 0.17 eV，所以这样的晶体会溶解过多的银。

要计算两相平衡时的成分，以及它们随温度的变化，请用 [`alloy_free_energy` 和 `follow_phase_boundary`](../properties/alloy-phase-boundaries.md)，它们会自动进行这种元素改变的模拟。

`ChangeElements(*, every, changes, chemical_potentials, fractions=None, stiffness=None, temperature=None, mask=None, seed=None, name=None)`：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `every` | int32 | | | 两轮改变之间的步数，改变在一步结束时进行 |
| `changes` | int64 | | | 每轮抽取的改变次数，向上取到整批 |
| `chemical_potentials` | str 到 float64 的字典 | | eV | 原子在哪些元素之间改变，以及每种元素的[化学势](#chemical-potentials) |
| `fractions` | str 到 float64 的字典 | `None` | | 其中某些元素的[原子分数](#holding-the-fraction)的目标 |
| `stiffness` | float64 | `None` | eV | 约束原子分数的强度，按每个原子计；设了 `fractions` 时必须给定 |
| `temperature` | float64 或 (float64, float64) | `None` | K | 改变用的温度，或者它在模拟开始和结束时的值。默认是 `"nvt"` 或 `"npt"` 的恒温器温度，升温或降温时也随之变化；`"nve"` 和 `"nph"` 必须设定它 |
| `mask` | (N,) bool | `None` | | 哪些原子可以改变，默认全部 |
| `seed` | int32 | `None` | | 抽取用的随机数种子，必须为正；`None` 表示每次不同。几段模拟用同一个种子时，会延续[同一个随机数序列](ensembles.md#seeds-over-several-runs) |
| `name` | str | `None` | | 设了名称时，`thermo` 记录 `<name>_attempted` 和 `<name>_accepted`（int64，这段模拟开始以来尝试和接受的改变次数）、`<name>_energy`（float64，eV，这些改变增加的势能），以及 `<name>_n_<element>`（int64，可以改变的原子中每种元素的原子数）；设了 `fractions` 时还有 `<name>_mu_<element>`（float64，eV），它的平均值就是测得的化学势 |

- **一轮改变的开销。** 改变之后要重新计算力，所以有改变的步要多算一次。
- **速度。** 原子改变元素时，质量也跟着改变。MDAPY 会调整速度，使动能不变，原来为零的总动量仍然为零。
- **改变用的温度。** 如果它与恒温器的温度不同，体系就不会达到平衡。
- **没有恒温器时。** 使用 `"nve"` 或 `"nph"` 时，改变与原子之间有热量流动，[与交换原子时一样](swap-monte-carlo.md#swaps-in-molecular-dynamics)，温度会有误差，时间步长越大误差越大。请使用恒温器。
- **与交换一起使用。** 同一段模拟中可以同时有 `SwapAtoms`。在混溶隙附近，它有助于在当时的组分下混合各元素。
- **不能与什么一起使用。** `ChangeElements` 需要 MDAPY 在单个进程中做动力学。它不能与 `beads`、磁矩、`"nphug"`、`"msst"`、`Switch`、`ElectronicStopping`、`TwoTemperature`、`Deposit`、[副本交换](parallel-tempering.md)或 [`thermal_conductivity`](../properties/thermal-conductivity.md) 的热场一起使用。固定的、被移动的，以及在某个方向上不能自由运动的原子，必须在 `mask` 之外。在 LAMMPS 中，可以用 `md.command` 定义它自己的 `fix sgcmc`。

## 使用机器学习势 { #with-a-machine-learned-potential }

[`NEP`](potentials/nep.md) 和 [`MIRAP`](potentials/mirap.md) 的用法相同。MIRAP 模型不能有消息层，尺寸 S、M 和 L 就是这样的模型；也不能有[成分专家](potentials/mirap.md#the-model-of-a-system)，因为有专家时，一次改变会影响盒子里每个原子的能量。

<!-- skip-test -->
```python
from mdapy.calculators import NEP

potential = NEP("nep.txt")  # 铬、钴、镍的
alloy = random_alloy(
    build_crystal("fcc", 3.55, repeat=(10, 10, 10)),
    {"Cr": 1 / 3, "Co": 1 / 3, "Ni": 1 / 3},
)
result = semi_grand_monte_carlo(
    alloy, potential, temperature=1200.0, changes=200_000,
    chemical_potentials={"Cr": 0.0, "Co": 1.9, "Ni": 2.6},
    fractions={"Cr": 0.3, "Co": 0.3}, stiffness=2.0,
)
```

有三种或更多元素时，除一种以外都可以固定原子分数。

## 在 GPU 上 { #on-the-gpu }

势函数在 GPU 上时，例如 `NEP("nep.txt", device="cuda")`，`semi_grand_monte_carlo` 和 `ChangeElements` 都在 GPU 上计算改变。在 55 296 个原子的合金中使用 NEP 时，NVIDIA V100 每秒尝试 310 000 次改变，是 Xeon Gold 6248 用 20 个线程时的五倍。使用 EAM 时，原子数达到一万左右，GPU 才更快。

**精度。** 使用 EAM 和 NEP 时，能量变化总是用双精度计算。使用 MIRAP 时，精度与势函数相同：在 GPU 上默认是混合精度，传入 `precision="double"` 则是双精度。在四种合金中，尺寸 S、M 和 L 用混合精度时，化学势的偏移都小于 0.01 meV。

**种子相同时**，GPU 上的改变与 CPU 上的相同，只有能量变化的舍入误差起作用时例外。

**在分子动力学中**，每一轮都要先在 GPU 上做好准备。使用 EAM 或 NEP 时，无论抽取的改变多么少，这都需要 9 到 18 步的时间。所以应当每轮抽取很多改变，大约为原子数的五分之一，而不是频繁地做少量改变。

## 参数 { #parameters }

`semi_grand_monte_carlo(system, calculator, *, temperature, changes, chemical_potentials, fractions=None, stiffness=None, mask=None, equilibration=0, record_every=None, seed=0, log=None, progress=None, cancel=None)`：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 原子，必须有 `element` 列 |
| `calculator` | `EAM`、`NEP` 或 `MIRAP` | | | 势函数；设了 `device="cuda"` 时，[在 GPU 上](#on-the-gpu)计算改变 |
| `temperature` | float64 | | K | 温度，必须为正 |
| `changes` | int64 | | | 抽取的改变次数，向上取到整批 |
| `chemical_potentials` | str 到 float64 的字典 | | eV | 原子在哪些元素之间改变，至少两种，以及每种元素的[化学势](#chemical-potentials)。可以有还没有原子的元素。其他元素的原子保持不变 |
| `fractions` | str 到 float64 的字典 | `None` | | 把这些元素在可以改变的原子中的[原子分数固定](#holding-the-fraction)在目标附近，至少要留出一种元素 |
| `stiffness` | float64 | `None` | eV | 约束原子分数的强度，按每个原子计；设了 `fractions` 时必须给定 |
| `mask` | (N,) bool | `None` | | 哪些原子可以改变，默认全部 |
| `equilibration` | int64 | 0 | | 开头抽取的多少次改变不计入平均 |
| `record_every` | int64 | `None` | | 两条记录之间抽取的改变次数，向上取到整批；默认是可以改变的原子数 |
| `seed` | int64 | 0 | | 抽取用的随机数种子，不能为负。种子相同时，无论用多少线程，改变都相同 |
| `log` | str、路径或流 | `None` | | 每条记录写入这个文件或流，已有的文件会被覆盖 |
| `progress` | callable | `None` | | 调用方式是 `progress(done, total)`，两个参数都是抽取的改变次数 |
| `cancel` | `CancelToken` | `None` | | 用来取消计算，取消后抛出 `Cancelled` |

## 结果 { #results }

`semi_grand_monte_carlo` 返回一个 `SemiGrandMonteCarloResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `system` | `System` | 最后一次改变后的原子，`info` 中有 `energy` |
| `records` | `polars.DataFrame` | 第一行是开始时的状态，之后每抽取 `record_every` 次改变一行：`drawn`、`attempted` 和 `accepted`（int64，到这时为止的改变次数）、`energy`（float64，eV），以及 `n_<element>`（int64，可以改变的原子中每种元素的原子数）；设了 `fractions` 时还有 `mu_<element>`（float64，eV） |
| `drawn`、`attempted`、`accepted` | int64 | 抽取的改变次数、其中计算过能量变化的次数，以及接受的次数 |
| `acceptance` | float64 | `accepted` 除以 `attempted` |
| `temperature` | float64 | 温度，单位 K |
| `chemical_potentials` | str 到 float64 的字典 | 给定的化学势，单位 eV |
| `fractions` | str 到 float64 的字典 | `equilibration` 之后，每种元素在可以改变的原子中的平均原子分数 |
| `fraction_errors` | str 到 float64 的字典 | 它们的标准误差，由记录的十个连续分块得到；记录不到十条时为 NaN |
| `measured_chemical_potentials` | str 到 float64 的字典，或 `None` | 设了 `fractions` 时，每种元素在平均原子分数处的化学势，单位 eV。没有约束的元素保持给定的值 |
| `chemical_potential_errors` | str 到 float64 的字典，或 `None` | 它们的标准误差，单位 eV；没有约束的元素为 0 |

`system` 中原子的位置和其他列保持不变。体系有 `type` 和 `mass` 列时，改变了的原子采用新元素的值。原来没有原子的元素，采用最小的空闲 type 和它的标准质量。速度会按新的质量调整。原体系中每个原子的力、能量和维里会被去掉。

## 错误 { #errors }

`semi_grand_monte_carlo` 在下面几种情况会抛出 `InvalidParameter`：

- 参数超出允许的范围，或者 `fractions` 和 `stiffness` 只给了一个；
- `chemical_potentials` 中的每种元素都设了原子分数，或者这些原子分数之和大于 1；
- 势函数不是 EAM、NEP 或 MIRAP，例如是 `Overlay`，或者缺少其中某种元素；
- EAM 是平均原子势，或者 MIRAP 模型有消息层或成分专家，或是磁性模型；
- 没有可以改变的原子，或者同一种元素的原子有几种质量或几种 type。

体系没有元素时，它抛出 `MissingProperty`；能量不是有限的数时，抛出 `CalculationFailed`；计算被取消时，抛出 `Cancelled`。

参数超出允许的范围时，`ChangeElements` 会抛出 `InvalidParameter`。使用上面那些势函数，或者 [`ChangeElements` 不能一起使用的功能](#changes-in-molecular-dynamics)时，`run` 和 `iterate` 会抛出该异常。

## 方法 { #the-method }

**一次改变。** MDAPY 先从可以改变的原子中抽一个，再从其他元素中抽一种，概率都相等。然后按 [Metropolis 等 (1953)](../reference/references.md#metropolis1953) 的规则，以概率 $\min(1, \exp(-\Delta W / k_\mathrm{B} T))$ 接受这次改变，其中

$$
W = U - \sum_X \left(\mu_X + \tfrac{3}{2} k_\mathrm{B} T \ln m_X\right) n_X
  + \sum_X N \kappa \left(\frac{n_X}{N} - x_X\right)^2 .
$$

$U$ 是势能，$n_X$ 是元素 $X$ 的原子数，$m_X$ 是它的质量。最后一个求和只包括 `fractions` 中的元素，$x_X$ 是它们的目标。

**同时做很多改变。** 一批中的每次改变，都占用它的原子和截断半径内的全部近邻。如果一次改变要占用的原子已经被更早的改变占用，它就被丢弃。余下的改变，能量变化互不影响，所以由各线程同时计算。化学势和约束则取决于各元素的原子数，每接受一次改变，这些数就会变。因此 MDAPY 按顺序逐个决定，每次都用当时的原子数。这时能量已经算好，所以几乎不增加开销。势函数在 GPU 上时，由 GPU 算出能量，再由 CPU 逐个决定。哪些改变被丢弃，只取决于抽取的结果和位置，与元素无关。所以无论有没有约束，每一步都保持正确的分布。

**测得的化学势。** 平衡时，约束与自由能的斜率相抵。平均原子分数 $\langle x \rangle$ 处的化学势是 $\mu - 2 \kappa (\langle x \rangle - x_0)$。

**速度。** 质量改变时，MDAPY 把所有 $\sqrt{m_i}\, v_i$ 组成的向量转动一个最小的角度，使原来各原子共同运动的方向转到新的方向。转动不改变动能，也不改变平衡时的分布。如果有固定的原子，动量本来就不守恒，这时每个原子保持自己的动能。

!!! quote "请引用"
    [Metropolis 等 (1953)](../reference/references.md#metropolis1953)；约束原子分数，或者在分子动力学中改变元素时，还有 [Sadigh 等 (2012)](../reference/references.md#sadigh2012)。

<!-- translated from 74d033a9bfbf -->
