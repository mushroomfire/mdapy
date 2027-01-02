# 空位的动力学蒙特卡洛

<p class="runs-on" markdown>**运行环境** CPU，单线程 · 拟合也可以用 [GPU](gpu.md)，使用任何计算器</p>

固态合金里的原子大多借助空位换位置。短程有序的形成、析出相的长大，以及合金在几秒到几年里的时效，都靠这个过程。`vacancy_monte_carlo` 在晶格上模拟它：一个空位在合金里一次一次地跳，每次跳跃按速率抽取，时间则按空位等了多久往前推进。十亿次跳跃只需要几分钟。

[蒙特卡洛（MC）交换原子](swap-monte-carlo.md)能得到同一合金的平衡态，但没有时间。[不限于晶格的动力学蒙特卡洛](kinetic-monte-carlo.md)用势函数计算每次跳跃的势垒，不需要晶格，不过只能走几千次跳跃，而不是几十亿次。

势垒来自 `VacancyJumpModel`。得到它有两种办法：

- `fit_vacancy_jumps` 用任意势函数计算一批势垒，再拟合出模型。
- `VacancyJumpModel(...)` 直接使用[已知的能量](#given-energies)，例如论文里的数值。

第一个例子模拟铜里的镍原子怎样聚集。先为含四分之一镍的随机合金拟合模型：

```python
import numpy as np
from mdapy.analysis import WarrenCowley
from mdapy.build import add_vacancies, build_crystal, random_alloy
from mdapy.calculators import EAM
from mdapy.simulation.monte_carlo import fit_vacancy_jumps, vacancy_monte_carlo
from mdapy.visualization import plot

potential = EAM.zhou(["Cu", "Ni"])
crystal = build_crystal("fcc", 3.59, elements="Cu", repeat=(12, 12, 12))
alloy = random_alloy(crystal, {"Cu": 0.75, "Ni": 0.25}, seed=1)

model = fit_vacancy_jumps(alloy, potential, temperature=600.0, jumps=60, parallel=2)
model.fit.error, model.fit.spread  # 0.023 eV 和 0.099 eV
```

拟合时，MDAPY 在一些原子排布各不相同的小晶体里，用[微动弹性带](neb.md)计算 60 次跳跃的势垒。这些势垒的离散度是 0.099 eV，而模型预测没见过的势垒时，误差是 0.023 eV。这里只用 60 次跳跃，是为了让例子短一些。做自己的研究时请用默认的 300 次。

接着去掉一个原子，让空位在 600 K 跳一百万次：

```python
start = add_vacancies(alloy, atoms=[0])
model.barrier(start)  # 十二个近邻的势垒，从 0.56 eV 到 0.80 eV

result = vacancy_monte_carlo(
    start, model, temperature=600.0, jumps=1_000_000, vacancy_concentration=1e-8
)
result.time  # 21 s
result.records  # 跳跃次数、时间、能量和每种元素的跳跃次数，共 101 行
result.system  # 原子现在的位置
```

时间以秒为单位，与 `vacancy_concentration` 成反比，所以[这个数](#time)和势垒一样重要。

镍会聚到镍的周围。镍周围镍的 [Warren–Cowley 参数](../analysis/warren-cowley.md)能看出这一点：在随机合金中它是 0，原子聚集时为负。也可以用上一次模拟的结果代替体系传入，从那里接着走。下面每一段模拟的长度都是前一段的三倍：

```python
order = WarrenCowley(num_neighbors=12)

with plot.style():
    fig, ax = plot.figure("single", 70)
    for temperature in (500.0, 600.0, 800.0):
        state, times, around = start, [], []
        for jumps in 10_000 * 3 ** np.arange(6):
            state = vacancy_monte_carlo(
                state,
                model,
                temperature=temperature,
                jumps=int(jumps),
                vacancy_concentration=1e-8,
            )
            times.append(state.time)
            around.append(order.compute(state.system)["Ni", "Ni"])
        ax.plot(times, around, "o-", label=f"{temperature:.0f} K")
    ax.set_xscale("log")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Warren–Cowley α of Ni around Ni")
    ax.legend()
    plot.save(fig, "images/vacancy-clustering", formats=("png",))
```

![镍在铜中随时间聚集](images/vacancy-clustering.png)

*6911 个原子的 Cu<sub>75</sub>Ni<sub>25</sub> 在三个温度下，镍的第一近邻壳层中镍的 Warren–Cowley 参数随时间的变化，空位浓度为每个格点 10<sup>−8</sup>。温度越高，变化越早。数据点的起伏来自单个小盒子的统计误差。*

## 时间 { #time }

盒子里有一个空位，这比同样大小的真实合金里的空位多得多。所以 MDAPY 会把行走的时间换算成你给定的空位浓度下合金的时间。怎样给这个浓度，取决于合金：

- **浓合金。** 不设 `matrix`。这时 `vacancy_concentration` 是整个合金每个格点的空位数。如果这个数来自测量、淬火或辐照，也用这种方式。
- **稀合金。** 用 `matrix` 指明主要元素。这时 `vacancy_concentration` 是这种纯元素每个格点的空位数。平衡时它等于 $\exp(S_f / k_\mathrm{B}) \exp(-E_f / k_\mathrm{B} T)$，其中 $E_f$ 是[空位形成能](../properties/defect-energies.md)，$S_f$ 是形成熵。行走的大部分时间里，空位往往停在溶质原子和析出相旁边。MDAPY 考虑了这一点：只有当模型的所有近邻壳层里都是基体原子时，空位停留的时间才计入。这样，时间既不随盒子的大小改变，也不受溶质束缚空位强弱的影响。

平衡空位浓度的误差很少能小于十倍，时间也就有同样大的不确定度。

## 已知的能量 { #given-energies }

论文常常列出晶格上原子对的能量，`VacancyJumpModel` 可以直接使用它们。下面的例子用 [Clouet 等 (2004)](../reference/references.md#clouet2004) 给铝中的钪定出的能量，温度为 873 K：

```python
from mdapy.analysis import ClusterAnalysis
from mdapy.simulation.monte_carlo import VacancyJumpModel
from mdapy.visualization import render

T = 873.0
energies = VacancyJumpModel(
    "fcc",
    ["Al", "Sc"],
    # eV，第一和第二近邻壳层
    pairs={
        ("Al", "Al"): [-0.560, 0.0],
        ("Al", "Sc"): [-0.759 + 21.0e-6 * T, 0.113 - 33.4e-6 * T],
        ("Sc", "Sc"): [-0.650, 0.0],
    },
    vacancy_pairs={"Al": [-0.222, 0.0], "Sc": [-0.757, 0.0]},
    saddles={"Al": -8.219, "Sc": -9.434},  # eV
    prefactors={"Al": 136.0, "Sc": 4000.0},  # THz
)
crystal = build_crystal("fcc", 4.05, elements="Al", repeat=(16, 16, 16))
solution = random_alloy(crystal, {"Al": 0.97, "Sc": 0.03}, seed=1)

aged = vacancy_monte_carlo(
    add_vacancies(solution, atoms=[0]),
    energies,
    temperature=T,
    jumps=100_000_000,
    vacancy_concentration=1e-4,
    matrix="Al",
    save_every=10_000_000,
)
aged.time  # 1.2e-4 s
aged.records["matrix_share"][-1]  # 2e-5：空位几乎一直在钪附近

clusters = ClusterAnalysis(cutoff=4.3)  # 到第二近邻壳层
for state in aged.states:
    sizes = clusters.compute(state.filter(element="Sc")).sizes
    sizes[0], (sizes > 10).sum()  # 从 13 个原子、7 个团簇到 73 个原子、12 个团簇

for name, system in (("start", solution), ("aged", aged.system)):
    atoms = system.filter(element="Sc")
    found = clusters.compute(atoms)
    render(
        atoms.with_columns(size=found.sizes[found.cluster]),
        f"images/vacancy-{name}.png",
        color="size",
        value_range=(1, 60),
        radius=1.4,
        width=560,
        height=560,
        legend="atoms in the cluster",
    )
```

![开始时铝中的钪](images/vacancy-start.png){ width="49%" }
![一亿次跳跃后的含钪析出相](images/vacancy-aged.png){ width="49%" }

*含 3 % 钪的 16 384 个格点中的钪原子，左图是开始时，右图是一亿次跳跃之后。颜色表示同一团簇中钪原子的数目，铝原子没有画出。*

析出相具有 Al<sub>3</sub>Sc 的有序结构，其中钪原子互为第二近邻。这样的状态可以接着交给 MDAPY 的其他函数：用[原子探针层析](../analysis/atom-probe.md)看实验会测到什么，或者计算[全散射](../analysis/total-scattering.md)。

能量有两种给法：

- 用 `saddles` 时，势垒等于跳跃原子在两个格点之间的能量，减去跳跃之前这个原子和空位参与的所有原子对的能量。
- 用 `barriers` 时，势垒等于该元素的一个常数，加上能量变化的一半。

## hcp 晶格的合金 { #hcp }

镁、钛、锆、钴的合金用法相同。这时一个原子有两种最近邻：六个在它的基面内，六个在基面外。两种跳跃的势垒不同，所以模型对每种元素给出两个数：

```python
crystal = build_crystal("hcp", 2.93, c=4.78, elements="Ti", repeat=(8, 8, 5))
titanium = random_alloy(crystal, {"Ti": 0.85, "Al": 0.15}, seed=1)
hexagonal = fit_vacancy_jumps(
    titanium, EAM.zhou(["Ti", "Al"]), temperature=800.0, jumps=60, parallel=2
)
hexagonal.fit.error  # 0.030 eV
hexagonal.barriers  # 基面内和基面外：Ti 0.76 和 0.80 eV，Al 0.45 和 0.46 eV
```

c/a 取自 `alloy`，可以在 1.5 到 1.95 之间，锌和镉也在这个范围内。

近邻间距随 c/a 改变，所以这里的近邻壳层需要另外定义：一个壳层由对称性相同的近邻组成。这样，无论 c/a 是多少，壳层的编号和含义都不变。表中的距离是理想 c/a（1.633）时的数值：

| 壳层 | 近邻数 | 位置 | 距离 |
|---|---|---|---|
| 1 | 6 | 基面内 | *a* |
| 2 | 6 | 上下相邻的两层 | *a* |
| 3 | 6 | 上下相邻的两层 | 1.41 *a* |
| 4 | 2 | 沿 c 方向 | 1.63 *a* |
| 5 | 6 | 基面内 | 1.73 *a* |
| 6 | 12 | 上下相邻的两层 | 1.73 *a* |

!!! warning "拟合得好，不等于势函数正确"
    用这个势函数时，钛中的铝原子会聚在一起，空位的行走是这样，[直接用势函数交换原子](swap-monte-carlo.md)也是这样。真实的钛铝合金却会形成有序的 Ti<sub>3</sub>Al，其中铝原子彼此避开。研究时间之前，先检查势函数给出的有序结构对不对。

## 拟合模型 { #fitting }

拟合得好不好，取决于三件事：

- **合金。** 传入的合金，成分和体积要与之后的模拟一致，hcp 合金的 c/a 也要一致。势垒在一批小晶体里计算，它们的成分从纯的主要元素到其他元素含量加倍，所以模型也适用于溶质变多或变少的区域。超出这个范围的合金，或者另一个体积，模型都不适用。
- **温度。** 每两次跳跃中有一次，是在先用[蒙特卡洛交换原子](swap-monte-carlo.md)达到 `temperature` 下有序程度的晶体里计算的。这需要 EAM、NEP 或 MIRAP。用其他计算器时，所有晶体都是随机的。
- **误差。** 一定要看 `model.fit.error`。0.03 eV 的误差会让一个速率在 773 K 差 1.6 倍，在 300 K 差 3.2 倍。

下表列出用 300 次跳跃和默认的近邻壳层能达到的误差。势函数都是 `EAM.zhou`，只有 Al-Cu 和 Ni-Al 用的是 LAMMPS 自带的 EAM 文件。

| 合金 | 势垒的离散度 | 模型的误差 |
|---|---|---|
| Al，含 4 % Cu | 59 meV | 17 meV |
| Cu，含 25 % Ni | 96 meV | 19 meV |
| Ti，含 15 % Al，hcp | 177 meV | 18 meV |
| Fe，含 15 % Cr，bcc | 83 meV | 23 meV |
| Ti，含 10 % Al 和 10 % Zr，hcp | 186 meV | 48 meV |
| Ni，含 15 % Al | 233 meV | 62 meV |
| Cu，含 25 % Au | 173 meV | 80 meV |
| Cu，含 30 % Ni 和 20 % Au | 182 meV | 92 meV |
| Mg，含 10 % Al，hcp | 160 meV | 76 meV |
| W，含 30 % Ta，bcc | 309 meV | 99 meV |

在 Apple M5 上设 `parallel=2` 时，每个拟合用了半分钟到两分钟。元素的原子大小相差越大，误差越大。如果误差对你的问题来说太大，增加跳跃次数帮助不大。可以缩小成分范围，或者改用[不限于晶格的方法](kinetic-monte-carlo.md)。

把模型写入文件，以后再读回来，就只需要拟合一次：

```python
model.write("cuni.json")
model = VacancyJumpModel.read("cuni.json")
```

## 长时间的模拟 { #long-runs }

- **用时。** 在 Apple M5 上，稀合金每秒走 1000 万到 3000 万次跳跃，浓合金每秒 300 万到 600 万次。hcp 用六个壳层时，速度约为一半。盒子变大时只会稍慢一点。一个空位只能一次接一次地跳，所以更多线程或 GPU 都不能让行走变快。想改善统计，可以用不同的种子同时运行几个模拟。
- **中断的模拟。** 设 `restart="run.restart"` 后，每次记录时都会保存当时的状态。续算时用 `vacancy_monte_carlo(VacancyMonteCarloResult.read("run.restart"), model, ...)`。
- **种子。** 用同一个 `seed` 接着走，得到的跳跃与一次走完的长模拟相同。

## 空位来回跳的时候 { #basins }

温度低时，空位可能被困在几个格点之间。例如在含铝的镍中，空位会与同一个铝原子交换位置几百万次，其间什么也没有发生。设 `basins=True` 后，这样的一整段停留只算一步：

```python
crystal = build_crystal("fcc", 3.55, elements="Ni", repeat=(12, 12, 12))
nickel = random_alloy(crystal, {"Ni": 0.85, "Al": 0.15}, seed=1)
trapping = fit_vacancy_jumps(
    nickel, EAM.zhou(["Ni", "Al"]), temperature=400.0, jumps=60, parallel=2
)
skipping = vacancy_monte_carlo(
    add_vacancies(nickel, atoms=[0]),
    trapping,
    temperature=400.0,
    jumps=200_000,
    vacancy_concentration=1e-8,
    basins=True,
)
made = skipping.records.select("jumps_Ni", "jumps_Al").row(-1)
sum(made)  # 200 000 步中有 4700 万次跳跃，计算用时 0.7 s
```

这时 `jumps` 计的是步数。一步可以是一次普通的跳跃，也可以是在至多八个状态之间的一段停留，再加上结束它的那次跳跃。`jumps_Ni` 和 `jumps_Al` 计入所有跳跃，其中跳过的部分取期望值。

这样做不一定更快。下表是在 Apple M5 上跳跃的速度变为原来的多少倍，其中 Ni-Al 取最初的一千万次跳跃：

| 合金，开始时随机分布 | 300 K | 400 K | 500 K |
|---|---|---|---|
| Ni，15 % Al | 10<sup>5</sup> 到 10<sup>7</sup> 倍 | 850 到 60 000 倍 | 2 到 1300 倍 |
| Al，3 % Sc | 3 到 5 倍 | 0.8 倍 | 0.6 倍 |
| Al，0.5 % Sc；Cu，25 % Ni；Fe，15 % Cr | 0.5 到 0.8 倍 | 0.5 到 0.9 倍 | 0.7 到 0.9 倍 |
| Al，2 % Cu | 1.0 倍 | 1.0 倍 | 1.0 倍 |

- **适合使用的情况。** 不设它时跳跃很多，时间和能量却几乎不变。Ni-Al 的前一百万次跳跃往往就是这样。
- **不必使用的情况。** 普通的扩散。如果一步只代替几次跳跃，它的计算量比这几次跳跃还大。如果没有哪次跳跃占到总速率的一半，就什么也不跳过，速度也不受影响。
- **有序化会消除许多陷阱。** 所以 Ni-Al 的加速会在模拟中逐渐变小。走过 50 万步之后，300 K 时快 34 倍，400 K 时快 8 倍，500 K 时快 3 倍，这是六个晶体的平均。在 500 K 下经过 8000 万次跳跃后，一半的晶体中只快 1.3 到 1.5 倍。如果不需要从随机合金开始的历史，可以先让合金在较高的温度下时效，或者从[蒙特卡洛交换](swap-monte-carlo.md)得到的结构开始。

每条出路的概率是精确的，对于每条出路，平均时间和平均跳跃次数也是精确的。只有单次停留的时间涨落是近似的，它不影响对许多次停留的平均。结果中的状态和能量都取自一步结束之后，所以看不到空位在陷阱里面时的样子。比较打开和不打开这个选项的两次模拟时，要取相同的时间，而不是相同的跳跃次数，因为停留中跳过的跳跃是按期望值计入的，不是某一次行走的实际次数。

## 晶格没有包含什么 { #limits }

- 只有空位。间隙原子、空位对，以及晶界这样的空位阱都不存在。对于辐照，这只是一半的图像。辐照产生的空洞和位错环可以用[团簇动力学](cluster-dynamics.md)计算。
- 晶格是刚性的。拟合的能量包含了原子周围的弛豫，但不包含析出相在较远处引起的应变，也不包含晶体结构的改变。例如含铜的铝，可以模拟早期的团簇，但不能模拟片状的 θ′ 相。
- 尝试频率是常数，所有时间都与它成反比。默认的 10 THz 是金属中常见的数值，[`vineyard_rate`](transition-rates.md) 可以用你的势函数算出来。
- 温度低时，时间可能前进得很慢。安排长模拟之前，先看看时间走了多远，并试一试 [`basins=True`](#basins)。

!!! warning "时间还没有与实验比较过"
    行走已经与精确解比较过：纯晶体的关联因子、溶质只改变近旁跳跃时的解析公式、hcp 晶体中的一个溶质，以及 Metropolis 抽样的平均值。实验测得的或文献发表的动力学过程，还没有重现过任何一个。用上面 Clouet 等的能量，铝的自扩散系数与论文中的数值相差不到 1 %，钪和锆的扩散系数却是论文拟合这些能量时所用数值的 1.8 到 2.1 倍，原因还不清楚。

## 参数 { #parameters }

`vacancy_monte_carlo(system, model, *, temperature, jumps, vacancy_concentration, matrix=None, record_every=None, save_every=None, basins=False, seed=0, restart=None, log=None, progress=None, cancel=None)`：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` 或 `VacancyMonteCarloResult` | | | fcc、bcc 或 hcp 晶体，有 `element` 列，恰好有一个空的格点，可以用 [`add_vacancies`](../structures/build/defects.md) 得到。晶体在所有方向上都是周期性的，可以转动过，也可以弛豫过。也可以传入一次模拟的结果，从那里接着走 |
| `model` | `VacancyJumpModel` | | | 势垒 |
| `temperature` | float64 | | K | 温度，正数 |
| `jumps` | int64 | | | 空位跳跃的次数，设了 `basins` 时是步数 |
| `vacancy_concentration` | float64 | | | 每个格点的空位数，在 0 和 1 之间：[基体的或合金的](#time) |
| `matrix` | str | `None` | | 稀合金的主要元素 |
| `record_every` | int64 | `None` | | 两次记录之间的跳跃次数，默认为 `jumps` 的百分之一 |
| `save_every` | int64 | `None` | | 在 `states` 中保存的两个状态之间的跳跃次数，默认不保存 |
| `basins` | bool | `False` | | 空位[来回跳](#basins)的整段停留只算一步 |
| `seed` | int64 | 0 | | 随机数的种子，不能为负 |
| `restart` | str 或路径 | `None` | | 每次记录时保存模拟状态的文件 |
| `log` | str、路径或流 | `None` | | 每次记录写入的文件或流，文件会被覆盖 |
| `progress` | 可调用对象 | `None` | | 以 `progress(done, total)` 的形式调用，参数是跳跃次数 |
| `cancel` | `CancelToken` | `None` | | 停止模拟，模拟随即抛出 `Cancelled` |

`fit_vacancy_jumps(alloy, calculator, *, temperature, shells=3, jumps=None, prefactor=10.0, seed=0, parallel=1, log=None)`：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `alloy` | `System` | | | 合金的 fcc、bcc 或 hcp 晶体，在所有方向上都是周期性的。起作用的是元素、成分、体积和 c/a，与大小无关 |
| `calculator` | `Calculator` | | | 势函数 |
| `temperature` | float64 | | K | 每两个晶体中有一个具有这个温度下的有序程度 |
| `shells` | int32 | `None` | | 计入原子的近邻壳层数：1 到 5，默认 3；hcp 有[自己的壳层](#hcp)，2 到 6，默认 6 |
| `jumps` | int64 | `None` | | 跳跃次数，两种元素时默认 300，每多一种元素再加 300 |
| `prefactor` | float64 或 dict | 10.0 | THz | 尝试频率，可以共用一个，也可以每种元素一个；hcp 还可以每种元素两个 |
| `seed` | int64 | 0 | | 抽取的种子，不能为负 |
| `parallel` | int32 | 1 | | 同时计算的跳跃数，每个用一个线程 |
| `log` | str、路径或流 | `None` | | 每次跳跃写入一行的文件或流 |

`VacancyJumpModel(lattice, elements, *, pairs, vacancy_pairs, saddles=None, barriers=None, prefactors=10.0)`：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `lattice` | `"fcc"`、`"bcc"` 或 `"hcp"` | | | 晶格 |
| `elements` | str 的序列 | | | 元素 |
| `pairs` | (str, str) 到 (S,) float64 的 dict | | eV | 一对原子在 1 到 5 个近邻壳层中的能量，hcp 是[自己的](#hcp) 2 到 6 个壳层，成键时为负；每两种元素都要给，每种元素与自身也要给 |
| `vacancy_pairs` | str 到 (S,) float64 的 dict | | eV | 原子与空位之间的能量，形式相同 |
| `saddles` | str 到 float64 的 dict | `None` | eV | 每种元素的原子在两个格点之间时的能量；hcp 给一个数，或者基面内和基面外两个数 |
| `barriers` | str 到 float64 的 dict | `None` | eV | 代替 `saddles`：能量不变时跳跃的势垒；hcp 给一个数或两个数 |
| `prefactors` | float64 或 dict | 10.0 | THz | 尝试频率，可以共用一个，也可以每种元素一个；hcp 还可以每种元素两个 |

它的方法有 `barrier(system)`，返回空位所有近邻的势垒，以及 `write(path)` 和 `read(path)`。

## 结果 { #results }

`vacancy_monte_carlo` 返回 `VacancyMonteCarloResult`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `system` | `System` | | 结束时的原子，顺序与开始时相同。`displacements` 列是 (N, 3) float64，单位 Å，表示每个原子移动了多远，没有卷回盒内 |
| `states` | `System` 的元组 | | 每 `save_every` 次跳跃之后的原子 |
| `records` | `polars.DataFrame` | | `jumps`（int64）、`time_s`（float64，s）、`energy`（float64，eV，原子对的能量，开始时为 0），设了 `matrix` 时还有 `matrix_share`（float64，空位周围只有基体原子的时间所占的比例），以及 `jumps_Cu` 等（float64），即每种元素的跳跃次数，设了 `basins` 时，跳过的部分取期望值 |
| `jumps` | int64 | | 跳跃次数，设了 `basins` 时是步数，包括之前的模拟 |
| `time` | float64 | s | 时间，包括之前的模拟 |
| `raised` | float64 | | 势垒被提高到至少 0.02 eV 的跳跃所占的比例。如果超过百分之几，例如用上面的 Cu-Au 势函数时，就不要相信算出的时间 |

`model.fit` 是 `VacancyJumpFit`；用已知能量构造的模型，它是 `None`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `error` | float64 | eV | 没有参与拟合的势垒的均方根误差 |
| `spread` | float64 | eV | 势垒的标准差 |
| `unconverged` | int64 | | 因弹性带没有收敛而舍去的跳跃数 |
| `moved` | int64 | | 因有原子离开格点而舍去的跳跃数 |
| `bands` | `polars.DataFrame` | | 每次跳跃的 `element`、`barrier`、`reverse` 和 `fitted`（float64，eV） |

## 错误 { #errors }

遇到下面几种情况，`vacancy_monte_carlo` 和 `model.barrier` 会抛出 `InvalidParameter`：

- 参数超出范围；
- 原子不是一整块该晶格的晶体，例如有自由表面、有间隙原子，或者某个原子离格点的距离超过近邻间距的四分之一；
- 没有空的格点，或者不止一个；
- 盒子太小，一次跳跃会碰到自己的周期镜像。用三个近邻壳层时，fcc 盒子每条边至少要有 4 个立方晶胞；用六个壳层时，hcp 盒子要有 6 × 6 × 4 个晶胞；
- hcp 晶体的 c/a 小于 1.5 或大于 1.95；
- 合金中有模型里没有的元素；
- 没有一个格点的周围只有 `matrix` 的原子。这时不要设 `matrix`。

合金只有一种元素或者是别的晶格时，`fit_vacancy_jumps` 抛出 `InvalidParameter`；舍去的跳跃超过一半时，抛出 `CalculationFailed`。没有元素信息时，两个函数都抛出 `MissingProperty`。

## 方法 { #the-method }

**跳跃的势垒。** 元素 $\alpha$ 的原子跳跃时，越过的势垒是

$$E = Q_\alpha + \sum_{o, \beta} u_{\alpha\beta}^{o}\, n_\beta^{o} + \tfrac{1}{2} \Delta E.$$

$\Delta E$ 是所有原子对能量的变化，每个近邻壳层有各自的能量。第二项描述跳跃周围的原子怎样抬高或降低鞍点。$n_\beta^{o}$ 是一组格点上元素 $\beta$ 的原子数，同一组的格点到跳跃两端的近邻壳层相同，不分先后。在 hcp 中，基面内和基面外的跳跃有各自的 $Q$ 和 $u$。因此，前两项对正向和反向的跳跃相同，只有 $\Delta E$ 改变符号。每种元素用一个尝试频率，两个速率之比就正好符合两个状态的能量。这样的行走严格满足细致平衡，会到达这些原子对能量所决定的平衡态。

如果一次跳跃或它的反向跳跃的势垒会低于 0.02 eV，就把两者提高同样的数值。`raised` 表示这种情况有多常见。

**拟合。** 每次跳跃的两端都在固定体积下弛豫，再用带爬坡像点的弹性带找鞍点。在 bcc 晶体中，路径中间常常有一个浅的极小值，所以用 6 个像点不收敛的弹性带，会用 15 个像点重新计算。原子对的能量由两端的能量差得到，其余的数由鞍点得到。估计误差时，留出五分之一的跳跃，预测它们再作比较，这样轮流做五次。这些原子对的能量只是势垒模型的一部分，不能用来计算相图。

**行走。** 设所有近邻的速率为 $k_d$，MDAPY 以概率 $k_d / \sum k$ 抽取一次跳跃，再抽取平均值为 $1 / \sum k$ 的等待时间，做法与 [Bortz 等 (1975)](../reference/references.md#bortz1975) 相同。空位在主要元素的原子之间移动时，任何格点的周围都不变。MDAPY 保存这些格点的速率，空位回来时就接着用。

**盆地。** 设 `basins=True` 时，如果某个状态中有一次跳跃的速率至少占总速率的一半，就从这个状态开始建立一个集合。只要最可能的出路至少占全部离开概率的一半，它通向的状态就加入集合，最多八个状态。这些状态之间的跳跃构成一棵树，树上的行走是一条吸收马尔可夫链。求解它的方程只用到正数的加、乘、除，所以速率相差三十个数量级时，结果仍然准确。一个随机数决定出路。对于这条出路，每个状态的停留时间取平均值，再一起乘以同一个 $-\ln u$，其中 $u$ 是另一个 0 到 1 之间的随机数。[不用晶格的行走](kinetic-monte-carlo.md#basins)也用这一类马尔可夫链处理盆地。

**时间。** 设空位在基体格点上停留了 $\Delta t$，这样的格点有 $N_A$ 个，那么合金的时间前进 $\Delta t / (N_A c_A)$，其中 $c_A$ 是纯基体中的空位浓度。Clouet 等 (2004) 用同样的方法计时，但只看第一近邻壳层。MDAPY 计入模型的所有近邻壳层，并且在每次跳跃时更新 $N_A$。不设 `matrix` 时，$N$ 个格点的合金前进 $\Delta t / (N c)$。

!!! quote "请引用"
    [Bortz 等 (1975)](../reference/references.md#bortz1975)；用到稀合金的时间时，再引用 [Clouet 等 (2004)](../reference/references.md#clouet2004)。

<!-- translated from cf34ceb45fbb -->
