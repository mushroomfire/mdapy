# 辐照缺陷的对象动力学蒙特卡洛

<p class="runs-on" markdown>**运行环境** CPU，每次独立运行用一个线程</p>

高速粒子会在晶体中留下成群的空位和间隙原子。分子动力学能看到这些缺陷在几皮秒里怎样形成，而之后的过程要持续几微秒到几小时：缺陷扩散、复合、聚集成团簇，或者到达表面。`object_monte_carlo` 计算的就是这段过程。它不管原子，只记录每个空位、间隙原子和团簇的位置，让它们扩散，直到其中两个相遇。

当缺陷的**位置**重要时，就用这个函数：

- 级联碰撞的缺陷有多少能留下来，留在哪些团簇中；
- 电子辐照造成的损伤在哪些温度下通过退火消失；
- 薄膜的表面怎样改变损伤。

[`cluster_dynamics`](cluster-dynamics.md) 用同样的输入描述同样的团簇，但只知道它们的平均浓度。它只需几秒就能算完 100 dpa 的剂量、若干年的时间。而逐个记录对象时，边长 80 nm 的盒子算到 0.01 dpa 需要半分钟，并且盒子里要有足够多的对象，结果才有意义。因此，要计算空洞在多年里的长大、缺陷很少的高温情形，或者所有缺陷产生时就相距很远的情形，请用 `cluster_dynamics`。两者也可以配合使用：先用 `object_monte_carlo` 计算[级联碰撞留下什么](#from-a-cascade-to-cluster-dynamics)，再由 `cluster_dynamics` 接着算。

这里的时间以**秒**为单位，剂量以**每个原子的平均离位次数（dpa）**为单位。团簇和过程的各个阶段用 `DefectClusters` 和 `Stage` 描述，见[它们的参数表](cluster-dynamics.md#parameters)。

## 级联碰撞留下什么 { #what-is-left-of-a-cascade }

下面的例子在 350 K 下，对一种类似铁的金属中含 50 对缺陷的一次级联碰撞做退火。不超过四个空位或三个间隙原子的团簇能够移动。更大的空位团簇是球形空洞，更大的间隙原子团簇是平的位错环，两者都停在原处：

```python
import numpy as np
from mdapy.simulation.monte_carlo import DamageEvents, object_monte_carlo
from mdapy.simulation.rate_theory import (
    DefectClusters,
    Stage,
    capillary_law,
    cluster_dynamics,
    loop_law,
)

volume = 11.8  # 每个原子，Å³
vacancies = DefectClusters(
    energies=[2.07, 3.84, 5.54, 6.99],  # eV，含 1 到 4 个空位
    law=capillary_law(1.656, volume),  # 更大的团簇由 law 计算
    prefactors=82.0,  # Å²/ps
    barriers=[0.67, 0.62, 0.35, 0.48],  # eV，能移动的团簇
)
interstitials = DefectClusters(
    energies=[3.77, 6.74, 9.59, 11.72],
    law=loop_law(82.0, 0.29, 2.48, volume, core_radius=2.48),
    shape="loop",
    burgers=2.48,  # Å
    prefactors=82.0,
    barriers=[0.34, 0.42, 0.43],
)
crystal = {
    "volume": volume,
    "contact": 3.7,  # Å
    "recombination_distance": 6.5,  # Å
    "dislocation_density": 1e-6,  # 1/Å²，即每 m² 1e14
    "dislocation_efficiency": (1.0, 1.05),
}

random = np.random.default_rng(1)


def cascade():
    """50 vacancies in the middle of 50 interstitials: places in Å and sizes."""
    places = np.concatenate(
        [random.normal(scale=12, size=(50, 3)), random.normal(scale=30, size=(50, 3))]
    )
    return places, np.repeat([-1, 1], 50)


places, sizes = cascade()
run = object_monte_carlo(
    vacancies,
    interstitials,
    Stage(duration=100.0, temperature=350.0),  # 100 s，没有辐照
    box=(240.0, 240.0, 240.0),
    initial=(places + 120.0, sizes),
    times=np.geomspace(1e-10, 100.0, 49)[:-1],
    runs=20,
    **crystal,
)
run.recombined[:, -1].mean() / 50  # 0.61，复合的缺陷对所占的比例
run.density("vacancies", 2)[-1] * run.box.volume  # 留下 2.4 个空位团簇
```

大小带符号：n 表示 n 个间隙原子，−n 表示 n 个空位。一次级联碰撞由位置和大小这两个数组组成。这里的位置是随机抽取的，怎样从原子模拟中得到它们，见[下文](#a-cascade-from-molecular-dynamics)。

20 次运行的初始状态相同，之后各用不同的随机数。结果是这些运行的平均值，在 Apple M5 上总共需要 0.1 s。为了作图，结果还保存了第一次运行在每个时刻的位置。`system` 把它们变成可以绘制或写入文件的原子体系，`loops` 以圆环的形式返回位错环：

```python
from mdapy.visualization import plot, render, write_png

pictures = []
for index in (0, 20, 49):
    system = run.system(index)
    loop = (system["type"] == 2) & (system["size"] > 1)
    picture = render(
        system,
        atoms=~loop,
        color=np.where(
            system["type"][:, None] == 1, (0.06, 0.4, 0.71), (0.83, 0.17, 0.28)
        ),
        radius=2.5 * system["radius"],
        lines=run.loops(index) or None,
        line_color="#d32b48",
        line_radius=1.5,
        box_radius=0.4,
        view=(1, 0.15, -0.1),
        width=500,
        height=500,
    )
    pictures.append(picture)
write_png("images/object-monte-carlo.png", np.hstack(pictures))
```

![一次级联碰撞的缺陷，分别在开始时、1 微秒后和 100 秒后](images/object-monte-carlo.png)

*350 K 下的一次级联碰撞，从左到右依次是开始时、1 µs 后和 100 s 后。空位和空洞为蓝色，间隙原子和位错环为红色，球的半径是缺陷半径的 2.5 倍。在最初的 1 µs 内移动的是间隙原子，它们有的复合，有的形成位错环，有的离开。空位的移动需要几秒，最后只剩下几个空洞和位错环。*

## 从级联碰撞到团簇动力学 { #from-a-cascade-to-cluster-dynamics }

单独对一次事件做退火后留下的缺陷，就是 [`cluster_dynamics`](cluster-dynamics.md) 需要的 `production`。方法 `production` 计算它，结果是每个离位原子留下的团簇数。退火过程中被位错吸收的缺陷已经逃出了级联碰撞区，所以也计算在内。这里对 20 次级联碰撞取平均：

```python
from dataclasses import replace

events = [cascade() for _ in range(20)]
left = [
    object_monte_carlo(
        vacancies,
        interstitials,
        Stage(20.0, 350.0),
        box=(800.0, 800.0, 800.0),
        initial=(places + 400.0, sizes),
        times=[],
        runs=10,
        seed=k,
        **crystal,
    ).production(displacements=50.0)
    for k, (places, sizes) in enumerate(events)
]


def mean(arrays):
    return sum(np.pad(a, (0, 28 - len(a))) for a in arrays) / len(arrays)


made_v, made_i = (mean(arrays) for arrays in zip(*left))
stage = Stage(30.0, 350.0, dose_rate=1e-6)  # 到 3e-5 dpa
field = cluster_dynamics(
    replace(vacancies, production=made_v),
    replace(interstitials, production=made_i),
    stage,
    **crystal,
)
field.density("vacancies", 2)[-1] * 1e24  # 每 cm³ 9.7e16 个空位团簇
```

退火要足够长，让空位也离开它们所在的级联碰撞区。在 350 K 下，这需要几秒。如果只退火 0.02 s，许多空位其实之后还会遇到同一次级联碰撞的团簇，却会被误算为自由的空位。

## 辐照 { #irradiation }

要辐照晶体，就用 `DamageEvents` 传入这些事件，并给 `Stage` 设置剂量率。这些事件会在随机的时刻和位置发生，每次都从列表中取一个，再按立方体的 24 种旋转之一转动。`displacements` 是一次事件相当于多少个离位原子：

```python
run = object_monte_carlo(
    vacancies,
    interstitials,
    stage,
    box=(1000.0, 1000.0, 1000.0),
    source=DamageEvents(events, displacements=50.0),
    **crystal,
)
run.density("vacancies", 2)[-1] * 1e24  # 每 cm³ 1.10e17 个
run.density_error("vacancies", 2)[-1] * 1e24  # 标准误差为 7e15
```

这与上面团簇动力学的结果接近。在我们的测试中，对级联碰撞造成的损伤，直到 1e-4 dpa，两种方法的结果相差 5 % 到 20 %。要做到这一点，必须先对级联碰撞做退火：如果两类缺陷都用 `production=[1.0]`，也就是每个缺陷都单独产生、彼此相距很远，`cluster_dynamics` 就只得到每 cm³ 1.6e16 个空位团簇，而且几乎没有位错环。

`source=None` 时，函数把 `production` 中的团簇逐个放在随机的位置上，与 `cluster_dynamics` 的做法相同。

## 薄膜 { #a-thin-film }

给出 `thickness` 后，盒子在 z 方向的两个面就是表面，会吸收每个到达表面的可移动缺陷。这时 `box` 只需要 x 和 y 方向的边长。这里在 673 K 下辐照 150 nm 厚的薄膜：

```python
film = object_monte_carlo(
    vacancies,
    interstitials,
    Stage(3.0, 673.0, dose_rate=1e-4),
    box=(500.0, 500.0),
    thickness=1500.0,
    source=DamageEvents(events, displacements=50.0),
    times=[],
    runs=8,
    **crystal,
)
depth = np.concatenate([table["z"] for table in film.final]) / 10  # nm，所有运行
size = np.concatenate([table["size"] for table in film.final])

with plot.style():
    fig, ax = plot.figure("single", 55)
    edges = np.linspace(0, 150, 16)
    cells = 8 * 50 * 50 * 10 * 1e-21  # cm³，八次运行中一层的总体积
    for label, here in (("voids", size < -1), ("loops", size > 1)):
        number, _ = np.histogram(depth[here], edges)
        ax.stairs(number / cells / 1e16, edges, baseline=None, label=label)
    ax.set(xlim=(0, 150), ylim=(0, None))
    ax.set_xlabel("Depth (nm)")
    ax.set_ylabel("Clusters (10$^{16}$ cm$^{-3}$)")
    ax.legend()
    plot.save(fig, "images/object-monte-carlo-film", formats=("png",))
```

![辐照后的薄膜中，空洞和位错环的数密度随深度的变化](images/object-monte-carlo-film.png)

*剂量达到 3e-4 dpa 后，薄膜中空洞和位错环的数密度随深度的变化。在离每个表面 10 nm 以内，位错环只有其他地方的一半，因为许多间隙原子还没有遇到别的间隙原子就到达了表面。*

表面和位错不放出缺陷。高温下热平衡空位变得重要，这时请用 `cluster_dynamics`，它考虑了这些空位。

## 电子辐照后的回复 { #the-recovery-after-an-electron-irradiation }

电子产生一个个孤立的缺陷对。之后加热金属时，每种缺陷在各自的温度下开始移动，损伤也就分阶段消失，这个过程叫回复（recovery）。这个例子放入 1500 对缺陷，每对相距 7 到 20 Å，每 5 分钟把温度提高 3 %：

```python
vacancy = random.random((1500, 3)) * 800.0
apart = random.normal(size=(1500, 3))
apart *= random.uniform(7, 20, (1500, 1)) / np.linalg.norm(apart, axis=1)[:, None]
temperatures = 80.0 * 1.03 ** np.arange(55)
anneal = object_monte_carlo(
    vacancies,
    interstitials,
    [Stage(300.0, temperature) for temperature in temperatures],
    box=(800.0, 800.0, 800.0),
    initial=(np.concatenate([vacancy, vacancy + apart]), np.repeat([-1, 1], 1500)),
    times=[],
    **(crystal | {"dislocation_density": 0.0}),
)
pairs = (anneal.counts @ np.abs(anneal.sizes)).mean(axis=0) / 3000
lost = -np.diff(pairs) / np.diff(temperatures, prepend=temperatures[0] / 1.03)

with plot.style():
    fig, (a, b) = plot.figure("double", 55, ncols=2)
    a.plot(temperatures, 100 * pairs[1:])
    a.set(xlim=(80, 400), ylim=(0, 100))
    a.set_xlabel("Temperature (K)")
    a.set_ylabel("Defects left (%)")
    b.plot(temperatures[1:], 100 * lost[1:])
    b.set(xlim=(80, 400), ylim=(0, None))
    b.set_xlabel("Temperature (K)")
    b.set_ylabel("Defects lost (% K$^{-1}$)")
    plot.save(fig, "images/object-monte-carlo-recovery", formats=("png",))
```

![留下的缺陷和消失的缺陷随温度的变化](images/object-monte-carlo-recovery.png)

*左：在每个温度停留 5 分钟后留下的缺陷。右：温度每升高 1 K 消失多少缺陷。各个峰的位置就是各种缺陷开始移动的温度。*

第一个峰在 115 K 附近，这时间隙原子回到自己原来的空位。逃脱的间隙原子在 130 K 附近遇到其他缺陷。两个和三个间隙原子组成的团簇在 170 K 附近移动，空位在 270 K 附近移动。[Martin-Bragado 等 (2013)](../reference/references.md#martin-bragado2013) 总结了电子辐照过的铁的实验结果：这几个阶段分别出现在 107.5 K、123 到 144 K、164 到 185 K 和 220 到 278 K。实验中在 520 到 550 K 还有一个阶段，超出了这个例子的温度范围。这些温度由势垒决定。峰的高低取决于缺陷对的间距，而这里的间距是假设的。

## 从分子动力学得到级联碰撞 { #a-cascade-from-molecular-dynamics }

对[级联碰撞](../examples/radiation-cascade.md)做 [Wigner–Seitz 分析](../analysis/wigner-seitz.md)，可以找到空的格点和含有多个原子的格点。每个多出的原子就是一个间隙原子。相互接触的缺陷会立刻形成团簇，所以不必事先分组：

<!-- skip-test -->
```python
from mdapy.analysis import WignerSeitz

# reference: 完整晶体；damaged: 级联碰撞之后的同一批原子
found = WignerSeitz(reference).compute(damaged)
count = np.bincount(found.site, minlength=len(reference))  # 每个格点的原子数
sites = np.repeat(np.arange(len(reference)), np.abs(count - 1))
event = reference["positions"][sites], np.where(count[sites] == 0, -1, 1)
```

如果级联碰撞区跨过盒子的周期性边界，请先把它移到盒子中间。一次事件的范围必须小于 `object_monte_carlo` 的盒子。

## 继续运行和查看进度 { #going-on-and-watching-a-run }

把以前的结果作为 `initial` 传入，就可以接着算，`box` 和 `runs` 必须相同。如果 `seed` 也相同，并且两次计算都保存了中断时刻的状态，那么接着算的结果与不中断的结果完全相同。新结果中的计数和时间重新从 0 开始。

`log` 为每个保存的时刻写一行：时间、剂量、温度，一个盒子中空位、间隙原子以及这两类团簇的数目，已复合的缺陷对数，事件数，以及从开始算起实际用去的秒数。

在 Apple M5 上，每个事件需要 0.2 到 0.6 µs。一个事件就是一个缺陷穿过它周围的空区域，到达这个区域的边缘。最耗时的是什么也遇不到的缺陷。因此，如果可移动的缺陷会游走好几秒，请给晶体加上位错或表面。如果从日志看到事件数急剧增加，原因通常是某种小团簇的势垒很低。

## 参数 { #parameters }

`mdapy.simulation.monte_carlo.object_monte_carlo(vacancies, interstitials, stages, *, volume, box, contact=0.0, recombination_distance=0.0, dislocation_density=0.0, dislocation_efficiency=(1.0, 1.0), thickness=None, source=None, initial=None, times=None, runs=4, seed=0, log=None, progress=None, cancel=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `vacancies`、`interstitials` | `DefectClusters` 或 `None` | | | 两类缺陷的团簇，[与 `cluster_dynamics` 相同](cluster-dynamics.md#parameters)。`None` 表示不考虑这一类 |
| `stages` | `Stage` 或由它们组成的序列 | | | 整个过程：各阶段的时长、温度和剂量率 |
| `volume` | float64 | | Å³ | 一个原子的体积 |
| `box` | 3 个 float64，给出 `thickness` 时为 2 个 | | Å | 周期性盒子的边长 |
| `contact` | float64 | 0.0 | Å | 两个对象的表面相距这么近时发生反应 |
| `recombination_distance` | float64 | 0.0 | Å | 空位和间隙原子相距这么近时会自发复合。它是异类对象之间反应距离的下限 |
| `dislocation_density` | float64 | 0.0 | 1/Å² | 单位体积内位错线的长度。位错没有具体位置，在任何地方都可能吸收可移动的对象。10¹⁴ m⁻² 即 1e-6 |
| `dislocation_efficiency` | (float64, float64) | (1.0, 1.0) | | 位错吸收空位和间隙原子的效率 |
| `thickness` | float64 或 `None` | `None` | Å | 薄膜在 z 方向的厚度，两个表面会吸收缺陷。`None` 表示 z 方向为周期性 |
| `source` | `DamageEvents` 或 `None` | `None` | | 损伤事件。`None` 表示使用团簇的 `production` |
| `initial` | dict、元组、`ObjectMonteCarloResult` 或 `None` | `None` | 每个原子，Å | 每次运行开始时的对象。可以是以带符号的大小为键、平均每个原子的对象数为值的字典，如 `{-1: 1e-5}`，位置随机；也可以是 (K, 3) 的位置和 (K,) 的带符号大小；还可以是以前的结果。`None` 表示完整晶体 |
| `times` | (T,) float64 或 `None` | `None` | s | 除开始时刻和每个阶段的终点外，还要保存哪些时刻的状态。`None` 表示每个阶段保存 60 个状态，与 `cluster_dynamics` 相同 |
| `runs` | int64 | 4 | | 独立运行的次数，每次运行用一个线程 |
| `seed` | int64 | 0 | | 随机数种子。种子相同，结果就相同，与线程数无关 |
| `log` | str、路径、流或 `None` | `None` | | 日志的输出位置，每个保存的时刻写一行 |
| `progress` | 可调用对象或 `None` | `None` | | 以 `progress(done, total)` 的形式调用 |
| `cancel` | `CancelToken` 或 `None` | `None` | | 取消计算，见[并行](../structures/parallelism.md) |

`DamageEvents(events, displacements)`

| 名称 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `events` | 由二元组组成的序列 | Å | 每次事件给出其中缺陷的 (K, 3) float64 位置和 (K,) 带符号大小。坐标轴与盒子的坐标轴一致 |
| `displacements` | float64 | | 计算剂量时，一次事件相当于多少个离位原子，例如由 NRT 公式得到 |

## 结果 { #results }

`object_monte_carlo` 返回 `ObjectMonteCarloResult`。R 是运行次数，T 是时刻数，C 是出现过的不同大小的个数。所有数目都是一个盒子中的数目。

| 名称 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `times`、`doses`、`temperatures` | (T,) float64 | s、dpa、K | 保存的时刻以及当时的剂量和温度，第一个是开始时刻 |
| `sizes` | (C,) int64 | | 大小，n 表示 n 个间隙原子，−n 表示 n 个空位 |
| `counts` | (R, T, C) int64 | | 每种大小的对象数 |
| `absorbed` | (R, T, C) int64 | | 从开始算起，被位错和表面吸收的每种大小的对象数 |
| `produced` | (R, T, 2) int64 | | 从开始算起，辐照产生的空位数和间隙原子数 |
| `recombined` | (R, T) int64 | | 从开始算起，复合的缺陷对数 |
| `events` | (R,) int64 | | 每次运行的步数 |
| `objects` | 由 T 个表组成的元组 | Å | 第一次运行在每个时刻的对象，各列为 `x`、`y`、`z` 和 `size`。如果某一类缺陷形成位错环，`normal_x`、`normal_y` 和 `normal_z` 给出每个位错环所在平面的法向，其他对象为 0 |
| `final` | 由 R 个表组成的元组 | Å | 每次运行结束时的对象 |
| `draws` | (R, 2) int64 | | 随机数的状态，用来接着算 |
| `box`、`vacancies`、`interstitials`、`volume` | | | 输入的参数 |

各方法的名称与 `cluster_dynamics` 结果的方法相同。`kind` 是 `"vacancies"` 或 `"interstitials"`，`minimum` 是计入的最小团簇：

| 方法 | 返回值 | 单位 |
|---|---|---|
| `density(kind, minimum=1)` | (T,) float64，单位体积内的团簇数，各次运行的平均值 | 1/Å³ |
| `density_error(kind, minimum=1)` | (T,) float64，它的标准误差，只有一次运行时为 NaN | 1/Å³ |
| `mean_radius(kind, minimum=2)` | (T,) float64，平均半径，没有团簇时为 NaN | Å |
| `swelling(minimum=2)` | (T,) float64，空洞体积与晶体体积之比 | |
| `distribution(kind, index=-1, bins=20)` | 两个 (B,) float64：半径，以及 `times[index]` 时刻单位体积内、半径每 Å 区间的团簇数 | Å、1/Å⁴ |
| `production(displacements)` | 两个数组：结束时平均每个离位原子留下多少个含 1、2、…个空位的团簇，以及含 1、2、…个间隙原子的团簇，被吸收的也计算在内 | |
| `system(index=-1)` | `System`，第一次运行的对象：`type` 为 1 表示空位，为 2 表示间隙原子；另有 `size` 和 `radius`，后者是同体积球的半径 | Å |
| `loops(index=-1)` | 由 (41, 3) float64 组成的元组，第一次运行中每个位错环的圆 | Å |

## 错误 { #errors }

参数超出上面各表的范围时，会抛出 `InvalidParameter`。下面几种情况也会：

- 盒子的某条周期性边长小于可移动团簇的半径与反应距离的一半之和的八倍；
- 一次事件的范围大于盒子，或者其中有的团簇大于 `largest` 或盒子允许的大小；
- 给出了 `source`，但没有一个阶段有剂量率；或者 `production` 留下的空位数和间隙原子数不同；
- `initial` 是以前的结果，但盒子或运行次数不同。

如果有团簇长得比 `largest` 更大、含有超过 100 000 个缺陷，或者超过盒子的四分之一，会抛出 `CalculationFailed`。错误信息会给出这次计算的上限。

如果辐照期间所有盒子中的对象加起来平均不到十个，MDAPY 会发出警告。这时结果主要由偶然性决定。请用更大的盒子或更多次运行，或者改用 `cluster_dynamics`。

## 这种方法没有考虑什么 { #what-the-method-leaves-out }

- **滑移的位错环。** 所有能移动的团簇都做三维扩散。在 bcc 金属中，间隙原子位错环会沿一条直线滑移。这里它们停在原处，所以算出的位错环过多。
- **弹性力。** 两个对象在相遇之前感觉不到对方。只能改变它们的反应距离。
- **溶质和气体。** 没有氦、氢和陷阱。可以改变势垒来描述陷阱。
- **反应距离以内的近距离缺陷对。** 它们立刻复合。要在回复过程中看到它们，缺陷对的间距必须大于 `recombination_distance`。

有些程序让缺陷以长度为 l 的跳跃移动。反应距离同为 R 时，这类程序中的吸收较少。如果距离取自这样的程序，请输入 R − 0.298 l。

## 方法 { #the-method }

半径、扩散系数、能量和发射速率都[与 `cluster_dynamics` 相同](cluster-dynamics.md#the-method)。两个对象的距离等于它们的半径与 `contact` 之和时，较大的吸收较小的。对位错环，这个距离从环的位错线算起。产物停在较大对象的位置，两个同样大的对象则合并在它们的中点。两个对象之间的间隙小于这个距离的千分之一时，就发生反应。

每个可移动的对象周围都有一个空的球形区域，它的大小以不碰到近邻为限。对象何时到达球面、到达球面上哪一点，都按扩散方程的精确解抽取。这样，对象一步就能穿过很大的空区域。如果另一个对象需要这片空间，这次行走就提前结束，对象的位置按此刻的精确分布抽取。这就是 [Oppelstrup 等 (2006)](../reference/references.md#oppelstrup2006) 和 [Donev 等 (2010)](../reference/references.md#donev2010) 的首次通过方法（first-passage method）。他们还使用包围两个对象的球，MDAPY 因为反应的间隙很小，不需要这样做。

团簇放出的对象从两倍反应距离处开始移动。从那里出发，有一半会回来，所以 MDAPY 放出的对象数是逃脱数的两倍。这样吸收与发射达到平衡，封闭的盒子也会达到团簇的热平衡。

温度变化时，MDAPY 把时间分成若干段，使每个速率在一段内的变化不超过约 20 %，并在每一段内使用各个速率的平均值。

MDAPY 的测试与精确解比较：相遇的缺陷对、处在大量游走对象中的静止目标、圆环、薄膜，以及封闭盒子的热平衡。当缺陷产生时都相距很远时，结果与 `cluster_dynamics` 一致。

## 参考文献 { #references }

- [Oppelstrup 等 (2006)](../reference/references.md#oppelstrup2006) 和 [Donev 等 (2010)](../reference/references.md#donev2010)，首次通过方法
- [Martin-Bragado 等 (2013)](../reference/references.md#martin-bragado2013)，另一个同类程序，其中有铁的回复的例子

<!-- translated from 77131cc43332 -->
