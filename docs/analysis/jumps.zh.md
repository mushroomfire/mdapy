# 原子跳跃

晶体中的原子靠跳跃扩散：一个原子离开自己的格点，落到另一个格点上，通常是旁边的空位。MDAPY 从分子动力学的各帧中确定每个原子在每一时刻所在的格点，并列出每一次跳跃。有了这份列表，就能得到各元素的跳跃速率（[动力学蒙特卡洛](../simulation/vacancy-monte-carlo.md)需要它）、扩散研究中常报告的关联因子，以及空位走过的路径。扩散系数本身由[均方位移](msd.md)计算。

在 MDAPY 中它是 `AtomicJumps` 类。下面的例子用 EAM 势，在 1250 K（接近铜的熔点，实验值 1358 K）追踪 fcc 铜中的一个空位。模拟长 120 ps，每 0.1 ps 存一帧，用时约半分钟：

```python
from mdapy.analysis import AtomicJumps
from mdapy.build import add_vacancies, build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics

copper = EAM.zhou(["Cu"])
sites = build_crystal("fcc", 3.737, elements="Cu", repeat=(4, 4, 4))  # 256 个格点
with MolecularDynamics(add_vacancies(sites, 1, seed=1), copper, timestep=0.002) as md:
    md.velocities(2500, seed=2)  # 其中一半转为势能
    md.run(2000, ensemble="nvt", temperature=1250)
    frames = list(
        md.iterate(60000, save_every=50, ensemble="nvt", temperature=1250)
    )  # 每 0.1 ps 一帧

found = AtomicJumps(sites).compute(frames)
found.jumps  # 每次跳跃一行
found.rates  # 按元素和近邻壳层列出
found.correlation_factor, found.correlation_factor_error
found.recrossing, found.returns, found.multiple
```

参考结构 `sites` 是完整晶体，有 256 个格点，而模拟中有 255 个原子。这次模拟中 MDAPY 找到 132 次跳跃，除两次外都是跳进空位；你的结果可能略有不同。空位每皮秒约跳 1.1 次。关联因子是 0.85 ± 0.03。作为对照，无限大 fcc 晶格中随机跳跃的空位，关联因子是 0.7815。这么短的模拟，8 个时间段中每段只有约 16 次跳跃，仅这一点就会使这个大小的盒子里的期望值升到约 0.81。

空位到访过的格点在 `vacancy_sites` 中。要画出前 12 次跳跃，可以从空位起始的格点出发依次连接：

```python
import numpy as np
import mdapy as mp
from mdapy.visualization import colormap, render

hops = found.vacancy_sites.head(12)
x = sites["positions"]
step = x[hops["to"]] - x[hops["from"]]
step -= sites.box.lengths * np.round(step / sites.box.lengths)  # 取最近的周期镜像
path = x[hops["from"][0]] + np.vstack([[0, 0, 0], np.cumsum(step, axis=0)])

# 平移晶体，使整条路径落在盒子里
shift = sites.box.lengths / 2 - (path.min(axis=0) + path.max(axis=0)) / 2
path = path + shift
x = sites.box.wrap(x + shift)[0]

order = colormap(np.arange(12), "viridis")  # 每次跳跃的颜色
marks = mp.System(np.vstack([x, path[[0, -1]]]), sites.box, elements="Cu")
colors = np.full((len(marks), 3), 0.75)
colors[-2], colors[-1] = order[0][:3], order[-1][:3]
render(
    marks,
    "images/jumps.png",
    color=colors,
    radius=np.r_[np.full(len(x), 0.22), 0.7, 0.7],
    lines=np.stack([path[:-1], path[1:]], axis=1),
    line_radius=0.2,
    line_color=order,
    view=(-1.0, -0.45, -0.35),
    width=700,
    height=700,
)
```

![一个空位在 fcc 铜的格点间走过的路径](images/jumps.png)

*空位的前 12 次跳跃，画在 256 个格点（灰色）上。每条线段是一次跳跃，颜色从深（最早）到黄（最后）。两个大球是路径的起点和终点。路径没有固定方向，还绕成一个小圈，和随机游走一样。*

## 为什么 Wigner–Seitz 胞数出的跳跃偏多 { #why-wigner-seitz-cells-count-too-many-jumps }

[Wigner–Seitz 分析](wigner-seitz.md)把每个原子归给最近的格点。空位旁的热原子常常越界进入空格点的胞，随即又退回去，并没有在那里停下。每一次这样的往返都被记成两次跳跃。De Lorenzi 和 Ercolessi (1992) 在金的模拟中观察到这一点，并去掉了很快又跳回的那些跳跃。

MDAPY 的做法是给每个格点设一个芯区：以格点为球心的球，半径是 `radius` 乘以它到最近邻格点的距离（默认 0.4）。原子在进入另一个格点的芯区之前，一直算在原来的格点上。传入 `radius=None` 则得到普通的 Wigner–Seitz 胞，可以用来比较：

```python
from mdapy.visualization import plot

plain = AtomicJumps(sites, radius=None).compute(frames)
with plot.style():
    fig, ax = plot.figure("single", 60)
    for result, label in ((plain, "Wigner-Seitz cells"), (found, "core radius 0.4")):
        t = np.sort(result.jumps["time"].to_numpy())
        ax.step(t, np.arange(1, len(t) + 1), where="post", label=label)
    ax.set(xlabel="time (ps)", ylabel="jumps")
    ax.legend()
    plot.save(fig, "images/jumps-count", formats=("png",))
```

![有无芯区时跳跃次数随时间的变化](images/jumps-count.png)

*到每一时刻为止找到的跳跃次数。Wigner–Seitz 胞数出 168 次，芯区判据数出 132 次。在普通胞的结果中，有 15 % 的跳跃被空位的下一次跳跃撤销，而 fcc 晶格上的随机游走约为 8 %（1/12），用芯区时是 4 %。普通胞给出的关联因子 0.67 远低于随机游走的 0.78。*

芯区的代价是：原子到达新芯区时才记下一次跳跃，在那之前仍算在原来的格点上。所以就单帧而言，普通胞可能更贴近那一时刻的原子位置，而芯区给出的跳跃先后顺序更可靠。

## 帧间隔的选择 { #choosing-the-frame-interval }

帧间隔应远小于两次跳跃之间的平均时间，大约取它的十分之一。结果中的 `multiple` 是含两个或更多原子的事件所占的比例，超过 0.1 时 MDAPY 会发出警告。这个值偏大，说明有些跳跃落在了同一个帧间隔里，它们的先后顺序、空位的路径和跳跃机制就都看不出来了。真正的协同跳跃也会使它增大。把同一次铜的模拟按不同帧间隔分析，就能看出影响：

| 帧间隔（ps） | 0.01 | 0.1 | 0.5 | 1 | 2 | 5 |
|---|---|---|---|---|---|---|
| 用芯区时的跳跃次数 | 138 | 132 | 126 | 126 | 124 | 120 |
| 用 Wigner–Seitz 胞时的跳跃次数 | 192 | 168 | 138 | 132 | 128 | 122 |
| 用芯区时的 `multiple` | 0.00 | 0.02 | 0.17 | 0.38 | 0.64 | 0.97 |

用芯区时，跳跃次数几乎不随帧间隔变化。用普通胞时则变化很大，因为短暂的越界只有帧取得密才看得到。

## 速率与关联因子 { #rates-and-correlation-factors }

某元素在某个近邻壳层上的速率，等于跳跃次数除以一个时间积分，被积量是该元素的原子与其空近邻格点组成的原子—空位对的数目。它是一个原子面对一个空近邻时的跳跃速率，所以在只有一个空位的纯 fcc 金属中，它是空位跳跃频率的十二分之一。可以把它与 `VacancyJumpModel` 的 `prefactor * exp(-barrier / kT)` 比较；要得到势垒和指前因子，需在两个或更多温度下模拟，再自行拟合。单个间隙溶质原子也用同一定义，这时的“对”由它和周围的空格点组成。表中还列出按每个原子和按每个空位计算的跳跃频率。`error` 是计数的泊松涨落，`block_error` 是各时间段之间的离散程度。

关联因子是原子在格点间的均方位移，除以跳跃相同但互不关联的随机行走的均方位移，因此热振动不计在内。集体因子对所有原子位移之和做同样的计算，单个随机游走的空位给出 1。单个时间窗口的集体因子涨落约 100 %，读数时要连同误差一起看。两者都对每次模拟的 8 个时间段取平均；模拟有四次或更多时，则对各次模拟取平均。每段跳跃次数少会使因子偏大：在例子这个 256 个格点的盒子里做随机游走，每段 16 次跳跃时平均为 0.81，每段 100 次或更多时为 0.79。

要检验等待时间是否服从指数分布，可用 `np.diff(np.unique(found.jumps["time"]))`。

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `reference` | `System` | | | 格点，通常是完整晶体，也可以是任意一组格点，例如间隙亚晶格的格点 |
| `radius` | float64 或 None | `0.4` | | 芯区半径，以该格点到最近邻格点的距离为单位，大于 0 且不超过 0.5；`None` 表示普通的 Wigner–Seitz 胞 |
| `shells` | int32 | `1` | | 计入速率的近邻壳层数：跳到这些壳层内的跳跃才计数 |
| `affine` | bool | `True` | | 按分数坐标把原子映射到参考盒子中，从而消除盒子的变化，例如恒压模拟中的变化 |
| `remove_drift` | bool | `True` | | 在每一帧中扣除晶体的整体漂移 |

如果原子占据了一半或更多的格点，漂移取原子相对各自格点的平均位移。否则取未被追踪的原子（例如下面碳的例子中的铁原子）自第一帧以来的平均运动。所以这种情况下，第一帧里基体原子必须位于其参考格点上。

`compute(*runs, atoms=None, interval=None, progress=None, cancel=None)` 接受一次模拟，或同一批原子的若干次独立模拟。

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `runs` | `System` 的可迭代对象 | | | 每次模拟的各帧，例如 [`Trajectory`](../structures/trajectory.md)、列表或 `MolecularDynamics.iterate`，只读一遍 |
| `atoms` | 掩码或索引 | 全部 | | 每次模拟第一帧中位于这些格点上的原子 |
| `interval` | float64 | 各帧的 `time` | ps | 帧间隔 |

第一帧有 `id` 列时按该列匹配原子，否则各帧中原子的顺序必须相同。原子的元素取自第一帧。

要追踪处在自己亚晶格上的溶质，把它的格点作为参考结构，并选出它的原子。例如 bcc 铁八面体间隙中的碳：

<!-- skip-test -->
```python
# octahedral_sites: 碳原子所在的格点，一个 System
# carbon_mask: (N,) bool，第一帧中碳原子处为 True
AtomicJumps(octahedral_sites).compute(frames, atoms=carbon_mask)
```

## 结果 { #results }

`compute` 返回一个 `AtomicJumpsResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `jumps` | polars DataFrame | 每次跳跃一行：`run`、`frame`、`time`（ps）、`atom`、`element`、`from`、`to`（格点）、`x`、`y`、`z`（位移矢量，Å）、`shell`（超出 `shells` 时为 0）、`event`、`mechanism`、`atoms`（该事件涉及的原子数） |
| `vacancy_sites` | polars DataFrame | `run`、`frame`、`event`、`from`、`to`：空位的移动，仅当格点至少一半被占据时给出 |
| `rates` | polars DataFrame | `element`、`shell`、`count`、`time`（ps，原子—空位对数目的时间积分）、`rate`、`error`、`block_error`（1/ps）、`per_atom`、`per_vacancy`（1/ps） |
| `vacancies`、`interstitials` | (T,) int32 | 每一帧的空格点数，以及各格点上超出一个的原子数 |
| `initial_sites` | (R, N) int32 | 每次模拟第一帧中各原子所在的格点 |
| `atoms` | (N,) int64 | 所追踪的每个原子在帧中的索引 |
| `run_frames` | (R,) int64 | 每次模拟的帧数 |
| `correlation_factor`、`correlation_factor_error` | float64 | 示踪关联因子及其误差；没有跳跃或时间段不足时为 NaN |
| `collective_factor`、`collective_factor_error` | float64 | 所有原子位移之和的关联因子及其误差 |
| `partial_correlation_factor`、`partial_correlation_factor_error` | dict | 各元素的示踪关联因子 |
| `crossings` | int64 | 原子的最近格点发生改变的次数 |
| `recrossing` | float64 | 1 − 跳跃次数 / `crossings` |
| `returns` | float64 | 被其两个格点之一上的下一次跳跃撤销的跳跃所占比例 |
| `multiple` | float64 | 含两个或更多原子的事件所占比例 |
| `outside` | float64 | 所有帧中处在任何芯区之外的原子所占比例 |
| `num_frames`、`time` | int64、float64 | 帧数，以及模拟的总时间（ps） |

`result.sites_at(frame, run=0)` 返回某一帧中各原子所在的格点，(N,) int32。

事件是同一帧间隔内共用格点的一组跳跃。当一个原子或一串原子移进空的近邻格点时，`mechanism` 为 `vacancy`；两个或更多原子沿闭合环路移动时为 `exchange`；其他情况（例如 Frenkel 对）为 `unknown`。溶质原子在间隙位置之间跳跃时，标签也是 `vacancy`，因为它同样是移进一个空格点。同一事件中的每次跳跃标签相同。

`recrossing` 衡量本分析与普通胞的差别。帧取得越密，它越大；它不是过渡态理论中的透射系数。

## 错误 { #errors }

参考结构少于两个格点、有两个格点重合，或者 `radius`、`shells` 超出范围时，`AtomicJumps` 抛出 `InvalidParameter`。下列情况下 `compute` 抛出该异常：没有任何帧；某次模拟只有一帧；原子或周期性方向发生变化；各帧时间间隔不相等，或帧中没有时间且未给 `interval`；原子多于格点；第一帧中超过十分之一的原子处在任何芯区之外，这说明参考结构不匹配。取消时抛出 `Cancelled`。

超过十分之一的原子处在任何芯区之外时，MDAPY 会发出警告，因为晶体可能正在熔化。

## 限制 { #limits }

- **不追踪自间隙原子。** 哑铃构型中两个原子各自偏离格点约 0.4 倍近邻距离，正处在芯区边缘，分析会把它们放错。原子数多于格点数时 `compute` 直接拒绝；单帧请用 [Wigner–Seitz 分析](wigner-seitz.md)。模拟中途出现的 Frenkel 对会计入 `interstitials`，它的跳跃标为 `unknown`。
- 处在自己亚晶格上的间隙溶质（例如铁中的碳）可以分析。
- 格点必须由你给出。MDAPY 不从轨迹中寻找格点，离子导体和玻璃需要这一点。
- 一个原子在一个帧间隔内移过两个格点，会记成一次跳到更远壳层的跳跃。
- 多个空位出现在同一事件中时，会列出各原子的跳跃，但不判定哪个空位去了哪里。

## 另见 { #see-also }

- [空位的动力学蒙特卡洛](../simulation/vacancy-monte-carlo.md)使用跳跃速率。
- 扩散系数见[均方位移](msd.md)。
- 位移的分布见[自 Van Hove 函数](van-hove.md)。

!!! quote "请引用"
    [De Lorenzi 和 Ercolessi (1992)](../reference/references.md#delorenzi1992) 用 Wigner–Seitz 胞分析分子动力学中的空位跳跃，并去掉了很快又跳回的跳跃。

<!-- translated from 65f1102d88b9 -->
