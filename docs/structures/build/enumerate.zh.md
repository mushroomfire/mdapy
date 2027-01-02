# 全部有序结构与磁序

寻找合金的基态，或者为 DFT、MLIP 训练集准备结构时，需要把元素在晶格上的排列方式全部列出来，而且每种只列一次。`ordered_structures` 列出给定晶胞大小以内的全部排列，`magnetic_orders` 对朝上、朝下的共线磁矩做同样的事。两者都采用 [Hart 和 Forcade (2008)](../../reference/references.md#hart2008) 的方法。

```python
from mdapy.build import build_crystal, ordered_structures

sites = build_crystal("fcc", 3.85, elements="Cu")
structures = ordered_structures(sites, ["Cu", "Au"], cells=4)
print(len(structures))  # 29
print(structures.table())
```

这里 `cells=4` 表示超胞最多包含 4 个 fcc 原胞，也就是最多 4 个原子。结构还一个都没有生成，总数就已经知道了。`structures` 不是列表，循环取到哪个结构，才生成哪个 `System`。

某个势函数认为哪些结构更稳定？下面用 Zhou 的 [EAM](../../simulation/potentials/eam.md) 势弛豫每个结构，并以弛豫后的纯金属为参考，计算每个原子的形成能。

```python
from mdapy.calculators import EAM
from mdapy.simulation import minimize

calculator = EAM.zhou(["Cu", "Au"])
relaxed = []
for system in structures:
    relaxed.append(minimize(system, calculator, cell="full").system)
energies = [calculator.compute(s, ("energy",)).energy / len(s) for s in relaxed]
gold = [s["element"].tolist().count("Au") / len(s) for s in relaxed]
pure = {x: e for x, e in zip(gold, energies) if x in (0.0, 1.0)}
formation = [e - (1 - x) * pure[0.0] - x * pure[1.0] for x, e in zip(gold, energies)]

lowest = {}  # 金的比例：能量最低的结构的索引
for i, x in enumerate(gold):
    if x not in lowest or formation[i] < formation[lowest[x]]:
        lowest[x] = i
```

```python
import numpy as np
from mdapy.analysis import SpaceGroup
from mdapy.transform import orthogonal_cell, replicate
from mdapy.visualization import plot, render, write_png

with plot.style():
    fig, ax = plot.figure("single", 60)
    ax.plot(gold, formation, "o", color="0.65", label="all structures")
    ax.plot(
        list(lowest),
        [formation[i] for i in lowest.values()],
        "o",
        color=plot.COLORS[0],
        label="lowest of a composition",
    )
    ax.set_xlabel("fraction of Au")
    ax.set_ylabel("formation energy (eV/atom)")
    ax.legend()
    plot.save(fig, "images/enumerate-energies", formats=("png",))

pictures = []
for x in (0.25, 0.5, 0.75):
    cell = orthogonal_cell(relaxed[lowest[x]], tolerance=1e-3)
    n = [round(7.8 / length) for length in np.linalg.norm(cell.box.matrix, axis=1)]
    block = replicate(cell, n)
    pictures.append(render(block, radius=0.85, width=500, height=500, legend=True))
    print(
        x,
        SpaceGroup(tolerance=1e-2).compute(cell).symbol,
        round(formation[lowest[x]], 3),
    )
write_png("images/enumerate-ground-states.png", np.hstack(pictures))
```

![最多四个原子的全部 Cu-Au 结构的形成能](images/enumerate-energies.png)

*最多 4 个原子的全部 fcc Cu-Au 结构的形成能（纵轴）随金的比例（横轴）的变化，蓝点是每个成分中能量最低的结构。所有混合结构的形成能都小于零，说明按这个势函数，任何成分下两种元素都倾向于混合。*

![能量最低的 Cu-Au 结构](images/enumerate-ground-states.png)

*金含量为 25%、50% 和 75% 时能量最低的结构：L1<sub>2</sub> 型 Cu<sub>3</sub>Au、L1<sub>0</sub> 型 CuAu 和 L1<sub>2</sub> 型 CuAu<sub>3</sub>。*

前两个结果与 [Ozolins 等 (1998)](../../reference/references.md#ozolins1998) 的密度泛函研究一致，该研究发现低温下最稳定的相是 L1<sub>2</sub> 型 Cu<sub>3</sub>Au 和 L1<sub>0</sub> 型 CuAu。在富金一侧，同一研究找到了比 L1<sub>2</sub> 能量更低的其他结构，所以第三张图不能当作定论：势函数只能在你给它的结构之间排序，而且排序的好坏取决于势函数本身。结构在弛豫时还可能离开原来的晶格，应当比较弛豫前后的空间群。

[`phase_stability`](../../properties/phase-stability.md) 根据这些能量判断哪些结构相对于其他所有结构是稳定的，元素种数不限。

## 位置、空位与成分 { #sites-vacancies-and-compositions }

`species` 指定各个位置上可以放什么。像上面那样给一个列表，表示所有位置都一样。如果只想改变某一种元素所在的位置，就用字典指明这种元素，其他位置保持原来的元素。给一个列表的列表，则可以为母结构的每个原子单独指定。`"Va"` 代表空位。

```python
rocksalt = build_crystal("rocksalt", 4.2, elements=["Mg", "O"])
doped = ordered_structures(rocksalt, {"Mg": ["Mg", "Ca", "Va"]}, cells=4)

half = ordered_structures(
    sites, ["Cu", "Au"], cells=8, concentrations={"Au": (0.5, 0.5)}
)
print(len(doped), len(half))
```

`concentrations` 中的比例只针对可以放多于一种元素的位置，所以在 `doped` 里氧的位置不计在内。

母结构可以是这个晶体的任意晶胞。MDAPY 会把它约化成原胞，其中只有可放元素不同的位置才算作不同，`cells` 数的就是这个原胞。

## 只在一个晶胞内 { #one-cell-only }

用 `supercell=` 代替 `cells=`，可以得到能在某个给定晶胞里周期重复的全部排列；当所有计算必须使用同一个盒子时，需要的就是它。矩阵的各行是以母结构盒子矢量表示的新矢量，和 [`replicate`](transform.md) 的约定相同。

```python
# 两个含四个原子的立方晶胞并排
fixed = ordered_structures(
    sites, ["Cu", "Au"], supercell=[[2, 0, 0], [0, 1, 0], [0, 0, 1]]
)
print(len(fixed))
```

只要母晶体的任一对称操作能把一个晶体变成另一个，两种排列就算同一种，即使这个操作并不保持盒子不变。周期更小的排列（例如纯金属）也包括在内。

## 磁序 { #magnetic-orders }

`magnetic_orders` 在你指定元素的原子上放置朝上或朝下的磁矩，磁矩大小以 μ<sub>B</sub> 为单位。全部磁矩反向后仍算同一个磁序，其他原子的磁矩为零。研究反铁磁体时，`zero_moment=True` 只保留每种磁性元素朝上和朝下磁矩数目相等的磁序。

```python
from mdapy.build import magnetic_orders

oxide = build_crystal("rocksalt", 4.17, elements=["Ni", "O"])
orders = magnetic_orders(oxide, {"Ni": 1.7}, cells=2, zero_moment=True)
first, second = orders
```

```python
pictures = []
for order in orders:
    cell = orthogonal_cell(order, tolerance=1e-3)
    n = [round(8.34 / length) for length in np.linalg.norm(cell.box.matrix, axis=1)]
    pictures.append(
        render(
            replicate(cell, n),
            color="magmoms",
            colormap="coolwarm",
            value_range=(-1.7, 1.7),
            radius=0.8,
            width=500,
            height=500,
        )
    )
write_png("images/enumerate-magnetic.png", np.hstack(pictures))
```

![原胞含两个 Ni 原子时 NiO 的两种反铁磁序](images/enumerate-magnetic.png)

*原胞含两个 Ni 原子时岩盐结构 NiO 的两种反铁磁序。磁矩朝上为红色，朝下为蓝色，没有磁矩的氧为灰色。左图的磁矩在 (111) 面之间交替，右图的磁矩在 (010) 面之间交替。*

磁矩保存在 `magmoms` 列中，每个原子一个数。[DFT](../../dft/index.md) 计算器通过它自己的参数接收初始磁矩，因此要把这一列传给它：

<!-- skip-test -->
```python
from mdapy.calculators import DFT

for order in orders:
    dft = DFT(900.0, kpoints=(4, 4, 4), magmoms=order["magmoms"])
    energy = dft.compute(order, ("energy",)).energy
```

非共线磁矩的计算器，例如磁性 [MIRAP](../../simulation/potentials/mirap.md) 模型，需要矢量形式的磁矩：`order.with_columns(magmoms=np.outer(order["magmoms"], [0, 0, 1]))`。

## 结构很多时 { #many-structures }

结构数目随晶胞增大而飞快增长。fcc 二元结构在 16 个原子以内有 163 373 个，仅 24 个原子的就有 38 517 429 个。应当先看 `len()` 或 `table()`，再用 `concentrations` 或更小的 `cells` 缩小范围。找出各种排列花的时间很少，但每生成一个 `System` 大约需要 0.1 ms。用索引或切片（例如 `structures[10]`）只生成你要的结构。如果要的是数组而不是体系，`labels()` 按超格子依次返回格点、每个结构中各格点上的组元，以及简并度。

## 参数 { #parameters }

`ordered_structures(parent, species, *, cells=None, concentrations=None, supercell=None)`

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `parent` | `System` | | 提供位置的晶体，三个方向都是周期性的，至多 2000 个原子 |
| `species` | list of str、dict，或每个原子一个列表 | | 各位置上可放的元素，`"Va"` 表示空位，总共至多 36 种 |
| `cells` | int64 或 (int64, int64) | `None` | 原胞数的最大值，或最小值和最大值 |
| `concentrations` | dict of str to (float64, float64) | `None` | 某元素在可选位置中所占比例的下限和上限 |
| `supercell` | (3, 3) int64 | `None` | 代替 `cells`，只指定一个晶胞 |

`magnetic_orders(system, moments, *, cells=None, supercell=None, zero_moment=False)`

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `system` | `System` | | 带元素信息的晶体，原有的 `magmoms` 会被忽略 |
| `moments` | dict of str to float64 | | 磁性元素及其磁矩大小（μ<sub>B</sub>），必须为正 |
| `cells`、`supercell` | | `None` | 同上，两者必须给出一个 |
| `zero_moment` | bool | `False` | 只保留每种磁性元素总磁矩为零的磁序 |

## 结果 { #results }

两个函数都返回一个 [`Enumeration`](../../reference/api/build.md)。遍历它时，结构按晶胞大小、超格子和排列的顺序返回，每次运行的顺序都相同。每个结构的原子位于母结构的位置上，未经弛豫，空位处没有原子，盒子由较短的矢量构成；使用 `supercell=` 时，盒子就是你指定的那个。

| `info` 中的项 | 类型 | 含义 |
|---|---|---|
| `name` | str | 原胞数、超格子和排列方式，例如 `n2-h1.0.1.0.1.2-01`；在同一版本的 MDAPY 中，相同的输入得到相同的名称 |
| `cells` | int64 | 盒子包含的原胞数 |
| `supercell` | (3, 3) int64 | 以母结构原胞矢量表示的盒子矢量 |
| `degeneracy` | int64 | 这个结构所代表的格点排列方式数 |

对全部排列求平均时，简并度就是每个结构的权重。

| 成员 | 含义 |
|---|---|
| `len(e)`、`e.count` | 结构数目；可能超过 2<sup>63</sup> 时用 `count` |
| `e.table()` | polars 表：`cells`、各组元的原子数和 `count` |
| `e.species` | 一个位置可以放什么，例如 `("Cu", "Au")` 或 `("Ni up", "Ni down", "O")` |
| `e.labels()` | 按超格子返回数组：格点、(M, N) int64 的各格点组元、(M,) int64 的简并度 |

## 错误 { #errors }

母结构不是三个方向周期性、元素未知、没有任何位置有多种选择，或者 `cells` 和 `supercell` 同时给出或都没给出时，两个函数都会报 `InvalidParameter`。如果单个超格子的结构超过一千万个，遍历时也会报这个错误。

!!! quote "请引用"
    [Hart 和 Forcade (2008)](../../reference/references.md#hart2008)。

<!-- translated from c560a25239bf -->
