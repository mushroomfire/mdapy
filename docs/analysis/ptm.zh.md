# 多面体模板匹配 { #polyhedral-template-matching }

多面体模板匹配（PTM）把一个原子的最近邻与理想模板比较，由此识别它周围的晶体结构。如果除了结构还需要更多信息，就用这种分析：它还计算每个原子处晶体的取向、弹性变形和元素的化学有序。在 MDAPY 中它是 `PolyhedralTemplateMatching` 类：

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.identify import PolyhedralTemplateMatching

# Cu3Au：按 L1_2 结构有序的 fcc 晶格，原子略有随机位移
alloy = build_crystal("l1_2", 3.75, elements=("Cu", "Au"), repeat=(4, 4, 4))
rng = np.random.default_rng(1)
alloy = alloy.with_columns(
    positions=alloy["positions"] + rng.normal(scale=0.05, size=(256, 3))
)

ptm = PolyhedralTemplateMatching(deformation_gradient=True, ordering=True)
result = ptm.compute(alloy)
result.counts()["fcc"]  # 256
result.interatomic_distance.mean()  # 约 2.65 Å，3.75 / sqrt(2)
result.orientation[0]  # 接近 (0, 0, 0, 1)：立方轴沿 x、y、z
result.ordering_names[result.ordering[0]]  # "L12_B"：Au 位点，在顶角
alloy = alloy.with_columns(result)  # structure、rmsd、orientation 等
```

## 能识别的结构 { #the-structures }

PTM 识别八种结构。哪种都不符合的原子是 `other`。用 `structures` 选择要寻找的结构，默认是 fcc、hcp 和 bcc，与 OVITO 相同。每种结构的模板包含固定数目的最近邻：

| 结构 | 匹配的近邻 | 例如 |
|---|---|---|
| `fcc` | 12 | Cu、Al、Ni，以及 A1、L1<sub>0</sub> 和 L1<sub>2</sub> 合金 |
| `hcp` | 12 | Mg、Ti、Zn，以及 fcc 的层错和孪晶 |
| `bcc` | 14，其中第一近邻 8、第二近邻 6 | Fe、W、Mo 和 B2 合金 |
| `ico` | 12 | 金属玻璃和团簇中二十面体的中心 |
| `sc` | 6 | α-Po，以及岩盐结构（PTM 不区分它的两种元素） |
| `cubic_diamond` | 第一近邻 4、第二近邻 12 | Si、Ge、金刚石和闪锌矿 |
| `hexagonal_diamond` | 第一近邻 4、第二近邻 12 | 六方金刚石（lonsdaleite），以及纤锌矿 |
| `graphene` | 第一近邻 3、第二近邻 6 | 石墨烯和六方氮化硼 |

只寻找体系中可能出现的结构。每多找一种结构就多一个模板，其他结构或缺陷中的原子就可能碰巧与它匹配。液体、表面和晶界的原子大多是 `other`。

下面的例子分析七种晶体和一个 309 个原子的 Mackay 二十面体，在每个体系中寻找全部八种结构：

```python
import itertools
import mdapy as mp
from mdapy.visualization import render, write_png


def mackay(shells, d):
    """A Mackay icosahedron: on each shell, triangular lattices on 20 faces."""
    g = (1 + 5**0.5) / 2
    corners = [(0, s, t * g) for s, t in itertools.product((-1, 1), repeat=2)]
    corners = np.array([np.roll(c, k) for c in corners for k in range(3)]) * d / 2
    faces = [
        f
        for f in itertools.combinations(range(12), 3)
        if all(
            np.isclose(np.linalg.norm(corners[i] - corners[j]), d)
            for i, j in itertools.combinations(f, 2)
        )
    ]
    points = [np.zeros(3)]
    for n in range(1, shells + 1):
        for a, b, c in faces:
            for i in range(n + 1):
                for j in range(n + 1 - i):
                    points.append(
                        i * corners[a] + j * corners[b] + (n - i - j) * corners[c]
                    )
    points = np.unique(np.round(points, 6), axis=0)
    return mp.System(points + 30.0, mp.Box(60.0, pbc=False), elements="Cu")


everything = PolyhedralTemplateMatching(PolyhedralTemplateMatching.NAMES[1:])
crystals = [
    build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3)),
    build_crystal("hcp", 3.21, c=5.21, elements="Mg", repeat=(4, 4, 3)),
    build_crystal("bcc", 2.865, elements="Fe", repeat=(4, 4, 4)),
    build_crystal("sc", 3.35, elements="Po", repeat=(4, 4, 4)),
    build_crystal("diamond", 5.431, elements="Si", repeat=(2, 2, 2)),
    build_crystal("lonsdaleite", 2.52, c=4.12, elements="C", repeat=(4, 4, 3)),
    build_crystal("graphene", 2.46, c=10.0, elements="C", repeat=(5, 5, 1)),
]
pictures = []
for crystal in crystals:
    found = everything.compute(crystal)
    pictures.append(render(crystal, color=found, legend=True, width=520, height=440))
icosahedron = mackay(4, 2.55)
found = everything.compute(icosahedron)
found.counts()  # 中心 1 个 ico，90 个 hcp，20 个 fcc，198 个 other
pictures.append(
    render(
        icosahedron,
        atoms=icosahedron["positions.z"] < 30.5,
        color=found,
        view="top",
        box=False,
        legend=True,
        width=520,
        height=440,
    )
)
write_png(
    "images/ptm-structures.png",
    np.vstack([np.hstack(pictures[:4]), np.hstack(pictures[4:])]),
)
```

![多面体模板匹配识别的结构](images/ptm-structures.png)

*八种结构，每个原子按它的类型着色。上：fcc 铜、hcp 镁、bcc 铁和简单立方的钋。下：立方金刚石结构的硅、六方金刚石（lonsdaleite）、石墨烯，以及半个 Mackay 二十面体。二十面体中心的原子是二十面体结构，二十个四面体之间的平面是 hcp，四面体内部是 fcc，表面是 other。*

## RMSD 及其截断值 { #the-rmsd-and-its-cutoff }

热运动使近邻偏离理想模板。PTM 缩放并旋转模板，让它尽可能与近邻重合。剩下的均方根偏差（RMSD）衡量原子周围的结构畸变了多少。如果所有模板中最小的 RMSD 也大于 `rmsd_cutoff`，这个原子就是 `other`。

不设截断值，就能看到所有原子的 RMSD 怎样分布，再据此选择截断值：

```python
from mdapy.visualization import plot

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 8))
rng = np.random.default_rng(3)
no_cutoff = PolyhedralTemplateMatching(rmsd_cutoff=0)
with plot.style():
    fig, ax = plot.figure("single")
    for shake in (0.05, 0.1, 0.2, 0.4):
        moved = crystal["positions"] + rng.normal(0, shake, (len(crystal), 3))
        rmsd = no_cutoff.compute(crystal.with_columns(positions=moved)).rmsd
        ax.hist(rmsd, bins=np.linspace(0, 0.4, 81), histtype="step", label=f"{shake} Å")
    ax.axvline(0.1, color="0.5", ls="--")
    ax.set_xlabel("RMSD")
    ax.set_ylabel("Atoms")
    ax.legend(title="shaken by")
    plot.save(fig, "images/ptm-rmsd", formats=("png",))
```

![原子随机位移后的铜的 RMSD](images/ptm-rmsd.png)

*原子随机位移后的铜晶体中 RMSD 的直方图。位移沿每个轴服从正态分布，宽度为 0.05 到 0.4 Å。室温下，铜原子沿每个轴的振动约为 0.08 Å。位移为 0.05 和 0.1 Å 时，默认截断值 0.1（虚线）保留了几乎所有原子；位移为 0.2 Å 时只保留一小部分。位移为 0.4 Å 时，晶体已经不再是晶体。*

对于高温下的晶体，应该提高截断值；也可以设为 0，让每个原子都取最佳模板的结构。

## 取向 { #orientations }

`orientation` 是每个原子处的晶格相对标准取向的旋转。对于立方结构，标准取向的立方轴沿 x、y 和 z。旋转用四元数 (x, y, z, w) 表示。晶格有许多等价的旋转，MDAPY 取其中位于对称性基本区内的那一个。

同一个晶粒中的原子取向几乎相同，[晶粒分割](grain-segmentation.md)就是利用这一点来找晶粒的。下面用四元数的 x、y 和 z 决定每个原子的颜色：

```python
from mdapy.build import build_polycrystal

grains = build_polycrystal(
    build_crystal("fcc", 3.615, elements="Cu"), mp.Box(50.0), 8, seed=3
)
grains = grains.with_columns(
    positions=grains["positions"] + rng.normal(0, 0.05, (len(grains), 3))
)
found = PolyhedralTemplateMatching().compute(grains)
rotation = np.clip(0.5 + 1.25 * found.orientation[:, :3], 0, 1)
rotation[found.structure == 0] = 0.95  # other
write_png(
    "images/ptm.png",
    np.hstack(
        [
            render(grains, color=found, legend=True, width=520, height=440),
            render(grains, color=rotation, width=440, height=440),
        ]
    ),
)
```

![结构与取向](images/ptm.png)

*由八个晶粒组成的铜多晶。左：每个原子的结构。晶粒内部是 fcc，晶界是 other，两个晶粒共用一层原子的地方有一些 hcp。右：每个原子的取向，每个晶粒因此有自己的颜色。*

`interatomic_distance` 是与原子最吻合的晶格中最近邻之间的距离。设 `deformation_gradient=True` 时，PTM 还计算弹性变形梯度。它把按这个距离缩放的模板映射到实际的近邻上。由它可以得到每个原子的[弹性应变](elastic-strain.md)。

## 化学有序 { #chemical-ordering }

设 `ordering=True` 时，PTM 还把近邻的元素与每种结构的有序晶体比较。体系必须有 `element` 列。PTM 能区分这些有序类型：

| 有序类型 | 结构 | 属于它的原子 |
|---|---|---|
| `pure` | 任意 | 所有近邻都与该原子元素相同 |
| `L10` | `fcc` | 两种元素的层沿一个立方轴交替，如 CuAu |
| `L12_A` | `fcc` | L1<sub>2</sub> 的面心，如 Cu<sub>3</sub>Au 中的 Cu |
| `L12_B` | `fcc` | L1<sub>2</sub> 的顶角，如 Cu<sub>3</sub>Au 中的 Au |
| `B2` | `bcc` | 八个第一近邻是另一种元素，六个第二近邻与该原子元素相同，如 CuZn |
| `zincblende_wurtzite` | `cubic_diamond`、`hexagonal_diamond` | 四个第一近邻是另一种元素，十二个第二近邻与该原子元素相同，如 GaAs 和 ZnO |
| `boron_nitride` | `graphene` | 三个第一近邻是另一种元素，六个第二近邻与该原子元素相同，如六方 BN |
| `other` | 任意 | 不属于以上任何一种，随机合金中大多数原子都是这样 |

```python
ordered = PolyhedralTemplateMatching(
    PolyhedralTemplateMatching.NAMES[1:], ordering=True
)
alloys = [
    build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3)),
    build_crystal("fcc", 3.8, elements=("Cu", "Au"), repeat=(3, 3, 3)),
    build_crystal("l1_2", 3.75, elements=("Cu", "Au"), repeat=(3, 3, 3)),
    build_crystal("cscl", 2.95, elements=("Cu", "Zn"), repeat=(4, 4, 4)),
    build_crystal("zincblende", 5.65, elements=("Ga", "As"), repeat=(2, 2, 2)),
    build_crystal("wurtzite", 3.25, c=5.21, elements=("Zn", "O"), repeat=(4, 4, 3)),
    build_crystal("graphene", 2.50, c=10.0, elements=("B", "N"), repeat=(5, 5, 1)),
]
side = [1.0, 0.5, 0.35]  # 避开沿 [111] 的原子列
pictures = []
for crystal in alloys:
    found = ordered.compute(crystal)
    title = ", ".join(found.ordering_names[k] for k in np.unique(found.ordering))
    pictures.append(
        render(crystal, radius=0.8, view=side, legend=title, width=520, height=440)
    )

# 交换了 4 对 Cu 和 Au 的 Cu3Au：它们周围的原子为 other
mixed = build_crystal("l1_2", 3.75, elements=("Cu", "Au"), repeat=(4, 4, 4))
element = np.asarray(mixed["element"]).copy()
copper = rng.choice(np.flatnonzero(element == "Cu"), 4, replace=False)
gold = rng.choice(np.flatnonzero(element == "Au"), 4, replace=False)
element[copper], element[gold] = "Au", "Cu"
found = ordered.compute(mixed.with_columns(element=element))
colors = np.array(PolyhedralTemplateMatching.ORDERING_COLORS)
names = {found.ordering_names[k]: colors[k] for k in np.unique(found.ordering)}
pictures.append(
    render(
        mixed,
        color=colors[found.ordering],
        radius=0.8,
        view=side,
        legend=names,
        width=520,
        height=440,
    )
)
write_png(
    "images/ptm-ordering.png",
    np.vstack([np.hstack(pictures[:4]), np.hstack(pictures[4:])]),
)
```

![化学有序](images/ptm-ordering.png)

*有序晶体，按元素着色。每幅图的标题列出 PTM 找到的有序类型。上：纯铜、L1<sub>0</sub> CuAu、有两个亚晶格的 L1<sub>2</sub> Cu<sub>3</sub>Au，以及 B2 CuZn。下：闪锌矿 GaAs、纤锌矿 ZnO、六方氮化硼，以及 64 个 Au 原子中有 4 个与 Cu 原子交换了位置的 Cu<sub>3</sub>Au。最后一幅图按有序类型着色：如果一个原子的近邻不再与任何亚晶格匹配，这个原子就是 other。*

有序类型属于原子的最佳模板。因此，如果一个原子是因为 RMSD 大于截断值而成为 `other` 的，它仍然保留最佳模板的有序类型。与任何模板都不匹配的原子，有序类型是 `other`。

具有某种有序类型的原子所占的比例，可以衡量合金的化学有序。[Warren–Cowley 参数](warren-cowley.md)是另一种衡量方法。

## 参数 { #parameters }

`PolyhedralTemplateMatching(structures=("fcc", "hcp", "bcc"), *, rmsd_cutoff=0.1, deformation_gradient=False, ordering=False, template_neighbors=False)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `structures` | str 的可迭代对象 | `("fcc", "hcp", "bcc")` | | 要寻找的结构：`fcc`、`hcp`、`bcc`、`ico`、`sc`、`cubic_diamond`、`hexagonal_diamond` 和 `graphene` |
| `rmsd_cutoff` | float64 | 0.1 | | RMSD 大于它的原子是 `other`；0 表示不设截断 |
| `deformation_gradient` | bool | `False` | | 还计算每个原子的弹性变形梯度 |
| `ordering` | bool | `False` | | 还根据 `element` 列识别化学有序 |
| `template_neighbors` | bool | `False` | | 还按模板的顺序给出每个原子的近邻 |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 的参数是[所有分析共有的](index.md#parameters)。如果传入近邻列表，它必须包含每个原子的 18 个最近邻。

不传入列表时，PTM 在需要时才查找近邻，占用的内存更少。对于金刚石和石墨烯结构，它还要用到近邻的近邻。如果要寻找这些结构，传入由 `NeighborList.build(system, num_neighbors=18)` 得到的列表会更快。

## 结果 { #results }

`compute` 返回 `PTMResult`。它是一个 [`StructureResult`](index.md#results)，类型有 `other`、`fcc`、`hcp`、`bcc`、`ico`、`sc`、`cubic_diamond`、`hexagonal_diamond` 和 `graphene`，编号与 OVITO 相同。它还有下面这些属性：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `rmsd` | (N,) float64 | | 缩放后与最佳模板的均方根偏差；没有匹配的模板时为 0 |
| `interatomic_distance` | (N,) float64 | Å | 所匹配晶格中最近邻之间的距离 |
| `orientation` | (N, 4) float64 | | 晶格相对其标准取向的旋转，四元数 (x, y, z, w) |
| `deformation_gradient` | (N, 3, 3) float64 或 `None` | | 弹性变形梯度，把按原子间距缩放的模板映射到近邻上 |
| `ordering` | (N,) int8 或 `None` | | 化学有序，是 `ordering_names` 中的索引：`other`、`pure`、`L10`、`L12_A`、`L12_B`、`B2`、`zincblende_wurtzite` 和 `boron_nitride` |
| `correspondences` | (N,) uint64 | | 与模板匹配的近邻顺序，编码方式同 OVITO 的 Correspondences |
| `template_index` | (N,) int8 | | 匹配的是该结构的哪一个等价模板 |
| `neighbors` | (N, 16) `index_dtype` 或 `None` | | 每个原子的近邻，按模板各点的顺序排列；没有用到的位置是 -1 |

结果的列是 `ptm_structure`、`ptm_rmsd`、`ptm_interatomic_distance` 和 `ptm_orientation`。如果要求计算，还有 `ptm_deformation_gradient`（每个原子 9 个值，逐行排列）和 `ptm_ordering`。

RMSD 大于截断值的原子是 `other`，但其他结果仍是最佳模板的，与 OVITO 相同。与任何模板都不匹配的原子，各项结果是零，`neighbors` 中是 −1。

## 错误 { #errors }

遇到下面的情况，构造函数会抛出 `InvalidParameter`：

- `structures` 是空的，或者包含未知的名称；
- `rmsd_cutoff` 是负数。

`compute` 会抛出：

- `InvalidParameter`：近邻列表不属于这个体系，或者没有包含每个原子的 18 个最近邻；
- `MissingProperty`：要求识别化学有序，但体系没有 `element` 列。

## 定义 { #definition }

**近邻。** PTM 取原子的 18 个最近邻。在 Voronoi 构造中，每个近邻与这个原子共有一个面。PTM 按这个面所张的立体角给近邻排序，最大的在前。

**映射。** 对于 fcc、hcp、二十面体、bcc 和简单立方，排在前面的 12、14 或 6 个近邻构成一个凸包。PTM 把这个凸包的棱构成的图化为规范形式，然后找出图相同的模板，以及近邻与模板各点的所有对应方式。对于金刚石结构和石墨烯，PTM 只用每个原子的 13 个最近邻，也按立体角的顺序排列。对于金刚石结构，它匹配其中的前 4 个，以及这 4 个原子各自的 3 个近邻。对于石墨烯，它匹配前 3 个，以及它们各自的 2 个近邻。

**拟合。** 对于每一种映射，PTM 先平移近邻，使它们的中心落在原点，再加以缩放，然后用四元数方法求出使模板与它们最接近的旋转。RMSD 最小的映射和结构就是结果。原子间距由这次拟合的缩放比例得到。变形梯度是使缩放后的模板与近邻最接近的线性映射。对于化学有序，PTM 把近邻的元素与同一模板上各种有序结构的亚晶格比较。

**与 OVITO 的差别。** 在完美晶体中，几个近邻的距离完全相同，MDAPY 取它们的顺序可能与 OVITO 不同。得到的结构类型相同，但对于不符合任何结构的原子，两者给出的最佳模板可能不同。

## 另见 { #see-also }

- [共近邻分析](cna.md)更快，但不计算取向。
- OVITO 中同样的分析是 [Polyhedral template matching](https://docs.ovito.org/reference/pipelines/modifiers/polyhedral_template_matching.html)。

!!! quote "请引用"
    [Larsen, Schmidt and Schiøtz (2016)](../reference/references.md#larsen2016)。

<!-- translated from f596d61ed7af -->
