# 多面体模板匹配 { #polyhedral-template-matching }

`PolyhedralTemplateMatching` 通过把原子最近邻构成的多面体与九种结构的模板相匹配（Larsen、Schmidt 和 Schiøtz 的方法），给出每个原子近邻环境的晶体结构、该晶体的旋转、其弹性变形以及其元素的化学有序。

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.identify import PolyhedralTemplateMatching

# Cu3Au：按 L1_2 结构有序的 fcc 晶格，略有无序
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

## 结构类型 { #the-structures }

PTM 识别九种类型：`other` 和八种结构。要寻找的结构用 `structures` 选择；默认为 fcc、hcp 和 bcc，与 OVITO 相同。每种结构按原子最近邻构成的多面体匹配：

| 结构 | 匹配的近邻 | 例如 |
|---|---|---|
| `fcc` | 12 | Cu、Al、Ni，以及 A1、L1<sub>0</sub> 和 L1<sub>2</sub> 合金 |
| `hcp` | 12 | Mg、Ti、Zn，以及 fcc 的层错和孪晶 |
| `bcc` | 14，其中第一近邻 8、第二近邻 6 | Fe、W、Mo 和 B2 合金 |
| `ico` | 12 | 金属玻璃和团簇中二十面体的中心 |
| `sc` | 6 | α-Po 和岩盐（该结构不区分其两种元素） |
| `cubic_diamond` | 第一近邻 4、第二近邻 12 | Si、Ge、金刚石和闪锌矿 |
| `hexagonal_diamond` | 第一近邻 4、第二近邻 12 | 六方金刚石（lonsdaleite）和纤锌矿 |
| `graphene` | 第一近邻 3、第二近邻 6 | 石墨烯和六方氮化硼 |

每种晶体，以及切成两半的 309 原子 Mackay 二十面体，寻找全部八种结构：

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

![多面体模板匹配的各种结构](images/ptm-structures.png)

*上：fcc 铜、hcp 镁、bcc 铁和简单立方钋。下：立方金刚石硅、六方金刚石（lonsdaleite）、石墨烯，以及半个 Mackay 二十面体：其中心为二十面体结构，二十个四面体之间的面为 hcp，四面体内部为 fcc，表面为 other。*

只寻找体系可能具有的结构：每多加一种结构，就多一个模板，另一种结构或缺陷中的原子可能偶然与之匹配。液体、表面或晶界上的原子是 `other`。

## RMSD 及其截断值 { #the-rmsd-and-its-cutoff }

热运动使近邻偏离模板；RMSD 度量把模板缩放并旋转到近邻上之后两者相差多远。最优 RMSD 超过 `rmsd_cutoff` 的原子为 `other`。不设截断时，每个原子的 RMSD 显示晶体在何处结束、无序在何处开始：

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

![扰动铜的 RMSD](images/ptm-rmsd.png)

*铜的每个原子沿每个轴按标准差 0.05 到 0.4 Å 的正态分布扰动；室温下铜原子沿每个轴的振动幅度约 0.08 Å。默认截断值 0.1（虚线）保留扰动 0.05 Å 的晶体，以及扰动 0.1 Å 晶体中相当大的部分；扰动 0.4 Å 的晶体已不再是晶体。热晶体请提高截断值，或用 0 让每个原子都按最优模板分类。*

## 取向 { #orientations }

`orientation` 是每个原子的晶格相对其标准取向（立方结构为立方轴沿 x、y、z）的旋转，用四元数 (x, y, z, w) 表示，并按晶格对称性约化。同一晶粒的原子取向几乎相同；[晶粒分割](grain-segmentation.md)按此把它们分组。这里用四元数的 x、y、z 给每个原子着色：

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
rotation[found.structure == 0] = 0.95  # 其他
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

*八个晶粒的铜多晶。左：每个原子的结构，晶粒内部为 fcc，边界处为 other，两个晶粒共享一层原子处有一些 hcp。右：每个原子的取向，每个晶粒一种颜色。*

`interatomic_distance` 给出每个原子所匹配晶格中最近邻之间的距离；给 `deformation_gradient=True` 时，弹性变形梯度把缩放到该距离的模板映射到近邻上：由此得到每个原子的[弹性应变](elastic-strain.md)。

## 化学有序 { #chemical-ordering }

给 `ordering=True` 且有 `element` 列时，PTM 还把近邻的元素与每种结构的有序晶体的亚晶格进行比较：

| 有序类型 | 结构 | 其原子 |
|---|---|---|
| `pure` | 任意 | 所有近邻都与该原子元素相同 |
| `L10` | `fcc` | 两种元素的层沿一个立方轴交替，如 CuAu |
| `L12_A` | `fcc` | L1<sub>2</sub> 的面心，如 Cu<sub>3</sub>Au 中的 Cu |
| `L12_B` | `fcc` | L1<sub>2</sub> 的顶角，如 Cu<sub>3</sub>Au 中的 Au |
| `B2` | `bcc` | 八个第一近邻为另一种元素，如 CuZn |
| `zincblende_wurtzite` | `cubic_diamond`, `hexagonal_diamond` | 四个第一近邻为另一种元素，如 GaAs 和 ZnO |
| `boron_nitride` | `graphene` | 三个第一近邻为另一种元素，如六方 BN |
| `other` | 任意 | 不属于以上任何一种，如无序合金 |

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

*有序晶体，按元素着色，标题为找到的有序类型。上：纯铜、L1<sub>0</sub> CuAu、带两个亚晶格的 L1<sub>2</sub> Cu<sub>3</sub>Au 和 B2 CuZn。下：闪锌矿 GaAs、纤锌矿 ZnO、六方氮化硼，以及 64 个 Au 原子中有 4 个与 Cu 原子互换的 Cu<sub>3</sub>Au，按有序类型着色：近邻不再匹配任何亚晶格的原子为 other。*

原子的有序类型是其结构最优模板的有序类型；结构为 `other` 的原子有序类型也是 `other`。在无序固溶体中大多数原子同样是 `other`，某种有序类型的比例是与 [Warren–Cowley 参数](warren-cowley.md)并列的化学有序度量。

## 参数 { #parameters }

`PolyhedralTemplateMatching(structures=("fcc", "hcp", "bcc"), *, rmsd_cutoff=0.1, deformation_gradient=False, ordering=False, template_neighbors=False)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `structures` | str 的可迭代对象 | `("fcc", "hcp", "bcc")` | | 要寻找的结构：`fcc`、`hcp`、`bcc`、`ico`、`sc`、`cubic_diamond`、`hexagonal_diamond` 和 `graphene` |
| `rmsd_cutoff` | float64 | 0.1 | | 与最优模板偏差更大的原子为 `other`；0 表示不设截断 |
| `deformation_gradient` | bool | `False` | | 计算每个原子的弹性变形梯度 |
| `ordering` | bool | `False` | | 由 `element` 列识别化学有序 |
| `template_neighbors` | bool | `False` | | 按模板的顺序给出每个原子的近邻 |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 接收[所有分析](index.md#parameters)都有的参数。给定的近邻列表须包含每个原子的 18 个最近邻。不给时按需查找近邻，占用内存更少；金刚石和石墨烯结构还要看近邻的近邻，包含 18 个最近邻的列表（`NeighborList.build(system, num_neighbors=18)`）能更快地给出它们。

## 结果 { #results }

返回 `PTMResult`，它是一个 [`StructureResult`](index.md#results)，类型为 `other`、`fcc`、`hcp`、`bcc`、`ico`、`sc`、`cubic_diamond`、`hexagonal_diamond` 和 `graphene`，编号与 OVITO 相同，另有：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `rmsd` | (N,) float64 | | 缩放后与最优模板的均方根偏差；没有匹配时为 0 |
| `interatomic_distance` | (N,) float64 | Å | 所匹配晶格中最近邻之间的距离 |
| `orientation` | (N, 4) float64 | | 晶格相对其标准取向的旋转，四元数 (x, y, z, w) |
| `deformation_gradient` | (N, 3, 3) float64 or `None` | | 弹性变形梯度，从缩放到原子间距的模板到近邻 |
| `ordering` | (N,) int8 or `None` | | 化学有序，是 `ordering_names` 中的索引：`other`、`pure`、`L10`、`L12_A`、`L12_B`、`B2`、`zincblende_wurtzite` 和 `boron_nitride` |
| `correspondences` | (N,) uint64 | | 与模板匹配的近邻顺序，编码方式同 OVITO 的 Correspondences |
| `template_index` | (N,) int8 | | 匹配的是该结构的哪一个等价模板 |
| `neighbors` | (N, 16) `index_dtype` or `None` | | 按模板各点顺序排列的每个原子的近邻，超出其个数处为 -1 |

对应的列为 `ptm_structure`、`ptm_rmsd`、`ptm_interatomic_distance`、`ptm_orientation`，以及计算时才有的 `ptm_deformation_gradient`（每原子 9 个值，按行排列）和 `ptm_ordering`。与 OVITO 一样，超过 RMSD 截断值的原子为 `other`，但保留其最优模板的其他结果；没有匹配任何模板的原子各项为零。

## 错误 { #errors }

结构未知、没有结构或 RMSD 截断值为负时，构造函数抛出 `InvalidParameter`；近邻列表不包含 18 个最近邻时 `compute` 抛出该异常，做有序识别但没有 `element` 列时抛出 `MissingProperty`。

## 定义 { #definition }

先按原子的 Voronoi 胞中与各近邻共有的面所张的立体角，对其 18 个最近邻排序。对 fcc、hcp、二十面体、bcc 和简单立方，其中前 12、14 或 6 个构成一个凸包；其棱图化为规范形式后，可找出具有相同图的模板以及近邻映射到模板各点上的每一种方式。对金刚石结构，4 个最近邻和它们各自的 3 个近邻一起匹配，石墨烯则是 3 个和各自的 2 个。对每一种映射，把近邻中心化并缩放，用四元数方法求出使模板最接近它们的旋转；该拟合的均方根偏差（RMSD）挑出最优映射和结构。原子间距来自拟合的缩放因子，变形梯度是使缩放后的模板最接近近邻的线性映射。化学有序在同一模板上比较近邻的元素与有序结构的亚晶格。

距离完全相同的近邻（如完美晶体中）的顺序可能与 OVITO 不同。此时结构类型仍相同，但不匹配任何结构的原子可能报告另一个最优模板。

## 另见 { #see-also }

- [共近邻分析](cna.md)：更快，不给取向。
- OVITO [Polyhedral template matching](https://docs.ovito.org/reference/pipelines/modifiers/polyhedral_template_matching.html)。

!!! quote "请引用"
    [Larsen, Schmidt and Schiøtz (2016)](../reference/references.md#larsen2016)。

<!-- translated from e316a92a6e7e -->
