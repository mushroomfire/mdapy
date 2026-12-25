# 位错分析 { #dislocation-analysis }

`DislocationAnalysis` 用 OVITO 的位错提取算法（DXA）找出晶体中的位错：穿过位错芯的线、每条线的 Burgers 矢量，以及它们相交处的结点。层错边缘的不全位错也能找出。不是位错的缺陷（如晶界、自由表面和空洞）则在其周围构成缺陷网格。

```python
import numpy as np
from mdapy.analysis import DislocationAnalysis
from mdapy.build import dislocation_quadrupole

# 铜中的一条刃位错和一条 Burgers 矢量相反的刃位错，每条分解为两个
# 相距 10 Å 的 Shockley 不全位错
system = dislocation_quadrupole(
    "fcc edge", 3.615, (168.4, 121.4, 75.4), (14, 8, 6), elements="Cu", dissociation=10
)
result = DislocationAnalysis("fcc").compute(system)
len(result.lines)  # 4 条不全位错
line = result.lines[0]
line.family  # 1/6<112>：Shockley 不全位错
line.burgers  # 晶格坐标系中的 [-1/6, -1/3, 1/6]，单位为 a
line.spatial_burgers  # Å，沿盒子各轴为 [-1.278, 0, 0.738]
line.loop, line.infinite  # True, True：直穿周期盒子
line.length  # Å，26.6
result.lengths()  # Å，{"1/2<110>": 0, "1/6<112>": 106.3, ..., "other": 0}
result.counts()  # 原子数，{"other": 120, "fcc": 3630, "hcp": 138, ...}
system = system.with_columns(result)  # dxa_structure, dxa_crystal_cluster
```

(111) 面内的一个空位圆盘坍塌成 Frank 环，在铜中它转变为层错四面体：六条 Shockley 不全位错和沿其棱的六条压杆位错（stair-rod），在结点处相交。

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import minimize

copper = build_crystal(
    "fcc",
    3.615,
    elements="Cu",
    orientation=[(1, -1, 0), (1, 1, -2), (1, 1, 1)],
    repeat=(14, 8, 4),
)
p = copper["positions"] - copper.box.matrix.diagonal() / 2
plane = p[np.argmin(np.abs(p[:, 2])), 2]  # 穿过中部的 (111) 面
disc = (np.abs(p[:, 2] - plane) < 0.3) & (np.linalg.norm(p[:, :2], axis=1) < 10)
relaxed = minimize(copper.filter(~disc), EAM.zhou(["Cu"]), max_force=1e-2).system

tetrahedron = DislocationAnalysis("fcc").compute(relaxed)
len(tetrahedron.lines), len(tetrahedron.junctions)  # 12 条线，6 个结点
tetrahedron.lengths()  # Å，{"1/6<112>": 68.8, "1/6<110>": 56.7, ...}
tetrahedron.lines[0].junctions  # 其首末两点处的结点
```

不全位错与它们之间的层错，以及四面体，由[渲染器](visualization/rendering.md)按各自族的颜色绘出，并带有所显示的原子和线的图例：

```python
from mdapy.visualization import render, write_png

kinds = {"1/2<110>": "perfect", "1/6<112>": "Shockley", "1/6<110>": "stair-rod",
         "1/3<100>": "Hirth", "1/3<111>": "Frank"}  # fmt: skip


def legend(found, shown):
    """The structures of the atoms shown and the families of the lines."""
    names = {found.names[k]: found.colors[k] for k in np.unique(found.structure[shown])}
    palette = DislocationAnalysis.FAMILY_COLORS[found.crystal]
    for family in sorted({line.family for line in found.lines}):
        names[f"{kinds.get(family, 'other')} {family}"] = palette[family]
    return names


hcp = result.structure == result.names.index("hcp")
not_fcc = tetrahedron.structure != tetrahedron.names.index("fcc")
pictures = [
    render(
        system,
        atoms=hcp,
        color=result,
        legend=legend(result, hcp),
        radius=0.8,
        dislocations=result,
        burgers_vectors=True,
        burgers_scale=5,
        width=640,
        height=500,
    ),
    render(
        relaxed,
        atoms=not_fcc,
        color=tetrahedron,
        legend=legend(tetrahedron, not_fcc),
        radius=0.6,
        dislocations=tetrahedron,
        width=640,
        height=500,
    ),
]
write_png("images/dislocations.png", np.hstack(pictures))
```

![不全位错和层错四面体](images/dislocations.png)

*左：四条 Shockley 不全位错（琥珀色）及其 Burgers 矢量（灰色箭头），每对之间是其层错的两层 hcp 原子（红色），其中一处跨过周期边界。右：弛豫后的 Frank 环形成的层错四面体，沿其棱为 Shockley 不全位错（琥珀色）和压杆位错（品红色），还有四面体各面的 hcp 原子和角上的其他原子（白色）。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `crystal` | str | | | 晶体：`fcc`、`hcp`、`bcc`、`cubic_diamond` 或 `hexagonal_diamond` |
| `circuit_length` | int32 | 14 | | 能找出位错线的最长 Burgers 回路的边数；至少为 3 |
| `stretch` | int32 | 9 | | 回路为跟踪位错线可再增长的边数 |
| `perfect_only` | bool | `False` | | 只找全位错：层错原子视为其他结构，不全位错合成一条线 |
| `point_separation` | float64 | 2.5 | | 沿线的点的稀疏程度：每个点是找到的一段点的平均，线越宽这段越长；0 表示全部保留 |
| `smoothing` | int32 | 1 | | 位错线的平滑步数 |
| `mesh_smoothing` | int32 | 8 | | 缺陷网格的平滑步数 |
| `interface_mesh` | bool | `False` | | 同时给出界面网格（回路在其上运行） |
| `low_ca_ratio` | bool | `False` | | 用于 c/a 较低的 `hcp`：12 个最近邻不呈 hcp 的原子，把这些近邻沿该原子的 c 轴拉伸到理想 c/a 后再判断一次 |
| `core_atoms` | bool | `False` | | 同时给出每条线芯部的原子，[见下文](#core-atoms) |

`compute(system, *, progress=None, cancel=None)` 接收[所有分析](index.md#parameters)都有的 `progress` 和 `cancel`，但不接收近邻列表。任何两个原子不能位于同一位置。

结构类型即 OVITO 位错分析中的类型，按晶体确定：`fcc` 或 `hcp` 时为 fcc 和 hcp（各自是对方的层错），`bcc` 时为 bcc，任一种金刚石时为立方和六方金刚石。回路越长，能找到芯越宽的位错，耗时也越长。

当 c/a 低于约 1.15 时，hcp 的 12 个最近邻不再构成它的壳层，其原子被视为其他结构。给 `low_ca_ratio=True` 时，原子的 c 轴是其 6 个最近邻构成的两个三角形之间的方向，它的 14 个最近邻沿该轴拉伸到理想 c/a；这样热晶体直到 c/a 约 0.75 仍为 hcp，与 OVITO 一致。该选项对其他晶体不起作用。

```python
from mdapy.build import build_crystal

hcp = build_crystal("hcp", 3.0, c=3.0, elements="Mg", repeat=(8, 5, 5))
DislocationAnalysis("hcp").compute(hcp).counts()["hcp"]  # 0
DislocationAnalysis("hcp", low_ca_ratio=True).compute(hcp).counts()["hcp"]  # 400，全部
```

## 结果 { #results }

返回 `DislocationResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `crystal` | str | 所分析的晶体 |
| `lines` | `DislocationLine` 元组 | 位错线 |
| `junctions` | (J, 3) float64 | 三条或更多线相交的点（Å），位于盒内 |
| `structure` | (N,) int8 | 每个原子的结构类型，是 `names` 中的索引；对应的列为 `dxa_structure` |
| `names` | str 元组 | `other`、`fcc`、`hcp`、`bcc`、`cubic_diamond`、`hexagonal_diamond` |
| `colors` | (3,) float64 元组 | 每种结构的默认颜色 |
| `crystal_cluster` | (N,) int64 | 每个原子所属的晶体团簇，不属于任何团簇时为 −1；对应的列为 `dxa_crystal_cluster` |
| `clusters` | `CrystalClusters` | 晶体团簇 |
| `defect_mesh` | `TriangleMesh` | 非位错缺陷周围的表面，在位错线自由端处封闭，法向指向晶体内部 |
| `defect_atoms` | (V,) int64 | 缺陷网格每个顶点处的原子，位错线末端处为 −1 |
| `interface_mesh` | `TriangleMesh` or `None` | 好晶体与其余部分之间的网格，给 `interface_mesh=True` 时有 |
| `interface_atoms` | (V,) int64 or `None` | 其每个顶点处的原子 |
| `core_atoms` | (N,) int64 or `None` | 每个原子所在芯的位错线在 `lines` 中的索引，不在任何芯中的原子为 −1；给 `core_atoms=True` 时有；对应的列为 `dxa_core_atoms` |
| `lengths()` | dict of str to float64 | 晶体各族位错线的总长度（Å），`other` 排在最后 |
| `total_length` | float64 | 位错线总长度（Å） |
| `densities()` | dict of str to float64 | 单位盒子体积内各族位错线的长度（Å⁻²），`other` 排在最后；乘以 10<sup>20</sup> 即为 m⁻² |
| `density` | float64 | 单位盒子体积内位错线的总长度（Å⁻²） |
| `counts()` | dict of str to int64 | 按名称给出每种结构的原子数 |
| `write(path)` | | 把位错线、晶体团簇和缺陷网格写为 CA 文件，见下文 |

`DislocationLine`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `points` | (P, 3) float64 | 沿线的点（Å），展开的：相邻的点跨过周期边界时也彼此靠近 |
| `burgers` | (3,) float64 | 其晶体团簇晶格坐标系中的 Burgers 矢量，单位为晶格常数 |
| `spatial_burgers` | (3,) float64 | 沿盒子各轴的 Burgers 矢量（Å），按晶体团簇的取向和拉伸得到；若线周围 7 Å 以内的晶格相对团簇转动超过 3°（如一个团簇包含两个晶粒时），则按该处晶格的取向得到 |
| `cluster` | int32 | 晶格坐标系所属的晶体团簇 |
| `family` | str | Burgers 矢量所属的族，或 `other` |
| `length` | float64 | 长度（Å） |
| `loop` | bool | 线是否自身闭合：位错环，或穿过周期边界的线 |
| `infinite` | bool | 是否经周期边界闭合 |
| `junctions` | (int32, int32) | 其首末两点处的结点，自由端和闭合线的两端为 −1 |
| `character()` | (P,) float64 | 每个点处位错线与 `spatial_burgers` 之间的夹角（度）：螺位错为 0，刃位错为 90 |

各晶体的 Burgers 矢量族：

| 晶体 | 族 |
|---|---|
| `fcc` | `1/2<110>` 全位错，`1/6<112>` Shockley，`1/6<110>` Lomer–Cottrell 锁的压杆位错，`1/3<100>` Hirth，`1/3<111>` Frank，`1/6<310>` 和 `1/3<110>` 是两个 {111} 面上的 Shockley 不全位错以其他方式相交处的压杆位错 |
| `bcc` | `1/2<111>`、`<100>`、`<110>` |
| `cubic_diamond` | `1/2<110>`、`1/6<112>`、`1/6<110>`、`1/3<111>` |
| `hcp` | `1/3<11-20>`、`<0001>`、`<1-100>`、`1/3<1-100>`、`1/3<11-23>` |
| `hexagonal_diamond` | `1/3<11-20>`、`<0001>`、`<1-100>`、`1/3<1-100>` |

`CrystalClusters`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `structure` | (C,) int8 | 每个团簇的结构类型，是 `names` 中的索引 |
| `sizes` | (C,) int64 | 每个团簇的原子数 |
| `orientation` | (C, 3, 3) float64 | 把其晶格坐标系（单位为晶格常数）中的矢量变为沿盒子各轴的矢量（Å）的矩阵 |

立方晶体的晶格坐标系即其立方晶胞的坐标系；hcp 和六方金刚石的晶格坐标系中 c 沿 z、a<sub>1</sub> 沿 x，单位为具有相同最近邻距离的立方晶格常数（hcp 时为 √2 a）。在晶格对称性允许的各坐标系中，晶体团簇取最接近盒子各轴的那个，使得沿盒子放置的晶体，其晶格 Burgers 矢量按通常的方式书写。

`render(system, dislocations=result)` 把位错线画成按各族着色的管，并在周期边界处切开；其颜色为 `DislocationAnalysis.FAMILY_COLORS[crystal]`，或给 `dislocation_color` 时按下文的位错特征着色，或用一种颜色。给 `burgers_vectors=True` 时，从每条线的中点画一个箭头表示其在空间中的 Burgers 矢量，长度放大 `burgers_scale` 倍。`mesh=result.defect_mesh` 绘制缺陷网格。

### 螺与刃 { #screw-and-edge }

`line.character()` 给出每个点处位错线与其 Burgers 矢量的夹角，由该点前后的点得到（闭合线跨过其两端）：线为螺型时 0°，为刃型时 90°。fcc 刃位错的 Shockley 不全位错（如第一个例子中的）是 60° 不全位错，螺位错的是 30° 不全位错：

```python
angles = result.lines[0].character()  # 度，每个点约为 60
weights = np.linalg.norm(np.gradient(result.lines[0].points, axis=0), axis=1)
np.average(angles, weights=weights)  # 60，沿线的平均值
```

沿一个位错环，该角度从线沿 Burgers 矢量处的螺型变到线垂直于它处的刃型。

`render(..., dislocation_color="character")` 按该角度给线的每一段着色，用色图 coolwarm，从螺型的蓝色到刃型的红色：刃位错的 60° 不全位错与螺位错的 30° 不全位错并列，每对之间带有其层错：

```python
from mdapy.visualization import colormap

screws = dislocation_quadrupole(
    "fcc screw", 3.615, (168.4, 121.4, 75.4), (6, 8, 10), elements="Cu", dissociation=10
)
split = DislocationAnalysis("fcc").compute(screws)
shades = colormap(np.array([0.0, 30.0, 60.0, 90.0]), "coolwarm", value_range=(0, 90))
angles = dict(zip(("0°, screw", "30°", "60°", "90°, edge"), shades))
pictures = [
    render(
        crystal,
        atoms=found.structure == found.names.index("hcp"),
        color=(0.75, 0.75, 0.75),  # 灰色，与线的颜色区分
        radius=0.6,
        dislocations=found,
        dislocation_color="character",
        legend=angles,
        width=640,
        height=500,
    )
    for crystal, found in ((system, result), (screws, split))
]
write_png("images/dislocation-character.png", np.hstack(pictures))
```

![按与 Burgers 矢量夹角着色的不全位错](images/dislocation-character.png)

*刃位错（左）的 Shockley 不全位错与 Burgers 矢量成 60°，螺位错（右）的成 30°，从螺型的蓝色到刃型的红色着色，每对之间层错的 hcp 原子为灰色。*

### 芯原子 { #core-atoms }

给 `core_atoms=True` 时，结果给出哪些原子构成每条线的芯：`core_atoms` 为每个原子保存其位错线在 `lines` 中的索引，不在任何芯中的原子为 −1。一条线的芯是其 Burgers 回路所围的坏晶体，见[定义](#definition)。这与原子的结构类型无关：坏晶体边缘的晶体原子也是芯原子。

```python
cores = DislocationAnalysis("fcc", core_atoms=True).compute(system)
core = cores.core_atoms  # 每个原子所属的线，没有则为 -1
np.bincount(core[core >= 0])  # 原子数，不全位错芯中为 [42, 42, 42, 42]
np.bincount(cores.structure[core >= 0])  # [120, 23, 25]：other、fcc 和 hcp
system.with_columns(cores)  # 同时带 dxa_core_atoms 列

shown = core >= 0
picture = render(
    system,
    atoms=shown,
    color=cores,
    legend=legend(cores, shown),
    radius=0.8,
    dislocations=cores,
    width=640,
    height=500,
)
write_png("images/dislocation_cores.png", picture)
```

![四条不全位错芯中的原子](images/dislocation_cores.png)

*第一个例子中四条 Shockley 不全位错芯中的原子，按其结构类型着色，位于位错线（琥珀色）周围。*

终止于自由表面的线，其芯包含直到表面为止的坏晶体，但不包含其回路铺展到的表面原子。线终止于其他坏晶体（如晶界）时，离其最后回路比离边界其余部分更近的原子属于它的芯。同时处于两条线芯中的原子（如在结点处）归于 `lines` 中靠前的那条。

### 只分析部分原子 { #some-atoms-only }

只分析部分原子（如合金的一个亚晶格）时，分析由这些原子构成的体系；其他原子就像不存在一样。砷化镓是两个 fcc 晶格构成的闪锌矿，其中的镓是 fcc：

```python
from mdapy.build import dislocation_quadrupole

gaas = dislocation_quadrupole(
    "diamond screw", 5.65, (119.0, 53.8, 59.5), (6, 10, 3), elements=("Ga", "As")
)
gallium = gaas["element"] == "Ga"
found = DislocationAnalysis("fcc").compute(gaas.filter(gallium))
[line.family for line in found.lines]  # ["1/2<110>", "1/2<110>"]
structure = np.zeros(len(gaas), dtype=np.int8)  # 所有原子的，As 为 other
structure[gallium] = found.structure
```

逐原子结果是被分析原子的结果，按它们的顺序排列。

### CA 文件 { #ca-files }

`result.write("dislocations.ca")` 把结果写为 OVITO 的晶体分析文件（版本 6），OVITO 打开它与打开自己位错分析的文件一样；`read_dislocations` 读回这样的文件以及 OVITO 写出的文件：

```python
from mdapy.analysis import read_dislocations

result.write("dislocations.ca")
again = read_dislocations("dislocations.ca")
again.lengths()  # Å，同 result.lengths()
```

该文件包含盒子、各结构及其 Burgers 矢量族（颜色取自 `FAMILY_COLORS`）、晶体团簇及其结构、取向和大小、每条线及其点、晶格坐标系中的 Burgers 矢量和所属团簇、结点，以及缺陷网格（三角形按 OVITO 的保存方式反向排列）。OVITO 以 float32 保存团簇取向，因此它给出的空间 Burgers 矢量与 `spatial_burgers` 相差约 $10^{-6}$ Å。后缀 `.gz`、`.bz2`、`.xz` 或 `.zst` 表示压缩文件；OVITO 能读 `.gz`。OVITO 在其统计中以每族的一个矢量命名该族，如 `1/2<011>`。

文件不含原子：读回的结果中 `structure` 和 `crystal_cluster` 为空，每个顶点处的 `defect_atoms` 为 −1。它的 `spatial_burgers` 是按每个团簇取向得到的，即使线周围的晶格相对团簇有转动也如此；晶体取文件中给定的那个，对 OVITO 的文件则取各团簇中原子总数最多的那种结构类型。`read_dislocations` 读取版本 5 到 7（多帧文件只读第一帧），文件不符合格式时抛出 `FileFormatError`。CA 文件不含原子，因此读取体系的 `mdapy.io.read` 和 `read_trajectory` 不读它，它们对 `.ca` 文件的错误消息会指向 `read_dislocations`。

## 错误 { #errors }

`crystal` 未知、`circuit_length` 小于 3、`stretch`、`smoothing` 或 `mesh_smoothing` 不是不小于 0 的整数，以及 `point_separation` 为负或不是有限值时，构造函数抛出 `InvalidParameter`；周期盒子太短，以致原子遇到自身周期镜像或网格的某条棱跨过其一半时，`compute` 抛出该异常（请先复制体系）。

## 局限 { #limits }

- **晶界。** 在小角度晶界和孪晶界中，分析能很好地找到位错。在一般晶界中它只找到一部分，而且它在那里找到的线究竟是什么并不清楚；其数量和长度取决于边界原子被归给哪个晶粒。不要从这类边界中的线得出结论。OVITO 对它自己的分析也这样说。
- **小位错环。** 由于线经过平滑，得到的长度短于 2πR：半径 10 Å 时短 7 %，18 Å 时短 2 %。
- **宽不全位错。** 给 `perfect_only` 时，相距超过约 12 Å 的两个不全位错不会合成一条全位错线，而被略去；更大的 `circuit_length` 和 `stretch`（如 20 和 12）可达到 20 Å。
- **无序。** 原子随机移动 0.15 Å 的晶体中线仍能保持；0.2 Å 时断裂，0.25 Å 时一条也找不到。室温下铜原子的振动幅度约 0.08 Å。
- **单位。** 位置以 Å 为单位：原子之间空的空间的判定像 OVITO 一样把截断半径的五倍当作长度的平方使用，因此用其他长度单位会什么也找不到。
- **原子顺序。** 当回路可以走两条路时，由原子顺序决定；换一种顺序长度改变约 1 %。对相同顺序，每次运行、任意线程数下结果相同。
- **转动的晶格。** 线周围的晶格相对其团簇平均取向转动超过 3° 时（如包含两个晶粒的团簇或强烈弯曲的晶体），空间 Burgers 矢量是线周围晶格的。此时晶格取向不同处各线的空间矢量在结点处不必相加为零；同一团簇的晶格矢量 `burgers` 则相加为零。

## 结果与 OVITO 的差异 { #where-the-results-differ-from-ovito }

在直位错、分解位错和弯曲位错、位错环、锁、层错四面体、孪晶、小角度晶界和有限温度晶体上，两个程序找到相同的线，族和 Burgers 矢量相同，长度相差约 0.5 % 以内。它们的不同之处如下：

- **结点。** 线相交处，一个程序可能给出一段短的结点线，而另一个给出四条线的节点，或把一条线分成两段；Burgers 矢量之和相同。bcc 中两个交叉的环在 MDAPY 中构成一个八线节点，在 OVITO 中构成两个四线节点，总长多 4 %。
- **晶体薄片。** 在少于 100 个原子的团簇中追踪到的线（如紧邻锁的外禀层错内的那层晶体），按与之相关的最大晶体团簇给出。OVITO 保留该薄片的坐标系，其取向拟合很差：它在那里的 Burgers 矢量偏差可达 0.5 Å，也不一定是晶格矢量。
- **晶界。** 晶体之外的原子取其周围大多数晶体原子的团簇，而 OVITO 取其剖分列出的第一个原子的团簇。于是 MDAPY 的界面网格落在边界原子上，OVITO 的向外一层，在一般晶界中 MDAPY 找到的线长多 6 到 11 %；OVITO 自身的长度随原子顺序变化约 4 %。
- **转动的晶格。** MDAPY 给出线周围晶格的空间 Burgers 矢量（如上）；OVITO 给出团簇平均取向下的。
- **族。** OVITO 把 fcc 的压杆位错 `1/6<310>` 和 `1/3<110>` 命名为 "Other"。
- **剖分的简并。** 完美晶格中，位于一个圆上的四个原子可沿任一对角线分开。MDAPY 移动原子至多 $10^{-4}$ Å 来确定，OVITO 有自己的规则：两者网格在那里的三角形可以不同，面积不变。
- **晶格坐标系。** 在晶格对称性允许的各坐标系中，两者都给团簇取最接近盒子各轴的那个；两个同样接近时可能取不同的，此时晶格 Burgers 矢量相差一个晶格转动，空间矢量则相同。

- **芯原子。** `core_atoms=True` 给出的结果与 OVITO 标记位错芯原子的选项在粒子属性 `Dislocation` 中给出的相同（线的编号除外）。在位错环、带结点的交叉环、穿过半径 7 Å 坏晶体区域或绕过半径 4.5 Å 空洞的环，以及沿线方向长 7 到 11 Å 的周期盒子中的直线上，两者标记相同的原子，最多相差三个（出现在剖分不同处，即上述简并），这里指 macOS 上的 OVITO；Linux 上的 OVITO 在某些环旁多标记至多 11 个好晶体原子，在下述长线旁也是如此，而 MDAPY 在两种系统上结果相同。两者的不同之处：
    - 在穿过沿线方向更长的周期盒子的线上（铜约 9 Å 起，铁约 12 Å 起），OVITO 3.18.0 在线的某一处标记芯旁 3 到 15 个好晶体原子，这些原子不在其界面网格上或内部；在 25 Å 及更长的盒子中，它还可能使线的一部分没有芯原子：53 Å 的盒子中某不全位错有 37 Å 如此。MDAPY 在这类线的每个周期中标记相同的原子。
    - 线终止于自由表面时，两个程序的线端在表面上相距几 Å，紧邻的芯原子也不同：在穿过 13 Å 厚板的两条不全位错上，44 个中有 3 个不同。
    - 线终止于其回路绕不过去的坏晶体时，两者对该处原子的划分不同，线本身在那里也不同：对打断一个环的半径 9 Å 坏晶体区域，MDAPY 标记 146 个原子中的 103 个，OVITO 标记 80 个，其中 67 个相同。
    - 在环上半径 6 Å 的空洞周围（其四面体接近算作空的空间的尺寸），MDAPY 多标记 4 个原子（共 169 个）。

OVITO 只分析选中原子的选项这里没有：请分析由那些原子构成的体系，[见上文](#some-atoms-only)。

## 定义 { #definition }

晶体原子由自适应截断半径的共近邻分析找出，规则与 OVITO 位错分析相同，并把它们的近邻按所属晶格理想近邻的顺序排列。结构相同、近邻可经晶格的一个旋转相互对应的相邻原子构成一个晶体团簇，共用一个晶格坐标系；相接触的两个团簇，或同时接触第三个团簇的两个团簇，由它们坐标系之间的旋转联系起来。原子的 Delaunay 剖分的每条棱得到一个理想矢量，即完美晶体中它两端原子之间的矢量，沿晶体原子的近邻，至多走四步；不属于任何团簇的原子取其近邻晶体原子中大多数的团簇。

当六条棱的理想矢量都已知，沿每个面相加为零，坐标系之间的旋转沿每个面也闭合，即弹性映射在那里相容时，四面体是好的。界面网格由好四面体与其余部分之间的面组成。Burgers 回路是沿界面网格的一条有 $n$ 条棱的闭合路径；它的 Burgers 矢量

$$
\mathbf b = \sum_{k=1}^{n} \mathsf R_k \, \mathbf v_k
$$

是其各棱理想矢量 $\mathbf v_k$ 之和，每个矢量由 $\mathsf R_k$ 旋转到第一条棱的坐标系中。不闭合的回路（$\mathbf b \neq 0$）围住位错：按从短到长寻找，至多 `circuit_length` 条棱，每个回路沿其位错线向两个方向扫过网格的三角形并占用它们，途中各回路的中心就是线上的点。回路彼此靠拢的线在结点处相遇，若只有两条则相连；围绕其余回路之间留下的孔洞的回路，找出那里缺失的线。没有被任何回路占用的网格面，在位错线自由端处封闭，构成缺陷网格。Burgers 矢量随后以晶体某个团簇的坐标系给出，每条线的走向取它主要沿着的那个坐标轴的正方向，最后对线做粗化和平滑。

一条线的芯由其回路所占三角形背后的坏四面体（既不好也不是空的空间的四面体）以及从它们出发经其他坏四面体可到达的坏四面体组成。当坏四面体可从几条线的三角形或缺陷网格的三角形到达时，它归于按四面体逐个计步最近的那个：线优先于缺陷网格，靠前的线优先于其他线。一条线的芯原子是其四面体角上的原子。

位错线的走向及其 Burgers 矢量与 OVITO 一致，[`insert_dislocation`](../structures/build/dislocations.md) 和结构构建器的位错模型也遵循它：沿 +z，分析找到放入的那个 Burgers 矢量。按 Hirth 和 Lothe 的约定（FS/RH）则相反。

!!! quote "请引用"
    [Stukowski and Albe (2010)](../reference/references.md#stukowski2010) 和 [Stukowski, Bulatov and Arsenlis (2012)](../reference/references.md#stukowski2012dxa)。

## 另见 { #see-also }

- OVITO [Dislocation analysis (DXA)](https://docs.ovito.org/reference/pipelines/modifiers/dislocation_analysis.html)，同一方法，亦为参照。
- 构建位错见[位错](../structures/build/dislocations.md)，缺陷原子见[共近邻分析](cna.md)和[面缺陷](planar-faults.md)，另见[表面网格](surface-mesh.md)。

<!-- translated from 54be00f3e5c3 -->
