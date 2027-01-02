# 填充分子

`pack_molecules` 把分子放在随机的位置，取随机的取向，并保证任意两个分子都不重叠。可以用它搭建一盒水、几种液体的混合物、溶质周围的溶剂，或者金属表面上的水。整个过程只涉及几何，不用势函数。分子是刚性的，内部也不做任何模拟。

```python
import mdapy as mp
from mdapy.build import Block, Sphere, add_vacuum, build_crystal, pack_molecules
from mdapy.io import write

# 边长 31 Å 的立方盒子，装 1 g/cm³ 的 SPC/E 水，带键、键角和电荷
water = pack_molecules(mp.Box(31.0), "SPC/E", density=1.0, seed=1)
write("water.data", water)  # atom_style 为 full 的 LAMMPS data 文件

# 每个乙醇分子配四个水分子
mixture = pack_molecules(
    mp.Box(31.0), ["water", "ethanol"], density=0.93, fractions=[0.8, 0.2], seed=1
)

# 铜上的一层水膜：铜原子留在原处
slab = add_vacuum(build_crystal("fcc", 3.615, elements="Cu", repeat=(9, 9, 3)), 25.0)
film = pack_molecules(slab, "water", density=1.0, region=Block(z=(0, 24)), seed=1)

# 一个液滴
ball = Sphere([22.0, 22.0, 22.0], 15.0)
droplet = pack_molecules(mp.Box(44.0), "water", density=1.0, region=ball, seed=1)
```

下面的代码画出这四个结构：

```python
import numpy as np
from mdapy.visualization import render, write_png

pictures = [
    render(
        system,
        representation="space_filling",
        view=(-0.35, 1.0, -0.3),
        box_radius=0.1,
        width=450,
        height=400,
        legend=True,
    )
    for system in (water, mixture, film, droplet)
]
rows = [np.hstack(pictures[:2]), np.hstack(pictures[2:])]
write_png("images/molecules.png", np.vstack(rows))
```

![水、混合物、铜上的水膜和液滴](images/molecules.png)

*水（左上），水和乙醇（右上），铜上的水膜（左下），以及较大盒子里的液滴（右下）。*

得到的结构只是模拟的起点：分子互不重叠，但还没有形成真实液体中的氢键。接下来用你选择的势函数弛豫并平衡它，例如用 LAMMPS 中的经典力场。也可以用预训练的 [MIRAP](../../simulation/potentials/mirap.md) 模型，它是在分子数据集 SPICE 上训练的，既不需要电荷，也不需要键。由于截断半径有限，它不包含长程库仑相互作用：

<!-- skip-test -->
```python
from mdapy.calculators import MIRAP
from mdapy.simulation import minimize

# https://github.com/mushroomfire/MIRAP_models/releases/download/v1.0/mirap-m-spice2.txt.xz
potential = MIRAP("mirap-m-spice2.txt.xz")  # H C N O F P S Cl Br I
relaxed = minimize(mixture, potential, max_force=0.05).system
```

## 分子 { #molecules }

写出下表中分子的名称，或者传入一个 `System`，里面是一个分子的全部原子。`build_molecule(name)` 返回表中的分子，`MOLECULES` 列出它们的名称。

| 名称 | 几何构型的来源 |
|---|---|
| `"water"` | 实验，[Hoy 和 Bunker (1979)](../../reference/references.md#hoy1979) |
| `"SPC/E"`、`"TIP3P"` | [Berendsen 等 (1987)](../../reference/references.md#berendsen1987) 和 [Jorgensen 等 (1983)](../../reference/references.md#jorgensen1983) 的水模型，带各自的电荷 |
| `"methanol"` | 实验，[Venkateswarlu 和 Gordy (1955)](../../reference/references.md#venkateswarlu1955) |
| `"ethanol"` | 反式构象，[Coussan 等 (1998)](../../reference/references.md#coussan1998) |
| `"methane"` | 实验，[Hirota (1979)](../../reference/references.md#hirota1979) |
| `"ammonia"`、`"carbon dioxide"`、`"benzene"` | 实验，[Herzberg (1966)](../../reference/references.md#herzberg1966) |
| `"nitrogen"`、`"oxygen"` | 实验，[Huber 和 Herzberg (1979)](../../reference/references.md#huber1979) |

这些分子有键和键角，没有二面角，只有两个水模型带电荷。在混合物里，其他分子的原子电荷为 0。键和键角按元素组合分类型，每种组合一个类型，按它们在拓扑中第一次出现的顺序编号。

你自己的分子会保留拓扑和各列，例如电荷、质量和类型。分子必须是完整的一块；如果带有 `image` 标志，`pack_molecules` 会先把它拼完整。离子就是只有一个原子的体系：

```python
sodium = mp.System([[0.0, 0.0, 0.0]], elements="Na").with_columns(charge=[1.0])
chloride = mp.System([[0.0, 0.0, 0.0]], elements="Cl").with_columns(charge=[-1.0])
brine = pack_molecules(
    mp.Box(31.0), ["SPC/E", sodium, chloride], [960, 18, 18], tolerance=2.2, seed=1
)
```

## 区域 { #regions }

`region` 把分子限制在盒子的一部分里。不只是分子中心，每个原子都在区域之内。

| 区域 | 含义 |
|---|---|
| `Sphere(center, radius)` | 球 |
| `Cylinder(center, radius, axis="z")` | 沿一个盒子矢量、贯穿整个盒子的圆柱 |
| `Block(x=None, y=None, z=None)` | 盒子中最低坐标和最高坐标之间的部分。`Block(z=(14, 40))` 是一层，`z=(14, None)` 从 14 Å 一直到盒子的面 |

设 `outside=True` 时，区域改为盒子的其余部分，例如气泡周围的水。区域可以跨越周期边界，但不能比周期盒子还大。在三斜盒子里，`Block` 的坐标沿各个面的法线方向量取。

每次调用只有一个区域。如果不同的分子要放在不同的地方，就把上一次的结果作为下一次的起点：

```python
box = mp.Box([30.0, 30.0, 50.0])
lower = pack_molecules(box, "water", density=1.0, region=Block(z=(0, 25)), seed=1)
layers = pack_molecules(lower, "benzene", density=0.87, region=Block(z=(25, 50)), seed=1)
```

## 参数 { #parameters }

`pack_molecules(into, molecules, counts=None, *, density=None, fractions=None, region=None, tolerance=2.0, seed=None, progress=None, cancel=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `into` | `System`、`Box` 或数组 | | Å | 要填充的盒子，可以是周期的，也可以不是；或者一个体系，它的原子都留在原处 |
| `molecules` | str、`System` 或它们的列表 | | | 分子的种类 |
| `counts` | int32 或 int32 列表 | | | 每种分子的个数。`counts` 和 `density` 只给一个 |
| `density` | float64 | | g/cm³ | 填入分子的总质量除以自由体积 |
| `fractions` | float64 列表 | | | 与 `density` 一起用，指每种分子占分子总数的份额，会归一化为总和等于 1。多于一种分子时必须给出 |
| `region` | `Sphere`、`Cylinder` 或 `Block` | 整个盒子 | Å | 分子的原子所在的区域 |
| `tolerance` | float64 | 2.0 | Å | 不同分子的原子之间，以及分子与 `into` 的原子之间的最小距离 |
| `seed` | int64 或 `numpy.random.Generator` | | | 决定随机的位置和取向。同一个种子总是得到同一个结构，与线程数无关 |
| `progress`、`cancel` | 可调用对象、`CancelToken` | | | 见[并行](../parallelism.md#progress-and-cancellation)。`progress` 收到的是已经没有重叠的分子数 |

**自由体积**是区域中与 `into` 的每个原子都相距至少 `tolerance` 的部分。既没有区域也没有其他原子时，它就是盒子的体积。其他情况下用至多大约一百万个随机点来测量，对本页的结构，误差约为 0.1 %。

## 结果 { #results }

`pack_molecules` 返回一个 `System`，盒子就是 `into` 的盒子。`into` 的原子排在最前面，没有任何改变，后面是分子，一种接一种。

- `molecule` 给分子编号，从 1 开始，或者从 `into` 中最大的编号往后接着编。`into` 中没有编号的原子为 0。
- 原子都卷回了盒内。`image` 说明怎样把被盒子切开的分子拼回去，例如用 [`unwrap`](transform.md)。
- 键、键角、二面角和反常二面角的类型按分子的种类依次往后编号。因此水的 O–H 键和乙醇的 O–H 键类型不同，因为力场对它们的处理不同。
- 只有 `into` 或你的某个分子带 `type` 列时，结果才有这一列，这时原子的类型也按分子的种类依次往后编号。没有这一列时，LAMMPS 文件里每种元素一个原子类型。

其余各列的填法与 [`combine`](combine.md) 相同。分子各列中的矢量，例如偶极矩，不会跟着分子转动。

## 工作原理 { #how-it-works }

分子一开始放在随机的点上，这些点均匀地分布在自由体积中。然后最小化一个表示重叠的罚函数，每个分子作为刚体平移和转动。始终卡住的分子会挪到别的地方，再重新最小化，重复的次数有上限。这就是 Packmol 的方法（[Martínez 和 Martínez 2003](../../reference/references.md#martinez2003)、[Martínez 等 2009](../../reference/references.md#martinez2009)）。

在 Apple M5 上用四个线程，填充 1.0 g/cm³ 的 10 000 个水分子大约需要 0.1 s，100 000 个大约需要 1 s。越接近能放下的最大密度，用时越长；对水，用默认的容差时，这个密度约为 2.1 g/cm³。

## 错误 { #errors }

遇到下面的情况，`pack_molecules` 抛出 `InvalidParameter`：

- 分子放不下。错误信息会说明为其中多少个分子找到了位置，由此可以知道个数或密度要减少多少。也可以改用更大的区域或更小的容差；
- 区域在盒子之外、没有自由体积，或者比周期盒子还大；
- 周期盒子比 `tolerance` 还薄；
- `counts` 和 `density` 都给了或都没给，几种分子给了密度却没有给 `fractions`，或者某个值的形状或符号不对；
- 给了密度，但原子既没有元素也没有质量；
- 分子的名称未知，或者盒子切断了你的分子的某个键。

## 另请参阅 { #see-also }

- [合并原子体系](combine.md)把一个体系的原子原样加到另一个体系里。
- [拓扑](../topology.md)描述键、键角和二面角。
- [多晶](polycrystals.md#molecules)也可以由完整的分子构成。

<!-- translated from 863b6728baed -->
