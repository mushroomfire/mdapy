# 切片

`mdapy.transform.slice` 保留平面一侧的原子，或平面附近一个薄层中的原子，做法同 OVITO 的 Slice 修改器：切开一个多晶、取半个圆柱、取一薄层来绘图。平面任意：其法向是任意矢量，或盒子矢量下的 Miller 指数。`slice_mask` 以掩码给出同样的选择，不生成新体系。

```python
from mdapy.build import build_crystal, build_polycrystal
from mdapy.transform import slice

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(10, 10, 10))
lower = slice(crystal, "z", 18.0)  # z ≤ 18 Å 的原子
upper = slice(crystal, "z", 18.0, invert=True)  # 其余原子
# 法向 [111]、厚 6 Å 的薄层，穿过盒子中心
slab = slice(crystal, (1, 1, 1), 31.3, width=6.0)
# 同一个面，用过一点代替到原点的距离
middle = crystal.box.origin + crystal.box.matrix.sum(axis=0) / 2
same = slice(crystal, (1, 1, 1), through=middle, width=6.0)
# 或用它在盒子矢量下的 Miller 指数，离盒子原点
# 1.5 个盒子面间距：仍是中心
also = slice(crystal, (1, 1, 1), 1.5, width=6.0, miller=True)
len(slab), len(same), len(also)  # 各 886 个原子
```

用掩码代替新体系，便于计数、绘图或组合，以及只作用于部分原子的平面：

```python
from mdapy.transform import slice_mask

kept = slice_mask(crystal, "z", 18.0)  # (N,) bool：slice 保留的原子
int(kept.sum())  # 2000；~kept 是 OVITO 选择模式会选中的原子
copper = crystal["element"] == "Cu"
lower_copper = slice(crystal, "z", 18.0, atoms=copper)  # 其余原子全部保留
```

穿过多晶的一个薄层，原子按结构着色：

```python
from mdapy.identify import CommonNeighborAnalysis
from mdapy.visualization import atom_colors, render

unit = build_crystal("fcc", 3.615, elements="Cu")
grains = build_polycrystal(unit, (80, 80, 80), 8, seed=3)
# 整个多晶的结构颜色，保存为一列
colors = atom_colors(grains, CommonNeighborAnalysis().compute(grains))
grains = grains.with_columns(rgb=colors)
middle = slice(grains, "z", 40.0, width=6.0)
render(
    middle, "images/slice.png", color=middle["rgb"], view="top", width=600, height=600
)
```

![穿过多晶的薄层](images/slice.png)

*从上方看穿过铜多晶中部、厚 6 Å 的薄层：晶粒为 fcc 的蓝色，晶界为白色。结构来自整个多晶，以颜色列保存；若只在薄层中判定，它的两个表面不会是 fcc。*

## 参数 { #parameters }

`slice(system, normal, distance=0.0, *, width=0.0, invert=False, miller=False, through=None, atoms=None)`，`slice_mask` 参数相同

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `normal` | (3,) float64 或 str | | | 平面法向的笛卡尔坐标，长度任意，或轴 `"x"`、`"y"`、`"z"`；给 `miller` 时为平面在盒子矢量下的 Miller 指数 $hkl$，不必是整数 |
| `distance` | float64 | 0 | Å 或 $d_{hkl}$ | 平面包含满足 $\hat{\mathbf n} \cdot \mathbf x$ = `distance` 的点 $\mathbf x$；给 `miller` 时，它距盒子原点 `distance` 个盒子面间距 $d_{hkl}$ |
| `width` | float64 | 0 | Å | 改为保留距平面小于 `width / 2` 的原子；0 时保留法向背离一侧的原子 |
| `invert` | bool | `False` | | 保留另外那部分原子 |
| `miller` | bool | `False` | | `normal` 是 Miller 指数 |
| `through` | (3,) float64 | `None` | Å | 平面经过的一点，代替 `distance` |
| `atoms` | 掩码或索引 | 全部 | | 平面作用于的原子；其他原子保留 |

原子按其所在位置取用，无论是否在盒内；不考虑它们的周期镜像。

### Miller 指数 { #miller-indices }

`miller=True` 时，三个数是平面在盒子矢量 $\mathbf a$、$\mathbf b$、$\mathbf c$ 下的 Miller 指数 $(hkl)$，`distance` 从一组平行平面中选出一个：该面包含盒子分数坐标 $\mathbf f$ 满足

$$
h f_1 + k f_2 + l f_3 = \text{distance} .
$$

的点。

`(0, 0, 1)` 取 0.5 时在 $\mathbf c$ 一半处切开盒子，`(1, 1, 1)` 取 1.5 时穿过盒子中心，与盒子形状无关：距离以盒子的面间距 $d_{hkl}$ 为单位从原点计数，$(h + k + l) / 2$ 即中心。

在矢量正交且等长的盒子中，平面 $(hkl)$ 垂直于笛卡尔矢量 $(h, k, l)$，两种方式给出同一平面。在其他盒子中则不然：在 hcp 晶体的六方盒子中（$\mathbf b$ 与 $\mathbf a$ 成 120°），盒子的 $(100)$ 面是晶体的一个棱柱面，沿 $\mathbf b$ 方向延伸，而笛卡尔法向 $(1, 0, 0)$ 的平面则横切它：

```python
import numpy as np
from mdapy.visualization import render, write_png

mg = build_crystal("hcp", 3.21, elements="Mg", repeat=(10, 10, 4))
# 盒子的 (1 0 0) 面，位于 a 的一半处：f1 = 0.5
prism = slice(mg, (1, 0, 0), 0.5, miller=True)
# 过盒子中心、笛卡尔法向 (1, 0, 0) 的面：x = 8.0 Å
middle = mg.box.origin + mg.box.matrix.sum(axis=0) / 2
across = slice(mg, (1, 0, 0), through=middle)
len(prism), len(across)  # 440 和 436 个原子
pictures = [render(s, view="top", width=500, height=500) for s in (prism, across)]
write_png("images/slice_miller.png", np.hstack(pictures))
```

![六方盒子的 (100) 面和垂直于 x 的平面](images/slice_miller.png)

*六方盒子中的镁，从上方看。左：盒子在 $\mathbf a$ 一半处的 $(100)$ 面保留盒子的一半，沿 $\mathbf b$ 切开。右：过中心的笛卡尔法向 $(1, 0, 0)$ 横切 $\mathbf b$。*

这些指数和面间距是盒子的（同 OVITO），不是晶体的。当盒子沿其矢量是整数个晶胞时（如 `build_crystal` 所生成），它们沿晶体方向，但对 $n$ 个晶胞，$d_{hkl}$ 是晶体的 $n$ 倍：在第一个例子的铜盒子中，$d_{111}$ = 20.9 Å，是其 (111) 原子层间距 2.09 Å 的十倍。由 `orientation` 旋转的晶体盒子矢量不同：请用笛卡尔法向切它。

## 结果 { #results }

`slice` 返回保留原子组成的新体系，原顺序、含所有列、盒子不变；`slice_mask` 返回这些原子的 (N,) bool 掩码，`system.filter(mask)` 把它变成同样的体系。掩码之外的原子是 OVITO 的 Slice 在选择模式下选中的原子。

## 错误 { #errors }

法向为零、不是三个数或轴未知、Miller 指数以轴给出、宽度为负、点不是三个数、同时给距离和点，以及所给原子不是该体系的掩码或索引时，`slice` 和 `slice_mask` 抛出 `InvalidParameter`。

## 定义 { #definition }

位于 $\mathbf x$ 的原子与平面的有符号距离为

$$
s = \hat{\mathbf n} \cdot \mathbf x - d
$$

其中 $\hat{\mathbf n}$ 为单位法向，$d$ 为距离；对原点为 $\mathbf o$ 的盒子使用 Miller 指数 $hkl$ 时，设原子在盒中的分数坐标为 $\mathbf f$，并用盒子的倒格矢构造 $\mathbf g = h\,\mathbf a^* + k\,\mathbf b^* +
l\,\mathbf c^*$，则

$$
s = (\mathbf g \cdot (\mathbf x - \mathbf o) - d)\, d_{hkl}
= (hkl \cdot \mathbf f - d)\, d_{hkl},
\qquad d_{hkl} = 1 / |\mathbf g| ;
$$

过点 $\mathbf p$ 时，$s = \hat{\mathbf n} \cdot (\mathbf x -
\mathbf p)$，或 $\mathbf g \cdot (\mathbf x - \mathbf p)\, d_{hkl}$。保留 $s \le 0$ 的原子，宽度 $w > 0$ 时保留 $|s| \le w/2$ 的原子。

## 另见 { #see-also }

- OVITO 的 [Slice](https://docs.ovito.org/reference/pipelines/modifiers/slice.html)，同样支持 Miller 指数、选择模式（这里是 `slice_mask`）和仅作用于选中原子（这里是 `atoms`）。
- 用 `"positions.z < 18"` 这样的条件[选择原子](../selecting.md)。

<!-- translated from 4c7151d4b9e2 -->
