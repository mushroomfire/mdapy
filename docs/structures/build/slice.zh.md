# 切片

`mdapy.transform.slice` 沿一个平面切开体系，保留平面某一侧的原子，或者平面附近一层的原子，和 OVITO 的 Slice 修改器一样。可以用它查看多晶的内部，把圆柱切成两半，或者只画一个薄层。平面的法向可以用一个矢量给出，也可以给出平面在盒子矢量下的 Miller 指数。

```python
from mdapy.build import build_crystal, build_polycrystal
from mdapy.transform import slice

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(10, 10, 10))
lower = slice(crystal, "z", 18.0)  # z ≤ 18 Å 的原子
upper = slice(crystal, "z", 18.0, invert=True)  # 其余原子
# 法向 [111]、厚 6 Å 的薄层，穿过盒子中心
slab = slice(crystal, (1, 1, 1), 31.3, width=6.0)
# 同一个面，但给出面上的一点，而不是到原点的距离
middle = crystal.box.origin + crystal.box.matrix.sum(axis=0) / 2
same = slice(crystal, (1, 1, 1), through=middle, width=6.0)
# 或用它在盒子矢量下的 Miller 指数，离盒子原点
# 1.5 个盒子面间距：仍是中心
also = slice(crystal, (1, 1, 1), 1.5, width=6.0, miller=True)
len(slab), len(same), len(also)  # 各 886 个原子
```

`slice_mask` 做同样的选择，但返回的是掩码，可以用来计数、画图，或者和其他掩码组合。给出 `atoms` 时，平面只对这一部分原子起作用，其余的原子全部保留：

```python
from mdapy.transform import slice_mask

kept = slice_mask(crystal, "z", 18.0)  # (N,) bool：slice 保留的原子
int(kept.sum())  # 2000；~kept 是 OVITO 选择模式会选中的原子
copper = crystal["element"] == "Cu"
lower_copper = slice(crystal, "z", 18.0, atoms=copper)  # 其余原子全部保留
```

下面从多晶里切出一个薄层，并按结构给原子着色：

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

*从铜多晶的中部切出的薄层，厚 6 Å，从上方看。fcc 晶粒为蓝色，晶界为白色。结构是在整个多晶里判定的，然后作为一列颜色保存下来。如果只用这个薄层来判定，它两个表面上的原子就不会算作 fcc。*

## 参数 { #parameters }

`slice(system, normal, distance=0.0, *, width=0.0, invert=False, miller=False, through=None, atoms=None)`，`slice_mask` 的参数相同

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `normal` | (3,) float64 或 str | | | 平面的法向，用笛卡尔坐标表示，长度任意，也可以是轴 `"x"`、`"y"`、`"z"`。使用 `miller` 时，是平面在盒子矢量下的 Miller 指数 $hkl$，不必是整数 |
| `distance` | float64 | 0 | Å 或 $d_{hkl}$ | 平面的位置：平面由满足 $\hat{\mathbf n} \cdot \mathbf x$ = `distance` 的点 $\mathbf x$ 组成。使用 `miller` 时，是平面到盒子原点的距离，以盒子的面间距 $d_{hkl}$ 为单位 |
| `width` | float64 | 0 | Å | 要保留的薄层的厚度，即保留离平面不超过 `width / 2` 的原子。为 0 时，保留法向所背离的那一侧的原子 |
| `invert` | bool | `False` | | 是否改为保留其他原子 |
| `miller` | bool | `False` | | `normal` 是否为 Miller 指数 |
| `through` | (3,) float64 | `None` | Å | 平面上的一点，用来代替 `distance` |
| `atoms` | 掩码或索引 | 全部 | | 平面对哪些原子起作用，其他原子全部保留 |

原子位置按原样使用，不管是不是在盒内。周期镜像不考虑在内。

### Miller 指数 { #miller-indices }

使用 `miller=True` 时，三个数是平面在盒子矢量 $\mathbf a$、$\mathbf b$、$\mathbf c$ 下的 Miller 指数 $(hkl)$，`distance` 从一组平行平面中选出一个。平面上的点，在盒子中的分数坐标 $\mathbf f$ 满足

$$
h f_1 + k f_2 + l f_3 = \text{distance} .
$$

例如，`(0, 0, 1)` 取 0.5 时，在 $\mathbf c$ 的一半处切开盒子。不管盒子是什么形状，它的中心总在距离 $(h + k + l) / 2$ 处，所以 `(1, 1, 1)` 取 1.5 时正好通过中心。

如果盒子是沿 x、y、z 的立方体，平面 $(hkl)$ 就垂直于笛卡尔矢量 $(h, k, l)$，所以用不用 `miller`，平面的方向都一样。在其他盒子里，两者的方向一般不同。以 hcp 晶体的六方盒子为例，$\mathbf b$ 与 $\mathbf a$ 的夹角是 120°。盒子的 $(100)$ 面是晶体的一个棱柱面，沿着 $\mathbf b$ 延伸，而笛卡尔法向为 $(1, 0, 0)$ 的平面则横切 $\mathbf b$：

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

*六方盒子中的镁，从上方看。左：盒子的 $(100)$ 面位于 $\mathbf a$ 的一半处，切完剩下半个盒子，切口沿着 $\mathbf b$。右：通过中心、笛卡尔法向为 $(1, 0, 0)$ 的平面，横切 $\mathbf b$。*

和 OVITO 一样，指数和面间距都是对盒子而言的，不是对晶体。如果盒子沿它的三个矢量都由完整的晶胞组成，就像 `build_crystal` 不带 `orientation` 时搭建的那样，这些指数也就是晶体的指数。但面间距仍然不同：如果沿每个矢量有 $n$ 个晶胞，盒子的 $d_{hkl}$ 就是晶体的 $n$ 倍。在第一个例子的铜盒子里，$d_{111}$ 是 20.9 Å，是 (111) 原子层间距 2.09 Å 的十倍。

用 `orientation` 搭建的晶体，盒子矢量不同，所以要用笛卡尔法向来切。

## 结果 { #results }

`slice` 返回由保留下来的原子组成的新体系，原子的顺序、所有的列和盒子都不变。`slice_mask` 返回这些原子的 (N,) bool 掩码，`system.filter(mask)` 会得到同样的体系。OVITO 的 Slice 在选择模式下正好相反：它选中的是不在这个掩码里的原子。

## 错误 { #errors }

遇到下面的情况，`slice` 和 `slice_mask` 会抛出 `InvalidParameter`：

- `normal` 为零、不是三个数，或者是未知的轴；设置了 `miller`，给出的却是一个轴；
- `width` 为负；
- `through` 不是三个数，或者同时给了 `distance` 和 `through`；
- `atoms` 不是这个体系的掩码或原子索引。

## 定义 { #definition }

位于 $\mathbf x$ 的原子到平面的有符号距离是

$$
s = \hat{\mathbf n} \cdot \mathbf x - d
$$

其中 $\hat{\mathbf n}$ 是单位法向，$d$ 是 `distance`。使用 Miller 指数时，设盒子的原点为 $\mathbf o$，原子的分数坐标为 $\mathbf f$，并用盒子的倒格矢构成 $\mathbf g = h\,\mathbf a^* + k\,\mathbf b^* + l\,\mathbf c^*$，这时距离是

$$
s = (\mathbf g \cdot (\mathbf x - \mathbf o) - d)\, d_{hkl}
= (hkl \cdot \mathbf f - d)\, d_{hkl},
\qquad d_{hkl} = 1 / |\mathbf g| .
$$

如果平面通过点 $\mathbf p$，距离是 $s = \hat{\mathbf n} \cdot (\mathbf x - \mathbf p)$，使用 Miller 指数时是 $\mathbf g \cdot (\mathbf x - \mathbf p)\, d_{hkl}$。保留 $s \le 0$ 的原子；如果宽度 $w$ 大于 0，则保留 $|s| \le w/2$ 的原子。

## 另见 { #see-also }

- OVITO 的 [Slice](https://docs.ovito.org/reference/pipelines/modifiers/slice.html) 也支持 Miller 指数。它的选择模式选中的是 `slice_mask` 为假的原子，它“只作用于选中的原子”的选项对应这里的 `atoms`。
- [选择与排序原子](../selecting.md)使用 `"positions.z < 18"` 这样的条件。

<!-- translated from a1a4cabecb52 -->
