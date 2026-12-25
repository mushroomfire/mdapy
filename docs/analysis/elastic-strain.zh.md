# 弹性应变

受载的晶体，以及缺陷附近的晶体，晶格会发生应变。原子的弹性应变衡量的就是它：把最近邻的位置与具有给定晶格常数的理想晶体中的位置比较。与[原子应变](atomic-strain.md)不同，它不需要参考构型。它也不包括位错的滑移，因为滑移使原子移动，却不使晶格应变。

在 MDAPY 中它是 `ElasticStrain` 类。下面的例子先检验受压铜晶体的应变，再计算两个分解的刃位错的应变场：

```python
import numpy as np
import mdapy as mp
from mdapy.analysis import ElasticStrain
from mdapy.build import build_crystal, dislocation_quadrupole
from mdapy.visualization import render

# 铜沿 x 压缩 1 %：变形产生的应变
cu = build_crystal("fcc", 3.615, elements="Cu", repeat=(5, 5, 5))
squeezed = cu.with_box(mp.Box(cu.box.matrix * [[0.99], [1], [1]]), scale_positions=True)
result = ElasticStrain("fcc", 3.615).compute(squeezed)
result.strain_tensor[0]  # (3, 3)，沿 x 为 -0.0102
squeezed = squeezed.with_columns(
    result
)  # elastic_strain_structure, elastic_strain, elastic_volumetric_strain

# 轴比不同于理想值的 hcp 镁
ElasticStrain("hcp", 3.21, c=5.21)

# 周期盒子中铜的两个分解的刃位错，沿位错线观察
dipole = dislocation_quadrupole("fcc edge", 3.615, (168.4, 121.4, 75.4), (14, 8, 3),
                                elements="Cu", dissociation=10)  # fmt: skip
strain = ElasticStrain("fcc", 3.615).compute(dipole)
render(dipole, "images/elastic-strain.png", color=strain.volumetric, colormap="coolwarm",
       value_range=(-0.02, 0.02), view="top", box=False, width=780, height=740, legend="volumetric strain")  # fmt: skip
```

![两个刃位错周围的体弹性应变](images/elastic-strain.png)

*铜中两个符号相反的刃位错周围的体弹性应变，沿位错线观察。每个位错分解为两个 Shockley 不全位错，它们之间是层错。晶体在两个滑移面之间受压（蓝色），在滑移面以外受拉（红色）。层错和位错芯的原子不是 fcc，没有应变（白色）。*

## 参数 { #parameters }

`ElasticStrain(crystal, a, c=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `crystal` | str | | | `"fcc"`、`"hcp"`、`"bcc"`、`"cubic_diamond"` 或 `"hexagonal_diamond"` |
| `a` | float64 | | Å | 无应变晶体的晶格常数：立方晶胞的常数，或六方晶胞的 a |
| `c` | float64 | a √(8/3) | Å | 无应变六方晶胞的晶格常数 c；只用于 hcp 和六方金刚石 |

`compute(system, *, progress=None, cancel=None)` 的 `progress` 和 `cancel` 与[其他分析](index.md#parameters)相同。它用与[位错分析](dislocations.md)相同的方法找出属于晶体的原子。这种方法也识别层错的原子：它们在 fcc 晶体中具有 hcp 结构，在 hcp 晶体中具有 fcc 结构。两种金刚石结构也是如此。`structure` 给出它们的结构，但它们的应变为零，与晶体以外的所有原子一样。

计算应变时，fcc 和 hcp 使用 12 个最近邻，bcc 使用 14 个。金刚石结构使用 4 个最近邻，以及它们各自的另外 3 个最近邻。

## 结果 { #results }

`compute` 返回 `ElasticStrainResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `structure` | (N,) int8 | 每个原子的结构，是 `names` 中的索引；写入 `elastic_strain_structure` 列 |
| `names`、`colors` | str 的元组，(3,) float64 的元组 | 名称 other、fcc、hcp、bcc、cubic_diamond 和 hexagonal_diamond，以及它们的颜色，与 [PTM](ptm.md) 相同 |
| `strain_tensor` | (N, 3, 3) float64 | 晶体中每个原子在空间坐标系中的弹性应变 $\varepsilon$，其他原子为零；写入 `elastic_strain` 列 |
| `volumetric` | (N,) float64 | $\operatorname{tr}\varepsilon / 3$，不属于晶体的原子为零；写入 `elastic_volumetric_strain` 列 |

MDAPY 只返回空间坐标系中的应变，这也是 OVITO 的默认输出。OVITO 还可以计算晶格坐标系中的应变，以及变形梯度。这两者都取决于它为一个晶体区域选取了哪一个等价的晶格坐标系。

两个程序的应变一致，只有一个例外：OVITO 会跨过六方晶体的层错把晶体区域连接起来，并以单精度保存它们之间的关系。因此，这些原子的应变最多相差 1e-7。

## 错误 { #errors }

遇到下面的情况，构造函数会抛出 `InvalidParameter`：

- 晶体类型未知；
- 晶格常数不是正数；
- 对立方晶体给出 `c`。

如果盒子沿某个周期方向太短，以致原子的近邻中有它自身的周期镜像，`compute` 会抛出该异常。请沿这个方向复制体系。

## 定义 { #definition }

晶体中一个原子的近邻位于矢量 $\mathbf d_k$ 处，每个都取最近的周期镜像。结构识别根据近邻之间的键排列它们的顺序，从而使每个近邻对应晶体的一个理想矢量 $\mathbf v_k$。

理想矢量是晶格常数为 $a$ 的立方晶胞中的矢量。对于 hcp 和六方金刚石，则取最近邻距离相同的立方晶体的矢量，再沿 c 拉伸 $(c/a)/\sqrt{8/3}$ 倍。弹性变形梯度 $F$ 使 $\sum_k |\mathbf d_k - F \mathbf v_k|^2$ 最小：

$$
F = \Big(\sum_k \mathbf d_k \mathbf v_k^T\Big)\Big(\sum_k \mathbf v_k \mathbf v_k^T\Big)^{-1},
\qquad
\varepsilon = \tfrac{1}{2}\big(I - F^{-T} F^{-1}\big),
$$

其中 $I$ 是单位矩阵。这是 Euler–Almansi 应变。它与晶体的取向无关，也与理想矢量取哪一个等价的坐标系无关。

## 另见 { #see-also }

- OVITO 中相同的分析是 [Elastic strain calculation](https://docs.ovito.org/reference/pipelines/modifiers/elastic_strain.html)。
- [原子应变](atomic-strain.md)计算相对参考构型的应变。

!!! quote "请引用"
    [Stukowski and Arsenlis (2012)](../reference/references.md#stukowski2012elastic)。

<!-- translated from 221985ccbb9d -->
