# 弹性应变

`ElasticStrain` 给出晶体中每个原子的弹性应变：其最近邻相对给定晶格常数的理想晶体中的最近邻有多大的拉伸和剪切，与 OVITO 的弹性应变计算相同。与[原子应变](atomic-strain.md)不同，它不需要参考构型，并且不计入位错的滑移（滑移使原子移动但晶格不应变）。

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

# 周期盒子中铜的两个扩展刃位错，沿位错线观察
dipole = dislocation_quadrupole("fcc edge", 3.615, (168.4, 121.4, 75.4), (14, 8, 3),
                                elements="Cu", dissociation=10)  # fmt: skip
strain = ElasticStrain("fcc", 3.615).compute(dipole)
render(dipole, "images/elastic-strain.png", color=strain.volumetric, colormap="coolwarm",
       value_range=(-0.02, 0.02), view="top", box=False, width=780, height=740, legend="volumetric strain")  # fmt: skip
```

![两个刃位错周围的体弹性应变](images/elastic-strain.png)

*铜中两个符号相反的刃位错周围的体弹性应变，沿位错线观察，每个位错分解为两个 Shockley 不全位错，中间是层错：晶体在两个滑移面之间受压（蓝色），在滑移面之外受拉（红色）；层错和位错芯的原子不是 fcc，没有应变值（白色）。*

## 参数 { #parameters }

`ElasticStrain(crystal, a, c=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `crystal` | str | | | `"fcc"`、`"hcp"`、`"bcc"`、`"cubic_diamond"` 或 `"hexagonal_diamond"` |
| `a` | float64 | | Å | 未应变晶体的晶格常数：立方晶胞的常数，或六方晶胞的 a |
| `c` | float64 | a √(8/3) | Å | 未应变六方晶胞的晶格常数 c；仅用于 hcp 和六方金刚石 |

`compute(system, *, progress=None, cancel=None)` 按[位错分析](dislocations.md)的方式找出晶体原子（包括层错中的原子：它们在 fcc 晶体中具有 hcp 结构，在 hcp 晶体中具有 fcc 结构，两种金刚石同理）及其近邻：fcc 和 hcp 取 12 个最近邻，bcc 取 14 个最近邻，两种金刚石取 4 个最近邻以及它们各自的 3 个最近邻。

## 结果 { #results }

返回 `ElasticStrainResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `structure` | (N,) int8 | 每个原子的结构，是 `names` 中的索引；对应的列为 `elastic_strain_structure` |
| `names`, `colors` | str 元组，(3,) float64 元组 | other、fcc、hcp、bcc、cubic_diamond、hexagonal_diamond 及其颜色（与 [PTM](ptm.md) 相同） |
| `strain_tensor` | (N, 3, 3) float64 | 晶体中每个原子在空间坐标系中的弹性应变 $\varepsilon$，其他原子为零；对应的列为 `elastic_strain` |
| `volumetric` | (N,) float64 | $\operatorname{tr}\varepsilon / 3$，不属于晶体的原子为零；对应的列为 `elastic_volumetric_strain` |

当 OVITO 跨过六方晶体的层错连接晶体区域时，它以单精度保存两者之间的关系，因此它在这些原子上的应变与这里的相差最多 1e-7。OVITO 还可以给出晶格坐标系中的应变和变形梯度，它们取决于它为晶体区域选取晶格的哪个等价坐标系；MDAPY 只给出空间坐标系中的应变，即 OVITO 的默认输出。

## 错误 { #errors }

晶体类型未知、晶格常数不为正，或对立方晶体给出 `c` 时，构造函数抛出 `InvalidParameter`；盒子沿某个周期方向太短，以致原子在其近邻中遇到自身的周期镜像时，`compute` 抛出该异常，沿该方向复制体系即可解决。

## 定义 { #definition }

晶体中一个原子的近邻位于矢量 $\mathbf d_k$ 处（各取最近周期镜像），并按照它们之间的化学键与晶体的理想矢量 $\mathbf v_k$ 匹配，匹配顺序与结构识别给出的一致。理想矢量取晶格常数为 $a$ 的立方晶胞中的矢量；hcp 和六方金刚石的理想矢量则取最近邻距离相同的立方晶体的矢量，并沿 c 拉伸 $(c/a)/\sqrt{8/3}$ 倍。弹性变形梯度使 $\sum_k |\mathbf d_k - F \mathbf v_k|^2$ 最小：

$$
F = \Big(\sum_k \mathbf d_k \mathbf v_k^T\Big)\Big(\sum_k \mathbf v_k \mathbf v_k^T\Big)^{-1},
\qquad
\varepsilon = \tfrac{1}{2}\big(I - F^{-T} F^{-1}\big),
$$

其中 $I$ 为单位张量：这是 Euler–Almansi 应变，它既不依赖晶体晶格的取向，也不依赖理想矢量取在哪个等价坐标系中。

## 另见 { #see-also }

- OVITO [Elastic strain calculation](https://docs.ovito.org/reference/pipelines/modifiers/elastic_strain.html)。
- [原子应变](atomic-strain.md)，相对参考构型。

!!! quote "请引用"
    [Stukowski and Arsenlis (2012)](../reference/references.md#stukowski2012elastic)。

<!-- translated from b861d5603f48 -->
