# 声子反折叠

合金和含缺陷的晶体没有可以重复的小晶胞，计算它们的声子需要大晶胞。大晶胞的模式很多，沿它自己很小的布里渊区中的路径画出来，看不出什么。`unfold` 把这些模式还原到理想小晶胞布里渊区中的一条路径上。这样就能与完美晶体的声子比较，看出无序使每个分支展宽或劈裂了多少。

对路径上的每个波矢，`unfold` 返回大晶胞的每个模式和它的谱权重。谱权重表示这个模式有多大一部分具有小晶胞在这个波矢处的平移对称性。`unfold` 是 `Phonons` 的方法，这个对象由 [`phonons`](phonons.md) 或 [`ForceConstants.phonons`](force-constants.md) 返回。下面计算铜金随机固溶体的声子：

```python
from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import EAM
from mdapy.properties.phonons import phonons, primitive_cell
from mdapy.simulation import minimize
from mdapy.visualization import plot

potential = EAM.zhou(["Cu", "Au"])
crystal = build_crystal("fcc", 3.75, elements="Cu", repeat=(3, 3, 3))  # 108 个原子
mixed = random_alloy(crystal, {"Cu": 0.75, "Au": 0.25}, seed=1)
alloy = minimize(mixed, potential, cell="isotropic", max_stress=1e-3).system

a = alloy.box.matrix[0, 0] / 3  # Å，合金的晶格常数
primitive = primitive_cell(build_crystal("fcc", a, elements="Cu"))  # 一个格点
unfolded = phonons(alloy, potential).unfold(primitive, "fcc")

with plot.style():
    fig, ax = plot.figure("single")
    plot.unfolded_phonons(unfolded, ax=ax, vmax=2.0)
    plot.save(fig, "images/unfolded-phonons", formats=("png",))
```

![铜金随机合金的反折叠声子](images/unfolded-phonons.png)

*108 个原子的随机合金沿 fcc 原胞路径的谱函数，铜占四分之三，金占四分之一。在 Γ 附近，合金和 fcc 晶体一样有三条清晰的分支。波长变短以后，质量和大小不同的原子会散射这些波，横波分支因此展宽到 1 THz 以上，在 K 和 Γ 之间，最低的一条几乎消失。*

合金没有对称性，`phonons` 要让每个原子沿三个轴各作位移，每个原子需要计算六次力。如果盒子的厚度小于计算器截断半径的两倍，例如这里，`phonons` 还会重复这个盒子。用 DFT 时每次计算都很久，应取足够厚的盒子，并传入 `supercell=1`。

## 参数 { #parameters }

`unfold(primitive, path, *, points=51)`

| 参数 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `primitive` | `System` | | 理想晶体的小晶胞。大晶胞的盒子矢量必须是它的晶格矢量的整数组合。它的原子就是理想晶体的格点，是什么元素不影响结果 |
| `path` | str 或若干段 | | `primitive` 的布里渊区中的路径，写法与 [`band_structure`](phonons.md#band-structures) 相同。使用 `"auto"` 时，路径由 `primitive` 的对称性决定，这时它的元素会有影响 |
| `points` | int32 | 51 | 路径每一段上的波矢数，包括两个端点 |

**格点。** 弛豫后的合金中，原子并不正好位于理想晶体的格点上。MDAPY 把理想晶体整体平移到与这些原子最接近的位置，再把每个原子归到离它最近的格点。因此 `primitive` 放在哪里都可以，只有晶格必须匹配：弛豫合金时使用 `cell="isotropic"` 或固定盒子，并由弛豫后的盒子得到 `primitive` 的晶格常数。

**缺陷。** 原子可以偏离格点、被其他原子替换或缺失。如果两个原子属于同一个格点，例如有间隙原子时，会报错。

**二维薄片。** [二维薄片](sheets.md)的声子要反折叠到同样高度的薄片 `primitive` 上。

## 结果 { #results }

`unfold` 返回一个 `UnfoldedPhonons`。表中 P 是波矢数，N 是大晶胞的原子数，E 是其中的元素数，F 是频率点数。

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `q` | (P, 3) float64 | 波矢，以 `primitive` 的倒格矢为单位 |
| `distances` | (P,) float64 | 各波矢沿路径的距离，单位 1/Å |
| `frequencies` | (P, 3N) float64 | 大晶胞的频率，单位 THz，在每个波矢处按升序排列。虚频以负数表示 |
| `weights` | (P, 3N) float64 | 每个模式的谱权重，从 0 到 1 |
| `projected` | (P, 3N, E) float64 | 每个权重中属于各元素的部分 |
| `elements` | str 的元组 | `projected` 对应的元素 |
| `labels` | (float64, str) 的元组 | 每个特殊点的距离和标记 |
| `spectral(frequencies, sigma=0.1, *, element=None)` | (P, F) float64 | 谱函数，单位 1/THz：每个模式的权重用宽度为 `sigma`（THz）的高斯函数展宽后求和。给出 `element` 时，只计入这种元素的部分 |

**权重的含义。** 在完美晶体中，有若干波矢折叠到一个模式的波矢上，这个模式在其中一个波矢处的权重为 1，在其他波矢处为 0。无序使不同波矢的模式混合，权重因此分散，但一个模式在所有这些波矢处的权重之和仍为 1。在同一个波矢处，所有模式的权重之和等于 `primitive` 原子数的三倍，有原子缺失时则更小。因此，谱函数对频率的积分在合金和完美晶体中相同。频率相同的模式平分它们的权重。

**晶胞的大小。** 大晶胞的模式数有限，晶胞较小时，看到的是几条分开的谱线，而不是光滑的峰。`sigma` 可以把它们抹平，但这时从图上读出的宽度至少为 `sigma`。要得到定量的结果，应计算几个随机合金，再对它们的 `spectral` 取平均。

**元素。** 从 `projected` 可以看出每个分支中是哪种元素在运动：

```python
with plot.style():
    fig, axes = plot.figure("double", ncols=2, sharey=True)
    for ax, element in zip(axes, unfolded.elements):
        plot.unfolded_phonons(unfolded, ax=ax, element=element, vmax=2.0)
        ax.set_title(element)
    plot.save(fig, "images/unfolded-elements", formats=("png",))
```

![谱函数中铜和金的部分](images/unfolded-elements.png)

*上图的谱函数中铜和金各自的部分。在最高的频率处，几乎只有较轻的铜原子在运动。较重的金原子主要参与 Γ 附近的长波和 4 THz 以下的横波模式。*

各元素的部分加起来等于总的谱函数。如果一种元素的运动与所有原子共同形成的波相反，它的部分可能略小于零，在图中显示为零的颜色。

**绘图。** `plot.unfolded_phonons(unfolded, *, ax=None, frequencies=None, sigma=0.1,
element=None, vmax=None, cmap="viridis")` 把谱函数画成色图。`frequencies` 是图中的频率，单位 THz。`vmax` 是最后一种颜色对应的值，默认为最大值。最大值出现在 Γ 处的长波上，所以把 `vmax` 取小一些，能更清楚地看到其他部分。

## 错误 { #errors }

遇到下面几种情况，`unfold` 抛出 `InvalidParameter`：

- 盒子不是 `primitive` 的超胞，或 `primitive` 没有原子；
- 两个原子属于同一个格点；
- `path` 不符合 [`band_structure`](phonons.md#band-structures) 的要求，或 `points` 小于 2；
- 大晶胞和 `primitive` 中只有一个是二维薄片。

如果 `sigma` 不为正，或 `element` 不在 `elements` 中，`spectral` 也会抛出该异常。

## 定义 { #definition }

设 $\mathbf e_j$ 为原子 $j$ 在大晶胞某个模式中的极化矢量，$\mathbf q$ 为小晶胞的一个波矢，它折叠到这个模式的波矢上。位于 $\mathbf r_j$ 的原子 $j$ 的位移乘以其质量的平方根，等于 $\mathbf e_j e^{i\mathbf q\cdot\mathbf r_j}$，详见 [`phonons`](phonons.md#definition) 的定义。这个原子属于小晶胞的格点 $s$，所在的晶胞位于晶格矢量 $\mathbf l_j$ 处。这个模式在 $\mathbf q$ 处的谱权重为

$$
w(\mathbf q) = \frac{1}{N_c} \sum_s \Big|\sum_{j \in s}
\mathbf e_j\, e^{i\mathbf q\cdot(\mathbf r_j - \mathbf l_j)}\Big|^2 ,
$$

其中 $N_c$ 是大晶胞中小晶胞的个数，里面的求和遍及位于格点 $s$ 各个副本上的原子 $j$。这个求和把位移投影到这样的波上：小晶胞的平移 $\mathbf l$ 使它乘以 $e^{i\mathbf q\cdot\mathbf l}$（[Allen 等 2013](../reference/references.md#allen2013)）。平移作用在格点上，所以原子偏离格点多远，不影响它属于哪个波。

元素 $X$ 的部分为

$$
w_X(\mathbf q) = \frac{1}{N_c} \sum_s \mathrm{Re}\Big[
\mathbf A_s^* \cdot \sum_{j \in s,\, j \in X}
\mathbf e_j\, e^{i\mathbf q\cdot(\mathbf r_j - \mathbf l_j)}\Big],
$$

其中 $\mathbf A_s$ 是上式中对所有原子的内层求和。它包含元素 $X$ 与自身的乘积，以及它与其他每种元素的乘积的一半。[Ikeda 等 (2017)](../reference/references.md#ikeda2017) 分别给出每对元素的乘积。

谱函数为 $A(\mathbf q, \nu) = \sum_n w_n(\mathbf q)\, \delta(\nu - \nu_n)$，对频率为 $\nu_n$ 的模式 $n$ 求和，其中每个 δ 函数用宽度为 `sigma` 的高斯函数代替。

<!-- translated from 884dd03d3218 -->
