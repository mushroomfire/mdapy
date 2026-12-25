# 生成的结构

`generate_structures` 无需模型、也无需计算即可生成训练集的结构：形状、大小和成分随机的周期性小晶胞，其中一些是真空中的平板或团簇；逐个结构地移动其原子、盒子和元素，只要这样能提高整个数据集描述符的熵就继续移动。这些结构散布在原子可能出现的各种环境中，从压缩到膨胀、从有序到无序、固体内部或表面，而不是集中在少数几种晶体周围。它们是对平衡附近结构（例如[扰动晶体](perturbation.md)）的补充，而非替代；也可以给出一个已有的训练集，让它们对其进行补充。

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.io import write
from mdapy.mlip import QUESTS, generate_structures, information_gain, perturb
from mdapy.visualization import plot

# 铝，晶体中每个原子 16.6 Å³，体积从其一半到两倍：
# 这里生成 300 个结构，默认为 1000 个
result = generate_structures("Al", 300, volume=(8.3, 33.2), seed=0)
write("generated.xyz", result.structures)

# 同样的随机晶胞，不做移动
cells = generate_structures("Al", 300, volume=(8.3, 33.2), steps=0, seed=0)

# 经扰动的晶体，两个数据集都不是由它们生成的
quests = QUESTS()
fcc = build_crystal("fcc", 4.05, elements="Al", repeat=(3, 3, 3))
bcc = build_crystal("bcc", 3.24, elements="Al", repeat=(3, 3, 3))
squeezed = fcc.with_box(fcc.box.matrix * 0.8, scale_positions=True)
crystals = [fcc, bcc, squeezed]
test = np.concatenate(
    [
        quests.descriptors(f)
        for c in crystals
        for f in perturb(c, 2, displacement=0.1, seed=1)
    ]
)

with plot.style():
    fig, (left, right) = plot.figure("double", ncols=2)
    # 从第十个结构起作图，横轴原子数取以 2 为底的对数刻度
    left.plot(result.atoms[9:], result.entropy[9:])
    left.set_xscale("log", base=2)
    left.set_xticks([128, 256, 512, 1024, 2048], ["128", "256", "512", "1024", "2048"])
    left.set_ylabel("Entropy of the set (nats)")
    for name, made in (("generated", result), ("random cells", cells)):
        atoms, gain = [], []
        for n in range(10, len(made.structures) + 1, 5):
            x = np.concatenate([quests.descriptors(f) for f in made.structures[:n]])
            atoms.append(len(x))
            gain.append(np.median(information_gain(test, x)))
        right.plot(atoms, gain, label=name)
    right.axhline(0, color="0.6", lw=0.8)
    right.set_ylabel("Information gain of the crystals (nats)")
    right.legend()
    for ax in (left, right):
        ax.set_xlabel("Atoms in the set")
    plot.save(fig, "images/generation", formats=("png",))
```

![生成数据集的熵，以及它与随机晶胞对扰动晶体覆盖度的对比](images/generation.png)

*左：每加入一个结构时数据集的熵，由 `result` 给出：数据集每增大一倍约增加 1.5 nat。右：经扰动的 fcc、bcc 和压缩 fcc 铝能为每个数据集增加什么，用其原子的[信息增益](coverage.md)中位数表示：数值越低，数据集对它们的覆盖越好，尽管没有任何结构是由晶体生成的。数据集包含 2 到 32 个原子的晶胞，随机晶胞中有五分之一是平板或团簇。最初的结构趋向所允许的体积和形状范围的边缘；之后数据集对这些晶体的覆盖就好于随机晶胞。*

## 生成多少结构 { #how-many-structures }

数据集的熵在最初的结构上增长很快，之后数据集每增大一倍增加的量大致相同，随着增大略有减少：每个结构的贡献越来越小，但熵从不停止增长，因为数据集永远无法包含所有存在的环境。因此生成过程产生 `count` 个结构，默认每种元素 1000 个（对铝约 7000 个原子），不再多做。这只是开始，而不是终点：

- 把 `result` 中的熵对原子数（以 2 为底的对数刻度）作图，可看出最后那些结构还增加了多少：也就是数据集扩大一倍能增加多少，代价是两倍的计算量；
- 模型必须描述的结构相对于数据集的[信息增益](coverage.md)（如上图右侧）说明数据集是否覆盖了它们；
- `result.extend(500)` 从生成结束处再添加 500 个结构，结果与用更大的 `count` 生成的相同，而不必重新生成前面那些；相同的 `seed` 配合更大的 `count` 会从头生成同样的结构；如果数据集大到算不过来，可以用[最远点采样](selection.md)从中取少一些。

## 工作原理 { #how-it-works }

每个结构起初是一个晶胞：原子数在 `atoms` 范围内随机选取，原子数的每个倍增区间（2 到 4、4 到 8，依此类推）内晶胞数相同，因此小晶胞多、大晶胞少；每原子体积在 `volume` 范围内按对数尺度随机抽取；形状随机。有多种元素时，成分在所有成分上均匀抽取，每个原子的元素再按成分抽取。原子随机放置，任意两个原子的距离（包括跨周期边界）不小于 `closest` 乘以其共价半径之和；对于过于致密而无法这样放置的晶胞，则放在加了抖动的网格上。比例为 `vacuum` 的晶胞是平板或团簇，各占一半。平板的盒子首先沿第三条边拉长、沿另外两条边缩窄（体积保持不变），直到厚度达到描述符的作用范围，即 2.4 乘以最大共价半径的两倍（铝为 5.8 Å），使其表面原子下方还有其他原子。原子放好后，盒子沿第三条边加宽（团簇则沿三条边都加宽），使原子与其跨越该方向的周期镜像之间的距离增加 10 Å；当描述符的作用范围更大时则增加得更多。原子停留在放置它们的那个盒子（即原子盒子）内，它们的表面为数据集提供了只有一侧有近邻的原子环境。

数据集中的点是其原子的描述符（`per="atom"`），或每个结构中描述符的平均值（`per="structure"`），每个值除以它在 20 个随机晶胞上的标准差。数据集的熵是这些点的高斯分布的熵：即它们协方差矩阵（对角元加上千分之一）行列式对数的一半。每个结构被移动的次数为每个原子 `steps` 次，每次移动为以下之一：

- 每十次移动中有两次，对原子盒子施加一个应变，其分量随机抽取（标准差 0.03）并对称化，原子随之移动，前提是每原子体积仍在 `volume` 内、盒子的每个面间距都不小于其最长边的四分之一，且平板厚度仍不小于作用范围；真空层保持原宽度；
- 原子含多种元素时，每十次移动中有一次交换其中两个原子的元素；
- 其他移动中，将一个原子按高斯分布位移，其尺度为各元素平均共价半径的 0.3 倍；平板或团簇中仅限在原子盒子之内；

当一次移动能提高加入该结构后数据集的熵、保持原子间距，并且在给定 `calculator` 时使每原子能量不超过 `max_energy`，该移动即被接受。结构能提高数据集的熵时被保留，并加入数据集。

原子的描述符采用固定的基，基于到每个近邻的距离与二者共价半径之和的比值 s = r / (R<sub>i</sub> + R<sub>j</sub>)：NEP 径向函数对近邻的求和，f<sub>k</sub>(s) = [T<sub>k</sub>(2(s/s<sub>c</sub> − 1)² − 1) + 1] f<sub>c</sub>(s) / 2，k < 8，其中 T<sub>k</sub> 为 Chebyshev 多项式，f<sub>c</sub>(s) = [1 + cos(π s / s<sub>c</sub>)] / 2，范围到 s<sub>c</sub> = 2.4；对 s<sub>c</sub> = 1.7 以内的近邻对 j、k 求和的 f<sub>n</sub>(s<sub>j</sub>) f<sub>n</sub>(s<sub>k</sub>) P<sub>l</sub>(cos θ<sub>jk</sub>)，n < 4，1 ≤ l ≤ 4；有多种元素时，还包括前两个径向函数对每种元素近邻的求和：单一元素时有 24 个值，多种元素时为 24 个值加上每种元素 2 个。

生成在得到 `count` 个结构后结束；如果连续 1000 个候选结构都不能再提高熵，或全部超过 `max_energy`，则以已保留的结构结束。

## 参数 { #parameters }

`generate_structures(elements, count=None, *, volume, atoms=(2, 32), vacuum=0.2, closest=0.75, per="atom", steps=10, reference=None, calculator=None, max_energy=None, seed=None, progress=None, cancel=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `elements` | str 或 str 序列 | | | 元素；有多种时，每个结构的成分随机 |
| `count` | int32 | 每种元素 1000 | | 要生成的结构数；相同的 `seed` 配合更大的数目，前面的结构相同，后面更多 |
| `volume` | float64 元组 | | Å³ | 原子盒子（不含真空）每原子体积的最小值和最大值，例如晶体值的一半和两倍 |
| `atoms` | int32 元组 | (2, 32) | | 结构的最少和最多原子数，原子数的每个倍增区间内结构数相同 |
| `vacuum` | float64 | 0.2 | | 随机晶胞中平板（厚度不小于描述符作用范围，跨第三条边有真空）和团簇（三个方向都有真空）所占的比例，两者各半；0 表示只生成周期晶胞 |
| `closest` | float64 | 0.75 | | 两个原子的最短距离，以其共价半径之和的比例表示（[Cordero et al. 2008](../reference/references.md#cordero2008)） |
| `per` | str | `"atom"` | | 数据集中的点：`"atom"` 为每个原子的描述符；`"structure"` 为每个结构中描述符的平均值 |
| `steps` | int32 | 10 | | 每个结构按每原子计的尝试移动次数；0 表示只保留能提高熵的随机晶胞 |
| `reference` | `System` 序列 | `None` | | 这些元素的一个训练集，其原子从一开始就在数据集中，使生成的结构对其形成补充 |
| `calculator` | 计算器 | `None` | | 计算每个结构和每次移动的能量，与 `max_energy` 配合使用 |
| `max_energy` | float64 | `None` | eV/atom | 结构的每原子能量上限 |
| `seed` | int64 或 `numpy.random.Generator` | `None` | | 随机数种子 |

给定 `max_energy` 时，移动会把结构推向该上限：熵朝着所允许范围的边缘增大。比晶体的每原子能量高几个 eV 的上限，可使结构保持在 DFT 能收敛、模型也应该学习的范围内。

## 结果 { #results }

一个 `GeneratedStructures`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `structures` | `System` 元组 | | 按保留顺序排列的结构，共 `count` 个 |
| `atoms` | (S,) int64 | | 前 1、2、…… S 个结构的原子数 |
| `entropy` | (S,) float64 | nat | 前 1、2、…… S 个结构组成的数据集的熵；给出了 `reference` 时包含它 |

| 方法 | 含义 |
|---|---|
| `extend(count, *, progress=None, cancel=None)` | 返回一个新的 `GeneratedStructures`，包含这些结构以及从其生成结束处再生成的 `count` 个结构；原对象保持不变 |

结构是带 `element` 列的周期晶胞，原子已折回盒子内，不带能量或力；平板或团簇是原子留出真空区的周期晶胞。每个结构 `info` 中的 `config_type`（`"bulk"`、`"slab"` 或 `"cluster"`）表明其类型，便于分组。前 n 个结构本身就构成一个数据集，因此一次生成即可得到多种大小的数据集。

## 错误 { #errors }

在以下情况下 `generate_structures` 抛出 `InvalidParameter`：没有元素、元素未知或没有共价半径、元素重复给出；数目、`atoms` 或 `steps` 不是非负整数或一对正整数；`volume` 不是较小者在前的一对正数；`vacuum` 不在 0 到 1 之内；`closest` 不大于零；`per` 未知；给了 `calculator` 却没有 `max_energy`，或反之；`reference` 不是体系序列或含有其他元素；以及体积太小，连续 200 个晶胞都无法把原子分开放置。当 reference 中的构型没有 `element` 列时，它抛出 `MissingProperty`。当数目不是非负整数，以及对不是由 `generate_structures` 生成的结构调用时，`extend` 抛出 `InvalidParameter`。

!!! quote "请引用"
    [Subramanyam and Perez (2025)](../reference/references.md#subramanyam2025) 和 [Bochkarev et al. (2026)](../reference/references.md#bochkarev2026)，本功能沿用了他们提高描述符高斯分布熵的方法。

## 另见 { #see-also }

- [描述符空间的覆盖度](coverage.md)：QUESTS 描述符的熵和信息增益，用于比较数据集。
- [扰动结构](perturbation.md)。
- [由 VASP 得到训练集](vasp.md)：用 DFT 计算这些结构。

<!-- translated from 49d4b7766cbb -->
