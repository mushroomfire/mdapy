# 生成的结构

模型只有在训练过的结构附近才可信。`generate_structures` 生成的数据集包含原子的各种不同环境：压缩的和膨胀的，有序的和无序的，固体内部的和表面的。它既不需要模型，也不需要计算。

函数从形状、大小和成分都随机的周期性小晶胞开始，其中一些是真空中的平板或团簇。然后逐个结构移动原子、改变盒子、交换元素。熵衡量数据集的多样程度，只有能提高数据集的熵的改动才会保留。

这些结构是对平衡附近的结构（例如[扰动的晶体](perturbation.md)）的补充，不能代替它们。如果已经有训练集，可以作为 `reference` 传入，新结构就会填补它的空缺。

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

![生成的数据集的熵，以及它和随机晶胞对扰动晶体的覆盖程度](images/generation.png)

*左：每加入一个结构后数据集的熵。数据集每增大一倍，熵约增加 1.5 nat。右：扰动的 fcc、bcc 和压缩 fcc 铝中，各原子相对于每个数据集的[信息增益](coverage.md)的中位数。数值越低，数据集对这些晶体覆盖得越好。*

两个数据集的晶胞含 2 到 32 个原子，随机晶胞中有五分之一是平板或团簇。没有一个结构是由晶体得到的。最初的结构趋向所允许的体积和形状的边缘。在这之后，生成的数据集对晶体的覆盖就好于随机晶胞。不过它的信息增益仍大于零，说明还没有完全覆盖这些晶体。如果模型必须描述它们，请在这样的数据集中再加入扰动的晶体。

## 生成多少结构 { #how-many-structures }

最初的结构让熵迅速增大。之后数据集每增大一倍，熵的增量大致相同，或者略有减小。所以每个新结构的贡献都比前一个小，但实际上熵并没有显示出明确的停止点。因此 `generate_structures` 生成 `count` 个结构后就停止，默认每种元素 1000 个，对铝来说约 7000 个原子。可以从这个数目开始，再根据下面几点判断需要更多还是更少：

- **熵：** 把结果中的熵对原子数作图，原子数用对数刻度，就能看出数据集最后一次增大一倍时熵增加了多少。再增大一倍，增量大致相同或略小，而计算量要翻倍。
- **[信息增益](coverage.md)：** 计算模型必须描述的那些结构相对于数据集的信息增益，就知道数据集是否覆盖了它们。上图右侧就是一例。
- **需要更多结构：** `result.extend(500)` 再添加 500 个结构，不必重新生成前面的结构。结果与用相同的 `seed` 和更大的 `count` 生成的相同。
- **需要更少结构：** 如果数据集太大，算不过来，可以用[最远点采样](selection.md)从中选出一部分。

## 参数 { #parameters }

`generate_structures(elements, count=None, *, volume, atoms=(2, 32), vacuum=0.2, closest=0.75, per="atom", steps=10, reference=None, calculator=None, max_energy=None, seed=None, progress=None, cancel=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `elements` | str 或 str 序列 | | | 元素。有多种元素时，每个结构的成分随机 |
| `count` | int32 | 每种元素 1000 | | 要生成的结构数。`seed` 相同时，更大的数目会先生成同样的那些结构，再接着生成更多 |
| `volume` | float64 元组 | | Å³ | 每个原子的最小体积和最大体积，例如晶体中体积的一半和两倍。平板和团簇的真空不计在内 |
| `atoms` | int32 元组 | (2, 32) | | 一个结构最少和最多的原子数。随机晶胞的原子数落在每个倍增区间（例如 2 到 4、4 到 8）的机会相同，但保留下来的以小晶胞居多 |
| `vacuum` | float64 | 0.2 | | 随机晶胞中平板和团簇所占的比例，两者各半。平板沿第三条边有真空，团簇沿三条边都有真空。设为 0 时所有晶胞都是填满的 |
| `closest` | float64 | 0.75 | | 两个原子的最短距离，以其共价半径之和的比例表示（[Cordero et al. 2008](../reference/references.md#cordero2008)） |
| `per` | str | `"atom"` | | 数据集中的一个点代表什么：每个原子的描述符（`"atom"`），或每个结构中描述符的平均值（`"structure"`） |
| `steps` | int32 | 10 | | 对每个结构尝试移动的次数，按每个原子计。设为 0 时不移动随机晶胞，只保留其中能提高熵的 |
| `reference` | `System` 序列 | `None` | | 这些元素已有的训练集，由新结构来补充。它的原子从一开始就计入熵 |
| `calculator` | 计算器 | `None` | | 为 `max_energy` 计算能量 |
| `max_energy` | float64 | `None` | eV/atom | 结构中每个原子的能量上限，需要同时给出 `calculator` |
| `seed` | int64 或 `numpy.random.Generator` | `None` | | 随机数种子 |

**什么时候要设 `max_energy`。** 熵在允许范围的边缘更高，所以移动会把结构推向那里。有些结构可能因此过于极端，DFT 不收敛，或者模型根本不需要学习它们。把上限设得比晶体高几个 eV（按每个原子计），就能排除这些结构。

## 结果 { #results }

`generate_structures` 返回一个 `GeneratedStructures`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `structures` | `System` 元组 | | 各个结构，按保留的先后排列 |
| `atoms` | (S,) int64 | | 前 1、2、…… S 个结构的原子总数 |
| `entropy` | (S,) float64 | nat | 前 1、2、…… S 个结构合在一起的熵。传入了 `reference` 时也包括它 |

| 方法 | 含义 |
|---|---|
| `extend(count, *, progress=None, cancel=None)` | 从上次结束的地方接着生成 `count` 个结构，返回包含全部结构的新 `GeneratedStructures` |

每个结构都是带 `element` 列的周期性晶胞，没有能量和力，原子都已卷回盒内。`info` 中的 `config_type` 为 `"bulk"`、`"slab"` 或 `"cluster"`，可以据此分组。前 n 个结构本身就是一个好的数据集，所以生成一次就能得到几种大小的数据集。

如果连续 1000 个候选结构都不能提高熵，或者能量过高，生成就会提前结束，结果中的结构少于 `count` 个。

## 工作原理 { #how-it-works }

**随机晶胞。** 每个结构起初是一个原子数、体积和形状都随机的晶胞。抽取原子数时小晶胞多、大晶胞少，每个原子的体积在对数尺度上均匀抽取。有多种元素时，先从所有可能的成分中均匀抽取一个成分，再按这个成分抽取每个原子的元素。原子随机放置，任意两个原子的距离（包括跨周期边界的）都不小于 `closest` 乘以它们的共价半径之和。如果晶胞太密，无法这样放置，就把原子放在网格上，再随机移动一点。

**平板和团簇。** 对于平板，先在体积不变的条件下沿第三条边拉长盒子、沿另外两条边缩窄，直到厚度不小于描述符的作用范围，这样表面原子的下方就有其他原子。作用范围是最大共价半径两倍的 2.4 倍，铝为 5.8 Å。放好原子之后，再加宽盒子，留出真空。原子与周期镜像之间的间隙增加 10 Å，如果描述符的作用范围更大，就增加这个作用范围。原子始终留在当初放置它们的盒子里。

**移动。** MDAPY 对每个结构尝试移动，次数为每个原子 `steps` 次：

- 每十次移动中有两次让盒子和其中的原子一起应变。应变是对称的，各分量随机，标准差为 0.03。每个原子的体积必须保持在 `volume` 的范围内，盒子任何一对面的间距都不能小于最长边的四分之一，平板的厚度也不能小于作用范围。真空的宽度不变。
- 有多种元素时，每十次移动中有一次交换两个原子的元素。
- 其余的移动都是让一个原子发生位移，沿 x、y、z 各取一个高斯随机数，标准差是各元素平均共价半径的 0.3 倍。在平板和团簇中，原子不能跑到真空里。

如果一次移动能提高数据集加上这个结构之后的熵，原子之间没有靠得太近，能量也不超过 `max_energy`，就接受这次移动。如果这个结构能提高熵，就把它加入数据集。

**熵。** 数据集中的点是各原子的描述符，设了 `per="structure"` 时则是每个结构中描述符的平均值。每个分量都除以它在 20 个随机晶胞上的标准差。这里的熵是协方差与这些点相同的高斯分布的熵，也就是先给协方差矩阵的对角元加上 0.001，再取行列式对数的一半。

**描述符。** 描述符取决于到每个近邻的距离除以两个原子共价半径之和，即 s = r / (R<sub>i</sub> + R<sub>j</sub>)，由三部分组成：

- 八个对近邻的求和，求和的是 NEP 的径向函数 f<sub>k</sub>(s) = [T<sub>k</sub>(2(s/s<sub>c</sub> − 1)² − 1) + 1] f<sub>c</sub>(s) / 2，k < 8。T<sub>k</sub> 是 Chebyshev 多项式，f<sub>c</sub>(s) = [1 + cos(π s / s<sub>c</sub>)] / 2 在 s<sub>c</sub> = 2.4 处降为零；
- 十六个对所有近邻 j 和 k（包括 j = k）的求和，求和的是 f<sub>n</sub>(s<sub>j</sub>) f<sub>n</sub>(s<sub>k</sub>) P<sub>l</sub>(cos θ<sub>jk</sub>)，n < 4，1 ≤ l ≤ 4，其中 P<sub>l</sub> 是 Legendre 多项式，s<sub>c</sub> = 1.7；
- 有多种元素时，再加上前两个径向函数分别对每种元素的近邻求和。

只有一种元素时共 24 个值，有多种元素时为 24 个值，再加上每种元素 2 个。

## 错误 { #errors }

以下情况 `generate_structures` 抛出 `InvalidParameter`：

- 没有给出元素，或者元素未知、没有共价半径、重复给出；
- `count` 或 `steps` 不是大于等于 0 的整数；
- `atoms` 不是一对正整数，或 `volume` 不是一对正数，或者没有把较小的放在前面；
- `vacuum` 不在 0 到 1 之间，`closest` 不大于零，或 `per` 未知；
- `calculator` 和 `max_energy` 只给了一个；
- `reference` 不是体系的序列，或者含有其他元素；
- `volume` 太小，连续 200 个晶胞都无法让原子保持足够的距离。

`reference` 中有构型缺少 `element` 列时，`generate_structures` 抛出 `MissingProperty`。`count` 不是大于等于 0 的整数，或者结构不是由 `generate_structures` 生成的，`extend` 抛出 `InvalidParameter`。

!!! quote "请引用"
    [Subramanyam and Perez (2025)](../reference/references.md#subramanyam2025) 和 [Bochkarev et al. (2026)](../reference/references.md#bochkarev2026)，他们提出了提高描述符高斯分布的熵这一方法。

## 另见 { #see-also }

- [描述符空间的覆盖度](coverage.md)用 QUESTS 的描述符计算熵和信息增益，可以用来比较数据集。
- [由 VASP 得到训练集](vasp.md)和 [DFT 计算器](../dft/dft.md)计算这些结构的标签。

<!-- translated from 582fe724ca3b -->
