# 对势

在对势中，两个原子的能量只取决于它们的距离和元素。MDAPY 有四种对势，用几个数就能创建，不需要文件：`LennardJones`、`Morse`、[Uhlenbeck–Ford 模型](#the-uhlenbeckford-model)和 [ZBL 排斥](#the-zbl-repulsion)。它们算出的能量和力与 LAMMPS 的 pair style 相同。

```python
from mdapy.calculators import LennardJones, Morse

# 氩和氪，epsilon 单位 eV，sigma 单位 Å，两者间的原子对按混合规则得到
lj = LennardJones({"Ar": (0.0104, 3.40), "Kr": (0.0140, 3.65)}, 8.5)
# 铜和镍，每对原子的 D0（eV）、alpha（1/Å）和 r0（Å）
morse = Morse(
    {
        "Cu": (0.3429, 1.3588, 2.866),
        "Ni": (0.4205, 1.4199, 2.780),
        ("Cu", "Ni"): (0.38, 1.39, 2.82),
    },
    7.0,
)
lj.elements, lj.cutoff
```

想看看这两种势函数的形状，可以计算两个原子在不同距离下的能量：

```python
import numpy as np
import mdapy
from mdapy.visualization import plot

distance = np.linspace(2.0, 8.0, 241)


def curve(potential, a, b):
    box = mdapy.Box(30.0, pbc=False)
    pairs = [
        mdapy.System([[0, 0, 0], [r, 0, 0]], box, elements=[a, b]) for r in distance
    ]
    return [potential.compute(pair, ("energy",)).energy for pair in pairs]


with plot.style():
    fig, (left, right) = plot.figure("double", ncols=2)
    for pair in (("Ar", "Ar"), ("Ar", "Kr"), ("Kr", "Kr")):
        left.plot(distance, 1000 * np.array(curve(lj, *pair)), label="–".join(pair))
    left.set(xlabel="Distance (Å)", ylabel="Energy (meV)", ylim=(-16, 10), xlim=(3, 8))
    left.legend()
    for pair in (("Cu", "Cu"), ("Cu", "Ni"), ("Ni", "Ni")):
        right.plot(distance, curve(morse, *pair), label="–".join(pair))
    right.set(xlabel="Distance (Å)", ylabel="Energy (eV)", ylim=(-0.5, 0.6))
    right.legend()
    plot.save(fig, "images/pair-potentials", formats=("png",))
```

![Lennard-Jones 势和 Morse 势中两个原子的能量](images/pair-potentials.png)

*两个原子的能量随距离的变化。左图是氩和氪的 Lennard-Jones 势，右图是铜和镍的 Morse 势。*

每条曲线都有一个极小值，Lennard-Jones 势在 2^(1/6) σ 处，深度为 ε；Morse 势在 r0 处，深度为 D0。Ar–Kr 的 σ 和 ε 是两种元素数值的几何平均。

## Lennard-Jones 和 Morse { #lennard-jones-and-morse }

`LennardJones(parameters, cutoff, *, mixing="geometric", shift=False)` 对应 LAMMPS 的 `pair_style lj/cut`，`Morse(parameters, cutoff, *, shift=False)` 对应 `pair_style morse`。在原子对的截断半径以内，能量为

$$
E_{LJ}(r) = 4 \varepsilon \left[ \left( \frac{\sigma}{r} \right)^{12} -
\left( \frac{\sigma}{r} \right)^{6} \right], \qquad
E_{M}(r) = D_0 \left[ e^{-2 \alpha (r - r_0)} - 2 e^{-\alpha (r - r_0)} \right],
$$

在截断半径以外为零。

### 参数 { #parameters }

| 参数 | 类型 | 含义 |
|---|---|---|
| `parameters` | 映射；`LennardJones` 也可以是 float64 序列 | 每个原子对的参数：`LennardJones` 是 (ε, σ) 或 (ε, σ, cutoff)，`Morse` 是 (D0, α, r0) 或 (D0, α, r0, cutoff)。用一种元素作键，表示这种元素的两个原子；用元组作键，例如 `("Cu", "Ni")`，表示这两种元素的原子对 |
| `cutoff` | float64 | 截断半径（Å），用于 `parameters` 中没有写截断半径的原子对 |
| `mixing` | str | 用于 `LennardJones`：没有指定两种不同元素之间的参数时，怎样由各自的参数混合得到，与 LAMMPS 的 `pair_modify mix` 相同。可以是 `"geometric"`（ε、σ 和截断半径都取几何平均）、`"arithmetic"`（ε 取几何平均，σ 和截断半径取算术平均，即 Lorentz–Berthelot）或 `"sixthpower"` |
| `shift` | bool | 是否从每个原子对的能量中减去截断半径处的能量，让能量在那里变为零，与 `pair_modify shift yes` 相同 |
| `device` | str | `"cpu"`（默认），或者用 `"cuda"` 在 [GPU](../gpu.md) 上计算 |
| `precision` | str 或 `None` | `"mixed"`（GPU 上的默认值）或 `"double"`。CPU 总是用双精度计算 |

如果只需要一种原子，直接传入数值即可：`LennardJones((ε, σ), cutoff)`。这时不管是什么元素，每个原子都按这一种原子计算，体系甚至可以没有元素。

Morse 势的参数不能混合。与 LAMMPS 一样，这些元素的每个原子对都要指定参数。同种元素的原子对，如果既用元素作键，又用元组作键，两处的数值必须相同。

| 属性 | 类型 | 含义 |
|---|---|---|
| `elements` | str 元组或 `None` | 元素，按参数中的顺序；只有一种原子时为 `None` |
| `cutoffs` | (E, E) float64 | 每个元素对的截断半径（Å） |
| `cutoff` | float64 | 最大的截断半径（Å） |
| `epsilon`、`sigma` | (E, E) float64 | 用于 `LennardJones`：混合之后每个元素对的参数 |

每个原子对的能量和维里平分给两个原子。LAMMPS 的长程修正（`pair_modify tail`）和成键近邻的权重（`special_bonds`）在这里都没有。

## Uhlenbeck–Ford 模型 { #the-uhlenbeckford-model }

Uhlenbeck–Ford 模型是一种作用范围很短的软排斥。用这种势函数的液体，自由能是已知的（[Paula Leite et al. (2016)](../../reference/references.md#paulaleite2016)），所以 MDAPY 以它为参考，计算其他液体的[自由能](../../properties/free-energy.md#definition)。`UhlenbeckFord(parameters, cutoff, *, mixing="geometric", shift=False)` 对应 LAMMPS 的 `pair_style ufm`：

$$
E_{UF}(r) = -\varepsilon \ln\left(1 - e^{-r^2/\sigma^2}\right),
$$

其中 ε 的单位是 eV，σ 的单位是 Å。参数、混合和 shift 的用法与 `LennardJones` 相同：可以为一种元素或一个元素对指定 (ε, σ) 或 (ε, σ, cutoff)，也可以直接传入数值，用于任意原子。

```python
from mdapy.calculators import UhlenbeckFord

model = UhlenbeckFord((1.29, 1.5), 6.0)  # ε = 300 K 下的 50 kT，σ = 1.5 Å
```

## ZBL 排斥 { #the-zbl-repulsion }

两个原子靠得比在固体中近得多，只相距零点几埃时，排斥主要来自它们的原子核。辐照损伤的级联碰撞中就有这种情况，而多数势函数没有对它拟合过。`ZBL(elements, inner, cutoff)` 就是用于这种情况的通用排斥，由 [Ziegler et al. (1985)](../../reference/references.md#ziegler1985) 提出。通常用 [`Overlay`](overlay.md) 把它加到另一个势函数上，并让 `cutoff` 小于晶体的最近邻距离，这样晶体就不受影响。

它对应 LAMMPS 的 `pair_style zbl`：

$$
E_{ZBL}(r) = \frac{Z_i Z_j e^2}{4 \pi \varepsilon_0 r}\, \phi(r / a), \qquad
a = \frac{0.46850\ \text{Å}}{Z_i^{0.23} + Z_j^{0.23}},
$$

$$
\phi(x) = 0.18175\, e^{-3.19980 x} + 0.50986\, e^{-0.94229 x}
+ 0.28022\, e^{-0.40290 x} + 0.02817\, e^{-0.20162 x},
$$

其中 $Z_i$ 和 $Z_j$ 是两种元素的原子序数。在 `inner` 和 `cutoff` 之间，会加上一个关于 $r - r_\text{inner}$ 的多项式，让能量及其前两阶导数在截断半径处变为零。为此，在所有距离上还要从能量中减去一个常数，与 LAMMPS 相同。所以在 `inner` 以内，力就是公式的力，能量则比公式低这个常数。对于两个铜原子，取 1 和 2 Å 时，这个常数是 15.4 eV。

```python
from mdapy.calculators import ZBL

zbl = ZBL(["Cu", "Ni"], 1.0, 2.0)  # 在 1 到 2 Å 之间关闭
```

| 参数 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `elements` | str 序列 | | 元素。原子核的电荷就是元素的原子序数 |
| `inner` | float64 | Å | 从这个距离开始逐渐关闭排斥 |
| `cutoff` | float64 | Å | 超过这个距离，排斥为零。必须大于 `inner` |
| `device`、`precision` | str | | 与其他对势相同 |

它有属性 `elements`、`inner`、`cutoffs` 和 `cutoff`。

## 错误 { #errors }

四种对势在下面几种情况都会抛出 `InvalidParameter`：

- 传入的名称不是元素；
- 截断半径不是正数；
- 计算体系时，某个原子的元素没有参数。

`LennardJones`、`Morse` 和 `UhlenbeckFord` 在下面几种情况也会抛出该异常：

- `parameters` 不是至少有一项的映射，不过 `LennardJones` 和 `UhlenbeckFord` 可以直接传入数值；
- 数值的个数不对，或者不是有限值；
- ε 或 D0 是负数，或者 σ、α 或 r0 不是正数；
- 某个元素对没有参数，或者同一个元素对指定了两次，数值却不同；
- 混合规则未知。

`ZBL` 的 `elements` 不是一组互不相同的元素，或者 `inner` 不是小于截断半径的正数时，也会抛出该异常。

体系没有 `element` 列时，`compute` 抛出 `MissingProperty`。直接传入数值创建的势函数不需要这一列。

!!! quote "请引用"
    [Jones (1924)](../../reference/references.md#jones1924)、[Morse (1929)](../../reference/references.md#morse1929) 或 [Ziegler et al. (1985)](../../reference/references.md#ziegler1985)，以及参数来源的论文。

<!-- translated from 12d9712521ad -->
