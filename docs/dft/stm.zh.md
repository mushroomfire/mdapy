# STM 图像 { #stm-images }

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#stm-images)</p>

扫描隧道显微镜（STM）让尖锐的针尖在表面上方几个 Å 处移动，测量电子在两者之间隧穿形成的电流。图像显示的是电子而不是原子，所以亮点不一定是原子，图像也可能随电压改变。`stm` 由平板模型的[电子结构](electronic-structure.md)计算它的图像，采用 Tersoff 和 Hamann 的近似（[1983](../reference/references.md#tersoffhamann1983)、[1985](../reference/references.md#tersoffhamann1985)）：电流正比于从费米能级到所加电压之间的态在针尖处的密度。

下面的例子是硅的 (001) 表面。最上层的原子两两成对，形成二聚体，每个二聚体都是倾斜的。脚本搭建六层原子，表面有四个二聚体，先弛豫原子，再计算 −2 V 的占据态图像和 +0.6 V 的空态图像：

<!-- skip-test -->
```python
import numpy as np

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.simulation import minimize
from mdapy.transform import replicate
from mdapy.visualization import plot

# 六层 Si(001)，表面 2 × 2 个二聚体，下面切断的键用氢饱和
a = 5.47
crystal = build_crystal("diamond", a, elements="Si", repeat=(2, 2, 2),
                        orientation=((1, 1, 0), (-1, 1, 0), (0, 0, 1)))  # fmt: skip
positions = crystal["positions"][8:].copy()  # 依次按 z、y、x 排序
top, bottom = positions[-4:], positions[:4]
top[:, 1] += 0.77 * np.array([1, 1, -1, -1])  # 两排原子靠近
top[:, 2] += -0.35 + 0.37 * np.array([1, -1, -1, 1])  # 相邻二聚体交替倾斜
hydrogen = [bottom + [0, 1.21, -0.85], bottom - [0, 1.21, 0.85]]
width = crystal.box.matrix[0, 0]
slab = mdapy.System(np.vstack([positions, *hydrogen]),
                    mdapy.Box(np.diag([width, width, 23.0])),
                    elements=["Si"] * 24 + ["H"] * 8)  # fmt: skip

options = dict(smearing="gaussian", sigma=0.05)
slab = minimize(slab, DFT(350.0, kpoints=(2, 2, 1), **options), max_force=0.03).system

dft = DFT(350.0, kpoints=(4, 4, 1), dipole_correction="z", **options)
structure = electronic_structure(slab, dft)
filled = structure.stm(-2.0, mesh=8)  # V
empty = structure.stm(0.6, mesh=8)

atoms = replicate(slab, (2, 2, 1))["positions"]
depth = atoms[:, 2].max() - atoms[:, 2]
upper, lower = atoms[depth < 0.3], atoms[(depth > 0.3) & (depth < 1.0)]
with plot.style():
    fig, axes = plot.figure("double", 75, ncols=2)
    for ax, scan, title in zip(axes, (filled, empty), ("−2 V", "+0.6 V")):
        plot.stm(scan.constant_current(4.0), ax=ax, repeat=(2, 2))
        ax.plot(upper[:, 0], upper[:, 1], "o", color="#d32b48", ms=5)
        ax.plot(lower[:, 0], lower[:, 1], "o", color="#4a92dd", ms=3)
        ax.set_title(title)
    plot.save(fig, "images/stm-silicon", formats=("png",))
```

![两个电压下 Si(001) 的 STM 图像](images/stm-silicon.png)

*同一个表面的恒流图像，标出了每个二聚体中较高（红）和较低（蓝）的原子。左：−2 V 时，占据态显示较高的原子，排成锯齿形。右：+0.6 V 时，空态显示的反而是较低的原子。使用 PBE，在一块 V100 上需要 5 分钟，大部分时间用于弛豫。*

## 电压 { #the-voltage }

`bias` 是样品偏压，单位 V，与大多数实验的约定相同：

- **为负**：电子从样品隧穿出来，图像显示从 `bias` 到费米能级之间的占据态。
- **为正**：电子隧穿进入样品，图像显示从费米能级到 `bias` 之间的空态。

这个能量窗口的边缘不是陡峭的，宽度为 `sigma`，默认等于计算器的展宽，所以窗口外大约两倍 `sigma` 以内的态仍有贡献。`sigma` 应远小于电压；电压很小时，还要用更密的 `mesh`。

绝缘体的带隙中没有态，如果电压够不到任何态，就会抛出 `InvalidParameter`。电压从计算得到的费米能级算起：`smearing="fixed"` 时它是价带顶，使用展宽时它位于带隙中。实验中它的位置由掺杂决定，两者不同时应当平移电压。另外请注意，PBE 的带隙偏小。

## 两种图像 { #two-kinds-of-image }

`stm` 返回 `TunnelingScan`，即这些态在最高原子上方 1.5 到 10 Å 的密度。由它可以得到两种图像，次数不限，不需要重新计算：

<!-- skip-test -->
```python
image = filled.constant_height(5.0)  # Å：那里的密度，e/Å³
image = filled.constant_current(5.0)  # Å：保持电流时针尖的高度
image = filled.constant_current(density=1e-6)  # e/Å³：同上，给定密度
image.values  # (n1, n2)
plot.stm(image, repeat=(3, 3))
```

- **恒高**：针尖保持在同一高度，图像就是那里的密度。
- **恒流**：针尖上下移动，使密度保持不变，图像是针尖的高度。大多数实验采用这种方式。可以给出取平均密度的高度，也可以直接给出密度。如果针尖必须降到扫描的最低高度以下，例如在很深的孔上方，图像在那里为 NaN。

实验给出的是以 nA 为单位的电流，而这个理论不能告诉你它对应哪个高度，因为这取决于针尖。应当比较图像的花样，以及它怎样随电压和高度变化，而不是比较绝对高度。

## 参数 { #parameters }

```text
ElectronicStructure.stm(bias, *, side="upper", mesh=None, sigma=None, axis=None)
```

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `bias` | float64 | | V | 样品偏压，不能为 0 |
| `side` | str | `"upper"` | | 哪个表面：`"upper"` 面向横跨真空的盒矢量所指的真空，`"lower"` 是另一个表面 |
| `mesh` | int32 或 (3,) int32 | 间隔 0.15 1/Å | | 沿每个倒格矢的波矢数目，网格包含 Γ 点。只给一个整数时，用于沿表面的两个方向 |
| `sigma` | float64 | 与计算器相同 | eV | 能量窗口边缘的宽度；0 表示陡峭的边缘，这也是 `smearing="fixed"` 时的默认值 |
| `axis` | int32 或 str | 偶极修正的轴，或 z | | 横跨真空的盒矢量 |

`plot.stm(image, *, ax=None, repeat=(3, 3), colormap="gray")` 画出图像，密度高或针尖离表面远的地方较亮。视线从横跨真空的盒矢量的末端沿这个矢量看过去，**a** 指向右方。`side="lower"` 时也是如此，因此看到的是透过平板的图像。

## 结果 { #results }

`TunnelingScan` 有以下属性：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `density` | (C, Z, n1, n2) float64 | e/Å³ | 态的密度。自旋共线时，第二个分量是自旋向上减自旋向下；有磁矩的旋量则另有沿 x、y、z 的三个分量 |
| `heights` | (Z,) float64 | Å | 最高原子上方的高度，间隔 0.1 |
| `vectors` | (2, 3) float64 | Å | 表面晶胞的两个矢量。点 (i, j) 位于 (i/n1) **a** + (j/n2) **b** |
| `bias`、`side`、`sigma` | | V、–、eV | 与输入相同 |
| `mesh` | (3,) int32 | | 波矢的数目 |
| `work_function` | float64 | eV | 这个表面的功函数 |

它的方法 `constant_height(height, *, polarization=None)` 和 `constant_current(height=None, *, density=None, polarization=None)` 返回 `TunnelingImage`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `values` | (n1, n2) float64 | e/Å³ 或 Å | 一个晶胞的图像 |
| `vectors` | (2, 3) float64 | Å | 同上 |
| `unit` | str | | `"e/Å^3"` 或 `"Å"` |
| `height` | float64 | Å | 给定的高度；给定密度时为 NaN |
| `level` | float64 | e/Å³ | 图像的平均密度，或针尖所保持的密度 |
| `bias` | float64 | V | 样品偏压 |

**磁性针尖**能看到表面的自旋。`polarization` 是针尖电子的极化，取值 −1 到 1，图像对应 n + **P** · **m**（[Wortmann 等 2001](../reference/references.md#wortmann2001)）。自旋共线时给一个数，非共线时给一个矢量。

## 图像的收敛 { #converging-an-image }

- **平板模型。** 至少留出 15 Å 真空。真空小于 10 Å 时 `stm` 会警告，小于 5 Å 时拒绝计算。两个表面不同时，应使用[偶极修正](slabs.md#slabs-and-the-dipole-correction)，这样每个表面都有自己的真空能级。
- **网格。** 电压很小时只选中少数态，所以图像需要比能量更密的网格。石墨烯和石墨的网格数必须是 3 的倍数，因为它们费米能级处的态位于布里渊区的角点 K。逐步增大 `mesh`，直到图像不再变化。重复的只是这第二步，不必重新做自洽计算。
- **截断能。** 对能量足够的截断能就够了。低截断能的平面波不能很好地描述真空，但 MDAPY 只在 2.5 Å 以内使用它们，[见下文](#from-the-surface-to-the-tip)。如果平面波在这里也不够好，`stm` 会警告，并建议提高 `encut`。

## 局域态密度 { #the-local-density-of-states }

`local_dos(low, high, *, mesh=None, sigma=None)` 给出两个能量之间的态在整个晶胞中的密度，能量以 eV 为单位，从费米能级算起。它适用于任何体系，不限于平板模型。结果是 [`VolumetricField`](fields.md#working-with-a-field)，可以显示某条能带或某个缺陷能级的电子在哪里：

<!-- skip-test -->
```python
from mdapy.properties.phonons import primitive_cell

silicon = primitive_cell(build_crystal("diamond", 5.431, elements="Si"))
bulk = electronic_structure(silicon, DFT(500.0, kspacing=0.2, smearing="fixed"))
edge = bulk.local_dos(-0.5, 0.0, mesh=12)  # 价带顶，e/Å³
edge.integral()  # 这些态的数目
```

`mesh` 和 `sigma` 的含义同上，只是一个整数用于三个方向。结果包含两种自旋；使用超软赝势和 PAW 时，也包含增强电荷。它的积分就是窗口中态的数目。离原子较远处，它带有平面波的噪声，所以图像应当用 `stm` 计算。

## 从表面到针尖 { #from-the-surface-to-the-tip }

离开表面每 1 Å，密度就降到十分之一或更低。平面波跟不上这么大的变化：对能量合适的截断能，从大约 4 Å 起，大小不变的噪声就会掩盖图像的起伏。

因此，MDAPY 只在最高原子上方 2.5 Å 以内使用平面波，再从那里把每个态延续出去。沿表面方向，一个态是若干个波 $a_{\mathbf q}(z)\,
e^{i\mathbf q\cdot\mathbf r}$ 之和。真空中的势几乎只与高度有关，所以每个波都满足

$$
a_{\mathbf q}'' = \left[q^2 + \frac{2m}{\hbar^2}\left(U(z) - E\right)\right] a_{\mathbf q} ,
$$

其中 $U(z)$ 是计算这些态所用的势在高度 $z$ 的平面上的平均值，向外过渡到这个表面的真空能级。MDAPY 取其中衰减的解。有自旋轨道耦合或自旋非共线时，两种自旋沿 2.5 Å 处的平均交换场取向。

与截断能很高的平面波相比，铝、石墨烯和单层铁在 3 到 6 Å 处的平均密度相差不超过 3 %，铝表面上单个原子的高度误差不超过 0.05 Å（[比较](verification.md#stm-images)）。

**泛函。** [DFT+U](functionals.md) 和 [r2SCAN](functionals.md) 中依赖轨道的项只在原子附近、有电子的地方起作用，到 2.5 Å 处已经消失，同样的比较也得到同样好的一致。HSE06 的精确交换不是一个能用平面平均代替的势，所以 `stm` 不接受 HSE06。`local_dos` 支持所有这些泛函。

## 理论忽略了什么 { #what-the-theory-leaves-out }

- **针尖。** 它被当作单个球形轨道。真实的针尖还有 p 和 d 轨道，往往使图像更锐利。对 Al(111) 这样的密排金属表面，计算得到的起伏在 4 Å 处为 0.04 Å，在 5 Å 处为 0.015 Å，而实验看到的可达 0.3 Å。[Wintterlin 等 (1989)](../reference/references.md#wintterlin1989) 用针尖与表面之间的力来解释它。
- **针尖的电场**，以及势随电压的变化。电压应远小于功函数。
- **隧穿随能量的衰减**已经包含在态里，但无论针尖的态密度如何，每个态的权重都相同。

## 错误 { #errors }

| 方法 | 抛出 `InvalidParameter` 的参数或设置 | 抛出 `CalculationFailed` 的情况 |
|---|---|---|
| `stm` | `bias` 为 0、达到真空能级，或其中没有任何态；`side` 为其他值；`sigma` 为负；网格不是一个或三个正整数；[`work_function`](slabs.md#work-functions) 不接受的 `axis`；真空小于 5 Å；HSE06、[带电晶胞](charged-cells.md)、[固定总磁矩](fixed-moment.md)、[激发态](excited-states.md)或[约束磁矩](constraints.md) | 有能带不收敛，或能带达不到所加的电压 |
| `local_dos` | 能量不是有限值或顺序不对；`sigma` 为负；网格同上；约束磁矩 | 有能带不收敛，或能带达不到 `high` |
| `constant_height` | 高度超出扫描范围；`polarization` 大于 1、形状不对，或态没有自旋 | |
| `constant_current` | 高度和密度都给或都没给；密度不是正数，或扫描中没有这个密度，或在最高高度以外才达到；`polarization` 同上 | |

## 另见 { #see-also }

- [平板模型、偶极与功函数](slabs.md)说明怎样搭建表面模型。
- [网格上的密度与势](fields.md)说明怎样画出局域态密度。

<!-- translated from f8e243c936a2 -->
