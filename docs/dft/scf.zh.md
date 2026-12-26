# 自洽迭代不收敛怎么办

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

如果自洽计算经过 `max_iterations` 步还没有收敛，MDAPY 会抛出 [`CalculationFailed`](../reference/api/utilities.md#mdapy.errors.CalculationFailed)，并在消息中列出最后几步的能量。这时先看[日志](logs.md)。正常情况下，能量的变化和密度残差每一两步就缩小到原来的十分之一左右。把看到的现象与下表对照，就知道该改什么。每个参数作用于哪个阶段，见[自洽计算流程图](index.md#a-self-consistent-field)。

如果要计算大量标签，不必逐个手工处理：设置 `rescue=True` 后，计算器会自动尝试常用的改法，详见[补救不收敛的计算](#rescuing-a-field)。

| 日志或 `last` 中的现象 | 该改什么 |
|---|---|
| 平板模型、表面、空位等既有金属又有真空的晶胞，能量缓慢爬行或来回振荡 | `preconditioner="ldos"` |
| 浓磁性合金（例如 CrCoNi）的磁矩飘忽不定或逐渐减小 | `preconditioner="ldos"`。用 PAW 计算稀磁合金（例如 FeNi）时，默认设置收敛得更好 |
| 用了 `preconditioner="ldos"`，相互竞争的磁矩（例如膨胀后的 CrCoNi 中铬的磁矩）仍在不同排布之间变来变去 | `relax_moments=True`。从几组初始磁矩分别计算，保留能量最低的结果，见[弛豫磁矩](constraints.md#relaxing-the-moments-of-a-field-that-does-not-converge) |
| 磁性金属的大块体晶胞（例如 54 个铁原子）收敛很慢 | `kerker=3.0`，步数大约减半。不要用于分子和平板模型：晶胞里有真空时，步数反而增加 |
| 能量变化和残差每一步都忽大忽小 | 减小 `mixing`（取 0.2 或 0.3），增大 `max_iterations` |
| 绝对磁化强度超过了电子数 | 迭代已经发散：减小 `mixing`，取 0.2 或 0.3 |
| 磁性材料失去磁矩（`last["moments_lost"]`），或收敛到另一个态 | 用 `magmoms` 设定初始磁矩，符号和大小都要符合预期，见[磁态](magnetism.md) |
| 计算的是金属，却设置了 `smearing="fixed"` | 改用展宽，例如 `"marzari-vanderbilt"`，并设置 `sigma` |
| 出现能带数太少的警告（`last["electrons_above"]`），只有自己设置了 `bands` 或使用 HSE06 时才会这样 | 增大 `bands` |
| 出现警告，说最后一步输入密度和输出密度的能量不一致（`last["energy_difference"]`） | 当前的态快要变成另一个态，往往磁矩也不同：换一组初始 `magmoms`，或增大 `sigma` |
| 弛豫或分子动力学中，每次计算的起点都离解很远 | `restart=True` 或 `"second_order"` |

## 示例 { #examples }

默认设置适合块体晶胞，也包括磁性块体。对于表面、空位、随机堆积等既有金属又有真空的晶胞，`preconditioner="ldos"` 收敛得更好，因为它只对金属做屏蔽，不对真空做屏蔽。它对 CrCoNi 这样的浓磁性合金也有帮助，但对用 PAW 计算的稀磁合金（例如 FeNi）没有帮助。下面的例子用它计算一个平板模型，如果还不收敛，就用更小的混合比例再算一次：

<!-- skip-test -->
```python
from mdapy.calculators import DFT
from mdapy.errors import CalculationFailed

# slab: 带真空层的金属平板模型的 System，沿 a、b、c 都是周期性的
dft = DFT(600.0, preconditioner="ldos")
try:
    result = dft.compute(slab, ("energy", "forces", "virial"))
except CalculationFailed:  # 仍未收敛：减小残差的混合比例，增加步数
    dft = DFT(600.0, preconditioner="ldos", mixing=0.2, max_iterations=200)
    result = dft.compute(slab, ("energy", "forces", "virial"))
print(dft.last["iterations"])
```

## 补救不收敛的计算 { #rescuing-a-field }

磁性合金的训练集往往有几百个晶胞，适合大多数晶胞的设置，总有少数几个晶胞用了不收敛。设置 `rescue=True` 后，计算器会换用其他设置重新计算这样的晶胞。这些设置称为补救办法，计算器逐个尝试，直到有一个收敛：

<!-- skip-test -->
```python
from mdapy.calculators import DFT
from mdapy.errors import CalculationFailed
from mdapy.io import read_trajectory, write

dft = DFT(600.0, magmoms={"Cr": -1.0, "Co": 1.5, "Ni": 0.6}, rescue=True, log="dft.log")
labels = []
for frame in read_trajectory("cells.xyz"):
    try:
        result = dft.compute(frame, ("energy", "forces", "virial"))
    except CalculationFailed as error:  # 所有补救办法都失败了
        print(error)
        continue
    labels.append(result.attach(frame))
write("labels.xyz", labels)
```

| 补救办法 | 改了什么 | 默认设置下最多多少步 |
|---|---|---|
| | 第一次尝试，与没有设置 `rescue` 时相同 | 100 |
| `"mixing"` | `mixing` 取 0.2，如果你设的值更小就保留你的值；`max_iterations` 加倍 | 200 |
| `"preconditioner"` | 把 `"kerker"` 换成 `"ldos"`，或者反过来；混合比例用你设的值 | 100 |
| `"moments"` | [弛豫磁矩](constraints.md#relaxing-the-moments-of-a-field-that-does-not-converge)，从第一次尝试的密度出发；如果第一次尝试的磁化强度超出了可能的范围，就从第一个没有出现这种情况的补救办法的密度出发 | 40 次约束磁矩的计算，每次 100 步，再加一次不加约束的计算，100 步 |

第一次尝试就收敛的晶胞不会增加任何开销，结果也逐位相同。如果计算收敛了，但绝对磁化强度超过了电子数，也会启动补救，因为没有哪种密度能做到这一点。前两种补救办法从第一次尝试的初始密度和初始磁矩出发。如果第一次尝试是从上一次计算接着算的（`restart`），前两种补救办法就改从自由原子和 `magmoms` 出发。能量、力和应力总是收敛到你设的 `tolerance`，绝不放宽。[日志](logs.md)会写明正在进行第几次尝试；如果所有补救办法都失败，`CalculationFailed` 会把它们列出来。

**补救得到的是一个自洽的态，它的能量、力和应力彼此一致。这个态不一定是能量最低的态**，也不一定是 `magmoms` 描述的态，因为磁性晶胞有许多个态。如果需要能量最低的态，就从几组初始磁矩分别计算并比较能量，方法见[磁态](magnetism.md)。

### 效果如何 { #what-to-expect }

我们用磁性 Cr–Co–Ni 和 Fe–Ni 合金的 17 个小晶胞试验了 `rescue=True`。这些晶胞有 2 到 31 个原子，用默认设置在 100 步内都不收敛：

| 结果 | 晶胞数 | 同样的晶胞用默认设置加 `max_iterations=300` |
|---|---:|---|
| 用 `"mixing"` 得到标签 | 8 | 8 个全部收敛 |
| 用 `"preconditioner"` 得到标签 | 0 | |
| 用 `"moments"` 得到标签 | 7 | 都不收敛 |
| 没有标签：所有补救办法都失败 | 2 | 都不收敛 |

- **增加步数可以代替 `"mixing"`，但代替不了 `"moments"`。** 不做补救，只增大 `max_iterations`，前 8 个晶胞也能得到标签。
- **标签可能处在能量较高的态。** 这 8 个中有一个比默认设置算 300 步得到的态高 4.9 meV/原子，MDAPY 对此发出了警告。另一个晶胞正好相反，默认设置得到的态高出 2.2 meV/原子。只有第一次尝试曾经过一个低 2 meV/原子以上的态，MDAPY 才能发出警告。
- **用 `"moments"` 得到的 7 个标签无法核对。** 这些晶胞用其他办法都不收敛，没有别的态可以比较。
- **`"preconditioner"` 对真空层很厚的平板模型有效。** 我们计算了 48 层、真空层 100 Å 和 72 层、真空层 60 Å 的 Al(100) 平板模型。用 `"kerker"` 时，不论是默认设置还是减小混合比例都不收敛；用 `"ldos"` 时，分别在 10 步和 14 步收敛。48 层、真空层 40 Å 的平板模型用默认设置就能收敛。
- **没有得到标签的两个晶胞几乎是空的**：每个原子占 411 和 1149 Å³。

### 哪些设置保持不变 { #what-stays-held }

如果你让计算器固定某个量，例如总磁矩，任何补救办法都不会放开它。必须放开才能用的补救办法会被跳过：

| 你的设置 | `"mixing"` | `"preconditioner"` | `"moments"` |
|---|---|---|---|
| 不考虑自旋 | 可用 | 可用 | 跳过：没有磁矩 |
| `magmoms`，共线 | 可用 | 可用 | 可用；磁矩全为零时跳过 |
| `total_magnetization` | 保持 | 保持 | 跳过 |
| `constrain_moments` | 保持 | 保持 | 跳过 |
| `hubbard` | 保持 | 保持 | 保持 |
| `charge` | 保持 | 保持 | 保持 |
| `spin_orbit`、非共线磁矩、`spin_spiral` | 保持 | 保持 | 跳过：只能用于共线磁矩 |

有些计算只能用其中一部分，或者完全不能补救：

- 设置 `hessian=True` 时也跳过磁矩弛豫，因为它最后得到的态可能仍带有约束。
- 计算[介电张量](dielectric.md)或[声子](dfpt.md)等响应之前，MDAPY 会让自洽计算进一步收敛。这一步不做补救，因为响应必须属于它出发时的那个态。
- 设置 `electron_temperature` 时，补救后的计算可能还需要更多能带。这时从补救得到的密度接着算，并沿用这个补救办法的设置。
- `rescue` 不能与 `relax_moments` 同时使用，因为前者已经包含后者；也不能与 `excitation` 同时使用，因为激发轨道必须一步一步地跟踪。[电子阻止](electronic-stopping.md)也不接受 `rescue`。

### 标签记录了什么 { #what-the-label-tells }

每次补救成功后，MDAPY 会发出一行警告，详细信息在 `last["rescue"]` 中：

| 键 | 含义 |
|---|---|
| `remedy`、`tried` | 最终收敛的补救办法，以及尝试过的所有补救办法 |
| `steps` | 第一次尝试和每种补救办法的步数；因显存不足而中断的记为 0 |
| `settings` | 补救办法改了哪些设置 |
| `returned` | `"free"`；如果磁矩弛豫结束时仍有很小的约束场作用在磁矩上，则为 `"held"` |
| `turned`、`gone` | 设置了 `magmoms` 时，磁矩方向变得与初始磁矩相反的原子数，以及磁矩降到 0.1 Bohr 磁子以下的原子数 |
| `above_first` | 能量比第一次尝试中残差低于 1e-3 eV/原子时出现过的最低能量高多少，单位 eV/原子；如果残差从未这么小，则为 `None`。超过 0.002 时，警告中会提到 |

`attach` 把补救办法的名称写入构型的 `info`，键为 `rescue`；没有用到补救时写 `"none"`。完整的记录写入 `info["dft"]["rescue"]`。

### 能量明显偏高的标签 { #labels-far-too-high }

如果一个标签所处的态能量远高于其他标签，它对训练集的危害比缺少一个标签更大。`above_first` 只能发现能量高于同一次计算中曾出现过的态的情况，所以训练前后还要把标签相互比较：

- **训练之前**，对同一成分的构型画出每原子能量随每原子体积的变化。它们大致落在一条曲线上。检查明显高出曲线的构型，先看经过补救的。
- **训练之后**，检查模型的能量误差远大于其他构型的那些构型。只依赖原子位置的模型对相似的结构预测相同的能量，所以处在另一个磁态的标签会很显眼。

<!-- skip-test -->
```python
import numpy as np
from mdapy.io import read_trajectory

frames = list(read_trajectory("labels.xyz"))  # 同一成分
volume = np.array([f.box.volume / len(f) for f in frames])
energy = np.array([f.info["energy"] / len(f) for f in frames])
fit = np.polynomial.Polynomial.fit(volume, energy, 3)
above = energy - fit(volume)
for k in np.argsort(-above)[:10]:  # 最高的几个，单位 eV/原子
    print(k, frames[k].info["rescue"], frames[k].info["magnetization"], above[k])

calm = [f for f in frames if f.info["rescue"] == "none"]  # 去掉经过补救的构型
```

对可疑的构型，换几组初始磁矩重新计算，保留能量较低的态，或者干脆去掉这个构型。

### 在分子动力学和弛豫中 { #in-molecular-dynamics-and-relaxations }

设置 `restart=True` 或 `"second_order"` 时，每次计算都从上一次的密度开始。如果由此不能收敛，MDAPY 就从自由原子和 `magmoms` 重新计算，补救办法也从那里开始。这样可能收敛到另一个磁态，使能量在相邻两步之间突变。如果分子动力学必须始终处在同一个态，就不要使用 `rescue`，或者在每一步之后检查 `last["rescue"]`。

<!-- translated from bc05319b747a -->
