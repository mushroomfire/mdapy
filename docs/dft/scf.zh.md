# 自洽迭代不收敛怎么办

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

经过 `max_iterations` 步仍未收敛的自洽场会抛出 [`CalculationFailed`](../reference/api/utilities.md#mdapy.errors.CalculationFailed)，异常中带有最后的能量。它的[日志](logs.md)说明原因：能量变化量和密度残差应大约每一两步下降一个数量级。[自洽场流程图](index.md#a-self-consistent-field)说明哪个参数作用于哪个阶段。

对一批标签，`rescue=True` 会自动尝试常用的改动：见[补救自洽场](#rescuing-a-field)。

| 日志或 `last` 中的现象 | 应改什么 |
|---|---|
| 平板模型、表面、空位，或金属加真空层的晶胞，收敛缓慢或振荡 | `preconditioner="ldos"` |
| 浓磁性合金（如 CrCoNi），磁矩游移或衰减 | `preconditioner="ldos"`；稀磁合金用 PAW（如 FeNi）时默认设置收敛更好 |
| 用了 `preconditioner="ldos"` 仍不行，存在相互竞争的磁矩（如膨胀的 CrCoNi 中铬的磁矩），自洽场在各种磁矩排布之间游移 | `relax_moments=True`，从几种初始磁矩出发，保留能量最低者：见[弛豫磁矩](constraints.md#relaxing-the-moments-of-a-field-that-does-not-converge) |
| 收敛缓慢的磁性金属大块体晶胞，如 54 个原子的铁 | `kerker=3.0`，步数约减半；不适用于分子和平板模型，它们的真空层反而会使步数增加 |
| 变化量和残差逐步忽高忽低 | 减小 `mixing`（0.2 或 0.3），并增大 `max_iterations` |
| 绝对磁化强度超过电子数 | 迭代发散了：减小 `mixing`（0.2 或 0.3） |
| 磁性体系失去磁矩（`last["moments_lost"]`），或收敛到另一个态 | 给定符号和大小合乎预期的初始磁矩 `magmoms`：见[磁态](magnetism.md) |
| 金属却用了 `smearing="fixed"` | 改用展宽，如 `"marzari-vanderbilt"`，并给出 `sigma` |
| 给定 `bands` 或使用 HSE06 时，出现能带数可能太少的警告（`last["electrons_above"]`） | 增加 `bands` |
| 警告最后一步输入与输出密度的能量不一致（`last["energy_difference"]`） | 该态接近转变为另一个态，往往是磁矩不同的态：换用其他初始 `magmoms`，或更大的 `sigma` |
| 弛豫或分子动力学中每一步都从离解很远处开始 | `restart=True` 或 `"second_order"` |

## 示例 { #examples }

默认设置适合大块体晶胞（包括磁性体系）。金属加真空层的晶胞、表面、空位、随机堆积和浓磁性合金（如 CrCoNi）用局域态密度预条件子收敛更好，它只对金属区域做屏蔽而不屏蔽真空；用 PAW 的稀磁合金（如 FeNi）则用默认设置更好：

<!-- skip-test -->
```python
from mdapy.calculators import DFT
from mdapy.errors import CalculationFailed

# slab: 带真空层的金属平板模型的 System，沿 a、b、c 周期
dft = DFT(600.0, preconditioner="ldos")
try:
    result = dft.compute(slab, ("energy", "forces", "virial"))
except CalculationFailed:  # 仍未收敛：减小残差的混合比例，增加步数
    dft = DFT(600.0, preconditioner="ldos", mixing=0.2, max_iterations=200)
    result = dft.compute(slab, ("energy", "forces", "virial"))
print(dft.last["iterations"])
```

## 补救自洽场 { #rescuing-a-field }

一个磁性合金的训练集有数百个晶胞，其中少数几个的自洽场用适合其他晶胞的设置无法收敛。设置 `rescue=True` 后，这样的自洽场会换用其他设置重新开始，一种补救办法接一种，直到某一个收敛：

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

| 补救办法 | 改动内容 | 默认设置下最多步数 |
|---|---|---|
| | 第一次尝试，与不用 `rescue` 相同 | 100 |
| `"mixing"` | `mixing` 取 0.2，若给定值更小则用给定值；`max_iterations` 加倍 | 200 |
| `"preconditioner"` | 用 `"ldos"` 代替 `"kerker"` 或反之，混合参数用给定值 | 100 |
| `"moments"` | 从第一次尝试的自洽场出发做[磁矩弛豫](constraints.md#relaxing-the-moments-of-a-field-that-does-not-converge) | 40 次固定磁矩的自洽场各 100 步，自由的一次 100 步 |

能收敛的自洽场不增加任何开销，结果逐比特相同。当自洽场收敛到绝对磁化强度超过电子数（任何密度都不可能有的状态）时，这套补救阶梯也会启动。前两种补救办法从第一次尝试所用的初始密度和磁矩出发。所有自洽场、力和应力都收敛到给定的 `tolerance`，绝不放宽。[日志](logs.md)写明当前是哪一次尝试。所有补救办法都失败时，`CalculationFailed` 会列出它们。

**目标是得到一个能量、力和应力彼此自洽的自洽态。它不一定是能量最低的态**，也不一定是 `magmoms` 描述的态。磁性晶胞有许多个态；要找最低态，需要用几种初始磁矩计算并比较（[磁态](magnetism.md)）。

### 预期效果 { #what-to-expect }

在磁性 Cr–Co–Ni 和 Fe–Ni 合金的 17 个小晶胞（2 到 31 个原子）上试验，这些晶胞的自洽场在默认的 100 步内都失败了：

| 结果 | 晶胞数 | 默认设置加 `max_iterations=300` 时 |
|---|---:|---|
| 由 `"mixing"` 得到标签 | 8 | 8 个全部收敛 |
| 由 `"preconditioner"` 得到标签 | 0 | |
| 由 `"moments"` 得到标签 | 7 | 无一收敛 |
| 无标签：所有补救办法都失败 | 2 | 无一收敛 |

- **耐心可以代替 `"mixing"`，但代替不了 `"moments"`。** 不用 `rescue` 时，增大 `max_iterations` 同样能让前 8 个得到标签。
- **标签可能处于能量较高的态。** 8 个中有一个比默认设置 300 步达到的态高 4.9 meV/原子，其警告中指出了这一点。另一个晶胞则相反，默认设置最终停在更高的态上，高出 2.2 meV/原子。只有当第一次尝试曾经过一个低 2 meV/原子或更多的态时，才会发出警告。
- **`"moments"` 得到的 7 个标签无从核对。** 除磁矩弛豫外，没有任何办法在那里收敛，因此没有别的态可比。
- **`"preconditioner"` 适用于真空很大的平板模型。** 一个 48 层、100 Å 真空层的 Al(100) 平板模型，以及一个 72 层、60 Å 真空层的，用 `"kerker"` 在默认设置和更小混合参数下都失败，用 `"ldos"` 则分别在 10 步和 14 步收敛。48 层加 40 Å 时默认设置即可收敛。
- **两个得不到标签的晶胞几乎是空的**，每原子体积分别为 411 和 1149 Å³。

### 哪些保持固定 { #what-stays-held }

任何补救办法都不会放开计算器被要求固定的量；会放开的办法被略过：

| 固定的量 | `"mixing"` | `"preconditioner"` | `"moments"` |
|---|---|---|---|
| 无自旋 | 是 | 是 | 略过：没有磁矩 |
| `magmoms`，共线 | 是 | 是 | 是；全部为零时略过 |
| `total_magnetization` | 保持 | 保持 | 略过 |
| `constrain_moments` | 保持 | 保持 | 略过 |
| `hubbard` | 保持 | 保持 | 保持 |
| `charge` | 保持 | 保持 | 保持 |
| `spin_orbit`、非共线磁矩、`spin_spiral` | 保持 | 保持 | 略过：它只接受共线磁矩 |

`hessian=True` 时也略过磁矩弛豫，因为它的结果可能是固定磁矩的自洽场。在计算[介电张量](dielectric.md)或[声子](dfpt.md)等响应之前继续进行、收敛得更紧的自洽场不做补救：响应属于它出发时所在的态。设置 `electron_temperature` 时，补救后需要更多能带的自洽场会用该补救办法的设置，从补救得到的密度继续。

`rescue` 不能与 `relax_moments` 同用（后者已经包含在其中），也不能与 `excitation` 同用（其轨道是逐步追踪的），[电子阻止](electronic-stopping.md)同样拒绝它。

### 标签记录了什么 { #what-the-label-tells }

每次经过补救的计算会发出一行警告，`last["rescue"]` 保存：

| 键 | 含义 |
|---|---|
| `remedy`、`tried` | 收敛的那个补救办法，以及运行过的全部办法 |
| `steps` | 第一次尝试和各补救办法的步数；GPU 显存不够处为 0 |
| `settings` | 补救办法改了什么 |
| `returned` | `"free"`；若磁矩弛豫停在对磁矩施加小场的自洽场上，则为 `"held"` |
| `turned`、`gone` | 给定 `magmoms` 时，磁矩与初始值反向的原子，以及磁矩降到 0.1 Bohr 磁子以下的原子 |
| `above_first` | 能量比第一次尝试在残差低于 1e-3 eV/原子时达到过的最低能量高多少，单位 eV/原子；没有达到过则为 `None`。高于 0.002 时警告中会说明 |

`attach` 把 `rescue`（`"none"` 或补救办法名）写入该构型的 `info`，完整记录写入 `info["dft"]["rescue"]`。

### 能量高得离谱的标签 { #labels-far-too-high }

能量远高于其他构型的态对训练集的危害比缺一个标签更大。`above_first` 只能发现高于同一自洽场曾经过的某个态的情况。训练前后还应把各标签相互比较：

- **训练前**：同一成分下，每原子能量随每原子体积变化。检查远高于同体积其他构型的那些构型，先查经过补救的。
- **训练后**：检查模型能量误差远大于其他构型的那些构型。只依赖原子位置的模型对相似结构给出相近能量，因而能暴露处于另一磁态的标签。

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

对可疑构型换用别的初始磁矩重新计算，保留能量较低的态，或将其剔除。

### 在分子动力学和弛豫中 { #in-molecular-dynamics-and-relaxations }

设置 `restart=True` 或 `"second_order"` 时，计算从前一步的密度出发。对它的补救会再次从那里开始；若前一步失败，则从自由原子和 `magmoms` 开始，可能收敛到另一个磁态：此时能量在相邻两步之间发生跳变。在必须保持同一态的分子动力学中应关闭 `rescue`，或在每一步之后查看 `last["rescue"]`。

<!-- translated from 8b1e397d477d -->
