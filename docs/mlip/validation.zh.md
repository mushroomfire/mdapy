# 验证

一个势函数在测试构型上的[力误差](errors.md)可以很小，给出的弹性常数或表面能却是错的。`Validation` 直接检查这类性质。它用你的势函数和一个参考分别计算同一种晶体的性质，并对每个数值说明两者之差是否在容差以内。检查的内容包括各相的能量高低、状态方程、弹性常数、空位、间隙原子、表面、层错、声子，以及你选定的温度和压强下的分子动力学。

参考可以是任意计算器，也可以是你已经知道的数值。通常用生成标签的 [DFT](../dft/dft.md) 作参考。参考的数值只计算一次，MDAPY 会保存下来，所以再测试下一个势函数时，只需花这个势函数自己的计算时间。

下面的例子测试铜的两个势函数，一个 [EAM](../simulation/potentials/eam.md) 势和一个 [Morse](../simulation/potentials/pair-potentials.md) 对势。为了让例子在几秒内算完，这里用一个 [MIRAP](../simulation/potentials/mirap.md) 模型（[`mirap-m-unep16.txt.xz`](../examples/high-throughput/mirap-m-unep16.txt.xz)）代替 DFT 作参考：

<!-- files: ../examples/high-throughput -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM, MIRAP, Morse
from mdapy.mlip import Validation

validation = Validation(
    "copper",  # 存放全部内容的文件夹
    {"fcc": build_crystal("fcc", 3.6, elements="Cu")},
    reference=lambda: MIRAP("mirap-m-unep16.txt.xz"),
)
result = validation.run(
    {
        "EAM": EAM.zhou(["Cu"]),
        "Morse": Morse({"Cu": (0.3429, 1.3588, 2.866)}, cutoff=8.0),
    }
)
print(result)
result.failed  # 未通过的行，一个 polars 表
result.report("copper/report.html")  # 一个带图的文件，便于发给他人
```

```text
EAM: 9 passed, 13 failed, 2 without a verdict
  crystal  check              quantity        value           reference  error    within  verdict
  fcc      phase_order        bcc             37.74 meV/atom  38.96      -1.22    -       -  no tolerance
  fcc      phase_order        hcp             2.691 meV/atom  11.99      -9.3     -       -  no tolerance
  fcc      equation_of_state  volume          11.81 Å³/atom   12         -0.19    0.12    FAILED
  fcc      equation_of_state  bulk_modulus    135.4 GPa       138.2      -2.79    13.82   passed
  ...
no states were given, so these did not run: dynamics, frames
```

下面几行画出所有带容差的数值的误差：

```python
import numpy as np
from mdapy.visualization import plot

table = result.table.drop_nulls("tolerance")
names = table.filter(table["potential"] == "EAM").select("check", "quantity").rows()
place = np.arange(len(names))[::-1]
with plot.style():
    fig, ax = plot.figure("double", 130)
    ax.axvspan(-1, 1, color="0.9", lw=0)
    for name, marker in (("EAM", "o"), ("Morse", "s")):
        rows = table.filter(table["potential"] == name)
        ax.plot(rows["error"] / rows["tolerance"], place, marker, label=name)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xticks([-10, -1, 0, 1, 10], ["−10", "−1", "0", "1", "10"])
    ax.set_yticks(place, [f"{c}: {q}".replace("_", " ") for c, q in names])
    ax.set_xlabel("error / tolerance")
    ax.legend()
    plot.save(fig, "images/validation", formats=("png",))
```

![铜的一个 EAM 势和一个 Morse 势在 22 项性质上的误差](images/validation.png)

*每个数值的误差除以它的容差，落在灰色带内的数值通过。Morse 势给出的空位形成能和表面能约为参考值的三倍。金属中断开一根键后，剩下的键会变强，而对势描述不了这一点。*

如果脚本中途停止，再运行一次即可：已经算出的数值从文件夹中读取，其余的接着计算。势函数也可以写成一个返回计算器的函数，例如 `{"new": lambda: MIRAP("model.pt")}`。

测试势函数的机器上可能运行不了参考，例如没有 GPU 的机器运行不了 DFT。这时把文件夹复制到那台机器上，使用其中保存的数值：

```python
stored = Validation(
    "copper", {"fcc": build_crystal("fcc", 3.6, elements="Cu")}, reference="stored"
)
again = stored.run({"EAM": EAM.zhou(["Cu"])})
again.settings["reference"]  # 给出这些数值的计算器，以及每个数值是何时算出的
```

这样 MDAPY 就不再用参考做任何计算，没有保存过的数值也就没有结论。这时文件夹中只能有同一个计算器在同一套设置下的数值。否则 `run` 抛出 `InvalidParameter`，因为它无法知道该用哪些数值。

## 检查项 { #checks }

`Validation` 默认按以下顺序运行 `checks.METALS` 中的检查项：

| 检查项 | 数值 | 容差 |
|---|---|---|
| `phase_order` | fcc、bcc、hcp 中另外两种相相对于该晶体的能量，各相都经过弛豫 | 只看高低顺序 |
| `equation_of_state` | `volume` 和 `bulk_modulus`，由 ±6 % 以内的各个体积得到 | 1 %；5 GPa 或 10 % |
| `compression` | 体积为 90、80、70 和 60 % 时的压强 | 1 GPa 或 5 % |
| `elastic` | C11、C12 和 C44；hcp 还有 C13 和 C33 | 5 GPa 或 10 % |
| `vacancy` | 形成能 | 0.1 eV |
| `interstitial` | 形成能。fcc：<100> 哑铃和八面体位。bcc：<110> 和 <111> 哑铃。hcp：基面之间和基面内的八面体位 | 0.2 eV 或 5 % |
| `surface` | (100)、(110) 和 (111) 的表面能；hcp 为 (0001) 和 (10-10) | 10 % |
| `stacking_fault` | (111) 或基面上的 `unstable` 和 `intrinsic`；bcc 为 {110} 面上沿 <111> 的 `unstable` | 15 mJ/m² 或 15 % |
| `phonons` | X 和 L（fcc）、H 和 N（bcc）或 Γ、M 和 A（hcp）处的最低和最高频率；所有频率中的最低值 `lowest` | 0.2 THz 或 5 % |
| `dynamics` | 每个状态下的 `volume`，以及能量在 10 ps 内的漂移 `drift` | 0.5 %；1 meV/atom |
| `frames` | 每个状态下，在势函数自己的动力学中 `forces` 和 `energy` 的误差，以及 `volume`、`melting_shift` | 15 %；无；0.5 %；50 K |

表中给出两个限值时，以较大的为准。这些容差是我们对一般用途的判断，如果你的用途要求不同，请自行修改。

`phase_order` 没有容差，因为这些能量允许有多大误差取决于材料。只有顺序错了，这一项才不通过，也就是某个相在势函数中低于该晶体、在参考中却高于它，或者反过来。不超过 1 meV/atom 的差别在这里忽略不计（`Check` 的 `sign`）。如果还想限制能量的误差，请给出以 meV/atom 为单位的容差，例如 `tolerances={"phase_order": 5.0}`。

对于含多种元素的晶体，或者 fcc、bcc、hcp 和金刚石以外的结构，检查项计算全部 21 个弹性常数、分别沿三个盒子矢量方向切出的三种平板（每种的表面由另外两个盒子矢量张成），以及声子的最低和最高频率。不适用于某个晶体的检查项会在表中说明。

你可以选择检查项并修改它们的设置：

```python
from mdapy.mlip import checks

some = Validation(
    "copper",
    {"fcc": build_crystal("fcc", 3.6, elements="Cu")},
    reference=lambda: MIRAP("mirap-m-unep16.txt.xz"),
    checks=[
        *checks.METALS,
        checks.compression((0.95, 0.9, 0.85)),  # 替换 METALS 中的那一个
    ],
    tolerances={"vacancy": 0.2, "elastic": {"C44": 10.0}},
)
```

每个检查项的选项见 [API](../reference/api/mlip.md#checks-of-a-validation)。对于化合物，其他相要由你给出：`checks.phase_order({"B2": cell})`。

用 DFT 作参考时，大部分时间花在缺陷上。每个缺陷都要弛豫一个大晶胞，空位有一个，间隙原子有两个；fcc 约 108 个原子，bcc 为 54 到 128 个，hcp 为 64 到 96 个。如果不想计算间隙原子，写 `checks=[c for c in checks.METALS if c.name != "interstitial"]`。缺陷的能量是每个缺陷的能量，单位 eV，表面能的单位是 J/m²，层错能的单位是 mJ/m²。

### DFT 参考的 k 点 { #k-points-of-a-dft-reference }

如果 DFT 没有收敛，好的势函数也会因为 DFT 的误差而不通过。在所有检查项中，金属的弹性常数需要最密的 k 点网格。下表是 fcc 铝的弹性常数，单位 GPa，用 PBE、400 eV 的截断能和 Marzari-Vanderbilt 展宽计算：

| `sigma` (eV) | `kspacing` (1/Å) | 立方晶胞的网格 | C11 | C12 | C44 |
|---|---|---|---|---|---|
| 0.25 | 0.3 | 6 × 6 × 6 | 145 | 45 | −6 |
| 0.25 | 0.15 | 11 × 11 × 11 | 80 | 79 | 28 |
| 0.25 | 0.1 | 16 × 16 × 16 | 140 | 49 | 29 |
| 0.25 | 0.065 | 24 × 24 × 24 | 120 | 58 | 33 |
| 0.5 | 0.1 | 16 × 16 × 16 | 124 | 57 | 35 |
| 0.5 | 0.065 | 24 × 24 × 24 | 117 | 60 | 36 |

用 `DFT` 的默认值，即 `kspacing=0.25` 和 0.1 eV 的高斯展宽，得到的 C11 = 51 甚至低于 C12 = 89，具有这种弹性常数的真实晶体是不稳定的。所以在第一次验证之前，请逐步减小 `kspacing`，直到 C11、C12 和 C44 的变化都小于各自的容差。要比较几个网格，因为单独一个网格可能碰巧给出好的数值。

缺陷的大晶胞不需要这么密的网格。为了节省时间，可以在另一个 `Validation` 中用另一个文件夹单独运行 `elastic`。

如果参考认为晶体在小应变下不稳定，就像这里用默认值时那样，弹性常数就没有结论，`note` 会说明原因。其他数值仍然比较。如果原因在于网格，那么这些数值也不可信。

## 半导体与合金 { #semiconductors-and-alloys }

`checks.SEMICONDUCTORS` 用于硅、锗和其他金刚石结构的元素：

- `phase_order` 把六方金刚石、β 锡和简单立方与该晶体比较。
- `compression` 只到体积的 95、90 和 85 %。
- `interstitial` 计算 <110> 分裂间隙、四面体间隙和六角间隙。
- `vacancy` 还会从近邻两两靠拢的空位出发计算一次，如果能量更低，就采用这个结构。
- 不包括表面和层错。这些晶体的表面会重构，你可以用[自己的检查项](#a-check-of-your-own)测试某种重构。
- 所有缺陷都是电中性的，因为势函数不知道电荷。

随机合金没有完美晶体，所以使用 `checks.ALLOYS` 时要给出一个能代表该合金的晶胞，例如用 [`sqs_alloy`](../structures/build/sqs.md) 生成的晶胞。检查项 `formation` 还需要各元素的晶体：

```python
from mdapy.build import sqs_alloy

parent = build_crystal("fcc", 3.85, elements="Cu", repeat=2)
elements = {
    "Cu": build_crystal("fcc", 3.61, elements="Cu"),
    "Au": build_crystal("fcc", 4.08, elements="Au"),
}
alloys = Validation(
    "copper-gold",
    {
        "Cu3Au": build_crystal("l1_2", 3.75, elements=("Cu", "Au")),
        "random": sqs_alloy(parent, {"Cu": 0.75, "Au": 0.25}, seed=1),
    },
    reference=lambda: MIRAP("mirap-m-unep16.txt.xz"),
    checks=[*checks.ALLOYS, checks.formation(elements)],
)
alloys.run({"EAM": EAM.zhou(["Cu", "Au"])})
```

| 检查项 | 数值 | 容差 |
|---|---|---|
| `elastic(average=True)` | C11、C12 和 C44，对三个立方轴取平均，这三个轴必须沿盒子矢量方向 | 5 GPa 或 10 % |
| `vacancy(sites=10)` | `mean`，按各元素的比例加权的平均值；`scatter`，不同位置之间的离散程度 | 0.1 eV |
| `swap` | 两个不同元素的近邻互换位置时能量的变化，取 20 对 | 0.05 eV |
| `formation` | 化合物或合金相对于其组成元素的能量 | 只看正负 |

不同的计算器可以给同一元素的单个原子规定不同的能量。这些数值与这种选择无关。

## 更多检查项 { #more-checks }

以下检查项不在任何一个列表中，需要时请自行加入：

| 检查项 | 数值 | 容差 |
|---|---|---|
| `vacancy_migration` | 近邻原子跳入空位的势垒，适用于 fcc、bcc 和 hcp | 0.1 eV |
| `quasi_harmonic` | 给定温度下的体积和热膨胀，由[声子](../properties/quasi-harmonic.md)计算 | 0.5 %；15 % |
| `grain_boundary` | [晶界](../properties/grain-boundary-energy.md)能 | 10 % |
| `approach` | 把一个原子推向最近邻，直到间距缩短到原来的 40 %，所需的能量；`fall`，能量在途中下降了多少，应当为零 | 0.2 eV 或 10 %；0.01 eV |
| `hugoniot` | [冲击](../simulation/hugoniostat.md)后的体积和温度 | 1 %；5 % |
| `melting_point` | 由晶体与液体共存得到的[熔点](../properties/melting-point.md)，在 GPU 上约需一小时 | 50 K |

最后两项所需的分子动力学对 DFT 来说太长。请把它们与 `values` 中的已知数值比较，或者用另一个势函数作参考，并给检查项设置 `reference="compute"`。

```python
from mdapy.build import GrainBoundary

sigma5 = GrainBoundary(axis=(0, 0, 1), sigma=5, plane=(3, 1, 0))
more = Validation(
    "copper-more",
    {"fcc": build_crystal("fcc", 3.6, elements="Cu")},
    reference=lambda: MIRAP("mirap-m-unep16.txt.xz"),
    checks=[
        checks.vacancy_migration(),
        checks.approach(),
        checks.grain_boundary({"Σ5 (310)": sigma5}),
    ],
)
more.run({"EAM": EAM.zhou(["Cu"])})
```

## 温度与压强 { #temperature-and-pressure }

检查项 `dynamics` 和 `frames` 在你用 `states` 给出的温度和压强下运行，单位是 K 和 GPa。第三项写 `"liquid"` 时，计算的是液体而不是晶体。不给出 `states`，这两项就不运行。

<!-- skip-test -->
```python
hot = Validation(
    "copper-hot",
    {"fcc": build_crystal("fcc", 3.6, elements="Cu")},
    reference=lambda: MIRAP("mirap-m-unep16.txt.xz"),
    states=[(300, 0), (1000, 0), (1000, 0, "liquid")],
    checks=[checks.dynamics(), checks.frames()],
)
print(hot.run({"EAM": EAM.zhou(["Cu"])}))
```

```text
EAM: 3 passed, 3 failed, 10 without a verdict
  crystal                    check     quantity       value                         reference     error      within   verdict
  fcc 300 K, 0 GPa           dynamics  volume         12.13 ± 0.002 Å³/atom         -             -          -        -  no reference
  fcc 300 K, 0 GPa           dynamics  drift          2.309e-05 ± 0.0002 meV/atom   0             +2.31e-05  1        passed
  ...
  fcc 300 K, 0 GPa           frames    forces         17.66 ± 0.3 %                 0             +17.7      15       FAILED
  fcc 300 K, 0 GPa           frames    energy         0.4636 ± 0.08 meV/atom        0             +0.464     -        -  no tolerance
  fcc 300 K, 0 GPa           frames    volume         12.12 Å³/atom                 12.14 ± 0.03  -0.0228    0.06072  -  the noise is too large to tell
  ...
```

- **`dynamics`** 不需要参考。它告诉你势函数能不能运行、晶体是否保持原来的结构、平均体积是多少，以及不加恒温器时能量漂移多少。要把体积与实验比较，请把实验值写在 `values` 中。如果参考很快，例如它是另一个势函数，`checks.dynamics(reference="compute")` 会用参考运行同样的动力学，并比较体积。
- **`frames`** 用于 DFT 参考，因为 DFT 运行不了这么长的动力学。由势函数运行动力学，再用 DFT 计算其中的十个构型，每个约 100 个原子。`forces` 是力的均方根误差，以相对于 DFT 力大小的百分比表示。`energy` 是能量误差的标准差。MDAPY 还根据能量和压强的误差作一阶估计，得到 DFT 在该温度下会有的 `volume`。DFT 计算的次数等于 `count` 乘以状态数，再乘以势函数的个数。
- **`melting_shift`** 是势函数的熔点减去参考的熔点。如果 `states` 中有温度和压强都相同的晶体和液体，`frames` 就会给出它。换成参考的标签后，两相的自由能会相对移动，MDAPY 由移动的大小估计熔点之差。请选择接近势函数熔点的温度，这个熔点可以用 [`melting_point`](../properties/melting-point.md) 计算。

为了不用 DFT 就检验 `melting_shift`，我们把铜的一个 EAM 势与加上弱对势的同一个 EAM 势作了比较。用共存法得到的熔点分别为 1183 ± 2 K 和 1244 ± 1 K，相差 −61 K。每个相取 20 个构型时，`melting_shift` 在 108 个原子下给出 −57 ± 6 K，在 256 个原子（4×4×4 晶胞，`length=13`）下给出 −64 ± 5 K。

如果势函数离参考太远，一阶估计就不再成立。因此，只有当自由能的二阶项小于每原子 1 meV 时，MDAPY 才给出参考的体积和熔点偏移。不满足时，从力的误差已经能看出势函数偏离了多少。

± 后面的数字是标准误差。`frames` 的标准误差由每次去掉一个构型得到，其余的由运行的分块得到。换一个随机种子重复运行时，结果的离散程度最多可以达到标准误差的 1.5 倍。

在测量之前，晶体用 5 ps 从 300 K 升温，再保持 5 ps。液体先在两倍的温度下保持 5 ps，用 5 ps 降温，再保持 5 ps。如果晶体熔化或发生了变化，或者液体凝固了，`became` 列会说明。

## 自己的检查项 { #a-check-of-your-own }

其他任何性质都可以测试。写一个函数，它接收计算器和晶体，返回一个数值，或一个以名称为键的数值 dict；晶体已经由 `Validation` 用同一个计算器弛豫过。再把这个函数连同名称、单位和容差放进一个 `Check`。内置的检查项也是这样写成的。

```python
from mdapy.build import add_vacancies
from mdapy.mlip import checks
from mdapy.mlip.checks import Check
from mdapy.simulation import minimize
from mdapy.transform import replicate


def divacancy(calculator, crystal):  # 并排的两个空位的结合能
    bulk = replicate(crystal, (3, 3, 3))
    energy = calculator.compute(bulk, ("energy",)).energy / len(bulk)

    def formation(atoms):
        cell = add_vacancies(bulk, atoms=atoms)
        return minimize(cell, calculator, max_force=0.01).energy - energy * len(cell)

    return 2 * formation([0]) - formation([0, 1])


own = Validation(
    "copper",
    {"fcc": build_crystal("fcc", 3.6, elements="Cu")},
    reference=lambda: MIRAP("mirap-m-unep16.txt.xz"),
    checks=[*checks.METALS, Check("divacancy", divacancy, unit="eV", tolerance=0.05)],
)
own.run({"EAM": EAM.zhou(["Cu"])})
```

`Check` 还有以下功能：

- **精确值。** 设置 `reference=0.0` 时，数值与这个值比较。设置 `reference=None` 时，只与 `values` 比较。
- **噪声。** 如果数值带有标准误差，请返回 `Quantity(value, error)`，其中包含这个标准误差。
- **修改过的函数。** 如果函数给出的数值与以前不同，请增大 `version`，使已保存的数值重新计算。如果改了函数而没有改版本，你会得到警告。
- **温度和压强。** 设置 `states=True` 时，函数对每个状态各调用一次，可以从 `crystal.info` 中得到 `temperature`、`pressure` 和 `phase`。这时 `values` 中的数值要按状态给出：`{"fcc": {"dynamics": {(300, 0): {"volume": 11.9}}}}`。
- **返回构型而不是数值。** 设置 `reference="frames"` 时，函数返回一个 System 列表，再由参考计算这些构型。它们可以来自势函数对平板、晶界或裂纹的动力学。检查项给出误差 `forces` 和 `energy`。
- **弛豫。** 如果 `options` 中的 `max_force` 或 `max_steps` 为 None，函数得到的是 `Validation` 的值。

## 已知数值与测试构型 { #known-numbers-and-test-frames }

如果某个数值是已知的，例如来自实验，请写在 `values` 中。它取代参考的数值，参考也就不再计算这一项。你还可以把势函数从未训练过的带标签的构型作为 `test` 传入。表中就会给出它们的均方根误差，包括所有构型合在一起的误差和每种 `config_type` 的误差。维里的误差对六个独立分量统计，与训练日志相同。如果势函数对某个构型给出的数不是有限的，误差就是无穷大，这一项检查不通过：

<!-- skip-test -->
```python
from mdapy.calculators import DFT
from mdapy.mlip.checks import Quantity

validation = Validation(
    "copper",
    {"fcc": build_crystal("fcc", 3.6, elements="Cu")},
    reference=lambda: DFT(800.0, pseudopotentials={"Cu": "Cu.upf"}, kspacing=0.12),
    values={"fcc": {"vacancy": Quantity(1.28, 0.05, source="experiment")}},
    test="test.xyz",
    tolerances={"errors": {"energy": 3.0, "forces": 60.0}},  # meV/atom、meV/Å
    atom_energies={"Cu": -1234.5},  # 训练时从标签中扣除的值，单位 eV
)
```

为了确认标签与参考是一致的，MDAPY 会重新计算其中两个测试构型。如果力与标签之差（均方根）超过 10 meV/Å，或者两个构型之间的能量差与标签相差超过每原子 1 meV，`run` 就抛出 `InvalidParameter`。如果不作这项检查，两种方法之间的差别就会被算到势函数头上。如果标签是有意用另一个计算器生成的，例如 k 点网格更稀的计算器，请把那个计算器作为 `label` 给出。

## 在集群上运行 { #on-a-cluster }

给出 `slurm` 时，这些数值以作业的方式计算。你在登录节点上启动脚本，由它提交作业并等待作业完成。每个作业运行同一个脚本，计算自己分到的部分：

<!-- skip-test -->
```python
from mdapy.mlip import Slurm

validation = Validation(
    "copper",
    {"fcc": build_crystal("fcc", 3.6, elements="Cu")},
    reference=lambda: DFT(800.0, pseudopotentials={"Cu": "Cu.upf"}, kspacing=0.12),
    slurm=Slurm(explore="gpu.sh", label="gpu.sh", tasks={"explore": 1, "label": 4}),
)
validation.run({"new": lambda: MIRAP("model.txt")}).report("report.html")
```

- **作业脚本。** `explore` 是势函数的作业脚本，势函数最先计算；`label` 是参考的作业脚本。两者都要有一行 `{command}`，与[主动学习](active-learning.md#on-a-cluster)相同。不需要训练用的脚本。
- **作业数。** `tasks` 是分担这些工作的作业数。工作按检查项划分，每份是一个晶体在一个状态下的一个检查项，或者一个带标签的构型。
- **用函数代替计算器。** 请像这里一样，用函数的形式给出势函数和参考。登录节点上的脚本没有 GPU，也不会调用这些函数。
- **停止。** 如果停止脚本后再启动，它会找到自己的作业并继续。如果这期间改过模型文件或检查项，请先删除 `folder` 中的 `jobs` 文件夹。
- **失败。** 如果某个数值的作业中途失败了三次，势函数的数值按不通过处理，参考的数值按缺失处理，并附有说明。
- **再次运行已完成的脚本。** 它会再提交一次作业，因为只有作业才能判断计算器是否还与原来相同。这些作业读取已保存的数值。

## 参数 { #parameters }

| 参数 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `folder` | str | | 存放日志、表格和所有数值的文件夹。 |
| `crystals` | System 的 dict | | 以名称为键的晶体，晶格常数要接近正确值。 |
| `reference` | Calculator、callable 或 str | None | 参考：一个计算器、一个返回计算器的无参数函数，或 `"stored"`。 |
| `label` | Calculator 或 callable | None | 生成 `test` 标签的计算器，与 `reference` 不同时才需要给出。检查项 `frames` 的构型也由它计算。 |
| `values` | dict | None | 已知数值，`{crystal: {check: {quantity: number}}}`。 |
| `test` | 路径或 System 列表 | None | 从未用于训练的带标签的构型。 |
| `states` | 元组的序列 | () | 以 K 为单位的温度和以 GPa 为单位的压强，例如 `(300, 0)` 或 `(1000, 0, "liquid")`。 |
| `checks` | Check 的序列 | `METALS` | 检查项，例如 `SEMICONDUCTORS` 或 `ALLOYS`。如果有两项同名，使用后一项。 |
| `tolerances` | dict | None | 你自己的容差，`{check: number}` 或 `{check: {quantity: number}}`。 |
| `atom_energies` | dict | None | 训练前从标签中减去的每种元素的能量，单位 eV。必须包含 `test` 中的所有元素。 |
| `references` | str | None | 另一个存放参考数值的文件夹，使几次验证可以共用。 |
| `max_force` | float64 | 0.01 | 力降到这个值时弛豫停止，单位 eV/Å。 |
| `max_stress` | float64 | 0.05 | 应力降到这个值时晶体的弛豫停止，单位 GPa。 |
| `max_steps` | int32 | 500 | 每次弛豫的最大步数。 |
| `slurm` | Slurm | None | 作业脚本，用来在集群上以作业的方式计算这些数值。 |

势函数和参考用相同的限值弛豫。默认的 0.01 eV/Å 是用 DFT 做弛豫时常用的限值。对一个铝的 EAM 势，把限值缩小到百分之一，各数值的变化不到其容差的十分之一。

## 结果 { #results }

`run` 返回一个 `ValidationResult`。它的 `table` 中，每个势函数、每个晶体的每个数值各占一行：

| 列 | 类型 | 含义 |
|---|---|---|
| `potential`、`check`、`crystal`、`quantity`、`unit` | String | 计算的是什么。 |
| `state` | String | 温度、压强和相；静止的晶体为 null。 |
| `level` | Int32 | 0 表示测试构型，1 表示静止的晶体，2 表示动力学。 |
| `value`、`value_error` | Float64 | 势函数的数值及其标准误差。 |
| `reference`、`reference_error` | Float64 | 参考的数值及其标准误差。 |
| `source` | String | 参考数值的来源：计算器，或你给出的来源。 |
| `error`、`tolerance` | Float64 | 数值减去参考值，以及允许通过的最大误差。 |
| `passed` | Boolean | 结论；没有结论时为 null。 |
| `became` | String | 如果结构发生了变化，说明它变成了什么。 |
| `note` | String | 检查项为什么不通过或没有结论。 |
| `seconds` | Float64 | 势函数计算这个检查项所用的时间。 |

结论是这样得出的：

- **噪声。** 如果数值带有标准误差，误差加上两倍标准误差仍在容差以内才算通过。误差减去两倍标准误差仍超出容差，则不通过。介于两者之间时没有结论。
- **结构发生变化**时不作比较。`became` 说明发生了什么：晶体变成了另一种对称性，或在小应变下不稳定；空位或表面处的原子离开了原来的位置；间隙原子移到了另一个位置；或者有声子频率是虚的。如果用参考计算时结构保持不变，检查项不通过。如果用参考计算时结构也会变化，那么无论势函数的结果如何，都没有结论。
- **计算失败。** 如果势函数无法完成某个检查项，该项不通过。如果是参考无法完成，则没有结论。其他检查项照常运行。
- **没有总分。** 要把各检查项加起来，就得给它们分配权重，而合适的权重取决于你用势函数做什么。

要把结果交给别人，可以用 `result.report(path)` 写出一个 HTML 文件。它列出每个检查项有多少数值通过、误差与容差之比、哪些没有通过、哪些没有结论。文件中还有 `result.settings`，即得到这些结果的全部设置。

文件夹中有 `table.csv`、`log.txt` 以及文件夹 `references` 和 `potentials`，后两者中每个检查项、晶体和状态各有一个文件。只有当晶体、检查项的选项和版本、弛豫的限值以及计算器的设置都相同时，MDAPY 才使用已保存的数值。两个势函数可能设置相同而内容不同，所以对 DFT 以外的每个计算器，还会比较一个畸变晶体的能量和力。不完整的文件会重新计算。多个进程可以同时使用同一个参考文件夹。

## 磁性晶体 { #magnetic-crystals }

对铁、钴和镍，请给出磁矩。没有磁矩时，DFT 会把铁的各相的顺序排错。把以 Bohr 磁子为单位的初始磁矩存入 `magmoms` 列，形状为 (N,) 或 (N, 3)：

<!-- skip-test -->
```python
iron = build_crystal("bcc", 2.83, elements="Fe")
iron = iron.with_columns(magmoms=[2.3] * len(iron))
```

在每个超胞、平板和相中，磁矩都跟随各自的原子。磁性的 `MIRAP` 会使用它们。`DFT` 也会使用，并用它们取代自己的 `magmoms`。`VASP` 计算器不读取这一列。

- `phase_order` 的其他相从铁磁态出发，磁矩大小相同。要比较具有其他磁序的相，请把它们传给 `checks.phase_order`。表中不显示参考最终收敛到什么磁矩。
- 如果各原子的磁矩不同，例如反铁磁体，MDAPY 就完全按你给出的样子使用这个晶体。平板分别沿它的三个盒子矢量方向切出，空位则对每个原子各计算一次。各相、间隙原子和层错都略去。如果晶胞的层数为奇数，切出的平板可能带有净磁矩。

## 局限 { #limits }

- **强压缩需要合适的赝势。** 在体积的 60 % 处，相邻原子的芯区可能重叠，半芯电子也会起作用。请使用芯区小而硬的赝势，或用 `checks.compression((0.9, 0.8))` 减小压缩的程度。压缩时晶胞的形状保持不变，hcp 的 c/a 也不变。
- **不稳定的晶体可能看起来是稳定的。** 静止晶体上的力可以因为对称性而为零，尽管晶体并不稳定。`phonons` 能发现这种情况。
- **间隙原子只适用于单质**，不带 `sites` 的 `vacancy` 也是如此。
- **不给出 `states` 时，一切都在 0 K 下**，即针对静止的晶体。
- **盒子的角度保持不变**，在 `dynamics` 和 `frames` 中都是如此。立方晶体和液体只改变体积，其他晶体改变三条边长。
- **原子核是经典的。** 因此在大约低于 Debye 温度时，体积与测量值不同，势函数和参考都是这样。
- **过热。** 100 个原子的晶体在远高于熔点的温度下也可能保持 20 ps 不熔化。它在 `dynamics` 中没有熔化，并不能证明它在那个温度下稳定。要回答这个问题，请用 `melting_shift`。

## 错误 { #errors }

在以下情况抛出 `InvalidParameter`：

- 某个参数无效；
- 某个检查项返回的不是数值；
- 计算器得不到与测试构型的标签一致的结果；
- `label` 和 `reference` 都是 DFT 计算器，而且除 k 点网格外还有别的不同；
- 使用已保存的参考时，文件夹是空的，或者含有两个计算器的数值。

使用 `slurm` 时，如果某个作业因错误而结束，或者连续三个作业什么也没有做，`run` 抛出 `CalculationFailed`。消息中包含错误内容或输出的末尾。

<!-- translated from e21c6b6a364f -->
