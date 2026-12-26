# 验证

`Validation` 就晶体的性质将势函数与参考进行比较：物相、状态方程、弹性常数、空位、间隙原子、表面、层错和声子，以及在若干温度和压强下的分子动力学，每一项都有容差。测试构型上[力的误差](errors.md)很小，并不说明这些性质是对的。参考可以是任意计算器，通常是生成标签的 [DFT](../dft/dft.md)，也可以是已知数值；参考值只计算一次并保存下来。

下面是铜的两个势函数，一个 [EAM](../simulation/potentials/eam.md) 和一个 [Morse](../simulation/potentials/pair-potentials.md) 对势，与一个 [MIRAP](../simulation/potentials/mirap.md) 模型比较；这里用该模型代替 DFT，使示例在几秒内运行完（[`mirap-m-unep16.txt.xz`](../examples/high-throughput/mirap-m-unep16.txt.xz)）：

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

*每个数值的误差与其容差之比；落在灰色带内即通过。Morse 势的空位和表面能量约为参考值的三倍，因为对势看不到剩下的键会变强。*

同一个脚本会从停止处继续：参考已经给出的结果从文件夹中读取。势函数也可以是一个给出计算器的函数，`{"new": lambda: MIRAP("model.pt")}`。

如果参考无法运行（例如在没有 GPU 的机器上的 DFT），把文件夹复制过去，使用其中保存的结果：

```python
stored = Validation(
    "copper", {"fcc": build_crystal("fcc", 3.6, elements="Cu")}, reference="stored"
)
again = stored.run({"EAM": EAM.zhou(["Cu"])})
again.settings["reference"]  # 给出这些数值的计算器，以及每个数值的计算时间
```

此时参考不做任何计算：不在其中的数值没有结论。包含两个计算器的数值，或同一计算器两套设置的数值的文件夹会被拒绝。

## 检查项 { #checks }

默认为 `checks.METALS`，按以下顺序：

| 检查项 | 数值 | 容差 |
|---|---|---|
| `phase_order` | fcc、bcc、hcp 中另外两种相（弛豫后）相对于该晶体的能量 | 无，只看顺序 |
| `equation_of_state` | 由体积的 ±6 % 得到的 `volume`、`bulk_modulus` | 1 %；5 GPa 或 10 % |
| `compression` | 体积为 90、80、70 和 60 % 时的压强 | 1 GPa 或 5 % |
| `elastic` | C11、C12、C44；hcp 还包括 C13 和 C33 | 5 GPa 或 10 % |
| `vacancy` | 形成能 | 0.1 eV |
| `interstitial` | 形成能：fcc 的 <100> 哑铃构型和八面体间隙位；bcc 的 <110> 和 <111> 哑铃构型；hcp 中位于两层面之间和基面内的八面体间隙位 | 0.2 eV 或 5 % |
| `surface` | (100)、(110)、(111)；hcp 为 (0001) 和 (10-10) | 10 % |
| `stacking_fault` | (111) 或基面上的 `unstable` 和 `intrinsic`；bcc 为 {110} 上沿 <111> 的 `unstable` | 15 mJ/m² 或 15 % |
| `phonons` | X 和 L、H 和 N，或 Γ、M 和 A 处的最低和最高频率；所有频率中的最低值 `lowest` | 0.2 THz 或 5 % |
| `dynamics` | 每个状态下：`volume`，以及能量在 10 ps 内的漂移 `drift` | 0.5 %；1 meV/atom |
| `frames` | 每个状态下：在势函数自身动力学中的 `forces` 和 `energy` 误差；`volume`；`melting_shift` | 15 %；无；0.5 %；50 K |

有两个限值时取较大者。它们是对一般用途而言“足够好”的判断；请按你的用途调整。`phase_order` 只看顺序：某个相在参考中高于该晶体、在势函数中却低于它（或反过来），并且参考值和误差都超过 1 meV/atom 时，判为不通过（`Check` 的 `sign`）。能量允许偏离多少取决于体系，因此除非你给出容差，例如以 meV/atom 为单位的 `tolerances={"phase_order": 5.0}`，否则没有容差。

含多种元素或其他结构的晶体，计算全部 21 个弹性常数、沿三个盒子矢量方向的平板，以及声子频率的极值；不适用的检查项会说明这一点。要选择检查项并修改其设置：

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

每个检查项的选项见 [API](../reference/api/mlip.md#checks-of-a-validation)。化合物的物相需要给出：`checks.phase_order({"B2": cell})`。

用 DFT 时缺陷的开销最大：对约 108 个原子（fcc）、54 到 128 个原子（bcc）和 64 到 96 个原子（hcp）的晶胞做弛豫，空位一次，间隙原子两次。缺陷能量单位为每个缺陷 eV，表面能为 J/m²，层错能为 mJ/m²。若要不计算间隙原子：`checks=[c for c in checks.METALS if c.name != "interstitial"]`。

### DFT 参考的 k 点 { #k-points-of-a-dft-reference }

用未收敛的 DFT 来评判势函数，势函数会因为 DFT 的误差而不通过。金属的弹性常数要求最密的网格。以下是 fcc 铝的弹性常数（GPa），PBE、400 eV、Marzari-Vanderbilt 展宽：

| `sigma` (eV) | `kspacing` (1/Å) | 立方晶胞的网格 | C11 | C12 | C44 |
|---|---|---|---|---|---|
| 0.25 | 0.3 | 6 × 6 × 6 | 145 | 45 | −6 |
| 0.25 | 0.15 | 11 × 11 × 11 | 80 | 79 | 28 |
| 0.25 | 0.1 | 16 × 16 × 16 | 140 | 49 | 29 |
| 0.25 | 0.065 | 24 × 24 × 24 | 120 | 58 | 33 |
| 0.5 | 0.1 | 16 × 16 × 16 | 124 | 57 | 35 |
| 0.5 | 0.065 | 24 × 24 × 24 | 117 | 60 | 36 |

`DFT` 的默认值（`kspacing=0.25`，0.1 eV 的高斯展宽）给出 C11 = 51，低于 C12 = 89，这样的晶体是无法保持稳定的。在第一次验证之前，应不断减小 `kspacing`，直到 C11、C12 和 C44 的变化小于各自的容差：某一个网格看上去正确可能只是偶然。缺陷的大晶胞不需要这样的网格；可以为 `elastic` 单独建一个使用另一个文件夹的 `Validation`。

如果晶体在参考计算下对小应变不稳定（如此处使用默认值时），其弹性常数不给出结论，并在 `note` 中说明。其他数值仍会比较，如果原因在于网格，它们同样值得怀疑。

## 半导体与合金 { #semiconductors-and-alloys }

`checks.SEMICONDUCTORS` 用于硅、锗和其他金刚石结构的元素：`phase_order` 比较六方金刚石、β-锡和简单立方结构，`interstitial` 比较 <110> 分裂间隙、四面体间隙和六角间隙，`vacancy` 还会从近邻两两靠拢的构型出发，当能量更低时采用它。不包括表面和层错：这些晶体的表面会重构，可以用你自己的检查项来处理。所有缺陷都是电中性的，因为势函数不知道电荷。

随机合金没有完美晶体。`checks.ALLOYS` 接受一个代表它的晶胞，例如 [`sqs_alloy`](../structures/build/sqs.md) 生成的晶胞，`formation` 则接受各元素的晶体：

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
| `elastic(average=True)` | 对三个轴取平均的 C11、C12、C44；盒子沿立方体的轴 | 5 GPa 或 10 % |
| `vacancy(sites=10)` | 按各元素所占比例对元素取的平均值 `mean`，以及不同位点间的离散度 `scatter` | 0.1 eV |
| `swap` | 两个异类近邻交换位置时的能量，取 20 对 | 0.05 eV |
| `formation` | 化合物或合金的能量减去其组成元素的能量 | 无，只看符号 |

这些数值都不依赖于计算器给出的各元素单个原子的能量。

## 更多检查项 { #more-checks }

以下检查项不在任何列表中：

| 检查项 | 数值 | 容差 |
|---|---|---|
| `vacancy_migration` | fcc、bcc 和 hcp 中一个近邻跳入空位的势垒 | 0.1 eV |
| `quasi_harmonic` | 各温度下的体积和热膨胀，由[声子](../properties/quasi-harmonic.md)计算 | 0.5 %；15 % |
| `grain_boundary` | [晶界](../properties/grain-boundary-energy.md)能 | 10 % |
| `approach` | 把一个原子推向其近邻、直到二者距离的 40 % 所需的能量；`fall` 为途中出现的势能坑 | 0.2 eV 或 10 %；0.01 eV |
| `hugoniot` | [冲击](../simulation/hugoniostat.md)波后的体积和温度 | 1 %；5 % |
| `melting_point` | 用固液共存法得到的[熔点](../properties/melting-point.md)，在 GPU 上需一小时 | 50 K |

最后两项要运行长时间的动力学：它们与 `values` 比较，或在 `reference="compute"` 时与另一个势函数比较，但不与 DFT 比较。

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

`dynamics` 和 `frames` 在 `states` 给出的各状态下运行，每个状态是温度（K）和压强（GPa），第三项指明时则为液体；不给出状态时它们不运行。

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

- **`dynamics`** 不需要参考：它检查势函数能否运行、晶体是否保持原样、平均体积，以及不加恒温器时能量的漂移。当参考很快（例如另一个势函数）时，`checks.dynamics(reference="compute")` 用它运行长度和种子都相同的同样动力学，并比较体积；实验得到的体积放在 `values` 中。
- **`frames`** 用于无法运行这么长时间的 DFT：它对势函数自身动力学中的十个构型进行计算，每个约 100 个原子。`forces` 是力的均方根误差，以参考力大小的百分比表示；`energy` 是能量误差的标准差。由能量和压强的误差，可以在一阶近似下推出参考在该温度下的体积。DFT 计算次数等于 `count` 乘以状态数再乘以势函数数。
- **`melting_shift`** 在晶体和其液体处于相同温度和压强时给出：即势函数的熔点减去参考的熔点，由标签使两者自由能相对移动了多少推算。请取接近势函数熔点的温度，熔点可由 [`melting_point`](../properties/melting-point.md) 得到。对铜的一个 EAM，以叠加了弱对势的同一 EAM 代替 DFT 作为参考，108 个原子时给出 −57 ± 6 K，256 个原子（4×4×4，`length=13`）时给出 −64 ± 5 K，每个相取 20 个构型；两者由共存法得到的熔点 1183 ± 2 K 和 1244 ± 1 K 相差 −61 K。

只有当自由能的二阶项小于每原子 1 meV 时才给出体积和熔点偏移；超出该范围的势函数离参考太远，无法做这种估计，力的误差也会表明这一点。± 后的误差是标准误差：由一次运行的分块得到，对 `frames` 则是每次去掉一个构型得到。用其他种子的运行，离散程度可达其 1.5 倍。

晶体在 5 ps 内从 300 K 升温，再保持 5 ps；液体在两倍温度下保持 5 ps，在 5 ps 内降温，再保持 5 ps。当晶体熔化或发生变化、或液体凝固时，`became` 会指出。

## 自定义检查项 { #a-check-of-your-own }

检查项是一个以计算器和经它弛豫的晶体为参数的函数，带有名称、单位和容差。它给出一个数值，或按名称排列的数值 dict。内置检查项也是这样构成的。

```python
from mdapy.build import add_vacancies
from mdapy.mlip import checks
from mdapy.mlip.checks import Check
from mdapy.simulation import minimize
from mdapy.transform import replicate


def divacancy(calculator, crystal):  # 两个相邻空位的结合能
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

- `Check` 中的 `reference=0.0` 给出该数值应当是多少；`None` 则把该检查项交给 `values`。
- 带噪声的数值是 `Quantity(value, error)`，`error` 为其标准误差。
- 当函数给出的数值与以前不同时，请提高 `version`，使保存的参考值重新计算。版本相同而函数改变时会给出警告。
- 设置 `states=True` 时，函数在每个状态下调用，状态以 `temperature`、`pressure` 和 `phase` 记录在 `crystal.info` 中。这种检查项的 `values` 按状态给出：`{"fcc": {"dynamics": {(300, 0): {"volume": 11.9}}}}`。
- 设置 `reference="frames"` 时，它给出一个 System 列表而不是数值，由参考计算这些体系：势函数动力学中的平板、晶界或裂纹。该检查项的结果为 `forces` 和 `energy`。
- `options` 中值为 None 的选项 `max_force` 或 `max_steps` 会取 `Validation` 的相应值。

## 已知数值与测试构型 { #known-numbers-and-test-frames }

`values` 中是代替参考的数值，这些数值不再由参考计算；`test` 是从未用于训练的带标签构型，给出它后会增加其均方根误差（全部构型的，以及按 `config_type` 划分的），其中维里的误差与训练日志一样按六个独立分量计算。若势函数对其中某个构型给不出有限的数，误差为无穷大，判为不通过：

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

测试构型中有两个会用参考重新计算。如果它们的力与标签相差超过 10 meV/Å，或两者间的能量差与标签相差超过每原子 1 meV，`run` 抛出 `InvalidParameter`：否则两种方法之间的差异会算到势函数头上。如果标签的计算器本来就是另一个（例如 k 点网格更稀的计算器），请把它作为 `label` 给出。

## 在集群上运行 { #on-a-cluster }

给出 `slurm` 时，数值以作业的方式计算。脚本在登录节点上运行，提交作业并等待；每个作业运行同一个脚本，计算其中属于自己的部分：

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

- `explore` 是势函数（它们先计算）的作业脚本，`label` 是参考的作业脚本；`tasks` 是分担各自工作的作业数。脚本中包含一行 `{command}`，与[主动学习](active-learning.md#on-a-cluster)的脚本相同；这里不需要训练的作业脚本。工作单位是一个晶体在一个状态下的一个检查项，或一个带标签构型。
- 势函数和参考要以函数形式给出：登录节点上的脚本没有 GPU，也不创建其中任何一个。
- 脚本停止后重新启动，会接着处理已经存在的作业。某个数值的作业三次中途失败时，该数值记为不通过，并附说明。如果脚本停止期间修改了模型文件或检查项，请删除 `folder` 中的 `jobs` 文件夹。
- 运行结束后，同一个脚本会再次提交作业，因为只有作业才能判断计算器是否仍是原来的；作业会读取已保存的结果。

## 参数 { #parameters }

| 参数 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `folder` | str | | 存放日志、表格和全部数值的文件夹。 |
| `crystals` | System 的 dict | | 按名称排列的晶体，接近各自的晶格常数。 |
| `reference` | Calculator、callable 或 str | None | 参考：计算器、无参数且返回计算器的函数，或 `"stored"`。 |
| `label` | Calculator 或 callable | None | 当 `test` 的标签不是由 `reference` 生成时，生成它们的计算器；`frames` 的构型也由它计算。 |
| `values` | dict | None | 已知数值，`{crystal: {check: {quantity: number}}}`。 |
| `test` | 路径或 System 列表 | None | 从未用于训练的带标签构型。 |
| `states` | 元组序列 | () | 温度（K）和压强（GPa），`(300, 0)` 或 `(1000, 0, "liquid")`。 |
| `checks` | Check 序列 | `METALS` | 检查项，例如 `SEMICONDUCTORS` 或 `ALLOYS`；同名的两项以后者为准。 |
| `tolerances` | dict | None | `{check: number}` 或 `{check: {quantity: number}}`。 |
| `atom_energies` | dict | None | 从标签中扣除的各元素能量，单位 eV；须包含 `test` 中的每种元素。 |
| `references` | str | None | 参考数值的文件夹，用于共享。 |
| `max_force` | float64 | 0.01 | 所有弛豫的收敛标准，单位 eV/Å。 |
| `max_stress` | float64 | 0.05 | 晶体的收敛标准，单位 GPa。 |
| `max_steps` | int32 | 500 | 每次弛豫的最大步数。 |
| `slurm` | Slurm | None | 作业脚本，以集群作业方式计算。 |

势函数和参考用相同的限值做弛豫。0.01 eV/Å 的力是 DFT 自洽场所能支持的精度；把它缩小到百分之一，一个铝 EAM 的各项数值变化不到其容差的十分之一。

## 结果 { #results }

`run` 给出一个 `ValidationResult`；`table` 中每个势函数、晶体和数值各占一行：

| 列 | 类型 | 含义 |
|---|---|---|
| `potential`、`check`、`crystal`、`quantity`、`unit` | String | 计算的是什么。 |
| `state` | String | 温度、压强和相，静态时为 null。 |
| `level` | Int32 | 0 为测试构型，1 为静态晶体，2 为动力学。 |
| `value`、`value_error` | Float64 | 势函数的数值及其标准误差。 |
| `reference`、`reference_error` | Float64 | 参考的相应值。 |
| `source` | String | 计算器，或已知数值的来源。 |
| `error`、`tolerance` | Float64 | 数值减参考值；能通过的最大偏差。 |
| `passed` | Boolean | 结论，没有结论时为 null。 |
| `became` | String | 结构变成了什么。 |
| `note` | String | 检查项不通过或没有结论的原因。 |
| `seconds` | Float64 | 势函数完成该检查项所用的时间。 |

- 有噪声时，如果误差加两倍标准误差仍在容差之内，数值通过；如果误差减两倍标准误差仍超出容差，则不通过；介于两者之间时没有结论。
- 结构若变成了另一种结构，就不做比较。`became` 会指明其变化：对称性改变的晶体、在空位或表面处离开原位的原子、改换了位置的间隙原子、有虚频或对小应变不稳定的晶体。如果参考的结构保持不变，该检查项不通过；如果参考的结构也变了，则没有结论。
- 势函数无法计算某个检查项时，该项记为不通过；参考无法计算时则没有结论。其他检查项照常进行。
- `result.report(path)` 写出一个 HTML 文件：每个检查项有多少数值通过、误差与容差之比、哪些不通过、哪些没有结论，以及生成全部结果所用的 `result.settings`。
- 不给总分：权重会决定排名，而权重取决于用途。

文件夹中保存 `table.csv`、`log.txt`、`references` 和 `potentials`，其中每个检查项、晶体和状态对应一个文件。只有当晶体、选项、检查项版本和计算器设置都相同时，文件才会被使用；对于 DFT 以外的计算器，还会额外计算一个经扰动的晶体，用于区分设置相同的不同势函数。写了一半就中断的文件会重新生成，多个进程可以共享一个参考文件夹。

## 磁性晶体 { #magnetic-crystals }

铁、钴和镍需要磁矩：没有磁矩时，DFT 会把铁各相的顺序排错。`magmoms` 列保存以 Bohr 磁子为单位的初始磁矩，形状为 (N,) 或 (N, 3)，它随原子进入每个超胞、平板和相，供 `DFT` 使用（替换其自身的 `magmoms`），也供磁性 `MIRAP` 使用：

<!-- skip-test -->
```python
iron = build_crystal("bcc", 2.83, elements="Fe")
iron = iron.with_columns(magmoms=[2.3] * len(iron))
```

- 其他相以铁磁态起始，磁矩相同。其他磁序的相请通过 `checks.phase_order` 给出；表中不保存参考收敛到的磁矩。
- 当原子的磁矩不同时（例如反铁磁体），晶体按给出的样子使用：沿其盒子矢量切出平板，在每个原子处制造空位，并且不计算物相、间隙原子和层错。层数为奇数的晶胞此时可能带净磁矩。
- `VASP` 计算器不读取该列。

## 局限 { #limits }

- **在强压缩下，赝势 DFT 的好坏取决于其芯区。** 在体积的 60 % 时，近邻的芯区可能重叠，半芯电子起作用：请采用芯区硬而小的赝势，或减少压缩点，`checks.compression((0.9, 0.8))`。晶胞形状保持不变，hcp 的 c/a 也一样。
- 因对称性而静止的晶体即使不稳定也会停留在原处；`phonons` 可以指出这一点。
- `interstitial` 只用于单质，不带 `sites` 的 `vacancy` 也是如此。
- 不给出 `states` 时，所有数值都是静态晶体在 0 K 下的值。
- `dynamics` 和 `frames` 保持盒子的形状：立方晶体和液体只改变体积，其他情况改变三条边长。原子核是经典的，因此低于约 Debye 温度时，体积不是实验值；势函数和参考的偏差相同。
- 在 20 ps 内，100 个原子的晶体可以远高于其熔点而保持不熔：它保持原样并不说明它是稳定的。`melting_shift` 能说明。

## 错误 { #errors }

| 错误 | 抛出时机 |
|---|---|
| `InvalidParameter` | 参数有误；检查项给出了数值以外的东西；测试构型的标签不是该计算器给出的；或 `label` 和 `reference` 是 DFT 计算器且除 k 点网格外还有其他差别。 |

<!-- translated from 3c583038c6b6 -->
