# 计算器

计算器计算一个体系的能量、力和维里。MDAPY 中需要这些量的功能都接受一个计算器：[能量最小化](../minimize.md)、[分子动力学](../running.md)、[弹性带](../neb.md)、每一项[性质](../../properties/index.md)以及[模型](../../mlip/index.md)的各种评估。它们都使用同一个接口 `mdapy.calculators.Calculator`，因此任何种类的计算器都能用在其他计算器能用的地方。

## 选择计算器 { #choosing-a-calculator }

| 计算器 | 用途 | 读取 | GPU | 页面 |
|---|---|---|:-:|---|
| **经典势函数**，计算方式与 LAMMPS 相同 | | | | |
| `EAM` | 金属及其合金 | LAMMPS 的 `eam`、`eam/alloy`、`eam/fs` 文件 | ✓ | [EAM](eam.md) |
| `MEAM` | 金属、共价晶体及其合金 | LAMMPS `meam` 的库文件和参数文件 | ✓ | [MEAM](meam.md) |
| `ADP` | 键有方向性的合金 | LAMMPS `adp` 文件 | ✓ | [ADP](adp.md) |
| `Tersoff`、`StillingerWeber` | 硅、碳、锗和其他共价晶体 | LAMMPS `tersoff` 和 `sw` 文件 | ✓ | [Tersoff](tersoff.md)、[Stillinger–Weber](stillinger-weber.md) |
| `LennardJones`、`Morse`、`ZBL` | 稀有气体、简单模型，以及近距离原子的排斥 | 参数 | ✓ | [对势与 ZBL](pair-potentials.md) |
| **叠加** | | | | |
| `Overlay` | 多个计算器之和，例如 EAM 加 ZBL | 计算器 | ✓ | [叠加势](overlay.md) |
| `D3` | Grimme 的 DFT-D3 色散，加到模型或 DFT 上 | 泛函的参数 | ✓ | [DFT-D3 色散修正](d3.md) |
| `SpinHamiltonian` | 原子上的磁矩：交换作用、易轴和磁场，加到原子的势函数上 | 参数 | ✓ | [自旋-晶格动力学](../spin-lattice.md) |
| **机器学习** | | | | |
| `MIRAP` | 用 mirap 通用模型处理 89 种元素，或模型经过训练的任何材料 | mirap 的模型文件 | ✓ | [MIRAP](mirap.md) |
| `NEP` | 模型经过训练的任何材料 | GPUMD 的 `nep.txt` | ✓ | [NEP](nep.md) |
| `Torch` | 任何用 PyTorch 编写的模型 | AOTInductor 的 `.pt2` 包，或 `torch.nn.Module` | 随 PyTorch | [PyTorch 模型](torch.md) |
| `from_ase_calculator` | 任何带 ASE 计算器的模型 | 模型自身的文件 | | [ASE 计算器](ase-calculators.md) |
| **第一性原理** | | | | |
| `DFT` | 至多几百个原子的晶胞中的电子 | UPF 赝势 | 仅 GPU | [DFT 计算器](../../dft/dft.md) |
| `VASP` | 每次计算运行一次 VASP | VASP 的输入 | | [VASP 计算器](vasp.md) |
| **其他引擎** | | | | |
| `LAMMPS` | LAMMPS 的任意相互作用；动力学随后在 LAMMPS 中运行 | LAMMPS 命令 | 在 LAMMPS 中 | [LAMMPS 计算器](lammps.md) |

MDAPY 的势函数用 `device="cuda"` 放到 GPU 上：见[在 GPU 上](../gpu.md)。

## 示例 { #an-example }

<!-- skip-test -->
```python
from mdapy.calculators import EAM
from mdapy.io import read

potential = EAM("CuNi.eam.alloy")
system = read("alloy.xyz")
result = potential.compute(system, ("energy", "forces", "virial"))
result.energy  # eV
result.forces  # (N, 3) eV/Å
result.stress  # (3, 3) GPa
system = result.attach(system)  # 力作为列，能量和维里存入 info
```

## 计算器接口 { #the-calculator-interface }

每个计算器都有以下成员：

| 名称 | 类型 | 含义 |
|---|---|---|
| `cutoff` | float64 | 相互作用的截断半径，单位 Å |
| `elements` | str 元组或 `None` | 计算器能处理的元素，`None` 表示任意元素 |
| `implemented` | str 的 frozenset | `compute` 能返回的性质 |
| `compute(system, properties=("energy", "forces"), *, neighbors=None)` | `CalculatorResult` | 至少包含所要求的性质 |

`properties` 可以是 `"energy"`、`"atomic_energies"`、`"forces"`、`"virial"` 和 `"atomic_virials"`（`mdapy.calculators.PROPERTIES`）中的任意几项；计算器可以计算得比要求的多。带磁矩的计算器还给出 `"mforces"`：见[自旋-晶格动力学](../spin-lattice.md)。`neighbors` 是同一体系的 [`NeighborList`](../../structures/neighbor.md)，构建时的截断半径不小于 `calculator.cutoff`，使多个计算器和分析可以共用一次搜索；不给出时会自行构建。

`compute` 在性质未知或未实现时，以及近邻列表是为其他位置或另一个盒子构建的、截断半径更小或是最近邻列表时，抛出 [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)；当体系缺少计算器需要的列时，抛出 [`MissingProperty`](../../reference/api/utilities.md#mdapy.errors.MissingProperty)。

## 结果 { #results }

`CalculatorResult` 包含：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `energy` | float64 | eV | 总能量 |
| `atomic_energies` | (N,) float64 | eV | 它们之和为 `energy` |
| `forces` | (N, 3) float64 | eV/Å | |
| `virial` | (3, 3) float64 | eV | 压缩时为正 |
| `atomic_virials` | (N, 3, 3) float64 | eV | 它们之和为 `virial` |
| `volume` | float64 | Å³ | 盒子的体积 |
| `stress` | (3, 3) float64 | GPa | $\sigma = -W/V$，拉伸时为正；没有维里或体积时抛出 `InvalidParameter` |

未计算的值为 `None`；数组是只读的。

| 方法 | 返回值 |
|---|---|
| `attach(system)` | 带 `forces`、`atomic_energies` 和 `atomic_virials` 列、`info` 中带 `energy` 和 `virial` 的体系 |

维里是能量对盒子和原子位置的均匀应变 $\varepsilon$ 的响应，

$$
W_{ab} = -\frac{\partial E}{\partial \varepsilon_{ab}} = \sum_i x_{i,a} F_{i,b},
$$

其中 $E$ 是总能量，$a$ 和 $b$ 是笛卡尔方向 x、y 和 z，$x_{i,a}$ 和 $F_{i,b}$ 是原子 $i$ 的位置分量和受力分量，求和遍历所有原子；第二种形式适用于没有周期方向的体系。在上表中，$\sigma$ 是应力，$V$ 是盒子体积。

要编写自己的计算器，见[编写计算器](writing.md)。

<!-- translated from 91630f9e63ba -->
