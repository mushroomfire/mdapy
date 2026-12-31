# 计算器

计算器用来计算体系的能量、力和维里。MDAPY 中凡是需要力的功能，都要给它一个计算器：[能量最小化](../minimize.md)、[分子动力学](../running.md)、[微动弹性带](../neb.md)、[各种性质](../../properties/index.md)，以及[机器学习势](../../mlip/index.md)的测试。所有计算器的接口都相同，即 `mdapy.calculators.Calculator`，所以换一个计算器时，脚本的其他部分不用改。

## 选择计算器 { #choosing-a-calculator }

| 计算器 | 用途 | 读取 | GPU | 页面 |
|---|---|---|:-:|---|
| **经典势函数**，结果与 LAMMPS 相同 | | | | |
| `EAM` | 金属及其合金 | LAMMPS 的 `eam`、`eam/alloy`、`eam/fs` 文件 | ✓ | [EAM](eam.md) |
| `MEAM` | 金属、共价晶体及其合金 | LAMMPS `meam` 的库文件和参数文件 | ✓ | [MEAM](meam.md) |
| `ADP` | 键有方向性的合金 | LAMMPS `adp` 文件 | ✓ | [ADP](adp.md) |
| `Tersoff`、`StillingerWeber` | 硅、碳、锗和其他共价晶体 | LAMMPS `tersoff` 和 `sw` 文件 | ✓ | [Tersoff](tersoff.md)、[Stillinger–Weber](stillinger-weber.md) |
| `LennardJones`、`Morse`、`ZBL` | 稀有气体、简单模型，以及原子靠得很近时的排斥 | 参数 | ✓ | [对势与 ZBL](pair-potentials.md) |
| `UhlenbeckFord` | 自由能已知的软排斥势，计算[自由能](../../properties/free-energy.md)时用作参考液体 | 参数 | ✓ | [Uhlenbeck–Ford 模型](pair-potentials.md#the-uhlenbeckford-model) |
| **与其他计算器组合** | | | | |
| `Overlay` | 几个计算器之和，例如 EAM 加 ZBL | 计算器 | ✓，MIRAP 除外 | [叠加势](overlay.md) |
| `D3` | Grimme 的 DFT-D3 范德华色散，加到模型或 DFT 上 | 泛函的参数 | ✓ | [DFT-D3 色散修正](d3.md) |
| `SpinHamiltonian` | 原子的磁矩，包括交换作用、易轴和磁场，加到原子的势函数上 | 参数 | ✓ | [自旋-晶格 MD](../spin-lattice.md) |
| **机器学习** | | | | |
| `MIRAP` | 用 mirap 的通用模型可以计算 89 种元素；自己训练的模型用于相应的材料 | mirap 的模型文件 | ✓ | [MIRAP](mirap.md) |
| `NEP` | 模型训练时针对的材料 | GPUMD 的 `nep.txt` | ✓ | [NEP](nep.md) |
| `Torch` | 用 PyTorch 编写的任何模型 | AOTInductor 的 `.pt2` 包，或 `torch.nn.Module` | 通过 PyTorch | [PyTorch 模型](torch.md) |
| `from_ase_calculator` | 任何带 ASE 计算器的模型 | 由模型决定 | | [ASE 计算器](ase-calculators.md) |
| **第一性原理** | | | | |
| `DFT` | 晶胞中的电子，最多几百个原子 | UPF 赝势 | 仅 GPU | [DFT 计算器](../../dft/dft.md) |
| `OrbitalFreeDFT` | 只用电子密度、不用轨道，可以计算几千个原子，适合少数简单金属 | 局域赝势 | ✓ | [无轨道 DFT](../../dft/orbital-free.md) |
| `VASP` | 用 VASP 计算，MDAPY 为每个构型启动一次 VASP | VASP 的输入 | | [VASP 计算器](vasp.md) |
| **其他引擎** | | | | |
| `LAMMPS` | LAMMPS 的任何相互作用。这时分子动力学也在 LAMMPS 中运行 | LAMMPS 命令 | 通过 LAMMPS | [LAMMPS 计算器](lammps.md) |

想在 GPU 上计算 MDAPY 的势函数，创建时加上 `device="cuda"`，详见[在 GPU 上](../gpu.md)。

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

每个计算器都有下面这些成员：

| 名称 | 类型 | 含义 |
|---|---|---|
| `cutoff` | float64 | 相互作用的截断半径，单位 Å |
| `elements` | str 元组或 `None` | 计算器能计算哪些元素，`None` 表示任何元素都可以 |
| `implemented` | str 的 frozenset | `compute` 能返回哪些量 |
| `compute(system, properties=("energy", "forces"), *, neighbors=None)` | `CalculatorResult` | 计算所要求的量，也可能多算几个 |

想计算哪些量，就写在 `properties` 里：`"energy"`、`"atomic_energies"`、`"forces"`、`"virial"` 和 `"atomic_virials"`，它们也列在 `mdapy.calculators.PROPERTIES` 中。带磁矩的计算器还有 `"mforces"`，见[自旋-晶格 MD](../spin-lattice.md)。返回的结果可能比要求的多。

如果几个计算器或分析用的是同一个体系，`neighbors` 可以省去重复的近邻搜索。用不小于 `calculator.cutoff` 的截断半径建一个 [`NeighborList`](../../structures/neighbor.md)，传给它们即可。不给列表时，计算器自己搜索近邻。有些计算器总是自己搜索，不使用传入的列表，例如 GPU 上的势函数和 `LAMMPS`。

`compute` 在下面几种情况会抛出 [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)：

- 要求的量不存在，或者这个计算器不能计算；
- 近邻列表是用别的原子位置或别的盒子建的，截断半径太小，或者只包含最近的几个近邻或 Voronoi 近邻。

体系缺少计算器需要的列时，抛出 [`MissingProperty`](../../reference/api/utilities.md#mdapy.errors.MissingProperty)。

## 结果 { #results }

`compute` 返回 `CalculatorResult`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `energy` | float64 | eV | 总能量 |
| `atomic_energies` | (N,) float64 | eV | 每个原子的能量，加起来等于 `energy` |
| `forces` | (N, 3) float64 | eV/Å | 每个原子受的力 |
| `virial` | (3, 3) float64 | eV | 维里，压缩时为正 |
| `atomic_virials` | (N, 3, 3) float64 | eV | 每个原子的维里，加起来等于 `virial` |
| `volume` | float64 | Å³ | 盒子的体积 |
| `stress` | (3, 3) float64 | GPa | $\sigma = -W/V$，拉伸时为正。没有维里或体积时抛出 `InvalidParameter` |
| `mforces` | (N, 3) float64 | eV/μ<sub>B</sub> | 有磁矩时，能量对每个原子磁矩的导数的负值 |
| `entropy_term` | float64 | eV | 电子有温度时，电子的熵乘以温度再取负，它已经包含在 `energy` 中 |
| `per_atom` | dict | | 每个原子的其他量，以列名为键 |
| `info` | dict | | 计算器随结果保存的其他信息，例如 DFT 的参数 |

没有计算的量为 `None`。返回的数组是只读的。

| 方法 | 返回值 |
|---|---|
| `attach(system)` | 加上了计算结果的体系：每个原子的量作为列，例如 `forces`、`atomic_energies` 和 `atomic_virials`；`energy`、`virial` 等其他的量放在 `info` 中 |

维里表示盒子和原子位置一起应变时，能量怎样变化。对于均匀应变 $\varepsilon$，

$$
W_{ab} = -\frac{\partial E}{\partial \varepsilon_{ab}} = \sum_i x_{i,a} F_{i,b},
$$

其中 $E$ 是总能量，$a$ 和 $b$ 是笛卡尔方向 x、y、z，$x_{i,a}$ 和 $F_{i,b}$ 分别是原子 $i$ 的位置和它受的力的分量。求和包括所有原子，而且第二个等式只适用于没有周期方向的体系。在上面的表中，$\sigma$ 是应力，$V$ 是盒子的体积。

想自己写一个计算器，见[编写计算器](writing.md)。

<!-- translated from 097d49738e68 -->
