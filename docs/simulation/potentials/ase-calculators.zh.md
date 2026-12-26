# ASE 计算器

ASE 有自己的计算器接口，MDAPY 可以双向转换。用 `from_ase_calculator`，可以在 MDAPY 中使用 ASE 的计算器，例如用来做 [`minimize`](../minimize.md)、算[缺陷能量](../../properties/defect-energies.md)和[弹性常数](../../properties/elastic-constants.md)。许多机器学习势都带有这样的计算器。用 `to_ase_calculator`，可以在 ASE 的优化器、过滤器和分子动力学中使用 MDAPY 的计算器，例如 `EAM` 或 `MIRAP`。

两个函数都在 `mdapy.interop` 中，需要安装 ASE（`pip install "mdapy[ase]"`）。下面的例子按两个方向各弛豫一次铜：

```python
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.interop import from_ase_calculator, to_ase_calculator
from mdapy.simulation import minimize

# 在 ASE 中使用 mdapy 的势函数
atoms = bulk("Cu", "fcc", a=3.5, cubic=True)
atoms.calc = to_ase_calculator(EAM.zhou(["Cu"]))
BFGS(FrechetCellFilter(atoms), logfile=None).run(fmax=1e-4)
atoms.cell.lengths()  # [3.615, 3.615, 3.615]

# 在 mdapy 中使用 ASE 计算器
copper = build_crystal("fcc", 3.5, elements="Cu", repeat=(2, 2, 2))
relaxed = minimize(copper, from_ase_calculator(EMT()), cell="isotropic")
relaxed.system.box.lengths / 2  # [3.590, 3.590, 3.590]，EMT 的晶格常数
```

两个晶格常数不同，是因为势函数不同：3.615 Å 是 EAM 的值，3.590 Å 是 EMT 的值。

机器学习势的用法也一样。这里用的是 [mirap](https://github.com/mushroomfire/mirap) 为 ASE 提供的计算器。如果有 GPU，用这个模型并不需要 ASE，因为 MDAPY 自己的 [`MIRAP`](mirap.md#mirap-x) 计算器可以在 GPU 上直接计算导出的文件 [`mirap-x-omat.txt.xz`](https://github.com/mushroomfire/MIRAP_models/releases/download/v1.1/mirap-x-omat.txt.xz)：

<!-- skip-test -->
```python
from mirap.calculator import MIRAPCalculator

potential = from_ase_calculator(MIRAPCalculator("mirap-x-omat.pt", device="cuda"))
potential.compute(system, ("energy", "forces", "virial"))
```

## 参数 { #parameters }

| 函数 | 参数 | 返回值 |
|---|---|---|
| `to_ase_calculator(calculator)` | 任意 MDAPY `Calculator` | ASE 计算器 |
| `from_ase_calculator(calculator)` | 任意 ASE 计算器 | MDAPY `Calculator` |

## 结果 { #results }

下表列出两边相互对应的性质。原来的计算器能计算哪些，转换后的计算器就提供哪些：

| ASE 的性质 | 单位 | MDAPY 的性质 | 单位 |
|---|---|---|---|
| `energy`、`free_energy` | eV | `energy` | eV |
| `energies` | eV | `atomic_energies` | eV |
| `forces` | eV/Å | `forces` | eV/Å |
| `stress` | eV/Å³ | `virial`，$W = -\sigma V$ | eV |
| `stresses` | eV/Å³ | `atomic_virials`，$-\sigma_i V$ | eV |

其中 $\sigma$ 是 ASE 中的应力，$\sigma_i$ 是原子 $i$ 的应力，$W$ 是维里，$V$ 是盒子的体积。ASE 按 xx、yy、zz、yz、xz、xy 的顺序存放应力，拉伸时为正。

**能量。** 力是自由能的导数。所以，如果 ASE 的计算器能计算 `free_energy`，MDAPY 就把它当作能量。反过来，`energy` 和 `free_energy` 都是 MDAPY 计算器的能量。

**转换。** 每次计算都用 [`from_ase`](../../structures/interop/ase.md) 或 [`to_ase`](../../structures/interop/ase.md) 转换原子。ASE 的计算器自己搜索近邻，所以它在 MDAPY 中的 `cutoff` 为 0，传给它的近邻列表也不会使用。

**磁矩。** ASE 的计算器把体系的 `magmoms` 列作为初始磁矩。

**固定的原子。** 在 MDAPY 中，ASE 的计算器返回完整的力，`movable` 列固定的原子也不例外，这与 MDAPY 的所有计算器相同。

**何时重新计算。** 只要原子没有变化，ASE 就保留上一次的结果。对于 ASE 中的 MDAPY 计算器，只要它可能读取的任何一个数组有变化，包括磁矩 `magmoms`，就会重新计算。

## 错误 { #errors }

在 ASE 中，如果要求 MDAPY 计算器不能计算的性质，会抛出 ASE 的 `PropertyNotImplementedError`。在 MDAPY 中，如果要求 ASE 计算器不能计算的性质，会抛出 [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)。

## 另见 { #see-also }

- [计算器接口](calculators.md)。
- [ASE 计算器](https://wiki.fysik.dtu.dk/ase/ase/calculators/calculators.html)。

<!-- translated from 150650fb53bf -->
