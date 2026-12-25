# ASE 计算器

`mdapy.interop.to_ase_calculator` 把任意 MDAPY 计算器（例如 `EAM` 或 `MIRAP`）变成 ASE 计算器，供 ASE 的优化器、过滤器和分子动力学使用；`from_ase_calculator` 把任意 ASE 计算器（例如机器学习势的计算器）变成 MDAPY 计算器，供 [`minimize`](../minimize.md)、[缺陷能量](../../properties/defect-energies.md)和[弹性常数](../../properties/elastic-constants.md)使用。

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
relaxed.system.box.lengths / 2  # [3.590, 3.590, 3.590]，EMT 的晶格
```

任何 ASE 计算器都可以，例如 [mirap](https://github.com/mushroomfire/mirap) 为其 MIRAP-X 模型提供的计算器，[MIRAP](mirap.md) 计算器不读取它的等变层：

<!-- skip-test -->
```python
from mirap.calculator import MIRAPCalculator

potential = from_ase_calculator(MIRAPCalculator("mirap-x-omat.pt", device="cuda"))
potential.compute(system, ("energy", "forces", "virial"))
```

两者都需要 ASE（`pip install "mdapy[ase]"`）。

## 参数 { #parameters }

| 函数 | 参数 | 返回值 |
|---|---|---|
| `to_ase_calculator(calculator)` | 任意 MDAPY `Calculator` | 一个 ASE 计算器 |
| `from_ase_calculator(calculator)` | 任意 ASE 计算器 | 一个 MDAPY `Calculator` |

## 结果 { #results }

两侧的性质及其对应关系：

| ASE 性质 | 单位 | MDAPY 性质 | 单位 |
|---|---|---|---|
| `energy`、`free_energy` | eV | `energy` | eV |
| `energies` | eV | `atomic_energies` | eV |
| `forces` | eV/Å | `forces` | eV/Å |
| `stress` | eV/Å³ | `virial`，$W = -\sigma V$ | eV |
| `stresses` | eV/Å³ | `atomic_virials`，$-\sigma_i V$ | eV |

其中 $\sigma$ 是 ASE 的应力，$\sigma_i$ 是原子 $i$ 的应力，$W$ 是维里，$V$ 是盒子体积。ASE 按 xx、yy、zz、yz、xz、xy 的顺序给出应力，拉伸时为正。每一侧提供另一侧能计算的性质。ASE 中的 MDAPY 计算器把能量同时作为 `energy` 和 `free_energy` 给出；MDAPY 中的 ASE 计算器在能算 `free_energy` 时以它作为能量，因为力由它导出。

原子上任何可能被读取的数组（例如磁矩 `magmoms`）改变后，ASE 中的 MDAPY 计算器都会重新计算。MDAPY 中的 ASE 计算器以 `magmoms` 列为初始磁矩，与 [`to_ase`](../../structures/interop/ase.md) 的转换相同；它给出完整的力，包括被 `movable` 列固定的原子，与 MDAPY 的所有计算器一致。

每次计算用 [`from_ase`](../../structures/interop/ase.md) 或 [`to_ase`](../../structures/interop/ase.md) 转换原子。MDAPY 中的 ASE 计算器 `cutoff` 为 0：它自己搜索近邻，不接受 MDAPY 的近邻列表。

## 错误 { #errors }

对 MDAPY 计算器不计算的性质，ASE 抛出其 `PropertyNotImplementedError`；MDAPY 中的 ASE 计算器对该 ASE 计算器不计算的性质抛出 [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)。

## 另见 { #see-also }

- [计算器接口](calculators.md)。
- [ASE calculators](https://wiki.fysik.dtu.dk/ase/ase/calculators/calculators.html)。

<!-- translated from 2da8795549ef -->
