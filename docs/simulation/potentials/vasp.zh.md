# VASP 计算器

MDAPY 每需要计算一个构型，`VASP` 就启动一次 VASP。这样就可以像使用其他计算器一样，在 [`minimize`](../minimize.md)、[弹性常数](../../properties/elastic-constants.md)或[缺陷能量](../../properties/defect-energies.md)中使用 VASP 的 DFT。请在集群的作业脚本中运行这个 Python 脚本：

<!-- skip-test -->
```python
from mdapy.calculators import VASP
from mdapy.simulation import minimize

vasp = VASP(
    {"ENCUT": 520, "EDIFF": 1e-6, "ISMEAR": 1, "SIGMA": 0.1, "NCORE": 8},
    kpoints=(4, 4, 4),
    setups={"Ni": "Ni_pv"},
    command="srun vasp_std",  # 写法与集群的作业脚本中运行 VASP 时相同
    directory="relax",
)
result = vasp.compute(system, ("energy", "forces", "virial"))
relaxed = minimize(system, vasp, max_force=0.01).system
```

每次计算时，计算器把 POSCAR、INCAR 和 POTCAR 写到 `directory` 中，设了 `kpoints` 时还写 KPOINTS。然后它在那里运行 `command`，再从 OUTCAR 读取能量、力和应力。下一次计算会覆盖这些文件。没有设 `kpoints` 时，如果文件夹里已经有 KPOINTS 文件，计算器会把它删除。

如果要读取已经完成的计算，见[由 VASP 得到训练集](../../mlip/vasp.md)。

## 参数 { #parameters }

`VASP(incar=None, *, kpoints=None, potcars=None, setups=None, command=None, directory="vasp", restart=True)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `incar` | 映射 | `None` | | INCAR 中的标签。不能设 `NSW`、`IBRION` 和 `ISIF`，它们由计算器设定，使 VASP 做一次带应力的单点计算 |
| `kpoints` | (3,) int32 | `None` | | 以 Gamma 为中心的 k 点网格，三个数对应盒子的三个晶格矢量。左手系的盒子也是如此，虽然 [POSCAR 中交换了](../../reference/formats/poscar.md#writing)它的 **b** 和 **c**。不设 `kpoints` 时，VASP 使用 INCAR 中的 `KSPACING` |
| `potcars` | 路径 | `$VASP_PP_PATH` 或其中的 `potpaw_PBE` | | 存放 POTCAR 的文件夹，每个元素或每种 setup 有一个子文件夹 |
| `setups` | 映射 | `None` | | 如果某个元素的 POTCAR 所在的子文件夹不以元素符号命名，就在这里指定，例如 `{"Ti": "Ti_sv"}` |
| `command` | str | `$MDAPY_VASP_COMMAND`、`$ASE_VASP_COMMAND` 或 `"vasp_std"` | | 在文件夹中运行 VASP 的命令，例如 `"mpirun -np 128 vasp_std"` |
| `directory` | 路径 | `"vasp"` | | 运行 VASP 的文件夹，不存在时会新建 |
| `restart` | bool | `True` | | 两次计算之间是否保留 WAVECAR 和 CHGCAR，让每次计算从上一次的波函数开始 |

| 属性或方法 | 含义 |
|---|---|
| `cutoff` | 0，因为 VASP 不需要近邻列表 |
| `compute(system, properties, *, neighbors=None)` | 自由能（TOTEN，单位 eV）、力（eV/Å）和维里（eV）。不使用 `neighbors` |

## 输入文件 { #the-input-files }

**原子的顺序。** VASP 要求同一种元素的原子排在一起。因此计算器在 POSCAR 中重新排列原子，元素按它们在体系中第一次出现的顺序排列，POTCAR 的顺序与此相同。`compute` 返回的力仍按你的体系中原子的顺序排列。

**INCAR 的值。** 可以使用 Python 的值：`True` 和 `False` 会写成 `.TRUE.` 和 `.FALSE.`，序列会写成用空格分开的数。

**每个原子都有值的标签。** 这些标签请按你的体系中原子的顺序给出，可以是序列，也可以是 `"2*5.0 2*0.0"` 这样的文本。计算器会按 POSCAR 的顺序写出。它们是 `MAGMOM`（每个原子一个或三个值）、`M_CONSTR` 和 `EFOR`（三个值），以及 `PHON_BORN_CHARGES`（九个值）。用编号指定原子的标签（如 `LOCPROJ`）按原样写出，所以请按 POSCAR 的顺序给原子编号。计算器不使用体系的 `magmoms` 列，磁矩请写在 `MAGMOM` 中。

**左手系的盒子。** 这种盒子的 POSCAR 中交换了 **b** 和 **c**。与晶格矢量对应的标签也随之交换：`DIPOL`、`IDIPOL`、`QSPIRAL`、`NGY` 和 `NGZ`、`NGYF` 和 `NGZF`，以及 `NKREDY` 和 `NKREDZ`。`EFOR`、`M_CONSTR` 和 `SAXIS` 等矢量沿 x、y、z 方向，保持不变。

## 错误 { #errors }

如果 INCAR 中有 `NSW`、`IBRION` 或 `ISIF`，或者 `kpoints` 不是三个正整数，`VASP` 会抛出 `InvalidParameter`。

`compute` 会抛出：

- `InvalidParameter`：不知道 POTCAR 在哪个文件夹，或者找不到某个元素的 POTCAR；
- `InvalidParameter`：POSCAR 中原子的顺序与体系不同，而某个每个原子都有值的标签中，值的个数不对，或者有不是数的文本；
- `InvalidParameter`：盒子是左手系，而 `DIPOL` 或 `QSPIRAL` 不是三个数，或者 `IDIPOL` 不是数；
- `MissingProperty`：体系没有 `element` 列；
- [`CalculationFailed`](../../reference/api/utilities.md#mdapy.errors.CalculationFailed)：VASP 出错停止，或者电子步没有收敛。错误信息包含 VASP 最后打印的几行。

!!! quote "请引用"
    [Kresse 和 Furthmüller (1996)](../../reference/references.md#kresse1996)。

<!-- translated from 565378eaf383 -->
