# VASP 计算器

<!-- skip-test -->
```python
from mdapy.calculators import VASP
from mdapy.simulation import minimize

vasp = VASP(
    {"ENCUT": 520, "EDIFF": 1e-6, "ISMEAR": 1, "SIGMA": 0.1, "NCORE": 8},
    kpoints=(4, 4, 4),
    setups={"Ni": "Ni_pv"},
    command="srun vasp_std",  # 与集群作业脚本运行 VASP 的方式相同
    directory="relax",
)
result = vasp.compute(system, ("energy", "forces", "virial"))
relaxed = minimize(system, vasp, max_force=0.01).system
```

`VASP(incar=None, *, kpoints=None, potcars=None, setups=None, command=None, directory="vasp", restart=True)` 使 VASP 成为一个计算器：每次调用在目录中写出 POSCAR、INCAR、KPOINTS 和 POTCAR，用给定命令在其中运行 VASP，并从其 OUTCAR 读取能量、力和应力。这样，集群上作业脚本中的 Python 脚本就能像使用任何其他计算器一样，通过 [`minimize`](../minimize.md)、[弹性常数](../../properties/elastic-constants.md)或[缺陷能量](../../properties/defect-energies.md)驱动 VASP。

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `incar` | 映射 | `None` | | INCAR 标签；NSW、IBRION 和 ISIF 按带应力的单点计算设置，不可给出 |
| `kpoints` | (3,) int32 | `None` | | 以 Gamma 为中心的 k 点网格；不给出时 VASP 取 INCAR 中的 `KSPACING`；它对应盒子的晶格矢量，左手系的盒子也是如此（POSCAR 中交换了其 **b** 和 **c**） |
| `potcars` | 路径 | `$VASP_PP_PATH` 或其下的 `potpaw_PBE` | | POTCAR 所在文件夹，每个元素或 setup 一个子文件夹 |
| `setups` | 映射 | `None` | | 当某元素的 POTCAR 名称不是其元素符号时给出，例如 `{"Ti": "Ti_sv"}` |
| `command` | str | `$MDAPY_VASP_COMMAND`, `$ASE_VASP_COMMAND` 或 `"vasp_std"` | | 在该目录中运行 VASP 的命令，例如 `"mpirun -np 128 vasp_std"` |
| `directory` | 路径 | `"vasp"` | | VASP 运行的目录，不存在时创建 |
| `restart` | bool | `True` | | 在各次调用间保留 WAVECAR 和 CHGCAR，使每次运行从上一次的波函数开始 |

| 属性或方法 | 含义 |
|---|---|
| `cutoff` | 0：VASP 不需要近邻列表 |
| `compute(system, properties, *, neighbors=None)` | 自由能（TOTEN，eV）、力（eV/Å）和维里（eV）；不使用 `neighbors` |

体系需要有 `element` 列。VASP 把每种元素的原子放在一起：POSCAR 按元素首次出现的顺序列出元素，POTCAR 与之对应，返回的力按体系中原子的顺序排列。Python 布尔值在 INCAR 中写成 `.TRUE.` 和 `.FALSE.`，序列写成以空格分隔的数。

逐原子取值的标签按体系中原子的顺序给出，可以是序列，也可以是 `"2*5.0 2*0.0"` 这样的文本，写出时按 POSCAR 的顺序排列：`MAGMOM` 每个原子一个或三个值，`M_CONSTR` 和 `EFOR` 三个，`PHON_BORN_CHARGES` 九个。用编号指明原子的标签（例如 `LOCPROJ`）按 POSCAR 中的顺序计数。体系的 `magmoms` 列不会被使用：磁矩应由 `MAGMOM` 给出。

左手系盒子写入 POSCAR 时 **b** 与 **c** 互换，按晶格矢量给出的标签随之互换：`DIPOL`、`IDIPOL`、`QSPIRAL`，以及 `NGY` 与 `NGZ`、`NGYF` 与 `NGZF`、`NKREDY` 与 `NKREDZ`。`EFOR`、`M_CONSTR` 和 `SAXIS` 等矢量沿 x、y、z 给出，保持不变。

当 INCAR 中含 NSW、IBRION 或 ISIF，或 k 点不是三个正整数时，构造函数抛出 `InvalidParameter`；当没有 POTCAR、某元素缺少其 POTCAR，或 POSCAR 中原子顺序与体系不同而逐原子标签的数值个数不对或文本不是数值时，`compute` 抛出 `InvalidParameter`，缺少 `element` 列时抛出 `MissingProperty`，当 VASP 报错停止或没有留下收敛的电子步时抛出 [`CalculationFailed`](../../reference/api/utilities.md#mdapy.errors.CalculationFailed)，并附 VASP 输出的末尾部分。

!!! quote "请引用"
    [Kresse and Furthmüller (1996)](../../reference/references.md#kresse1996)。

<!-- translated from f62438a0db5d -->
