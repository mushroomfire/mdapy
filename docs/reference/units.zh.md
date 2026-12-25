# 单位与约定

MDAPY 处处使用同一套单位制：输入、输出、MDAPY 写出的文件和存储的属性。读取器在读入时从文件自身的单位换算过来，写出器在写出时再换算回去。

## 单位 { #units }

| 物理量 | 单位 |
|---|---|
| 长度 | Å |
| 能量 | eV |
| 时间 | ps |
| 质量 | amu |
| 温度 | K |
| 电荷 | e |
| 速度 | Å/ps |
| 力 | eV/Å |
| 应力、压强 | GPa |
| 维里 | eV |
| 二维材料的弹性模量 | N/m |
| 振动频率 | THz |

除应力和压强外（LAMMPS 以 bar 给出），这些与 LAMMPS 的 `metal` 单位制一致。GPUMD 使用 fs 和 Å/fs，其文件在读写时进行换算。

## 类型 { #types }

表格和 Python API 给出精确的类型，每一页都一致：

| 写法 | 含义 |
|---|---|
| `float64`、`float32` | 64 位或 32 位的实数 |
| `int8`、`int32`、`int64`、`uint8`、`uint64` | 相应位数的整数 |
| `(N, 3) float64` | 该形状和类型的数组 |
| `mdapy.index_dtype` | 原子索引：`int32`；用[64 位原子索引](../getting-started/installation.md#64-bit-atom-indices)构建的 MDAPY 中为 `int64` |
| indices | 原子索引数组，任意整数类型 |

作为参数时，Python 的 `float` 是 `float64`，Python 的 `int` 代表能容纳它的 `int32` 或 `int64`，其他数值类型的列表和数组会被转换。图片用 `float32` 计算，因此其选项以 `float32` 给出。

## 符号约定 { #sign-conventions }

- **应力**拉伸为正：
  \(\sigma_{\alpha\beta} = \frac{1}{V}\frac{\partial E}{\partial \varepsilon_{\alpha\beta}}\)。
- **压强**为 \(p = -\frac{1}{3}\operatorname{tr}\sigma\)，压缩为正。
- **维里**为 \(W = -V\sigma\)，单位 eV，压缩为正（GPUMD 约定）。
- 对称张量的 **Voigt 顺序**为 xx, yy, zz, yz, xz, xy。
- **Burgers 矢量**采用 OVITO 位错分析的约定：沿位错线的方向，取完美晶体中绕该线的逆时针回路各步之和，与 Hirth 和 Lothe 的约定（FS/RH）相反。结构构建器按同一约定引入位错。

## 换算因子 { #conversion-factors }

MDAPY 中所有换算都使用 [`mdapy.units`](api/utilities.md#mdapy.units) 中的常数。名为 `A_TO_B` 的因子乘以单位 A 的值即得单位 B 的值：

```python
from mdapy import units

stress_ev_per_a3 = 0.01
stress_gpa = stress_ev_per_a3 * units.EV_PER_A3_TO_GPA  # 1.602 GPa
```

定义常数取 2019 年 SI 的精确值（元电荷、Boltzmann、Planck 和 Avogadro 常数）；原子质量常数取 CODATA 2022 值。

<!-- translated from bb612b7f846f -->
