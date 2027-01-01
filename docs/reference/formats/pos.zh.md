# POS 和 ePOS

原子探针用这两种文件给出数据。POS 文件包含每个离子重构后的位置和质荷比。ePOS 文件还包含探测器记录的内容。扩展名为 `.pos` 或 `.epos` 时，`read` 和 `write` 会自动把文件识别为 `pos` 或 `epos` 格式。

```python
import numpy as np
import mdapy as mp
from mdapy.io import read, write

rng = np.random.default_rng(0)
places = rng.uniform(-200, 200, (1000, 3))  # Å
ions = mp.System(places, mp.Box.enclosing(places)).with_columns(
    mass_to_charge=rng.normal(26.98, 0.02, 1000)  # Da
)
write("ions.pos", ions)
same = read("ions.pos")
same["mass_to_charge"]
```

两种格式都不包含元素。[实测文件](../../analysis/atom-probe.md#measured-files)一节说明怎样用范围文件确定元素，以及怎样用 ePOS 文件中的击中点重新做重构。

## 列 { #columns }

两种文件都是离子的简单列表，没有文件头。每个数占四个字节，高位字节在前（大端序，big-endian）。每个离子的前四个数两种格式都有，其余的只在 ePOS 文件中：

| 数 | 类型 | 文件中的单位 | 在 MDAPY 中 |
|---|---|---|---|
| x、y、z | float32 | nm | `positions`（Å） |
| 质量 / 电荷 | float32 | Da | `mass_to_charge` |
| 飞行时间，未经修正 | float32 | ns | `time_of_flight` |
| 直流电压 | float32 | V 或 kV | `voltage`（kV） |
| 脉冲电压，激光脉冲时为 0 | float32 | V 或 kV | `pulse_voltage`（kV） |
| 在探测器上的 x、y | float32 | mm | `detector_x`、`detector_y` |
| 距上一个产生离子的脉冲的脉冲数 | uint32 | | `pulses` |
| 该脉冲的离子数 | uint32 | | `ions_per_pulse` |

如果一个脉冲产生几个离子，只有第一个离子带有最后两个数，其余离子的这两个数都为 0。盒子按离子的范围确定，没有周期性。MDAPY 保留文件中的坐标轴，不作旋转。

## 选项 { #options }

| 选项 | 用于 | 默认值 | 含义 |
|---|---|---|---|
| `voltage_unit` | 读取 `epos` | None | `"V"` 或 `"kV"`。None 时由数值判断 |
| `voltage_unit` | 写出 `epos` | `"V"` | 文件中两个电压的单位 |

各种资料对电压单位的说法不一致。原子探针的工作电压约为 0.5 到 15 kV，所以如果最大的直流电压小于 50，MDAPY 就把数值当作 kV，否则当作 V。

`write` 需要该格式的所有列。模拟得到的结构没有 `mass_to_charge`，要先加上，即离子的质量除以电荷。文件中的数约有 7 位有效数字。读入后再写出的文件，只要电压单位相同，每个字节都相同。

## 错误 { #errors }

以下情况 `read` 抛出 [`FileFormatError`](../api/utilities.md#mdapy.errors.FileFormatError)：

- 文件为空，或大小不是 16 字节（POS）或 44 字节（ePOS）的整数倍；
- 数值是小端序（little-endian）；
- 某个数不是有限值，或者大得、小得不可能来自原子探针。其他类型的文件会出现这种情况。

缺少某一列、某个值无法存入文件，或体系中没有离子时，`write` 抛出 [`InvalidParameter`](../api/utilities.md#mdapy.errors.InvalidParameter)。

## 另见 { #see-also }

- [原子探针层析](../../analysis/atom-probe.md)
- [读写文件](../../structures/io.md)
- [Larson 等 (2013)](../references.md#larson2013) 的附录 A 介绍这些格式，也包括范围文件的格式。

<!-- translated from 9d269c9141de -->
