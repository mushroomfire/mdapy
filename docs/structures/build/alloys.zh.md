# 随机合金

`random_alloy` 把晶体变成随机合金，例如高熵合金。只要给出每种元素的比例，各元素的原子数就是精确的，随机的只是它们的位置。

```python
from mdapy.build import build_crystal, random_alloy

sites = build_crystal("fcc", 3.6, repeat=(10, 10, 10))
cantor = random_alloy(sites, {"Co": 1, "Cr": 1, "Fe": 1, "Mn": 1, "Ni": 1}, seed=1)
steel = random_alloy(
    build_crystal("bcc", 2.87, repeat=(10, 10, 10)), {"Fe": 0.9, "Cr": 0.1}, seed=2
)
```

```python
import numpy as np
from mdapy.visualization import render, write_png

left = render(cantor, width=600, height=600, legend=True)
right = render(steel, width=600, height=600, legend=True)
write_png("images/alloys.png", np.hstack([left, right]))
```

![随机合金](images/alloys.png)

*左：fcc 位置上的 Cantor 合金 CoCrFeMnNi，每种元素占五分之一。右：bcc 位置上的 Fe-10Cr，铬为蓝色。*

## 参数 { #parameters }

`random_alloy(system, fractions, *, seed=None)`

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `system` | `System` | | 提供原子位置的体系，例如 [`build_crystal`](crystals.md) 搭建的晶体 |
| `fractions` | dict of str to float64 | | 每种元素的比例，必须为正。总和不必是 1，MDAPY 会归一化 |
| `seed` | int64 或 `numpy.random.Generator` | `None` | 决定随机顺序，种子相同，得到的合金也相同 |

## 结果 { #results }

`random_alloy` 返回带有新 `element` 列的体系。如果体系有质量或类型，它们会跟着元素改变：

- **质量。** 元素改变了的原子，`mass` 换成新元素的质量。
- **类型。** 如果合金只是重新排列体系里已有的元素，而且每种元素只有一个类型，就保留 `type` 列，每个原子的类型就是它的元素的类型。如果出现了新元素，或者某种元素有好几个类型，就去掉这一列，写文件时再由写出函数给元素编号。

其他列、盒子和全局值都不变。

各元素的原子数取整后，总和仍等于原子总数。每种元素先按比例分得原子数，向下取整。剩下的原子分给余数最大的元素，余数相同时，分给先写出的元素。例如，500 个原子按三个相等的比例分配，得到 167、167 和 166。

## 错误 { #errors }

如果 `fractions` 是空的，有不认识的元素，或者某个比例不是正数，`random_alloy` 会抛出 `InvalidParameter`。

<!-- translated from 13fde860358d -->
