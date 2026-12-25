# 随机合金

`random_alloy` 给一个体系的原子按给定比例随机分配元素，各元素数目精确，例如晶体上的高熵合金。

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
| `system` | `System` | | 位置，例如 [`build_crystal`](crystals.md) 生成的晶体 |
| `fractions` | dict of str to float64 | | 每种元素的比例，须为正；它们归一化为总和 1 |
| `seed` | int64 或 `numpy.random.Generator` | `None` | 随机顺序；同一种子给出同一合金 |

## 结果 { #results }

带有新 `element` 列、其他一切不变的体系。每种元素按其比例分得的原子数向下取整，剩余的原子分给余数最大者，余数相同时给先写出的元素：500 个原子按三个相等比例分为 167、167 和 166。

## 错误 { #errors }

没有给比例、元素未知或比例不为正时，`random_alloy` 抛出 `InvalidParameter`。

<!-- translated from 3b7ed8d90c3a -->
