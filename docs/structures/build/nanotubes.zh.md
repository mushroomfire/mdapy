# 纳米管

`build_nanotube` 把石墨烯、氮化硼这类蜂窝状单层卷成单壁纳米管。用手性指数 $(n, m)$ 选择纳米管，圆周矢量是单层晶格矢量的组合 $\mathbf C = n\mathbf a_1 + m\mathbf a_2$。$m = n$ 的叫扶手椅型（armchair），$m = 0$ 的叫锯齿型（zigzag），其余的是手性纳米管。

```python
from mdapy.build import build_nanotube

tube = build_nanotube(10, 10, repeat=5)  # 扶手椅型，碳，200 个原子
zigzag = build_nanotube(9, 0, repeat=3)
chiral = build_nanotube(6, 3)  # 一个周期：84 个原子，长 11.3 Å
boron_nitride = build_nanotube(8, 8, bond=1.446, elements=("B", "N"), repeat=5)
```

纳米管沿 z 方向按精确的平移周期做周期性重复，`repeat` 设置周期数。管轴是过 $x = y = 0$ 的 z 轴。垂直于管轴的方向上盒子不是周期性的，宽度比管径大 `vacuum`。

原子放在几何构造给出的位置上，没有做弛豫。细管的键长会比平直单层的略短。需要用它的能量，或者用它开始模拟之前，先用势函数[弛豫](../../simulation/minimize.md)。

## 多壁纳米管 { #multi-walled-tubes }

所有纳米管共用同一根轴，所以用 [`combine`](combine.md) 就能把一根套进另一根。各层管壁沿 z 方向的周期必须相同，两根扶手椅型或两根锯齿型纳米管就满足这一点。盒子取自第一根管，所以最外层的写在前面：

```python
from mdapy.transform import combine

double = combine(build_nanotube(10, 10, repeat=5), build_nanotube(5, 5, repeat=5))
```

这两根管的半径相差 3.39 Å，大约是石墨的层间距。

下面画出三种纳米管和这根双壁管：

```python
import numpy as np
from mdapy.transform import create_bonds
from mdapy.visualization import render, write_png

options = dict(
    bonds="topology", representation="ball_and_stick", box=False, width=380, height=380
)
pictures = [
    render(create_bonds(t, 1.6), view=(-0.9, 0.5, -0.35), **options)
    for t in (
        build_nanotube(8, 8, repeat=5),
        build_nanotube(14, 0, repeat=3),
        build_nanotube(10, 5),
    )
]
pictures.append(render(create_bonds(double, 1.6), view="top", **options))
write_png("images/nanotubes.png", np.hstack(pictures))
```

![四种碳纳米管](images/nanotubes.png)

*碳纳米管。从左到右：扶手椅型 (8, 8)、锯齿型 (14, 0)、手性 (10, 5)，以及沿管轴看到的双壁管，(5, 5) 套在 (10, 10) 里。*

## 参数 { #parameters }

`mdapy.build.build_nanotube(n, m, *, bond=1.42, elements="C", repeat=1, vacuum=10.0)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `n`、`m` | int32 | | | 手性指数，不能为负，也不能同时为 0。$(m, n)$ 是 $(n, m)$ 的镜像 |
| `bond` | float64 | 1.42 | Å | 平直单层的键长；石墨烯是 1.42，氮化硼约为 1.446 |
| `elements` | str 或两个 str 的序列 | `"C"` | | 一种元素，或者两个亚晶格各一种 |
| `repeat` | int32 | 1 | | 沿 z 方向的周期数 |
| `vacuum` | float64 | 10 | Å | 盒子沿 x 和 y 方向比管径宽多少 |

## 结果 { #results }

返回一个含 `positions` 和 `element` 两列的 `System`，原子按 z 排序。记 $d_R$ 为 $2n + m$ 和 $2m + n$ 的最大公约数，纳米管有

| 量 | 数值 |
|---|---|
| 一个周期内的原子数 | $4(n^2 + nm + m^2)/d_R$ |
| 直径 | $\lvert\mathbf C\rvert/\pi$，其中 $\lvert\mathbf C\rvert = \sqrt{3(n^2 + nm + m^2)}$ 乘以键长 |
| 沿 z 的周期 | $\sqrt 3\,\lvert\mathbf C\rvert/d_R$ |

每个原子有三个近邻。$n$、$m$ 较大且 $d_R = 1$ 的手性纳米管周期很长，原子数很多。

## 错误 { #errors }

遇到下面的情况，`build_nanotube` 会抛出 [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)：`n` 或 `m` 不是不小于 0 的整数，或者两者都是 0；`bond` 不是正数；`vacuum` 是负数；`repeat` 小于 1；`elements` 不是一种或两种已知元素。

## 另见 { #see-also }

- [弯曲与扭转](bending.md)可以卷任意薄片，也能扭转纳米管和纳米线。

<!-- translated from 5350d8c5bf52 -->
