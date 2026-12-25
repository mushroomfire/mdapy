# 石墨烯的弹性常数

石墨烯薄片面内刚硬、面外柔软。它的面外振动频率与波矢的平方成正比，使它在任何温度下都起伏，而起伏又使它在面内变软。本页用一个由 TorchNEP 在 GAP-2017 数据上训练的碳 [NEP](../simulation/potentials/nep.md) 模型（即[多晶石墨烯](graphene-polycrystal.md)所用的模型）计算石墨烯的弹性常数：静态值、准谐近似的值，以及 100 到 1000 K 分子动力学的值。然后说明它们如何依赖于薄片尺寸。函数本身见[二维材料](../properties/sheets.md)、[准谐近似](../properties/quasi-harmonic.md)和[由分子动力学计算弹性常数](../properties/md-elastic.md)。

!!! note "请引用模型和数据"

    模型来自 [Wu et al. (2026), TorchNEP](../reference/references.md#wu2026torchnep)，在 [Deringer and Csányi (2017)](../reference/references.md#deringer2017) 的数据上训练。使用时请引用两者。

下载模型 [`nep.txt`](carbon/nep.txt) 到工作目录。

## 0 K { #at-0-k }

<!-- skip-test -->
```python
import numpy as np
import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import NEP
from mdapy.properties.elastic import elastic_constants
from mdapy.simulation import minimize

potential = NEP("nep.txt")
crystal = build_crystal("graphene", 2.46, c=20.0, elements="C")
sheet = crystal.with_box(mdapy.Box(crystal.box.matrix, pbc=(True, True, False)))
sheet = minimize(sheet, potential, cell="full", max_stress=1e-3).system


def hexagonal(c):
    """C11, averaged over xx and yy, C12 and C66 of a sheet, in N/m."""
    return np.mean(np.diag(c)[:2]), c[0, 1], c[2, 2]


static = elastic_constants(sheet, potential)
print("C11 %.1f, C12 %.1f, C66 %.1f N/m" % hexagonal(static.constants))
print(f"area modulus {static.area_modulus():.1f} N/m")
```

```text
C11 359.2, C12 51.2, C66 154.0 N/m
area modulus 205.2 N/m
```

面积模量是单位相对面积变化对应的张力：六方薄片为 $(C_{11} + C_{12})/2$。

## 准谐近似 { #the-quasi-harmonic-approximation }

[`quasi_harmonic`](../properties/quasi-harmonic.md) 由振动自由能求出各温度下薄片的面积以及该处的面积模量。它只需一秒：

<!-- skip-test -->
```python
from mdapy.properties.thermodynamics import quasi_harmonic

temperatures = np.arange(0, 951, 25.0)
qha = quasi_harmonic(sheet, potential, temperatures, mesh=100)
for t, area, modulus in zip(temperatures[::8], qha.area[::8], qha.area_modulus[::8]):
    print(f"{t:3.0f} K: area {area:.4f} Å² per atom, area modulus {modulus:.1f} N/m")
```

```text
  0 K: area 2.5940 Å² per atom, area modulus 194.2 N/m
200 K: area 2.5919 Å² per atom, area modulus 187.1 N/m
400 K: area 2.5887 Å² per atom, area modulus 177.7 N/m
600 K: area 2.5856 Å² per atom, area modulus 166.7 N/m
800 K: area 2.5827 Å² per atom, area modulus 154.5 N/m
```

零点振动使薄片从静态面积（每原子 2.581 Å²）拉伸 0.5 %，使它在 0 K 时软化到 194 N/m。升温时，面外振动使它收缩并软化。在约 950 K，其面积达到静态面积，在静态面积以下这些振动具有虚频，准谐近似到此为止，见[二维材料](../properties/sheets.md#quasi-harmonic-approximation)的解释。

## 由分子动力学 { #from-molecular-dynamics }

[`md_elastic_constants`](../properties/md-elastic.md) 包含全部非谐振动。对薄片，它默认使用薄片平均面积处的应力涨落。这里在 16 × 16 个晶胞（512 个原子）上运行，时间步长 0.5 fs：每个温度下先在零压强下运行 500 ps 得到平均面积，再在该面积下运行 500 ps 得到涨落。模型在 [GPU](../simulation/gpu.md) 上以双精度运行，因为 Born 项要对 10⁻⁵ 应变下的维里做差分：

<!-- skip-test -->
```python
from mdapy.properties.elastic import md_elastic_constants
from mdapy.transform import replicate

gpu = NEP("nep.txt", device="cuda", precision="double")
big = replicate(sheet, (16, 16, 1))
hot = [100, 200, 300, 400, 600, 800, 1000]
md = [
    md_elastic_constants(
        big, gpu, t, timestep=0.0005, equilibration=20000, production=1000000
    )
    for t in hot
]
for t, result in zip(hot, md):
    print(
        "%4d K: C11 %.1f, C12 %.1f, C66 %.1f N/m" % (t, *hexagonal(result.constants)),
        f"area modulus {result.area_modulus():.1f} N/m",
    )
```

```text
 100 K: C11 349.4, C12 46.0, C66 151.4 N/m area modulus 197.7 N/m
 200 K: C11 341.0, C12 41.8, C66 148.3 N/m area modulus 191.4 N/m
 300 K: C11 332.2, C12 36.7, C66 146.4 N/m area modulus 184.5 N/m
 400 K: C11 326.1, C12 34.4, C66 144.1 N/m area modulus 180.3 N/m
 600 K: C11 309.2, C12 27.0, C66 138.9 N/m area modulus 168.0 N/m
 800 K: C11 303.4, C12 25.6, C66 137.2 N/m area modulus 164.5 N/m
1000 K: C11 298.4, C12 26.0, C66 134.2 N/m area modulus 162.2 N/m
```

每个温度在一块 V100 上约需一小时。标准误差 C11 为 1 到 3 N/m，C12 为 0.6 到 2 N/m，C66 为 0.2 到 1.2 N/m：面外振动变化缓慢，涨落需要长时间运行。

## 为什么不用应变法 { #why-not-strains }

`method="strain"` 取 +1 % 和 −1 % 应变下的平均应力。压缩薄片的应变会使它起皱：薄片宁愿弯出平面而不缩短，抵抗力比拉伸时小。在同样的 512 个原子上、100 K 时，沿 x 拉伸 1 % 使张力增加 3.4 N/m，压缩 1 % 使张力减小 2.4 N/m。原子高度的分布宽度在拉伸时为 0.10 Å，静止时为 0.13 Å，压缩时为 0.48 Å。应变法对两种响应取平均：100 K 时沿 x 给出 C11 为 298 N/m，沿 y 为 247 N/m（石墨烯的对称性要求两者相等），而涨落法给出两者都是 349 N/m。因此 `md_elastic_constants` 对薄片采用涨落法，除非指定 `method="strain"`。

## 分子动力学与准谐近似 { #molecular-dynamics-and-the-quasi-harmonic-approximation }

在 16 × 16 个晶胞上，当准谐近似取与薄片晶胞数相同的网格时，100 到 800 K 内两者相差不超过 5 %（见下图）：在约 250 K 以下分子动力学更硬，因为它的原子是经典的，没有使准谐近似中薄片软化的零点振动；在此之上分子动力学更软，因为它包含了准谐近似忽略的非谐振动。

这些非谐效应随薄片尺寸增大。面外振动是软的：其频率随波矢减小按波矢的平方下降，因此与薄片一样长的最长波振动幅度最大，使薄片起伏。拉伸一张起伏的薄片首先会压平它的起伏，这几乎不费力气。因此它在面内比平整的薄片软，而且越大越软，因为能容纳更长的起伏。准谐近似把每个面积处的振动当作谐振动处理：它看到振动随薄片拉伸而变硬（这使薄片受热时软化），却看不到不同波长的起伏会相互改变。分子动力学两者都包含。为了在同样的振动上比较两者，让准谐近似的 `mesh` 晶胞数与分子动力学薄片相同，这里在 300 K：

<!-- skip-test -->
```python
cells = [8, 16, 24, 32]
by_size = [
    md_elastic_constants(
        replicate(sheet, (n, n, 1)), gpu, 300.0, timestep=0.0005,
        equilibration=20000, production=1000000,
    )
    for n in cells
]  # fmt: skip
by_mesh = [
    quasi_harmonic(sheet, potential, [300.0], mesh=n).area_modulus[0] for n in cells
]
```

| 薄片 | 原子数 | 面积模量，分子动力学 | 面积模量，准谐近似 |
|---|---:|---:|---:|
| 8 × 8 | 128 | 195.5 ± 0.1 N/m | 190.3 N/m |
| 16 × 16 | 512 | 184.5 ± 1.2 N/m | 186.5 N/m |
| 24 × 24 | 1152 | 167.6 ± 2.1 N/m | 184.8 N/m |
| 32 × 32 | 2048 | 158.6 ± 4.8 N/m | 184.0 N/m |

在 8 × 8 个晶胞上分子动力学硬 3 %，100 K 时硬 4 %（201.4 ± 0.1 N/m 对 193.5 N/m）：原因是准谐近似中的零点振动。在更大的薄片上分子动力学继续软化，从 8 × 8 到 32 × 32 个晶胞软化 19 %，而准谐近似趋于平稳，网格为 100 时为 183 N/m。晶体没有这类振动，两者在 1000 K 以内相差不超过 5 %，如 [CrCoNi](crconi.md#from-molecular-dynamics)。由分子动力学得到的自由薄片的弹性常数是对应其尺寸的常数。

<!-- skip-test -->
```python
from mdapy.visualization import plot

strained = [
    md_elastic_constants(
        big, gpu, t, timestep=0.0005, equilibration=20000, production=200000,
        method="strain",
    )
    for t in hot
]  # fmt: skip
small = quasi_harmonic(sheet, potential, temperatures, mesh=16)


def spread(result):
    """The standard error of the area modulus, the errors taken as independent."""
    e = result.errors
    return np.sqrt(e[0, 0] ** 2 + e[1, 1] ** 2 + 4 * e[0, 1] ** 2) / 4


with plot.style():
    fig, (left, right) = plot.figure("double", ncols=2)
    left.plot(temperatures, qha.area_modulus, label="quasi-harmonic, mesh 100")
    left.plot(temperatures, small.area_modulus, "--", label="quasi-harmonic, mesh 16")
    left.errorbar(hot, [r.area_modulus() for r in md], [spread(r) for r in md],
                  fmt="o", capsize=2, label="MD, fluctuations")  # fmt: skip
    left.plot(hot, [r.area_modulus() for r in strained], "x", color="0.5",
              label="MD, strains")  # fmt: skip
    left.plot(0, static.area_modulus(), "s", color="0.2", label="static")
    left.set_xlabel("temperature (K)")
    left.set_ylabel("area modulus (N/m)")
    left.legend()
    right.plot(cells, by_mesh, "--", marker="^", color="C1", label="quasi-harmonic")
    right.errorbar(cells, [r.area_modulus() for r in by_size],
                   [spread(r) for r in by_size], fmt="o", color="C2", capsize=2,
                   label="MD, fluctuations")  # fmt: skip
    right.set_xticks(cells, [f"{n} × {n}" for n in cells])
    right.set_xlabel("cells of the sheet, and of the mesh")
    right.set_ylabel("area modulus at 300 K (N/m)")
    right.legend()
    plot.save(fig, "images/graphene-elastic", formats=("png",))
```

![石墨烯面积模量随温度和薄片尺寸的变化](images/graphene-elastic.png)

*NEP 模型的石墨烯面积模量。左图，随温度的变化：线是准谐近似，网格分别为 100 个晶胞和 16 个晶胞（后者与分子动力学薄片相同）；点是 16 × 16 个晶胞上由应力涨落得到的分子动力学结果及其标准误差，灰色点是应变法结果，受压薄片起皱使其过软。右图，300 K 下随薄片尺寸的变化：两者在较小薄片上一致，随薄片增大而分开。*

## 需要注意的几点 { #what-to-keep-in-mind }

- **分子动力学是经典的。** 准谐近似包含零点振动，它使薄片拉伸，并在 0 K 时软化 5 %。因此在约 250 K 以下分子动力学更硬。
- **对本模型，准谐近似在约 950 K 处终止**，此时薄片收缩到静态面积。通过 `pressure` 施加张力可使它保持拉伸状态。
- **薄片的涨落法需要长时间运行。** 512 个原子上 100 万个 0.5 fs 的步给出 1 到 3 N/m 的误差，误差随薄片尺寸增大。
- **尺寸是结果的一部分。** 给出自由薄片的常数时要同时给出晶胞数。

## 另见 { #see-also }

- [二维材料](../properties/sheets.md)和[弹性常数](../properties/elastic-constants.md)。
- [由分子动力学计算弹性常数](../properties/md-elastic.md)和[准谐近似](../properties/quasi-harmonic.md)。
- [NEP](../simulation/potentials/nep.md) 和[在 GPU 上](../simulation/gpu.md)。

下一篇（机器学习势与 DFT 部分）：[CrCoNi 的机器学习势](crconi.md)。

<!-- translated from 6bcad0d6cf27 -->
