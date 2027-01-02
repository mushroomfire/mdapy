# 石墨烯的弹性常数

石墨烯薄片在面内刚度大，垂直于薄片则很柔软。在任何温度下，频率与波矢的平方成正比的面外振动都会使薄片起伏，而起伏使它在面内变软。

本页用三种方法计算石墨烯的弹性常数：静态薄片、准谐近似，以及 100 到 1000 K 的 MD。然后说明它们怎样依赖于薄片的尺寸。势函数是碳的 [NEP](../simulation/potentials/nep.md) 模型，用 TorchNEP 在 GAP-2017 数据上训练。[多晶石墨烯](graphene-polycrystal.md)使用同一个模型。

函数本身见[二维材料](../properties/sheets.md)、[准谐近似](../properties/quasi-harmonic.md)和[由分子动力学计算弹性常数](../properties/md-elastic.md)。

!!! note "请引用模型和数据"

    模型来自 [Wu 等 (2026), TorchNEP](../reference/references.md#wu2026torchnep)，在 [Deringer 和 Csányi (2017)](../reference/references.md#deringer2017) 的数据上训练。使用这个模型时，请引用这两篇论文。

把模型 [`nep.txt`](carbon/nep.txt) 下载到工作目录。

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

面积模量是张力除以面积的相对变化。对六方薄片，它等于 $(C_{11} + C_{12})/2$。

## 准谐近似 { #the-quasi-harmonic-approximation }

[`quasi_harmonic`](../properties/quasi-harmonic.md) 由振动自由能求出每个温度下薄片的面积，并计算该面积下的面积模量。这只需约一秒：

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

静态薄片的面积为每原子 2.581 Å²。零点振动使它伸展 0.5 %，在 0 K 时把模量降到 194 N/m。薄片受热时，面外振动使它收缩并变软。在约 950 K，它的面积降到静态面积。薄片小于这个面积时，这些振动有虚频，因此准谐近似到此为止，解释见[二维材料](../properties/sheets.md#quasi-harmonic-approximation)。

## 由分子动力学计算 { #from-molecular-dynamics }

[`md_elastic_constants`](../properties/md-elastic.md) 包含全部非谐振动。对薄片，它的默认方法利用薄片在平均面积下应力的涨落。本例的薄片有 16 × 16 个晶胞，即 512 个原子，时间步长为 0.5 fs。在每个温度下，先在零压强下运行 500 ps 得到平均面积，再在该面积下运行 500 ps 得到涨落。

模型在 [GPU](../simulation/gpu.md) 上以双精度运行。Born 项由 10⁻⁵ 应变下维里的差分计算，因此需要双精度：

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

每个温度在一块 V100 上约需一小时。C11 的标准误差为 1 到 3 N/m，C12 为 0.6 到 2 N/m，C66 为 0.2 到 1.2 N/m。面外振动变化缓慢，因此需要长时间运行。

## 为什么不用应变 { #why-not-strains }

`method="strain"` 使用 +1 % 和 −1 % 应变下的平均应力。对薄片，这会给出错误的弹性常数，因为受压的薄片会起皱。它弯出平面而不是缩短，因此抵抗变形的能力比受拉时弱。

100 K 时，同样的 512 个原子说明了这一点。沿 x 拉伸 1 % 使张力增加 3.4 N/m，而压缩 1 % 只使张力减小 2.5 N/m。原子高度的离散程度在未加应变和拉伸时约为 0.1 Å，压缩时约为 0.5 Å。这种方法对两种响应取平均。在 100 K，它给出的 C11 沿 x 约为 300 N/m，沿 y 约为 250 N/m，而按石墨烯的对称性两者应相等。应变只取 ±0.2 % 时，同样的模拟给出的 C11 沿 x 为 349 N/m，沿 y 为 348 N/m；涨落方法给出的两者都是 349 N/m。因此，除非设置 `method="strain"`，`md_elastic_constants` 对薄片使用涨落方法。

## 分子动力学与准谐近似 { #molecular-dynamics-and-the-quasi-harmonic-approximation }

要公平地比较，两种方法必须包含相同的振动。因此，请把准谐近似的 `mesh` 设为 MD 中薄片的晶胞数。如下图所示，对 16 × 16 个晶胞，两者在 100 到 800 K 之间相差不超过 5 %。剩余的差别有两个原因：

- 在约 250 K 以下，MD 给出的薄片刚度更大。MD 中的原子是经典的，没有零点振动，而在准谐近似中，零点振动使薄片变软。
- 在这个温度以上，MD 给出的薄片更软，因为它包含准谐近似忽略的非谐振动。

非谐振动的影响随薄片尺寸增大。面外振动的频率与波矢的平方成正比，波长越长，频率越低。因此，与薄片一样长的最长波振动幅度最大，它们使薄片起伏。拉伸起伏的薄片时，首先被拉平的是起伏，这几乎不需要能量。因此，它在面内比平整的薄片软。更大的薄片能容纳更长的起伏，因而更软。

准谐近似把每个面积下的振动都当作简谐振动。它包含振动频率随薄片拉伸而升高的效应，正是这种效应使薄片受热时变软。它不包含不同波长的起伏之间的相互影响。MD 两者都包含。下面的代码在 300 K 对四种尺寸比较两者：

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

对 8 × 8 个晶胞，MD 给出的模量比准谐近似高 3 %。在 100 K 时高 4 %，两者分别为 201.4 ± 0.1 N/m 和 193.5 N/m。这是准谐近似中零点振动的影响。在 MD 中，薄片越大，模量越低，从 8 × 8 到 32 × 32 个晶胞下降 19 %。在准谐近似中，模量趋于平稳，网格为 100 时为 183 N/m。因此，MD 对自由薄片给出的弹性常数只属于该尺寸的薄片。

块体晶体没有这样软的振动，两种方法在 1000 K 以下相差不超过 5 %，例如 [CrCoNi](crconi.md#from-molecular-dynamics)。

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

*使用 NEP 模型的石墨烯的面积模量。左：随温度的变化。线是准谐近似，网格分别为 100 个晶胞和 16 个晶胞，后者与 MD 中的薄片相同。绿点是 16 × 16 个晶胞的 MD，由应力的涨落得到，带有标准误差。灰色叉号是使用应变的 MD，受压的薄片起皱，因此这些值过低。右：300 K 时随薄片尺寸的变化。两种方法对较小的薄片一致，随薄片增大相差越来越大。*

## 需要注意的几点 { #what-to-keep-in-mind }

- **分子动力学是经典的。** 准谐近似包含零点振动，它们使薄片伸展，并在 0 K 时使薄片软化 5 %。因此，在约 250 K 以下，MD 给出的薄片刚度更大。
- 对这个模型，**准谐近似在约 950 K 终止**，此时薄片收缩到静态面积。用 `pressure` 设置的张力可以使薄片保持拉伸状态。
- **对薄片，涨落方法需要长时间运行。** 对 512 个原子，一百万步、每步 0.5 fs，误差为 1 到 3 N/m，误差随薄片尺寸增大。
- **尺寸是结果的一部分。** 报告自由薄片的弹性常数时，请同时给出晶胞数。

## 另见 { #see-also }

- [二维材料](../properties/sheets.md)和[弹性常数](../properties/elastic-constants.md)。
- [由分子动力学计算弹性常数](../properties/md-elastic.md)和[准谐近似](../properties/quasi-harmonic.md)。
- [NEP](../simulation/potentials/nep.md) 和[在 GPU 上](../simulation/gpu.md)。

下一篇（机器学习势与 DFT 部分）：[CrCoNi 的机器学习势](crconi.md)。

<!-- translated from cabb7c2f3244 -->
