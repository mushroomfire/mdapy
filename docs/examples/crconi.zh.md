# CrCoNi 的机器学习势

机器学习势要对照它学习过的第一性原理计算和实验测量来检验。本页取一个 CrCoNi 合金的 [MIRAP](../simulation/potentials/mirap.md) 模型（由 [mirap](https://github.com/mushroomfire/mirap) 在 [Wu et al. (2026)](../reference/references.md#wu2026) 的 DFT 训练集上训练），计算 bcc Cr、hcp Co 和 fcc Ni 的声子色散，叠画在同一论文的 DFT 色散（VASP 和 phonopy）之上，并计算 CrCoNi 合金 0 到 1000 K 的弹性常数，与实测值比较。函数本身见[声子](../properties/phonons.md)、[准谐近似](../properties/quasi-harmonic.md)和[有限温度弹性常数](../properties/thermal-elastic.md)。

!!! note "请引用模型和数据"

    训练集和 DFT 色散来自 [Wu et al. (2026)](../reference/references.md#wu2026)；模型是按 mirap 的教程 `mirap train examples/crconi/input.toml` 在该训练集上训练的。使用时请引用该论文和 MIRAP 的论文 [Wu et al. (2026)](../reference/references.md#wu2026mirap)。

<!-- files: crconi -->

下载模型 [`mirap.txt.xz`](crconi/mirap.txt.xz)（其训练数据在 [NEP-CrCoNi 仓库](https://github.com/mushroomfire/NEP-CrCoNi)中）和 DFT 色散 [`Cr.band.dat`](crconi/Cr.band.dat)、[`Co.band.dat`](crconi/Co.band.dat)、[`Ni.band.dat`](crconi/Ni.band.dat)，以及 [`SQS.xyz`](crconi/SQS.xyz)（含 108 个原子的等原子比 CrCoNi 特殊准随机结构）到工作目录。

本页在一块 GPU 上运行。在一块 NVIDIA GH200 和 32 个核心上共用 5 小时：准谐近似 21 分钟，应变法分子动力学 85 分钟，应力涨落法 3.2 小时。

## Cr、Co 和 Ni 的声子 { #phonons-of-cr-co-and-ni }

### 晶体 { #the-crystals }

用该模型在零压强下弛豫每种金属的惯用晶胞，再化为原胞：

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import MIRAP
from mdapy.properties.phonons import phonons, primitive_cell
from mdapy.simulation import minimize

mirap = MIRAP("mirap.txt.xz")


def relaxed(element, structure, a):
    """The conventional cell of a metal, relaxed at zero pressure."""
    start = build_crystal(structure, a, elements=element)
    return minimize(start, mirap, cell="full", max_force=1e-6, max_stress=1e-5).system


conventional = {
    "Cr": relaxed("Cr", "bcc", 2.84),
    "Co": relaxed("Co", "hcp", 2.49),
    "Ni": relaxed("Ni", "fcc", 3.52),
}
primitive = {element: primitive_cell(cell) for element, cell in conventional.items()}
for element, cell in conventional.items():
    print(element, np.round(np.linalg.norm(cell.box.matrix, axis=1), 4))
```

```text
Cr [2.8433 2.8433 2.8433]
Co [2.4942 2.4942 4.0191]
Ni [3.5165 3.5165 3.5165]
```

### 声子 { #phonons }

力常数由超胞中原子的位移得到，默认超胞是边长至少为模型截断半径两倍、最接近立方的那个：

```python
results = {element: phonons(cell, mirap) for element, cell in primitive.items()}
for element, result in results.items():
    print(element, result)
```

```text
Cr Phonons(1 atom, supercell of 250 cells)
Co Phonons(2 atoms, supercell of 90 cells)
Ni Phonons(1 atom, supercell of 256 cells)
```

### 沿 DFT 计算的路径 { #along-the-paths-of-the-dft-calculations }

DFT 色散沿下面的路径。其特殊点以惯用晶胞倒易矢量为单位给出；用一个矩阵把它们换到原胞的倒易矢量上。Ni 的 DFT 路径从 U 到 K（布里渊区中两个等价点）单独作为一段；这里路径在 U 处断开，从 K 重新开始。

```python
paths = {
    "Cr": [[("N", [0.5, 0.5, 0]), ("Γ", [0, 0, 0]), ("H", [0, 1, 0]),
            ("P", [0.5, 0.5, 0.5]), ("Γ", [0, 0, 0])]],
    "Co": [[("Γ", [0, 0, 0]), ("K", [1 / 3, 1 / 3, 0]), ("M", [0.5, 0, 0]),
            ("Γ", [0, 0, 0]), ("A", [0, 0, 0.5])]],
    "Ni": [[("Γ", [0, 0, 0]), ("X", [0, 1, 0]), ("U", [0.25, 1, 0.25])],
           [("K", [0.75, 0.75, 0]), ("Γ", [0, 0, 0]), ("L", [0.5, 0.5, 0.5])]],
}  # fmt: skip

sections, bands = {}, {}
for element, path in paths.items():
    to_primitive = primitive[element].box.matrix @ np.linalg.inv(
        conventional[element].box.matrix
    )
    sections[element] = [[(name, to_primitive @ q) for name, q in s] for s in path]
    bands[element] = results[element].band_structure(sections[element], points=101)
```

### 与 DFT 比较 { #against-dft }

`read_band_structure` 读取 phonopy 的 band.dat 文件。两者中两个特殊点之间的每一段都有 101 个波矢，因此频率可以逐点比较；DFT 的各段拉伸到与模型的各段对齐，因为两者的晶格常数略有差别。

```python
from mdapy.properties.phonons import read_band_structure

dft = {element: read_band_structure(f"{element}.band.dat") for element in paths}


def lines(bands):
    """The distances and frequencies of each line between two special points."""
    n = len(bands.distances) // 101
    return list(zip(np.split(bands.distances, n), np.split(bands.frequencies, n)))


on_path = {}
for element in paths:
    theirs = lines(dft[element])
    if element == "Ni":
        del theirs[2]  # U 到 K 的那一段
    on_path[element] = [
        (np.interp(d, d[[0, -1]], x[[0, -1]]), frequencies)
        for (x, _), (d, frequencies) in zip(lines(bands[element]), theirs)
    ]
    difference = np.concatenate(
        [f - g for (_, f), (_, g) in zip(lines(bands[element]), on_path[element])]
    )
    print(f"{element}: {np.sqrt(np.mean(difference**2)):.2f} THz root mean square")
```

```text
Cr: 0.23 THz root mean square
Co: 0.21 THz root mean square
Ni: 0.10 THz root mean square
```

```python
from mdapy.visualization import plot

with plot.style():
    fig, axes = plot.figure("double", ncols=3)
    for ax, element, title in zip(axes, paths, ("bcc Cr", "hcp Co", "fcc Ni")):
        plot.band_structure(bands[element], ax=ax, color="#2a78d6")
        for x, frequencies in on_path[element]:
            ax.plot(x, frequencies, color="#eb6834", lw=0.8, ls="--")
        ax.set_title(title)
        ax.set_ylim(0, None)
    axes[0].plot([], [], color="#2a78d6", label="MIRAP")
    axes[0].plot([], [], color="#eb6834", lw=0.8, ls="--", label="DFT")
    axes[0].legend(frameon=False)
    plot.save(fig, "images/crconi-phonons", formats=("png",))
```

![bcc Cr、hcp Co 和 fcc Ni 的声子色散：MIRAP 模型与 DFT 比较](images/crconi-phonons.png)

### 超胞收敛了吗？ { #converged-with-the-supercell }

超胞以外的力常数被忽略。在 6 × 6 × 6 个惯用晶胞的超胞中检验 Ni 的色散，超胞以原胞的矩阵给出：

```python
matrix = 6 * conventional["Ni"].box.matrix @ np.linalg.inv(primitive["Ni"].box.matrix)
larger = phonons(primitive["Ni"], mirap, supercell=np.rint(matrix).astype(int))
again = larger.band_structure(sections["Ni"], points=101)
change = np.abs(again.frequencies - bands["Ni"].frequencies).max()
print(larger, f"{change:.3f} THz")
```

```text
Phonons(1 atom, supercell of 864 cells) 0.024 THz
```

默认超胞已收敛到百分之几 THz，远小于与 DFT 的差别，后者是模型本身的误差。

## CrCoNi 的弹性常数 { #elastic-constants-of-crconi }

### 0 K { #at-0-k }

在零压强下弛豫特殊准随机结构，并由小应变下的应力计算弹性常数，每个应变下原子都弛豫。该晶胞平均而言是立方的；把常数在三个等价方向上取平均：

```python
from mdapy.io import read
from mdapy.properties.elastic import ElasticResult, elastic_constants

start = read("SQS.xyz")
sqs = minimize(
    start, mirap, cell="full", max_force=1e-6, max_stress=1e-5, max_steps=20000
).system


def cubic(c):
    """C11, C12 and C44 averaged over the equivalent directions."""
    return (
        np.mean(np.diag(c)[:3]),
        np.mean(c[[0, 0, 1], [1, 2, 2]]),
        np.mean(np.diag(c)[3:]),
    )


static = elastic_constants(sqs, mirap, max_force=1e-6)
print("C11 %.1f, C12 %.1f, C44 %.1f GPa" % cubic(static.constants))
```

```text
C11 286.7, C12 173.7, C44 144.5 GPa
```

### 从 0 到 1000 K { #from-0-to-1000-k }

[准谐近似](../properties/quasi-harmonic.md)由振动自由能给出各温度下晶体的体积，[`thermal_elastic_constants`](../properties/thermal-elastic.md) 由静态能量和振动自由能对应变的二阶导数给出该体积处的弹性常数。这个宽 10.6 Å 的结构本身就当作超胞，以便计算量可以接受。晶体的第六近邻正好位于模型的截断半径 6 Å 处，在不同体积之间会有这样的原子对跨过它；MIRAP 的函数在那里连同一阶导数一起为零，但二阶导数不为零，因此当有原子对跨过时自由能有小的跳变。在默认体积范围（晶胞的 0.97 到 1.09 倍）内，跳变为自由能在该范围八分之一内变化的 3 %，超过 `quasi_harmonic` 接受的 2 %（[跨过截断半径](../properties/quasi-harmonic.md#crossing-the-cutoff)）；在 0.96 到 1.11 的体积范围内则在限度之内。0.95 到 1.13 的体积给出的热膨胀在 0.01 % 以内相同。

<!-- skip-test -->
```python
from mdapy.properties.elastic import thermal_elastic_constants
from mdapy.properties.thermodynamics import quasi_harmonic

temperatures = np.arange(0, 1001, 100.0)
volumes = np.linspace(0.96, 1.11, 9)
qha = quasi_harmonic(sqs, mirap, temperatures, volumes=volumes, supercell=1, mesh=4)
thermal = thermal_elastic_constants(qha, mirap, supercell=1, mesh=4)
print("0 K: C11 %.1f, C12 %.1f, C44 %.1f GPa" % cubic(thermal.isothermal[0]))
print(
    f"{qha.volume[0] * len(sqs) / sqs.box.volume - 1:.2%} larger than the static cell"
)
```

```text
0 K: C11 278.9, C12 171.2, C44 140.7 GPa
0.55% larger than the static cell
```

在 0 K，两种方法在同一结构上相差 1.4 到 2.7 %：原子的零点振动使晶体膨胀 0.55 %，从而使其软化，而 `elastic_constants` 的应变作用在静态晶体上。

### 由分子动力学 { #from-molecular-dynamics }

准谐近似只通过体积计入非谐振动。[`md_elastic_constants`](../properties/md-elastic.md) 由小应变下分子动力学的平均应力计入全部非谐振动。这里 MDAPY 用该模型在 [GPU](../simulation/gpu.md) 上运行，取结构的 4 × 4 × 4 个拷贝（6912 个原子），12 个应变每个运行 120 ps；每个温度在 GH200 上约需 11 分钟（V100 上 22 分钟）：

<!-- skip-test -->
```python
from mdapy.properties.elastic import md_elastic_constants
from mdapy.transform import replicate

gpu = MIRAP("mirap.txt.xz", device="cuda")
crystal = replicate(sqs, (4, 4, 4))
hot = np.arange(300, 1001, 100.0)
md = [
    md_elastic_constants(
        crystal, gpu, t, timestep=0.002, equilibration=10000, production=50000
    )
    for t in hot
]
for t, result in zip(hot[::3], md[::3]):
    print("%.0f K: C11 %.1f, C12 %.1f, C44 %.1f GPa" % (t, *cubic(result.constants)))
```

```text
300 K: C11 262.7, C12 164.0, C44 132.8 GPa
600 K: C11 239.2, C12 154.2, C44 120.5 GPa
900 K: C11 215.5, C12 144.2, C44 107.6 GPa
```

用 `method="fluctuation"` 时，晶体在每个温度下、在其平均盒子处再运行一次，常数由[应力涨落](../properties/md-elastic.md#from-the-fluctuations-of-the-stress)得到：先在零压强下运行 1 ns 得到平均盒子，再在该盒子下运行 1 ns，每个温度在 GH200 上约需 24 分钟：

<!-- skip-test -->
```python
fluctuating = [
    md_elastic_constants(
        crystal, gpu, t, timestep=0.002, equilibration=10000, production=500000,
        method="fluctuation",
    )
    for t in hot
]  # fmt: skip
for t, result in zip(hot[::3], fluctuating[::3]):
    print("%.0f K: C11 %.1f, C12 %.1f, C44 %.1f GPa" % (t, *cubic(result.constants)))
```

```text
300 K: C11 263.0, C12 164.0, C44 133.0 GPa
600 K: C11 239.2, C12 154.0, C44 120.6 GPa
900 K: C11 215.6, C12 143.9, C44 107.7 GPa
```

在 300、600 和 900 K，两种方法最多相差 0.3 GPa：同一晶体的应变法和涨落法给出相同的常数。

与准谐近似的等温弹性常数比较：

<!-- skip-test -->
```python
quasi = np.array([cubic(c) for c in thermal.isothermal])
dynamic = np.array([cubic(result.constants) for result in md])
spread = np.array([cubic(result.errors) for result in md])
fluctuation = np.array([cubic(result.constants) for result in fluctuating])
with plot.style():
    fig, ax = plot.figure("single")
    columns = [[], [], []]  # 图例的列：每行一个常数
    for k, name in enumerate(("C$_{11}$", "C$_{12}$", "C$_{44}$")):
        (line,) = ax.plot(temperatures, quasi[:, k], label=f"{name}, quasi-harmonic")
        bars = ax.errorbar(hot, dynamic[:, k], spread[:, k], fmt="o",
                           color=line.get_color(), capsize=2,
                           label=f"{name}, MD, strains")  # fmt: skip
        (boxes,) = ax.plot(hot, fluctuation[:, k], "s", ms=9, mfc="none",
                           color=line.get_color(),
                           label=f"{name}, MD, fluctuations")  # fmt: skip
        for column, handle in zip(columns, (line, bars, boxes)):
            column.append(handle)
    ax.set_xlabel("temperature (K)")
    ax.set_ylabel("elastic constants (GPa)")
    ax.legend(handles=sum(columns, []), ncol=3, fontsize="x-small", markerscale=0.7)
    plot.save(fig, "images/crconi-md", formats=("png",))
```

![CrCoNi 的等温弹性常数：准谐近似与分子动力学](images/crconi-md.png)

*MIRAP 模型的 CrCoNi 等温弹性常数：线来自准谐近似，点来自分子动力学，实心点为应变法（带标准误差，小于点的大小），空心方块为涨落法。300 K 时分子动力学比准谐近似在 C11 上高 2.5 GPa，在 C12 和 C44 上高 1 GPa。更高温度时，分子动力学的常数软化得更慢：600 K 时 C11 为 239.2 对 235.3 GPa，C12 为 154.2 对 151.1 GPa，C44 为 120.5 对 119.3 GPa：只通过体积计入非谐振动的准谐近似使晶体软化得更快。*

分子动力学把原子当作经典粒子，准谐近似按量子力学处理，包含其零点振动；300 K 起两者对这些常数的差别很小，在此以下应当使用准谐近似的常数。

### 与实验测量比较 { #against-measurements }

共振超声测得的弹性模量是绝热的（过程太快，热量来不及流动）；取绝热常数及其 Voigt–Reuss–Hill 平均，与 [Laplanche et al. (2018)](../reference/references.md#laplanche2018) 对 CrCoNi 测量值的拟合比较。分子动力学给出等温常数；绝热常数与之相差应变释放的热量，这里取同一温度下准谐近似的值。立方晶体中这一差值在 C11 和 C12 上相同，在 C44 上为零，因此它不改变剪切模量，只提高体积模量：

<!-- skip-test -->
```python
def moduli(constants):
    """Young's and shear moduli of a polycrystal, Hill averages, of each (6, 6)
    constants."""
    results = [ElasticResult(c) for c in constants]
    return np.array([[r.young_modulus(), r.shear_modulus()] for r in results])


# 应变释放的热量，加到 MD 的等温常数上
at = np.searchsorted(temperatures, hot)
heat = thermal.adiabatic[at] - thermal.isothermal[at]
quasi = moduli(thermal.adiabatic)
strains = moduli(np.array([r.constants for r in md]) + heat)
fluctuations = moduli(np.array([r.constants for r in fluctuating]) + heat)
einstein = 1 / (np.exp(362 / hot) - 1)
measured = np.stack([244.9 - 32 * einstein, 93.6 - 11.9 * einstein], axis=1)

for k, name in enumerate(("Young's modulus", "shear modulus")):
    print(f"{name} (GPa): quasi-harmonic, MD by strains, by fluctuations, measured")
    for t in (300, 600, 900):
        i, j = np.flatnonzero(temperatures == t)[0], np.flatnonzero(hot == t)[0]
        print(
            f"  {t:.0f} K: {quasi[i, k]:.1f}, {strains[j, k]:.1f}, "
            f"{fluctuations[j, k]:.1f}, {measured[j, k]:.1f}"
        )

with plot.style():
    fig, axes = plot.figure("double", ncols=2)
    for k, (ax, name) in enumerate(
        zip(axes, ("Young's modulus (GPa)", "shear modulus (GPa)"))
    ):
        ax.plot(
            temperatures,
            quasi[:, k],
            "-o",
            color="#2a78d6",
            label="MIRAP, quasi-harmonic",
        )
        ax.plot(hot, strains[:, k], "o", color="#d55e00", markersize=4,
                label="MIRAP, MD, strains")  # fmt: skip
        ax.plot(hot, fluctuations[:, k], "s", color="#d55e00", markerfacecolor="none",
                markersize=7, label="MIRAP, MD, fluctuations")  # fmt: skip
        ax.plot(hot, measured[:, k], "X", color="#1f1f1e", label="Exp.")
        ax.set_xlabel("temperature (K)")
        ax.set_ylabel(name)
    axes[1].legend(frameon=False)
    plot.save(fig, "images/crconi-moduli", formats=("png",))
```

```text
Young's modulus (GPa): quasi-harmonic, MD by strains, by fluctuations, measured
  300 K: 230.7, 233.3, 233.7, 231.2
  600 K: 207.0, 209.3, 209.6, 206.3
  900 K: 184.3, 184.3, 184.8, 180.3
shear modulus (GPa): quasi-harmonic, MD by strains, by fluctuations, measured
  300 K: 88.2, 89.2, 89.4, 88.5
  600 K: 78.5, 79.3, 79.4, 79.2
  900 K: 69.3, 69.1, 69.3, 69.6
```

![CrCoNi 的杨氏模量和剪切模量随温度的变化：准谐近似以及应变法和涨落法分子动力学下的 MIRAP 模型，与实验测量比较](images/crconi-moduli.png)

准谐近似和分子动力学给出几乎相同的模量，在 300、600 和 900 K 相差不超过 2.6 GPa，应变法与涨落法相差不超过 0.5 GPa。剪切模量与实验相差不超过 0.9 GPa；杨氏模量随温度升高偏离实验，900 K 时偏离 2 到 2.5 %。

## 另见 { #see-also }

- [弹性常数](../properties/elastic-constants.md)、[由分子动力学计算弹性常数](../properties/md-elastic.md)和[有限温度弹性常数](../properties/thermal-elastic.md)。
- [声子](../properties/phonons.md)和[准谐近似](../properties/quasi-harmonic.md)。
- [MIRAP](../simulation/potentials/mirap.md) 和[在 GPU 上](../simulation/gpu.md)。

下一篇：[用生成结构构建铝的训练集](aluminium-training.md)。

<!-- translated from 36c324229ad8 -->
