<!-- needs: lammps -->

# 固态氩的晶格动力学

固态氩是晶格动力学教科书里的晶体：同一种原子处于 fcc 点阵上，由 Lennard-Jones 势结合在一起，又轻又软，振动幅度大且强非谐。本页从几个位移原子上的力一直讲到它的热导率，用到 MDAPY 处理力常数的全部工具：谐性力常数和声子、phonopy 的文件、热位移和 Grüneisen 参数、沿键的弹簧、三阶力常数和声子热导率，以及用 Green–Kubo 关系由分子动力学得到的热导率。函数本身见[力常数](../properties/force-constants.md)、[声子](../properties/phonons.md)、[键刚度](../properties/bond-stiffness.md)、[热导率](../properties/thermal-conductivity.md)和 [Green–Kubo 热导率](../properties/green-kubo.md)。

## 晶体 { #the-crystal }

在 LAMMPS 中用氩的 Lennard-Jones 势（ε = 10.4 meV，σ = 3.405 Å，截断半径 8.5 Å）；在零压强下弛豫立方晶胞，并取其单原子原胞：

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import LAMMPS
from mdapy.properties.phonons import (
    bond_stiffness,
    displaced_supercells,
    force_constants,
    primitive_cell,
)
from mdapy.properties.transport import green_kubo, thermal_conductivity
from mdapy.simulation import minimize

EPSILON, SIGMA, CUTOFF = 0.0104, 3.405, 8.5
argon = LAMMPS(
    f"pair_style lj/cut {CUTOFF}\npair_coeff * * {EPSILON} {SIGMA}", elements=["Ar"]
)
crystal = minimize(
    build_crystal("fcc", 5.3, elements="Ar"), argon, cell="isotropic", max_stress=1e-6
).system
a = crystal.box.matrix[0, 0]  # 5.276 Å
cell = primitive_cell(crystal)


def with_forces(frames):
    """The frames with the forces of the potential."""
    return [f.with_columns(forces=argon.compute(f, ("forces",)).forces) for f in frames]
```

## 声子 { #phonons }

谐性晶体的力常数由 5 × 5 × 5 原胞超胞（宽度超过两倍截断半径）中一个原子位移后的力得到：利用 fcc 的对称性，一个超胞就包含全部独立的力常数。

```python
moved = displaced_supercells(cell, supercell=5)  # 一个超胞
harmonic = force_constants(cell, with_forces(moved))
harmonic.parameters  # 26 个独立力常数
phonons = harmonic.phonons()
bands = phonons.band_structure("fcc")
dos = phonons.dos(20)

harmonic.write("FORCE_CONSTANTS")  # 供 phonopy 使用，其单胞取原胞
```

```python
from mdapy.visualization import plot

with plot.style():
    fig, (left, right) = plot.figure(
        "single", ncols=2, sharey=True, width_ratios=[3, 1]
    )
    plot.band_structure(bands, ax=left)
    plot.phonon_dos(dos, ax=right)
    plot.save(fig, "images/argon-phonons", formats=("png",))
```

![氩的声子](images/argon-phonons.png)

*Lennard-Jones 势固态氩的声子，频率最高到 2 THz。*

## 原子如何运动 { #how-the-atoms-move }

即使在 0 K，氩原子也因零点运动而有很大的位移，其均方位移随温度增大；Debye–Waller 因子为 B = 8π² ⟨u²⟩：

```python
u = phonons.thermal_displacements([0.0, 20.0, 40.0, 80.0], mesh=20)
displacement = u[:, 0, 0, 0]  # 0.0109、0.0139、0.0216、0.0395 Å²
debye_waller = 8 * np.pi**2 * displacement  # 0.86、1.10、1.70、3.12 Å²
```

由体积缩小和增大 1 % 时的声子得到的模式 Grüneisen 参数，说明晶体膨胀时振动软化了多少：


```python
def scaled(volume):
    """The cell scaled to a fraction of its volume."""
    s = volume ** (1 / 3)
    return cell.with_box(cell.box.matrix * s).with_columns(
        positions=cell["positions"] * s
    )


def phonons_at(volume):
    moved = displaced_supercells(scaled(volume), supercell=5)
    return force_constants(scaled(volume), with_forces(moved)).phonons()


q = np.stack(np.meshgrid(*[np.arange(8) / 8] * 3, indexing="ij"), -1).reshape(-1, 3)
gamma = phonons.gruneisen(q, smaller=phonons_at(0.99), larger=phonons_at(1.01))
frequencies = phonons.frequencies(q)
above = frequencies > 0.2
np.nanmean(gamma[above])  # 3.0
```

高于 0.2 THz 的模式，其参数介于 2.7 和 3.4 之间。最靠近 Γ 点的声学模频率最低，绝对变化很小，而三个体积下同一大小超胞的力常数之差对它们来说过于粗糙，这里将它们略去。

## 沿键的弹簧 { #springs-along-the-bonds }

对势就是一组弹簧：长度为 r 的键，沿键方向的刚度是二阶导数 φ″(r)，垂直方向的刚度是一阶导数除以键长，即 φ′(r)/r。用弹簧拟合三种体积下晶体的力（截断半径内的五个近邻壳层各用一个多项式），即可得到它们：

```python
data = []
for volume in (0.97, 1.0, 1.03):
    moved = displaced_supercells(
        scaled(volume), supercell=5, method="random", count=1, seed=2
    )
    data.append((scaled(volume), with_forces(moved)))
springs = bond_stiffness(data, cutoff=(4.5, 5.8, 6.9, 7.9, 8.6), degree=2)

r = np.linspace(*springs.lengths[0], 50)  # 拟合的最近邻
along, across = springs.stiffness("Ar", "Ar", r)
x = SIGMA / r
second = 4 * EPSILON * (156 * x**12 - 42 * x**6) / r**2
first = 4 * EPSILON * (-12 * x**12 + 6 * x**6) / r

with plot.style():
    fig, (left, right) = plot.figure("single", ncols=2)
    left.plot(r, second, color="0.6", lw=3, label="φ″")
    left.plot(r, along, label="fitted")
    left.set(xlabel="Bond length (Å)", ylabel="Along the bond (eV/Å²)")
    right.plot(r, first / r, color="0.6", lw=3)
    right.plot(r, across)
    right.set(xlabel="Bond length (Å)", ylabel="Across the bond (eV/Å²)")
    left.legend(frameon=False)
    plot.save(fig, "images/argon-springs", formats=("png",))
```

![氩的弹簧](images/argon-springs.png)

*由力拟合出的最近邻之间的弹簧（键长范围取三种体积中出现的值）叠加在 Lennard-Jones 势的导数上：两者相差仅千分之几，即非谐力以及在该键长范围内用抛物线拟合带来的误差。*

## 热导率 { #thermal-conductivity }

三声子散射限制了声子输运热量的距离。对每个原子做 0.03 Å 的随机位移（一组位移及其反向），可同时得到二阶和三阶力常数；6.5 Å 以内覆盖前三个近邻壳层：

```python
moved = displaced_supercells(
    cell, supercell=5, method="random", displacement=0.03, count=2, seed=1
)
anharmonic = force_constants(cell, with_forces(moved), cutoff_third=6.5)
anharmonic.parameters_third, anharmonic.error  # 85，力中剩余 0.24 %

temperatures = np.array([20.0, 30.0, 40.0, 60.0, 80.0])
rta = thermal_conductivity(anharmonic, temperatures, mesh=11)
rta.kappa[:, 0, 0]  # 1.47、1.04、0.82、0.57、0.43 W/(m K)
```

分子动力学包含所有阶的非谐性，使用晶格常数相同的 256 原子盒子，在每个温度下做 400 ps 等能运行：

```python
md = [
    green_kubo(
        build_crystal("fcc", a, elements="Ar", repeat=4),
        argon,
        temperature,
        timestep=0.004,
        equilibration=5000,
        production=100000,
        every=5,
        correlation=10.0,
    )
    for temperature in (20.0, 40.0, 80.0)
]

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(temperatures, rta.kappa[:, 0, 0], marker="o", label="phonons, three-phonon")
    ax.errorbar(
        [r.temperature for r in md],
        [np.trace(r.kappa) / 3 for r in md],
        yerr=[np.sqrt(np.trace(r.errors**2) / 3) / np.sqrt(3) for r in md],
        marker="s",
        ls="none",
        capsize=3,
        label="Green–Kubo",
    )
    ax.set(xlabel="Temperature (K)", ylabel="κ (W/(m K))", ylim=(0, None))
    ax.legend(frameon=False)
    plot.save(fig, "images/argon-conductivity", formats=("png",))
```

![氩的热导率](images/argon-conductivity.png)

*固态氩的热导率：含三声子散射的声子计算和分子动力学结果，两者都按 1/T 下降。声子计算的值略高：它忽略了四声子及更高阶的散射（这部分随温度增大）；它的占据数是量子振子的，而分子动力学中的原子是经典的；并且 256 原子的盒子中没有波长超过盒子本身的声子。*

两种计算回答不同的问题，并相互检验：声子方法逐个模式给出热导率，以及各模式的频率、速度和寿命，只需少量静态构型的力，DFT 即可给出；分子动力学包含势函数的全部非谐性，代价是长时间运行和统计误差，误差棒即说明这一点。

## 另见 { #see-also }

- [phonopy](https://phonopy.github.io/phonopy/) 读取上面写出的 `FORCE_CONSTANTS`，以原胞作为它的单胞。

下一篇：[石墨烯的弹性常数](graphene-elastic.md)。

<!-- translated from 6c8febed5d0d -->
