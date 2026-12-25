<!-- needs: lammps -->

# 固态氩的晶格动力学

固态氩是晶格动力学教科书中的经典例子。它只有一种原子，处于 fcc 点阵上，由 Lennard-Jones 势结合在一起。原子轻，晶体软，因此振动幅度大，非谐性强。本页对它依次使用 MDAPY 处理力常数的全部工具：

1. 简谐力常数和声子，以及供 phonopy 使用的文件；
2. 热位移和 Grüneisen 参数；
3. 沿键的弹簧；
4. 三阶力常数和声子的热导率；
5. 用 Green–Kubo 关系由 MD 得到的热导率。

函数本身见[力常数](../properties/force-constants.md)、[声子](../properties/phonons.md)、[键刚度](../properties/bond-stiffness.md)、[热导率](../properties/thermal-conductivity.md)和 [Green–Kubo 热导率](../properties/green-kubo.md)。

## 晶体 { #the-crystal }

LAMMPS 计算氩的 Lennard-Jones 势，ε = 10.4 meV，σ = 3.405 Å，截断半径为 8.5 Å。下面的代码在零压强下弛豫立方晶胞，并取其只含一个原子的原胞：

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

简谐力常数由超胞中一个原子移动后产生的力得到。超胞有 5 × 5 × 5 个原胞，使原子到自身镜像的距离大于截断半径的两倍。利用 fcc 的对称性，一个超胞就足以得到全部独立的力常数。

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

*使用 Lennard-Jones 势的固态氩的声子谱和态密度。频率最高达 2 THz。*

## 原子如何运动 { #how-the-atoms-move }

即使在 0 K，氩原子也因零点运动而有很大的位移，其均方位移 ⟨u²⟩ 随温度增大。Debye–Waller 因子为 B = 8π² ⟨u²⟩：

```python
u = phonons.thermal_displacements([0.0, 20.0, 40.0, 80.0], mesh=20)
displacement = u[:, 0, 0, 0]  # 0.0109、0.0139、0.0216、0.0395 Å²
debye_waller = 8 * np.pi**2 * displacement  # 0.86、1.10、1.70、3.12 Å²
```

模式 Grüneisen 参数说明晶体膨胀时每个振动软化多少。它们由体积缩小 1 % 和增大 1 % 时的声子得到：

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

对频率高于 0.2 THz 的模式，参数介于 2.7 与 3.4 之间。最靠近 Γ 的声学模式频率最低，这里略去。它们频率的绝对变化很小，而三个体积下力常数之差太粗糙，分辨不出这种变化。

## 沿键的弹簧 { #springs-along-the-bonds }

对势的作用相当于一组弹簧。对长度为 r 的键，沿键的刚度是二阶导数 φ″(r)，垂直于键的刚度是一阶导数除以键长，即 φ′(r)/r。`bond_stiffness` 只由力就能得到这些弹簧。这里用三种尺寸的晶体中的力拟合它们，截断半径内的五个近邻壳层各用一个多项式：

```python
data = []
for volume in (0.97, 1.0, 1.03):
    moved = displaced_supercells(
        scaled(volume), supercell=5, method="random", count=1, seed=2
    )
    data.append((scaled(volume), with_forces(moved)))
springs = bond_stiffness(data, cutoff=(4.5, 5.8, 6.9, 7.9, 8.6), degree=2)

r = np.linspace(*springs.lengths[0], 50)  # 拟合所覆盖的最近邻键长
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

*最近邻键的刚度，左为沿键方向，右为垂直于键的方向。横轴是三种尺寸所覆盖的键长。蓝线由力拟合得到，灰线是 Lennard-Jones 势的导数。*

两者相差千分之几。差别来自力的非谐部分，以及在这段键长内用抛物线描述刚度。

## 热导率 { #thermal-conductivity }

三个声子之间的散射限制了声子携带的热量。计算它需要三阶力常数。三阶力常数与二阶力常数一起拟合，所用的超胞中每个原子都随机移动 0.03 Å。四个超胞是两组这样的位移，以及与每组相反的位移。截断半径为 6.5 Å 时，三阶力常数包含前三个近邻壳层：

```python
moved = displaced_supercells(
    cell, supercell=5, method="random", displacement=0.03, count=2, seed=1
)
anharmonic = force_constants(cell, with_forces(moved), cutoff_third=6.5)
anharmonic.parameters_third, anharmonic.error  # 85 个参数，力的拟合残差为 0.24 %

temperatures = np.array([20.0, 30.0, 40.0, 60.0, 80.0])
rta = thermal_conductivity(anharmonic, temperatures, mesh=11)
rta.kappa[:, 0, 0]  # 1.47、1.04、0.82、0.57、0.43 W/(m K)
```

MD 包含所有阶的非谐性。它在晶格常数相同的 256 个原子的盒子中运行，每个温度下都在 NVE 系综中运行 400 ps：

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

*固态氩的热导率，由考虑三声子散射的声子计算（线）和使用 Green–Kubo 关系的 MD（方块，带标准误差）得到。*

两种结果都大致按 1/T 下降。声子给出的热导率略大，两种方法有三点不同：

- 声子计算不包含四个及更多声子的散射，这种散射随温度增强。
- 声子的占据数是量子振子的占据数，而 MD 中的原子是经典的。
- 256 个原子的盒子中，没有波长大于盒子的声子。

两种计算回答不同的问题，并相互检验。声子方法逐个模式给出热导率，以及各模式的频率、速度和寿命。它只需要少量静态的力，这些力可以用 DFT 计算。MD 包含势函数的全部非谐性，但需要长时间运行，其结果带有统计误差，如误差棒所示。

## 另见 { #see-also }

- [phonopy](https://phonopy.github.io/phonopy/) 可以读取上面写出的 `FORCE_CONSTANTS`，以这里的原胞作为它的单胞。

下一篇：[石墨烯的弹性常数](graphene-elastic.md)。

<!-- translated from 56a23f919186 -->
