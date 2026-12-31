# 速查表

本页汇集各课用到的调用，从[用 DFT 计算](#compute-with-dft)起还有其他部分最常用的调用。每一节都链接到说明更详细的页面。所有的写法都以下面两行导入为前提：

<!-- skip-test -->
```python
import numpy as np
import mdapy as mp
```

其他名称来自[文末表格](#where-each-thing-is-imported-from)中的模块。

## 得到一个体系 { #get-a-system }

| 我想要 | 写法 |
|---|---|
| 一个文件 | `system = read("file.data")` |
| 一个晶体 | `build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 8))` |
| 沿指定方向的晶体 | `build_crystal("fcc", 3.615, elements="Cu", orientation=[[1, 1, 1], [-1, 1, 0], [-1, -1, 2]])` |
| 一个多晶 | `build_polycrystal(crystal, mp.Box(100.0), 8, seed=1)` |
| 一个合金 | `random_alloy(crystal, {"Cu": 0.5, "Ni": 0.5}, seed=1)` |
| 空位 | `add_vacancies(crystal, 10, seed=1)` |
| 把它并排复制几份 | `replicate(crystal, (2, 2, 1))` |
| 同一个晶体，盒子的各角为直角 | `orthogonal_cell(crystal)` |
| 我自己的原子 | `mp.System(positions, mp.Box(20.0), elements="Cu")` |
| 看看它包含什么 | `print(system)` |

## 读取它 { #read-it }

| 我想要 | 写法 |
|---|---|
| 一列 | `system["positions"]`、`system["element"]` |
| 一个分量 | `system["positions.z"]` |
| 一个表达式 | `system["positions.x**2 + positions.y**2"]` |
| 原子数 | `len(system)` |
| 盒子 | `system.box.matrix`、`system.box.volume`、`system.box.pbc` |
| 全局值 | `system.info["timestep"]` |
| 其他任何内容 | `system.table`，一个 polars DataFrame |

## 修改它 { #change-it }

体系从不改变。下面的每个调用都返回一个新的体系：

| 我想要 | 写法 |
|---|---|
| 新的列，或修改后的列 | `system.with_columns(charge=values)` |
| 某种分析的列 | `system.with_columns(result)`；列名是固定的，例如 `cna_structure` |
| 同一种分析用两次，列名由我自己取 | `system.with_columns(near=first, far=second)` |
| 移动原子 | `system.with_columns(positions=new_positions)` |
| 换一个盒子 | `system.with_box(matrix, scale_positions=True)` |
| 全局值 | `system.with_info(energy=-3.54)` |
| 按条件取部分原子 | `system.filter("positions.z > 10", element="Cu")` |
| 按索引取部分原子 | `system.gather(indices)` |
| 改变原子顺序 | `system.sort("id")` |
| 删除列 | `system.drop("velocities")` |

## 向它提问 { #ask-it }

每种分析都有同样的三步：

<!-- skip-test -->
```python
# Analysis: 任一分析类，如 CoordinationNumber；parameters: 它的参数
result = Analysis(parameters).compute(system)
system = system.with_columns(result)  # 逐原子的值，作为列
```

| 我想要 | 写法 |
|---|---|
| 每个原子的结构 | `CommonNeighborAnalysis()`、`PolyhedralTemplateMatching()` |
| 每种结构的原子数 | `result.counts()` |
| 近邻数 | `CoordinationNumber(cutoff=3.0)` |
| 径向分布 | `RadialDistributionFunction(cutoff=8.0)`，然后 `result.r`、`result.g` |
| 位错 | `DislocationAnalysis("fcc")`，然后 `result.lines`、`result.density` |
| 给 OVITO 用的位错文件 | `result.write("lines.ca")`；`read_dislocations("lines.ca")` 再读入它 |
| 几种分析共用一个列表 | `nl = mp.NeighborList.build(system, 5.0)`，然后 `compute(system, neighbors=nl)` |

## 计算能量 { #compute-energies }

| 我想要 | 写法 |
|---|---|
| 一个势函数 | `EAM.zhou(["Cu"])` 或 `EAM("Cu.eam.alloy")` |
| 一个机器学习势 | `MIRAP("mirap-m-omat.txt.xz")`，这是通用模型；或你自己的 `MIRAP("mirap.txt")` |
| 在 GPU 上的势函数 | `EAM.zhou(["Cu"], device="cuda")`、`MIRAP("mirap.txt", device="cuda")` |
| DFT | `DFT(500.0, kspacing=0.2)`，在 GPU 上 |
| 一个 LAMMPS 势函数 | `LAMMPS("pair_style eam/alloy\npair_coeff * * Cu.eam.alloy Cu", elements=["Cu"])` |
| 能量和力 | `potential.compute(system, ("energy", "forces"))` |
| 弛豫原子 | `minimize(system, potential)`，然后 `result.system` |
| 同时弛豫盒子 | `minimize(system, potential, cell="full")` |

## 跟踪轨迹 { #follow-a-trajectory }

| 我想要 | 写法 |
|---|---|
| 打开文件 | `with read_trajectory("dump.*.lammpstrj") as trajectory:` |
| 某一帧或某些帧 | `trajectory[0]`、`trajectory[::10]` |
| 对每一帧应用一个函数 | `trajectory.map(function)` |
| 每帧一个数 | `TimeSeries(function).compute(trajectory)` |
| 写出它们 | `write("out.xyz", trajectory.map(function))` |

## 显示和保存它 { #show-and-save-it }

| 我想要 | 写法 |
|---|---|
| 一个文件 | `write("out.xyz", system)` |
| 一张图片 | `render(system, "picture.png")` |
| 按某列着色 | `render(system, "picture.png", color="coordination")` |
| 按结构着色 | `render(system, "picture.png", color=result)` |
| 说明颜色的含义 | `render(system, "picture.png", color=result, legend=True)` |
| 只画部分原子 | `render(system, "picture.png", atoms=system["positions.x"] < 20)` |
| 在 GPU 上追踪光线的图片 | `render(system, "picture.png", device="gpu")` |
| 一张图表 | `with plot.style(): fig, ax = plot.figure("single")` |
| 保存图表 | `plot.save(fig, "figure")` |

## 模拟 { #simulate }

分子动力学可以用任意计算器运行。MDAPY 在 CPU 上运行它，势函数在 GPU 上时则在 GPU 上运行。使用 `LAMMPS` 计算器时，由 LAMMPS 运行它。大多数用到分子动力学的性质计算也是如此。

有些控制项和方法只能在 MDAPY 中运行，它们的页面顶部的“运行环境”一行有说明。`green_kubo` 和 `hnemd` 的热流需要 EAM、对势、至多一个消息层的 MIRAP、NEP、Stillinger–Weber 或 Tersoff。使用 `LAMMPS` 计算器时，`green_kubo` 也可以在 LAMMPS 中运行，`hnemd` 则不行。

参见[分子动力学](../../simulation/running.md)、[控制项](../../simulation/controls.md)、[变形](../../simulation/deformation.md)、[缺陷能量](../../properties/defect-energies.md)、[熔点](../../properties/melting-point.md)和[自由能](../../properties/free-energy.md)。

| 我想要 | 写法 |
|---|---|
| 分子动力学 | `with MolecularDynamics(system, potential, timestep=0.002) as md:` |
| 让它从某个温度开始 | `md.velocities(600, seed=1)` |
| 运行 | `md.run(10000, ensemble="npt", temperature=300, pressure=0.0, save_every=500)` |
| 它的结果 | `md.thermo`、`md.frames`、`md.system` |
| 应力随时间的变化 | `np.stack(md.thermo["stress"].to_numpy())`，GPa，顺序 xx yy zz yz xz xy |
| 沿 x 以每 ps 2 % 拉伸盒子 | `md.run(5000, ensemble="npt", temperature=300, pressure=0.0, barostat="aniso", controls=[Deform(xx=0.02)])` |
| 固定原子，或让原子以某速度运动 | `controls=[Hold(bottom), Move(top, (0.2, 0.0, 0.0))]`，每组原子是一个布尔掩码，速度单位为 Å/ps |
| 空位的能量 | `vacancy_formation_energy(crystal, potential).energy` |
| 正电子的寿命 | `positron_lifetime(system).lifetime`，单位 ps |
| 自间隙原子的能量 | `interstitial_formation_energy(crystal, potential, dumbbell=(1, 0, 0)).energy` |
| 表面能 | `surface_energy(crystal, potential).energy` |
| 熔点 | `melting_point(crystal, potential, 1000.0).temperature` |
| 冲击的 Hugoniot 曲线 | `shock_hugoniot(crystal, (e0, v0, p0), temperatures, runs)` |
| 自由能 | `free_energy(crystal, potential, temperatures)` |

## 性质 { #properties }

请对弛豫后的晶体 `relaxed = minimize(crystal, potential, cell="full").system` 计算这些性质，或对它的原胞 `cell = primitive_cell(relaxed)` 计算。

参见[弹性常数](../../properties/elastic-constants.md)、[声子](../../properties/phonons.md)、[力常数](../../properties/force-constants.md)、[准谐近似](../../properties/quasi-harmonic.md)和[热导率](../../properties/thermal-conductivity.md)。

| 我想要 | 写法 |
|---|---|
| 弹性常数 | `result = elastic_constants(relaxed, potential)`，然后 `result.constants`，单位 GPa |
| 多晶的模量 | `result.bulk_modulus()`、`result.shear_modulus()`、`result.young_modulus()` |
| 沿某方向的模量 | `result.young_modulus([1, 1, 1])`、`result.poisson_ratio([1, 0, 0], [0, 1, 0])` |
| 沿所有方向的 Young 模量 | `plot.elastic_surface(result)` |
| 压强下的弹性常数 | `pressure_elastic_constants(relaxed, potential, [0, 10, 20])`，单位 GPa |
| 某温度下的弹性常数 | `md_elastic_constants(relaxed, potential, 300.0)` |
| 声子 | `result = phonons(cell, potential)`，然后 `result.frequencies([0.5, 0.5, 0.5])`，单位 THz |
| 声子的能带和态密度 | `plot.band_structure(result.band_structure("fcc"))`、`plot.phonon_dos(result.dos(20))` |
| 声子自由能 | `result.thermal([100, 300, 600])` |
| 由 DFT 或任意计算器得到力常数 | `displaced_supercells(cell, supercell=4)`，计算它们的力，然后 `force_constants(cell, frames)` |
| phonopy 格式的力常数 | `read_force_constants("FORCE_CONSTANTS", cell, 4)` 和 `constants.write("FORCE_CONSTANTS")` |
| 热膨胀 | `quasi_harmonic(cell, potential, temperatures)`，然后 `result.volume`；对 `EAM.zhou` 的铜，请加上 `volumes=np.linspace(0.97, 1.06, 7)` |
| 热导率 | `thermal_conductivity(constants, temperatures, mesh=11)`，然后 `result.kappa` |
| 计算热导率所需的三阶力常数 | 对 `displaced_supercells(cell, supercell=4, method="random", count=2)` 用 `force_constants(cell, frames, cutoff_third=4.5)` |
| 由分子动力学得到热导率 | `green_kubo(system, potential, 300.0)`，然后 `result.kappa` |
| 液体的粘度 | `viscosity(liquid, potential, 1600.0, runs=4)`，然后 `result.shear`，单位 mPa s |

## 用 DFT 计算 { #compute-with-dft }

DFT 需要 GPU，还需要赝势，放在 `MDAPY_PSEUDO_DIR` 指定的文件夹中。

参见[第一个计算](../../dft/first.md)、[DFT 计算器](../../dft/dft.md)和[电子结构](../../dft/electronic-structure.md)。

| 我想要 | 写法 |
|---|---|
| 一个 DFT 计算器 | `dft = DFT(500.0, kspacing=0.2, smearing="marzari-vanderbilt", sigma=0.1)` |
| 一个磁体 | `DFT(600.0, magmoms={"Fe": 2.5})` |
| 能量、力和维里 | `dft.compute(system, ("energy", "forces", "virial"))`，然后 `dft.last` |
| 电子能带 | `structure = electronic_structure(cell, dft)`，然后 `plot.electronic_bands(structure.band_structure("fcc"))` |
| 电子态密度 | `plot.electronic_dos(structure.dos())`，单位为每个晶胞每 eV 的态数 |
| 网格上的电子密度 | `structure.density()`，然后 `.isosurface(0.4)` 用于 `render(..., mesh=...)` |

## 拟合数据 { #fit-data }

参见[插值](../../analysis/fitting/interpolation.md)、[曲线拟合](../../analysis/fitting/curve-fitting.md)和[状态方程](../../analysis/fitting/equation-of-state.md)。

| 我想要 | 写法 |
|---|---|
| 过各点的光滑曲线 | `curve = Spline(x, y)`，然后 `curve(new_x)`，其斜率 `curve(new_x, 1)` |
| 过网格的光滑曲面 | `GridSpline(x, y, z)` |
| 一个多项式 | `line = fit_polynomial(x, y, 2)`，然后 `line.coefficients`、`line(new_x)` |
| 二元多项式 | `fit_surface(x, y, z, 2)` |
| 一个峰、一个衰减、一个 Arrhenius 定律 | `fit = fit_curve(gaussian, x, y)`，然后 `fit["center"]`、`fit.errors` |
| 我自己的函数 | `fit_curve(lambda x, a, b: a * np.exp(-x / b), x, y, guess=[1.0, 10.0])`，然后 `fit.parameters` |
| 一个状态方程 | `eos = fit_eos(volumes, energies)`，然后 `eos.v0`、`eos.b0`、`eos.pressure(11.0)` |

## 训练集 { #training-sets }

参见[扰动结构](../../mlip/perturbation.md)、[检查构型](../../mlip/checks.md)、[模型误差](../../mlip/errors.md)和[挑选构型](../../mlip/selection.md)。

| 我想要 | 写法 |
|---|---|
| 扰动并施加应变的副本 | `frames = perturb(crystal, 50, seed=1)` |
| 检查构型 | `check_frames(frames)` |
| 模型误差 | `p = predict(frames, MIRAP("mirap.txt"))`，然后 `p.rmse()`、`p.worst(10)` |
| 模型的 parity 图 | `plot.parity(p.forces[:, 0], p.forces[:, 1], unit="eV/Å")` |
| 彼此差别最大的构型 | `farthest_point_sampling(structure_descriptors(frames, mirap), 100)` |

## 各个名称从哪里导入 { #where-each-thing-is-imported-from }

| 模块 | 包含 |
|---|---|
| `mdapy` | `System`、`Box`、`Topology`、`NeighborList`、`set_num_threads` |
| `mdapy.io` | `read`、`write`、`read_trajectory` |
| `mdapy.build` | `build_crystal`、`build_polycrystal`、`random_alloy`、`add_vacancies` 等 |
| `mdapy.transform` | `replicate`、`orthogonal_cell`、`wrap`、`combine`、`slice` 等 |
| `mdapy.identify` | 结构分析 |
| `mdapy.analysis` | 其余所有分析，包括 `DislocationAnalysis` 和 `read_dislocations` |
| `mdapy.analysis.atom_probe` | `cut_tip`、`evaporate`、`reconstruct`、`degrade`、`read_ranges`：原子探针层析 |
| `mdapy.calculators` | `EAM`、`MEAM`、`Tersoff`、`MIRAP`、`NEP`、`Overlay`、`D3`、`DFT`、`LAMMPS`、`VASP` 等 |
| `mdapy.simulation` | `MolecularDynamics`、`minimize`、`thermal_velocities`、`set_pka`；控制项在 `mdapy.simulation.controls` 中 |
| `mdapy.properties.defects` | `vacancy_formation_energy`、`interstitial_formation_energy`、`surface_energy`、`stacking_fault_energy`、`grain_boundary_energy`、`grain_boundary_search`、`stacking_fault_free_energy`、`finite_size_correction`、`defect_formation_energy`、`charge_transition_levels`、`huang_rhys`、`positron_lifetime` |
| `mdapy.properties.elastic` | `elastic_constants`、`pressure_elastic_constants`、`third_order_elastic_constants`、`thermal_elastic_constants`、`md_elastic_constants` |
| `mdapy.properties.electronic` | `electronic_structure` |
| `mdapy.properties.phonons` | `phonons`、`force_constants`、`thermal_phonons`、`bond_stiffness` 等 |
| `mdapy.properties.transport` | `thermal_conductivity`、`green_kubo`、`hnemd`、`nemd`、`viscosity` |
| `mdapy.properties.thermodynamics` | `quasi_harmonic`、`free_energy`、`melting_point`、相图、`shock_hugoniot` |
| `mdapy.fitting` | `Spline`、`GridSpline`、`fit_polynomial`、`fit_curve`、`fit_eos` 等 |
| `mdapy.mlip` | `perturb`、`generate_structures`、`check_frames`、`predict`、`farthest_point_sampling`、描述符 |
| `mdapy.visualization` | `render`、`plot`、`write_movie` |
| `mdapy.interop` | `to_ase`、`from_ase`、`to_ovito`、`from_ovito` 等 |

<!-- translated from f8e119a20ea3 -->
