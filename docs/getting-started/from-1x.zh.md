# 从 MDAPY 1.x 迁移

MDAPY 2.0 是重新编写的，1.x 的脚本不经修改不能在它上面运行。本页说明 1.x 的每个常用调用现在怎样写。如果你还有脚本需要旧版本，可以用 `pip install "mdapy<2"` 安装它（见[兼容性](../about/compatibility.md)）。

## 有哪些变化 { #what-changed }

- **体系从不改变。** 每次修改都返回一个新的体系，例如 `system.with_columns(...)` 或 `system.with_box(...)`。1.x 的 `system.cal_*` 方法把结果写入 `system.data`。它们现在是类，用法是 `result = Analysis(parameters).compute(system)`。要把结果的列加到体系中，请写 `system = system.with_columns(result)`。
- **位置是一列。** `positions` 是 (N, 3) float64 的一列，`velocities` 和 `forces` 也是。1.x 中则是 `x`、`y`、`z`、`vx` 等。原子的 polars DataFrame 在 1.x 中是 `system.data`，现在是 `system.table`。
- **所有功能都归入各个模块。** 它们是 `mdapy.io`、`mdapy.build`、`mdapy.transform`、`mdapy.identify`（结构分析）、`mdapy.analysis`、`mdapy.calculators`、`mdapy.simulation`、`mdapy.properties`、`mdapy.mlip`、`mdapy.visualization` 和 `mdapy.interop`。`mdapy` 本身只包含基础部分：`System`、`Box`、`Topology`、`NeighborList` 和线程数。
- **近邻列表是一个对象**，不再是体系的状态。只需创建一次，再交给共用它的所有分析：`compute(system, neighbors=nl)`。
- **势函数是一个参数**，例如 `minimize(system, potential)`。它不再作为 `system.calc` 附在体系上。
- **结果有带名称的属性。** 结果不再有 `plot()` 方法，图改由 [`mdapy.visualization.plot`](../analysis/visualization/plots.md) 绘制。

单位仍是 Å、eV 和 ps，即 LAMMPS 的 metal 单位。应力和压力的单位是 GPa（见[单位](../reference/units.md)）。

## 同一个脚本的两种写法 { #one-script-in-both }

在 MDAPY 1.x 中：

<!-- skip-test -->
```python
import mdapy as mp

system = mp.build_crystal("Cu", "fcc", 3.615, nx=10, ny=10, nz=10)
system.cal_common_neighbor_analysis()
system.cal_centro_symmetry_parameter(12)
rdf = system.cal_radial_distribution_function(rc=5.0, nbin=100)
rdf.plot()
system.write_dump("copper.dump")
```

在 MDAPY 2.0 中：

```python
from mdapy.analysis import RadialDistributionFunction
from mdapy.build import build_crystal
from mdapy.identify import CentroSymmetryParameter, CommonNeighborAnalysis
from mdapy.io import write
from mdapy.visualization import plot

system = build_crystal("fcc", 3.615, elements="Cu", repeat=(10, 10, 10))
system = system.with_columns(
    CommonNeighborAnalysis().compute(system),  # 列 cna_structure
    CentroSymmetryParameter(12).compute(system),  # 列 csp
)
rdf = RadialDistributionFunction(5.0, bins=100).compute(system)
with plot.style():
    fig, ax = plot.figure()
    plot.rdf(rdf, ax=ax)
write("copper.dump", system)
```

## 原子体系与文件 { #systems-and-files }

| MDAPY 1.x | MDAPY 2.0 |
|---|---|
| `mp.System("file.dump")` | `read("file.dump")`，来自 `mdapy.io`；格式由文件名决定，也可以由你给出：`read(path, "lammps-dump")` |
| `mp.System(pos=pos, box=10)` | `mp.System(pos, mp.Box(10.0))` |
| `mp.System(data=df, box=box)` | `mp.System(table=df, box=box)`，表中需要有 `positions` 列：`df.with_columns(positions=pl.concat_arr("x", "y", "z"))` |
| `mp.System(ase_atom=atoms)`、`mp.System(ovito_atom=data)` | `from_ase(atoms)`、`from_ovito(data)`，来自 `mdapy.interop` |
| `system.to_ase()`、`system.to_ovito()` | `to_ase(system)`、`to_ovito(system)` |
| `system.write_dump("a.dump")`、`write_data`、`write_xyz`、`write_poscar`、`write_mp` | `write("a.dump", system)`，格式由文件名决定：`a.data`、`a.xyz`、`POSCAR`、`a.mdapy` |
| `compress=True`、`mp.compress_file` | 以 `.gz` 结尾的文件名，例如 `write("a.dump.gz", system)` |
| `write_data(..., element_list=["Cu", "Ni"])` | `write("a.data", system, elements=["Cu", "Ni"])` |
| `XYZTrajectory(file)`、`Trajectory(file)` | `read_trajectory(file)`，用到某一帧时才读取它，可以用索引或切片 |
| `trajectory.save(file)` | `write(file, frames)` |
| `system.data` | `system.table` |
| `system.N` | `len(system)` |
| `system.box.box`、`system.box.boundary` | `system.box.matrix`、`system.box.pbc` |
| `system.global_info` | `system.info` |
| `system.get_positions()`、`get_velocities()` | `system["positions"]`、`system["velocities"]` |
| `system.set_element(...)` | `system.with_columns(element=...)` |
| `system.update_data(df)` | `system.with_table(df)` |
| `system.update_box(box, scale_pos=True)` | `system.with_box(box, scale_positions=True)` |
| `system.wrap_pos()` | `wrap(system)`，来自 `mdapy.transform` |
| `system.replicate(nx, ny, nz)` | `replicate(system, (nx, ny, nz))` |
| `mp.unwrap_trajectory(trajectory)` | 对每一帧用 `unwrap(frame)`，需要 `image` 列；轨迹的各种分析会自己跟踪原子（`unwrap=True`） |
| `system.delete_overlap(rc)` | `system.filter(~find_overlapping(system, rc))`，来自 `mdapy.neighbor` |

参见[原子体系](../structures/system.md)、[修改原子体系](../structures/changing.md)和[读写文件](../structures/io.md)。

## 近邻 { #neighbors }

| MDAPY 1.x | MDAPY 2.0 |
|---|---|
| `system.build_neighbor(rc, max_neigh)` | `nl = mp.NeighborList.build(system, rc)`，然后 `compute(system, neighbors=nl)`；[不再有 `max_neigh`](#what-20-does-otherwise) |
| `system.build_nearest_neighbor(k)` | `mp.NeighborList.build(system, num_neighbors=k)` |
| `system.build_voronoi_neighbor()` | `mp.NeighborList.build(system, voronoi=True)` |
| `system.create_bonds(rc)` | `create_bonds(system, rc)`，来自 `mdapy.transform`；这些键随后在拓扑中 |

参见[近邻列表](../structures/neighbor.md)。

## 结构分析 { #structure-analyses }

这些类在 `mdapy.identify` 中。`system.with_columns(result)` 添加表中所列的列。

| MDAPY 1.x | MDAPY 2.0 | 列 |
|---|---|---|
| `cal_common_neighbor_analysis(rc=None)` | `CommonNeighborAnalysis(cutoff=None)` | `cna_structure` |
| `cal_polyhedral_template_matching(structure)` | `PolyhedralTemplateMatching(structures=("fcc", "hcp", "bcc"))` | `ptm_structure`、`ptm_rmsd`、…… |
| `cal_ackland_jones_analysis()` | `AcklandJonesAnalysis()` | `ackland_jones_structure` |
| `cal_identify_diamond_structure()` | `DiamondStructure()` | `diamond_structure` |
| `cal_centro_symmetry_parameter(N)` | `CentroSymmetryParameter(N)` | `csp` |
| `cal_common_neighbor_parameter(rc)` | `CommonNeighborParameter(rc)` | `cnp` |
| `cal_chill_plus(cutoff)` | `ChillPlus(cutoff)` | `chill_plus_structure` |
| `identify_fcc_planar_faults=True` | `PlanarFaults()` | `planar_fault` |

各结构的编号与 1.x 和 OVITO 相同：0 为 other，1 为 fcc，2 为 hcp，3 为 bcc，4 为 ico。这些编号适用于共近邻分析、Ackland-Jones 和多面体模板匹配的前五种结构。`result.names` 包含各名称，`result.counts()` 返回每种结构的原子数。

## 其他分析 { #other-analyses }

这些类在 `mdapy.analysis` 中。

| MDAPY 1.x | MDAPY 2.0 |
|---|---|
| `cal_steinhardt_bond_orientation(llist, nnn=12)` | `SteinhardtParameters(degrees, num_neighbors=12)`；可用 `cutoff=`、`voronoi=True`，类固体原子用 `solid=True` |
| `cal_structure_entropy(rc, sigma)` | `EntropyFingerprint(cutoff, sigma)` |
| `cal_cluster_analysis(rc)` | `ClusterAnalysis(cutoff)`，或用 `cutoffs=` 对每对元素分别指定 |
| `cal_voronoi_volume()` | `VoronoiAnalysis()` |
| `cal_atomic_temperature(rc)` | `AtomicTemperature(cutoff)` |
| `cal_chemical_species()` | `ChemicalSpecies()` |
| `cal_radial_distribution_function(rc, nbin)` | `RadialDistributionFunction(cutoff, bins)`：`result.r`、`result.g`、`result.pair(a, b)` |
| `cal_structure_factor(k_min, k_max, nbins)` | `StructureFactor(q_max, bins)`：`result.q`、`result.s` |
| `cal_bond_analysis(rc, nbin)` | `BondLengthDistribution()` 用于拓扑中的键，`BondAngleDistribution(cutoff, bins)` |
| `cal_angular_distribution_function(rc_dict, nbin)` | `BondAngleDistribution(cutoffs=..., bins=...)`，`result.triplet(a, b, c)` |
| `cal_warren_cowley_parameter(rc)` | `WarrenCowley(cutoff)` |
| `WignerSeitzAnalysis(ref).compute(current)` | `WignerSeitz(reference).compute(system)` |
| `AtomicStrain(rc, ref).compute(current)` | `AtomicStrain(reference, cutoff).compute(system)` |
| `MeanSquaredDisplacement(pos_list).compute()` | `MeanSquaredDisplacement().compute(frames)` |
| `LindemannParameter(pos_list).compute()` | `LindemannIndex().compute(frames)` |
| `VoidAnalysis(system, rc).compute()` | `SurfaceMesh(radius, regions=True).compute(system)` |
| `SpatialBinning(data, box, direction, bin_width).compute(name, operation)` | `SpatialBinning(column, bins, axes=..., reduction=...)` |

参见[各种分析](../analysis/index.md)。

## 构建结构 { #building-structures }

这些函数在 `mdapy.build` 中。

| MDAPY 1.x | MDAPY 2.0 |
|---|---|
| `mp.build_crystal("Cu", "fcc", 3.615, nx=3, ny=3, nz=3)` | `build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3))` |
| `miller1=..., miller2=..., miller3=...` | `orientation=(x, y, z)` |
| `mp.build_hea(element_list, element_ratio, ...)` | `random_alloy(build_crystal(...), {"Cu": 0.5, "Ni": 0.5}, seed=1)` |
| `mp.SQS(system, cutoffs).compute()` | `sqs_alloy(system, fractions)` |
| `mp.CreatePolycrystal(unit, box, seed_number).compute()` | `build_polycrystal(unit, mp.Box(box), grains, seed=1)`；晶界处的石墨烯用 `add_graphene` |
| `build_partial_dislocation_fcc(...)` | [`insert_dislocation`](../structures/build/dislocations.md)、`dislocation_cylinder` 和其他位错构建函数 |

## 势函数与模拟 { #potentials-and-simulations }

| MDAPY 1.x | MDAPY 2.0 |
|---|---|
| `mp.NEP("nep.txt")`、`mp.EAM("Cu.eam.alloy")` | `NEP("nep.txt")`、`EAM("Cu.eam.alloy")`，来自 `mdapy.calculators` |
| `mp.EAMGenerator(elements)` | `EAM.zhou(elements)`、`.write(path)` |
| `mp.EAMAverage(filename, concentration)` | `EAM(filename).average(fractions)` |
| `LammpsPotential(pair_parameter, element_list)` | `LAMMPS(pair, elements)` |
| `NEP4ASE("nep.txt")` | `to_ase_calculator(NEP("nep.txt"))`，来自 `mdapy.interop` |
| `system.calc = calc; system.get_energy()`、`get_force()`、`get_virials()` | `calc.compute(system, ("energy", "forces", "virial"))`：`result.energy`、`result.forces`、`result.virial` |
| `mp.FIRE(system).run(steps, fmax)` | `minimize(system, calc, max_force=fmax, max_steps=steps)`，来自 `mdapy.simulation`；`cell="full"` 还会弛豫盒子 |
| `LammpsRunner(...).run_md(...)` | `with MolecularDynamics(system, potential) as md: md.run(steps, ensemble="nvt", temperature=300)` |
| `get_sfe_fcc(name, a, calc)` | `stacking_fault_energy(crystal, calc, direction)` |
| `mp.get_elastic_constant(system, calc)` | `elastic_constants(system, calc)`，来自 `mdapy.properties.elastic`：`result.constants` |
| `MDElastic(...)`、`QHAElastic(...)` | `md_elastic_constants(...)`、`quasi_harmonic(...)` 和 `thermal_elastic_constants(...)` |
| `Phonon(path, unitcell=system, repeat=...)` | `phonons(system, calc, supercell=...)`：`.band_structure(path)`、`.dos()`、`.thermal(temperatures)` |
| `potential_tool.PCA`、`fps_sample` | `principal_components`、`farthest_point_sampling`，来自 `mdapy.mlip` |
| `outcar2xyz(...)` | `write("train.xyz", read_trajectory("OUTCAR", "outcar"))` |

参见[计算器](../simulation/potentials/calculators.md)、[能量最小化](../simulation/minimize.md)和[分子动力学](../simulation/running.md)。

## 图片与图表 { #pictures-and-figures }

| MDAPY 1.x | MDAPY 2.0 |
|---|---|
| `TachyonRender(...).render_system(system, output_figure="a.png")` | `render(system, "a.png")`，来自 `mdapy.visualization`；`device="gpu"` 在 GPU 上追踪光线 |
| `colors=..., radii=...` | `color=`（一列、颜色或结构分析的结果），`radius=` |
| notebook 中的 `View(system)` | `show_image(render(system))` |
| `mp.set_figure()`、`mp.save_figure(fig, name)` | `with plot.style(): fig, ax = plot.figure()`，`plot.save(fig, name)` |
| `rdf.plot()` 和其他 `plot()` 方法 | `plot.rdf(rdf)`、`plot.structure_factor`、`plot.msd`、`plot.warren_cowley`、`plot.band_structure` 等 |

参见[渲染](../analysis/visualization/rendering.md)和[绘图](../analysis/visualization/plots.md)。

## 其他变化 { #what-20-does-otherwise }

**`max_neigh`** 没有了。近邻列表现在把所有原子对存在一个列表中，因此每个原子可以有任意多个近邻。搜索之前不必再猜测上限，也不会有原子因为上限太低而丢失近邻。内存只取决于原子对的数目，体系中同时有稠密区域和气体时也是如此。各种分析也没有这样的上限。

**`split_xyz`** 现在是一个简短的循环。它逐帧读取轨迹，并把每一帧写入单独的文件：

```python
from mdapy.io import read_trajectory

write("frames.xyz", [system, system])  # 一个文件中的两帧
with read_trajectory("frames.xyz") as trajectory:
    for k, frame in enumerate(trajectory):
        write(f"frame_{k}.xyz", frame)
```

**`average_by_neighbor`** 用近邻列表和几行 NumPy 代码就能实现。下面的例子对每个原子和它的近邻求 `csp` 的平均值：

```python
import numpy as np
import mdapy as mp

nl = mp.NeighborList.build(system, 3.0)
csp = system["csp"]
total = csp + np.bincount(nl.i, weights=csp[nl.j], minlength=len(system))
system = system.with_columns(csp_average=total / (nl.counts + 1))
```

**notebook 查看器 `View`** 没有保留，以使 MDAPY 保持精简。在 notebook 中，`show_image(render(system))` 显示体系的图片。功能更完整的图形界面程序另行开发。

**`orthogonal_cell`** 从 2.1 起是 `mdapy.transform.orthogonal_cell`（见[正交胞](../structures/build/orthogonal-cell.md)）。

**`Spline`** 从 2.1 起是 `mdapy.fitting.Spline`（见[插值](../analysis/fitting/interpolation.md)）。

**`BondStiffness(system, calculator, ...)`** 从 2.1 起是函数 `mdapy.properties.phonons.bond_stiffness`。它接受任意多个晶体的晶胞和帧，可以用任何计算器或 DFT 计算。它返回一个 `BondStiffness`，由此得到任意结构的力常数（见[键刚度](../properties/bond-stiffness.md)）。

**`System.set_pka(energy, direction, index, element, factor)`** 是 `mdapy.simulation.set_pka(system, energy, direction, index=..., element=...)`，返回一个新的体系。速度的单位是 Å/ps，因此不再需要 `factor`（见[初级离位原子](../simulation/running.md#a-knock-on-atom)）。

**线程：** 环境变量 `MDAPY_NUM_THREADS` 设置线程数，与 1.x 相同。`mp.set_num_threads(n)` 在脚本运行时修改它（见[并行](../structures/parallelism.md)）。

<!-- translated from e79b4520344d -->
