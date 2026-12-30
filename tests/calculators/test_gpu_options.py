"""The device and the precision of calculators, and what a calculator on the
GPU does with the module of the GPU, here a stand-in that computes on the
processor; tests/cuda compares the GPU itself with the processor."""

import sys
import types

import numpy as np
import pytest

import mdapy
from mdapy.calculators import EAM, LennardJones, Morse, _gpu
from mdapy.errors import InvalidParameter

from .eam_files import alloy
from .gpu_stand_in import stand_in


def test_device_and_precision():
    assert (EAM.zhou(["Cu"]).device, EAM.zhou(["Cu"]).precision) == ("cpu", "double")
    assert _gpu.resolve("cuda", None) == ("cuda", "mixed")
    assert _gpu.resolve("cuda", "double") == ("cuda", "double")
    with pytest.raises(InvalidParameter, match="device must be one of"):
        EAM.zhou(["Cu"], device="gpu")
    with pytest.raises(InvalidParameter, match="precision must be one of"):
        LennardJones((0.01, 3.4), 8.0, device="cuda", precision="single")
    with pytest.raises(InvalidParameter, match="double precision only"):
        Morse({"Cu": (0.3, 1.4, 2.5)}, 6.0, precision="mixed")


def test_without_the_gpu_part():
    if _gpu.module() is not None:
        pytest.skip("the GPU part is there")
    with pytest.raises(InvalidParameter, match=r"has no GPU part.*cuda12.*rocm6"):
        EAM.zhou(["Cu"], device="cuda")


def test_a_calculator_on_the_gpu(monkeypatch):
    monkeypatch.setattr(_gpu, "cuda", stand_in)
    system = alloy(repeat=3, a=3.6)
    cpu, gpu = EAM.zhou(["Cu", "Ni"]), EAM.zhou(["Cu", "Ni"], device="cuda")
    everything = ("energy", "atomic_energies", "forces", "virial", "atomic_virials")
    a, b = gpu.compute(system, everything), cpu.compute(system, everything)
    for name in everything:
        np.testing.assert_allclose(getattr(a, name), getattr(b, name), rtol=1e-12)
    # only what is asked, and the virial computed only then
    forces = gpu.compute(system, ("forces",))
    assert forces.energy is None and forces.atomic_virials is None
    potential = gpu._EAM__gpu.potential
    assert potential.asked[-2:] == [(True, True, True), (False, False, False)]
    gpu.compute(system, ("virial",))
    assert potential.asked[-1] == (False, True, False)
    # other atoms, other arrays; a box thinner than the cutoff and the skin,
    # the supercell of its copies folded back
    small = alloy(repeat=1, a=3.6)
    assert min(_gpu.copies_for(small.box, gpu.cutoff + _gpu.SKIN)) > 1
    a, b = gpu.compute(small, everything), cpu.compute(small, everything)
    for name in everything:
        y = np.asarray(getattr(b, name))
        np.testing.assert_allclose(
            getattr(a, name), y, rtol=0, atol=1e-12 * np.abs(y).max(), err_msg=name
        )
    lj = LennardJones({"Cu": (0.4, 2.3), "Ni": (0.5, 2.2)}, 4.0, device="cuda")
    np.testing.assert_allclose(
        lj.compute(system).forces,
        LennardJones({"Cu": (0.4, 2.3), "Ni": (0.5, 2.2)}, 4.0).compute(system).forces,
    )
    assert "device='cuda', precision='mixed'" in repr(lj)
    assert "device='cuda', precision='mixed'" in repr(gpu)
    assert "average atom" in repr(gpu.average({"Cu": 0.5, "Ni": 0.5}))


def test_no_atoms_on_the_gpu(monkeypatch):
    """What the processor gives for a system without atoms, as a process of
    MPI may hold."""
    monkeypatch.setattr(_gpu, "cuda", stand_in)
    system = mdapy.System(np.zeros((0, 3)), mdapy.Box(np.eye(3) * 20.0)).with_columns(
        element=np.array([], dtype=str)
    )
    wanted = ("energy", "forces", "virial", "atomic_energies", "atomic_virials")
    cpu, gpu = (EAM.zhou(["Cu"], **o).compute(system, wanted)
                for o in ({}, {"device": "cuda"}))  # fmt: skip
    for name in wanted:
        a, b = np.asarray(getattr(cpu, name)), np.asarray(getattr(gpu, name))
        assert a.shape == b.shape and not a.any() and not b.any(), name
    assert gpu.volume == cpu.volume
    forces = EAM.zhou(["Cu"], device="cuda").compute(system, ("forces",))
    assert forces.energy is None and forces.forces.shape == (0, 3)


def test_adp_on_the_gpu(monkeypatch, tmp_path):
    from mdapy.calculators import ADP

    from .potential_files import write_adp

    monkeypatch.setattr(_gpu, "cuda", stand_in)
    path = write_adp(tmp_path / "CuNi.adp")
    system = alloy(repeat=3, a=3.6)
    gpu, cpu = ADP(path, device="cuda", precision="double"), ADP(path)
    np.testing.assert_allclose(
        gpu.compute(system).forces, cpu.compute(system).forces, rtol=1e-12
    )
    assert gpu._on_device is not None and cpu._on_device is None
    assert "precision='double'" in repr(gpu) and "device" not in repr(cpu)


def test_three_body_on_the_gpu(monkeypatch, tmp_path):
    from mdapy.calculators import StillingerWeber, Tersoff

    from .potential_files import write_sw, write_tersoff

    monkeypatch.setattr(_gpu, "cuda", stand_in)
    path = write_sw(tmp_path / "Si.sw", ("Si",))
    system = mdapy.build.build_crystal("diamond", 5.43, elements="Si", repeat=(3, 3, 3))
    gpu, cpu = StillingerWeber(path, device="cuda"), StillingerWeber(path)
    np.testing.assert_allclose(
        gpu.compute(system).forces, cpu.compute(system).forces, atol=1e-12
    )
    assert gpu._on_device is not None and cpu._on_device is None
    assert "device='cuda'" in repr(gpu) and "device" not in repr(cpu)
    tersoff = write_tersoff(tmp_path / "Si.tersoff", ("Si",))
    np.testing.assert_allclose(
        Tersoff(tersoff, device="cuda").compute(system).forces,
        Tersoff(tersoff).compute(system).forces,
        atol=1e-12,
    )


def test_meam_on_the_gpu(monkeypatch, tmp_path):
    from mdapy.calculators import MEAM

    from .meam_files import write_library

    monkeypatch.setattr(_gpu, "cuda", stand_in)
    library = write_library(tmp_path / "library.meam")
    system = mdapy.build.build_crystal("fcc", 3.62, elements="Cu", repeat=(3, 3, 3))
    gpu, cpu = MEAM(library, ["Cu"], device="cuda"), MEAM(library, ["Cu"])
    np.testing.assert_allclose(
        gpu.compute(system).forces, cpu.compute(system).forces, atol=1e-12
    )
    assert gpu._on_device is not None and cpu._on_device is None
    assert "device='cuda'" in repr(gpu) and "device" not in repr(cpu)


def test_nep_on_the_gpu(monkeypatch, tmp_path):
    from mdapy.calculators import NEP

    from .nep_files import write_nep

    monkeypatch.setattr(_gpu, "cuda", stand_in)
    path = write_nep(tmp_path / "nep.txt", zbl="universal")
    system = alloy(repeat=3, a=3.6)
    gpu, cpu = NEP(path, device="cuda"), NEP(path)
    np.testing.assert_allclose(
        gpu.compute(system).forces, cpu.compute(system).forces, atol=1e-12
    )
    assert gpu._on_device is not None and cpu._on_device is None
    assert "device='cuda'" in repr(gpu) and "device" not in repr(cpu)
    # the descriptors on the processor
    np.testing.assert_array_equal(gpu.descriptors(system), cpu.descriptors(system))
    larger = write_nep(tmp_path / "larger.txt", n_max=(20, 3))
    with pytest.raises(InvalidParameter, match="at most 20 functions"):
        NEP(larger, device="cuda")


def test_no_device(monkeypatch):
    fake = stand_in(found=False)
    monkeypatch.setitem(sys.modules, "mdapy._cuda", fake)
    import mdapy

    monkeypatch.setattr(mdapy, "_cuda", fake, raising=False)
    with pytest.raises(InvalidParameter, match="no CUDA device"):
        EAM.zhou(["Cu"], device="cuda")
    found = stand_in()
    monkeypatch.setattr(mdapy, "_cuda", found)
    assert _gpu.cuda() is found


def plugin(
    version: str, found: bool = True, name: str = "mdapy_cuda12", part: str = "_cuda"
) -> types.ModuleType:
    """A stand-in for the package mdapy-cuda12 of a version, or for
    mdapy-rocm6 with its module _hip."""
    package = types.ModuleType(name)
    package.__version__ = version
    module = stand_in(found=found)
    module.__name__ = f"{name}.{part}"
    if not found:
        module.device_count = lambda: 0
    setattr(package, part, module)
    return package


def not_built_in(monkeypatch):
    """An MDAPY built without a GPU part."""
    import mdapy

    for part in ("_cuda", "_hip"):
        monkeypatch.setitem(sys.modules, f"mdapy.{part}", None)
        monkeypatch.delattr(mdapy, part, raising=False)


def test_the_gpu_part_of_mdapy_cuda12(monkeypatch):
    import mdapy

    not_built_in(monkeypatch)
    monkeypatch.setitem(sys.modules, "mdapy_rocm6", None)
    package = plugin(mdapy.__version__)
    monkeypatch.setitem(sys.modules, "mdapy_cuda12", package)
    monkeypatch.setitem(sys.modules, "mdapy_cuda12._cuda", package._cuda)
    assert _gpu.module() is package._cuda
    assert _gpu.cuda() is package._cuda
    assert mdapy.core.versions._gpu_part().startswith("mdapy-cuda12; ")
    # without a device
    package = plugin(mdapy.__version__, found=False)
    monkeypatch.setitem(sys.modules, "mdapy_cuda12", package)
    monkeypatch.setitem(sys.modules, "mdapy_cuda12._cuda", package._cuda)
    with pytest.raises(InvalidParameter, match="no CUDA device"):
        _gpu.cuda()
    assert "no CUDA device" in mdapy.core.versions._gpu_part()
    # of another version of MDAPY
    other = plugin("1.0.0")
    monkeypatch.setitem(sys.modules, "mdapy_cuda12", other)
    with pytest.raises(
        InvalidParameter, match=r"mdapy-cuda12 1\.0\.0 is not the GPU part"
    ):
        EAM.zhou(["Cu"], device="cuda")
    assert "--upgrade" in mdapy.core.versions._gpu_part()
    # neither
    monkeypatch.setitem(sys.modules, "mdapy_cuda12", None)
    assert _gpu.module() is None
    with pytest.raises(InvalidParameter, match='pip install "mdapy\\[cuda12\\]"'):
        _gpu.cuda()
    assert mdapy.core.versions._gpu_part() == "none"


def test_the_gpu_part_of_mdapy_rocm6(monkeypatch):
    """The package for AMD GPUs alone, then beside mdapy-cuda12: of the two,
    the first that sees a device."""
    import mdapy

    not_built_in(monkeypatch)

    def install(package):
        name = package.__name__
        part = _gpu.PACKAGES[name.replace("_", "-")]
        monkeypatch.setitem(sys.modules, name, package)
        monkeypatch.setitem(sys.modules, f"{name}.{part}", getattr(package, part))

    monkeypatch.setitem(sys.modules, "mdapy_cuda12", None)
    amd = plugin(mdapy.__version__, name="mdapy_rocm6", part="_hip")
    install(amd)
    assert _gpu.module() is amd._hip
    assert _gpu.cuda() is amd._hip
    assert EAM.zhou(["Cu"], device="cuda").device == "cuda"
    assert mdapy.core.versions._gpu_part().startswith("mdapy-rocm6; ")
    # both packages: mdapy-cuda12 without a device, then with one, then neither
    nvidia = plugin(mdapy.__version__, found=False)
    install(nvidia)
    assert _gpu.module() is amd._hip
    install(plugin(mdapy.__version__))
    assert _gpu.module() is sys.modules["mdapy_cuda12._cuda"]
    install(nvidia)
    install(plugin(mdapy.__version__, found=False, name="mdapy_rocm6", part="_hip"))
    assert _gpu.module() is nvidia._cuda
    # of another version of MDAPY
    monkeypatch.setitem(sys.modules, "mdapy_cuda12", None)
    install(plugin("1.0.0", name="mdapy_rocm6", part="_hip"))
    with pytest.raises(
        InvalidParameter, match=r'mdapy-rocm6 1\.0\.0 is not .* "mdapy\[rocm6\]"'
    ):
        _gpu.module()


def test_the_gpu_part_built_with_mdapy(monkeypatch):
    import mdapy

    found = stand_in()
    found.__name__ = "mdapy._cuda"
    monkeypatch.setitem(sys.modules, "mdapy._cuda", found)
    monkeypatch.setattr(mdapy, "_cuda", found, raising=False)
    assert _gpu.module() is found
    assert mdapy.core.versions._gpu_part().startswith("built with MDAPY; ")
    # with ROCm, the module is mdapy._hip
    not_built_in(monkeypatch)
    amd = stand_in()
    amd.__name__ = "mdapy._hip"
    monkeypatch.setitem(sys.modules, "mdapy._hip", amd)
    monkeypatch.setattr(mdapy, "_hip", amd, raising=False)
    assert _gpu.module() is amd
    assert mdapy.core.versions._gpu_part().startswith("built with MDAPY; ")


def test_in_double_precision(monkeypatch, tmp_path):
    """The potential in double precision for differences and tight relaxations:
    made once and kept, the calculator of the user left as it is."""
    from mdapy.calculators import (
        ADP,
        D3,
        MEAM,
        MIRAP,
        NEP,
        Overlay,
        SpinHamiltonian,
        StillingerWeber,
        Tersoff,
    )
    from mdapy.calculators._base import for_differences, in_double

    from .meam_files import write_library
    from .nep_files import write_nep
    from .potential_files import write_adp, write_sw, write_tersoff
    from .test_mirap import FILES

    module, made = stand_in(), []

    def noted(make):
        def call(*arguments):
            made.append(arguments[-1])
            return make(*arguments)

        return call

    for name in ("eam", "adp", "stillinger_weber", "tersoff", "meam", "nep", "mirap",
                 "d3", "pair"):  # fmt: skip
        monkeypatch.setattr(
            module, f"make_{name}", noted(getattr(module, f"make_{name}"))
        )
    monkeypatch.setattr(_gpu, "cuda", lambda: module)
    copper = mdapy.build.build_crystal("fcc", 3.615, elements="Cu", repeat=(4, 4, 4))
    silicon = mdapy.build.build_crystal(
        "diamond", 5.43, elements="Si", repeat=(3, 3, 3)
    )
    alloyed = alloy(repeat=4, a=3.6)
    mirap_file = tmp_path / "plain.txt"
    mirap_file.write_bytes((FILES / "plain.txt").read_bytes())
    chromium = mdapy.build.build_crystal("bcc", 2.9, elements="Cr", repeat=(4, 4, 4))
    cases = [
        (EAM.zhou(["Cu"], device="cuda"), copper),
        (LennardJones((0.4, 2.3), 4.0, device="cuda"), copper),
        (ADP(write_adp(tmp_path / "a.adp"), device="cuda"), alloyed),
        (
            StillingerWeber(write_sw(tmp_path / "Si.sw", ("Si",)), device="cuda"),
            silicon,
        ),
        (Tersoff(write_tersoff(tmp_path / "Si.t", ("Si",)), device="cuda"), silicon),
        (MEAM(write_library(tmp_path / "l.meam"), ["Cu"], device="cuda"), copper),
        (NEP(write_nep(tmp_path / "nep.txt"), device="cuda"), alloyed),
        (D3("pbe", cutoff=9.0, cn_cutoff=8.0, device="cuda"), copper),
        (MIRAP(mirap_file, device="cuda"), chromium),
    ]
    for calculator, system in cases:
        name = type(calculator).__name__
        double = for_differences(calculator, system)
        if name == "MIRAP":  # read by now: the file may go
            mirap_file.unlink()
        assert type(double) is type(calculator) and double is not calculator, name
        assert (calculator.precision, double.precision) == ("mixed", "double")
        assert double.device == "cuda"
        assert in_double(calculator) is double and in_double(double) is double
        made_before = len(made)
        forces = double.compute(system).forces
        assert set(made[made_before:]) <= {"double"}, name
        assert made[-1] == "double", name
        assert calculator._on_device.potential is not double._on_device.potential
        np.testing.assert_array_equal(calculator.compute(system).forces, forces)
    # the sum of its parts in double precision
    eam = cases[0][0]
    total = Overlay([eam, LennardJones({"Cu": (0.4, 2.3)}, 4.0, device="cuda")])
    double = in_double(total)
    assert (total.precision, double.precision) == ("mixed", "double")
    assert in_double(total) is double and in_double(double) is double
    assert double.calculators[0] is in_double(eam)
    np.testing.assert_allclose(
        double.compute(copper).forces, total.compute(copper).forces
    )
    # already double: itself
    cpu = EAM.zhou(["Cu"])
    assert in_double(cpu) is cpu
    spin = SpinHamiltonian((0.03, 0.4, 1.8), 3.0, device="cuda")
    assert (spin.precision, in_double(spin).precision) == ("mixed", "double")
    # no other precision, or no calculator of MDAPY's
    for other in (types.SimpleNamespace(), Rounded()):
        assert in_double(other) is other


class Rounded(mdapy.calculators.Calculator):
    """A calculator of single precision that has no other."""

    precision = "mixed"

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        raise NotImplementedError


def test_differences_take_double_precision(monkeypatch):
    """What takes differences of strained cells, or relaxes them below the noise
    of single precision, never computes in mixed precision."""
    from mdapy.properties import elastic, thermodynamics
    from mdapy.properties._md_elastic import _born

    module = stand_in()

    def make_pair(*arguments, make=module.make_pair):
        potential = make(*arguments)
        if arguments[-1] != "double":
            potential.compute = lambda *a, **k: pytest.fail("in mixed precision")
        return potential

    module.make_pair = make_pair
    monkeypatch.setattr(_gpu, "cuda", lambda: module)
    cell = mdapy.build.build_crystal("fcc", 3.7, elements="Cu")
    cpu = Morse({"Cu": (0.3429, 1.3588, 2.866)}, 4.9)
    gpu = Morse({"Cu": (0.3429, 1.3588, 2.866)}, 4.9, device="cuda")
    cell = mdapy.simulation.minimize(
        cell, cpu, cell="full", max_force=1e-8, max_stress=1e-6
    ).system
    quasi = dict(supercell=2, mesh=4)
    for run in (
        lambda c: elastic.elastic_constants(cell, c).constants,
        lambda c: elastic.third_order_elastic_constants(cell, c).third,
        lambda c: elastic.pressure_elastic_constants(cell, c, [0.0, 5.0]).constants,
        lambda c: _born(cell, c),
        lambda c: thermodynamics.quasi_harmonic(cell, c, [0.0, 300.0], **quasi).volume,
    ):
        a, b = run(cpu), run(gpu)
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-5 * np.abs(a).max())
