# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The Torch calculator: modules of pair potentials against MDAPY's own, a
package compiled by AOTInductor against its module, models of mirap
(pymirap) against MIRAP, and its derivatives and invariances."""

import io
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import mdapy  # noqa: E402
from mdapy.build import build_crystal  # noqa: E402
from mdapy.calculators import MIRAP, Morse, Torch  # noqa: E402
from mdapy.calculators.testing import check_calculator  # noqa: E402
from mdapy.errors import FileFormatError, InvalidParameter, MissingProperty  # noqa: E402
from mdapy.neighbor import NeighborList  # noqa: E402
from mdapy.simulation import MolecularDynamics  # noqa: E402

from .test_mirap import FILES, crystal, triclinic  # noqa: E402

D0, ALPHA, R0, CUTOFF = 0.3429, 1.3588, 2.866, 5.0
ALL = ("energy", "atomic_energies", "forces", "virial", "atomic_virials")


class MorsePair(torch.nn.Module):
    """Morse's pair potential shifted to zero at its cutoff, as
    ``Morse(..., shift=True)``, its gradient written out: half of each pair
    to each direction of the list."""

    elements = ("Cu", "Ni")
    cutoff = CUTOFF

    def forward(self, rij, i, j, types):
        r = torch.linalg.vector_norm(rij, dim=1)
        x = torch.exp(-ALPHA * (r - R0))
        end = float(np.exp(-ALPHA * (CUTOFF - R0)))
        phi = D0 * (x * x - 2.0 * x) - D0 * (end * end - 2.0 * end)
        slope = 2.0 * D0 * ALPHA * (x - x * x)
        energies = torch.zeros(types.shape[0], dtype=rij.dtype, device=rij.device)
        energies = energies.index_add(0, i, 0.5 * phi)
        return energies, (0.5 * slope / r).unsqueeze(1) * rij


class Smooth(torch.nn.Module):
    """A pair potential that goes smoothly to zero at its cutoff, an energy
    of each element, and the gradient by autograd."""

    elements = ("Cr", "Co", "Ni")
    cutoff = 4.5

    def forward(self, rij, i, j, types):
        rij = rij.detach().requires_grad_(True)
        r = torch.linalg.vector_norm(rij, dim=1)
        x = torch.exp(-ALPHA * (r - 2.5))
        cut = (1.0 - (r / self.cutoff) ** 2) ** 3
        phi = D0 * (x * x - 2.0 * x) * cut * (1.0 + 0.1 * types[j])
        own = torch.tensor([-1.0, -2.0, -3.0], dtype=rij.dtype)[types]
        energies = own.index_add(0, i, 0.5 * phi)
        (gradient,) = torch.autograd.grad(energies.sum(), [rij])
        return energies.detach(), gradient


class Message(torch.nn.Module):
    """Pairs weighted by a feature of the second atom from its own neighbors,
    as a message layer, and a readout that is not linear in their sum: the
    energy of an atom reaches twice the cutoff, and needs every pair of the
    atom to be right."""

    elements = ("Cr", "Co", "Ni")
    cutoff = 4.0
    reach = 8.0

    def forward(self, rij, i, j, types):
        rij = rij.detach().requires_grad_(True)
        r = torch.linalg.vector_norm(rij, dim=1)
        cut = (1.0 - (r / self.cutoff) ** 2) ** 3
        n = types.shape[0]
        count = torch.zeros(n, dtype=rij.dtype).index_add(0, i, cut)
        feature = torch.tanh(0.1 * count) * (1.0 + 0.1 * types)
        x = torch.exp(-ALPHA * (r - 2.5))
        phi = D0 * (x * x - 2.0 * x) * cut * (1.0 + 0.2 * feature[j])
        total = torch.zeros(n, dtype=rij.dtype).index_add(0, i, 0.5 * phi)
        energies = total + 0.1 * total * total + 0.05 * feature
        (gradient,) = torch.autograd.grad(energies.sum(), [rij])
        return energies.detach(), gradient


class Mirap(torch.nn.Module):
    """A model of mirap as a module: every pair in both lists of the model,
    whose envelopes vanish beyond their cutoffs."""

    def __init__(self, path):
        super().__init__()
        from mirap.train import load_model

        self.model = load_model(str(path), dtype=torch.float64).eval()
        self.elements = tuple(self.model.cfg.type_names)
        self.cutoff = max(self.model.rc_radial, self.model.rc_angular)
        self.reach = self.cutoff + sum(layer.rc for layer in self.model.mp_stack)

    def forward(self, rij, i, j, types):
        rij = rij.detach().requires_grad_(True)
        energies = self.model(rij, rij, i, j, i, j, types)
        (gradient,) = torch.autograd.grad(energies.sum(), [rij])
        return energies.detach(), gradient


A, B, DJ = 0.02, 0.4, 2.2  # Bethe-Slater curve of the exchange: eV, -, Å


def bethe_slater(r):
    """J(r) of SpinHamiltonian's Bethe-Slater curve (A, B, DJ)."""
    ra = (r / DJ) ** 2
    return 4.0 * A * ra * (1.0 - B * ra) * torch.exp(-ra)


class Heisenberg(torch.nn.Module):
    """SpinHamiltonian's exchange of directions with the Bethe-Slater curve,
    counted from aligned moments, -sum_{i != j} J(r_ij) (e_i . e_j - 1),
    every pair twice, and its Landau energy of the sizes, a |m|^2 + b |m|^4
    of each atom; the gradients by autograd."""

    elements = ("Fe", "Co")
    cutoff = 4.0
    magnetic = True

    def __init__(self, landau=(0.0, 0.0)):
        super().__init__()
        self.landau = landau

    def forward(self, rij, i, j, types, magmoms):
        rij = rij.detach().requires_grad_(True)
        m = magmoms.detach().requires_grad_(True)
        size2 = (m * m).sum(dim=1)
        e = m / torch.sqrt(size2)[:, None]
        r = torch.linalg.vector_norm(rij, dim=1)
        aligned = (e[i] * e[j]).sum(dim=1) - 1.0
        energies = self.landau[0] * size2 + self.landau[1] * size2**2
        energies = energies.index_add(0, i, -bethe_slater(r) * aligned)
        gradient, dm = torch.autograd.grad(energies.sum(), [rij, m])
        return energies.detach(), gradient, dm


class Landau(torch.nn.Module):
    """Moments of any size: an exchange of the moments themselves,
    -sum_{i != j} J(r_ij) m_i . m_j, with J going smoothly to zero at the
    cutoff, and a Landau energy of each atom, a_t |m|^2 + b_t |m|^4; both
    gradients written out, so that AOTInductor compiles it."""

    elements = ("Fe", "Co")
    cutoff = 4.0
    magnetic = True

    def forward(self, rij, i, j, types, magmoms):
        r = torch.linalg.vector_norm(rij, dim=1)
        s = 1.0 - (r / self.cutoff) ** 2
        coupling = 0.01 * s**3
        slope = -0.06 * s**2 * r / self.cutoff**2  # dJ/dr
        product = (magmoms[i] * magmoms[j]).sum(dim=1)
        size2 = (magmoms * magmoms).sum(dim=1)
        a = torch.tensor([-0.4, -0.3], dtype=rij.dtype, device=rij.device)[types]
        b = torch.tensor([0.05, 0.08], dtype=rij.dtype, device=rij.device)[types]
        energies = (a * size2 + b * size2 * size2).index_add(0, i, -coupling * product)
        gradient = (-slope * product / r).unsqueeze(1) * rij
        dm = (2.0 * a + 4.0 * b * size2).unsqueeze(1) * magmoms
        dm = dm.index_add(0, i, -coupling.unsqueeze(1) * magmoms[j])
        dm = dm.index_add(0, j, -coupling.unsqueeze(1) * magmoms[i])
        return energies, gradient, dm


def magnetic_crystal(repeat=3, seed=0, a=2.87):
    """A bcc crystal of iron and cobalt, its atoms moved and its moments of
    sizes 1.5 to 2.5 Bohr magnetons turned at random."""
    rng = np.random.default_rng(seed)
    base = build_crystal("bcc", a, elements="Fe", repeat=repeat)
    moved = base["positions"] + rng.normal(scale=0.08, size=(len(base), 3))
    chosen = np.array(["Fe", "Co"])[rng.integers(0, 2, len(base))]
    u = rng.normal(size=(len(base), 3)) + np.array([0.0, 0.0, 1.5])
    sizes = rng.uniform(1.5, 2.5, len(base))
    magmoms = u / np.linalg.norm(u, axis=1, keepdims=True) * sizes[:, None]
    return base.with_columns(positions=moved, element=chosen, magmoms=magmoms)


def copper_nickel(repeat=3, seed=0):
    """An fcc crystal of copper and nickel, its atoms moved at random."""
    rng = np.random.default_rng(seed)
    base = build_crystal("fcc", 3.6, elements="Cu", repeat=repeat)
    moved = base["positions"] + rng.normal(scale=0.08, size=(len(base), 3))
    chosen = np.array(["Cu", "Ni"])[rng.integers(0, 2, len(base))]
    return base.with_columns(positions=moved, element=chosen)


def morse():
    parameters = (D0, ALPHA, R0)
    return Morse(
        {"Cu": parameters, "Ni": parameters, ("Cu", "Ni"): parameters},
        CUTOFF,
        shift=True,
    )


def assert_same(a, b, atol=1e-10, names=ALL):
    for name in names:
        np.testing.assert_allclose(
            getattr(a, name), getattr(b, name), rtol=0, atol=atol, err_msg=name
        )


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    """MorsePair compiled by AOTInductor for the processor, with any number of
    atoms and pairs."""
    from torch.export import Dim

    system = copper_nickel(2)
    neighbors = NeighborList.build(system, CUTOFF)
    args = (
        torch.as_tensor(neighbors.vectors),
        torch.as_tensor(neighbors.i.astype(np.int64)),
        torch.as_tensor(neighbors.j.astype(np.int64)),
        torch.zeros(len(system), dtype=torch.int64),
    )
    pairs, atoms = Dim("pairs", min=0), Dim("atoms", min=1)
    path = tmp_path_factory.mktemp("torch") / "morse.pt2"
    metadata = {"elements": "Cu Ni", "cutoff": str(CUTOFF), "dtype": "float64"}
    with warnings.catch_warnings():
        # of PyTorch's own modules, which the tests turn into errors
        warnings.simplefilter("ignore", DeprecationWarning)
        warnings.simplefilter("ignore", FutureWarning)
        program = torch.export.export(
            MorsePair(),
            args,
            dynamic_shapes=({0: pairs}, {0: pairs}, {0: pairs}, {0: atoms}),
            strict=False,
        )
        return torch._inductor.aoti_compile_and_package(
            program,
            package_path=str(path),
            inductor_configs={
                "aot_inductor.metadata": metadata,
                "cpp.simdlen": 1,
                "cpp.dynamic_threads": True,
            },
        )


def test_a_module_is_morse():
    """The forces, energies and virials of the atoms and their sums from
    the pairs of a module, those of MDAPY's Morse to rounding."""
    potential = Torch(MorsePair())
    for system in (copper_nickel(), copper_nickel(2, seed=1)):
        assert_same(potential.compute(system, ALL), morse().compute(system, ALL))
    assert potential.precision == "double" and potential.reach == CUTOFF
    assert repr(potential).startswith("Torch(<module>, elements=('Cu', 'Ni')")


@pytest.mark.parametrize("system", ["crystal", "slab", "triclinic"])
def test_passes_the_calculator_checks(system):
    systems = {
        "crystal": crystal(["Cr", "Co", "Ni"]),
        "slab": crystal(["Cr", "Co", "Ni"], seed=3, vacuum=12.0),
        "triclinic": triclinic(["Cr", "Co", "Ni"], seed=4),
    }
    for model in (Smooth(), Message()):
        check_calculator(Torch(model), systems[system])


def test_a_package_is_its_module(package):
    """A package of AOTInductor computes as its module, on the device it
    was compiled for, with the elements and cutoff of its metadata."""
    potential = Torch(package)
    assert potential.elements == ("Cu", "Ni") and potential.cutoff == CUTOFF
    assert potential.device == "cpu" and potential.dtype == "float64"
    assert repr(potential).startswith(f"Torch({package!r}")
    for system in (copper_nickel(), copper_nickel(2, seed=1)):
        assert_same(potential.compute(system, ALL), morse().compute(system, ALL))
    with pytest.raises(InvalidParameter, match="compiled for 'cpu', not 'cuda'"):
        Torch(package, device="cuda")
    # the metadata given instead
    assert Torch(package, elements=["Ni", "Cu"]).elements == ("Ni", "Cu")


def test_a_wider_list_and_atoms_that_move():
    """A list with a skin gives the pairs within the cutoff; the dynamics's
    list of the atoms moved, the same pairs, gives those of the atoms where
    they are now; a list of another box, or sorted in place, its own."""
    potential, reference = Torch(Smooth()), Torch(Smooth())
    system = crystal(["Cr", "Co", "Ni"])
    wide = NeighborList.build(system, Smooth.cutoff + 1.0)
    assert_same(
        potential.compute(system, ALL, neighbors=wide), reference.compute(system, ALL)
    )
    rng = np.random.default_rng(5)
    moved = system.with_columns(
        positions=system["positions"] + rng.normal(scale=0.1, size=(len(system), 3))
    )
    reused = wide._reuse(moved, Smooth.cutoff)
    assert reused is not None and reused.j is wide.j
    assert_same(
        potential.compute(moved, ALL, neighbors=reused), reference.compute(moved, ALL)
    )
    wide._put_nearest_first(4)  # the pairs moved in place
    assert_same(
        potential.compute(system, ALL, neighbors=wide), reference.compute(system, ALL)
    )
    strained = mdapy.System(
        system["positions"] * 1.01, mdapy.Box(system.box.matrix * 1.01)
    ).with_columns(element=system["element"])
    assert_same(potential.compute(strained, ALL), reference.compute(strained, ALL))


def test_no_atoms_and_no_pairs():
    potential = Torch(Smooth())
    empty = mdapy.System(np.zeros((0, 3)), mdapy.Box(np.eye(3) * 10.0)).with_columns(
        element=np.array([], dtype=str)
    )
    result = potential.compute(empty, ALL)
    assert result.energy == 0.0 and result.forces.shape == (0, 3)
    apart = mdapy.System(
        np.array([[1.0, 1.0, 1.0], [9.0, 9.0, 9.0]]),
        mdapy.Box(np.eye(3) * 20.0, pbc=(False, False, False)),
    ).with_columns(element=np.array(["Co", "Ni"]))
    result = potential.compute(apart, ALL)
    assert result.energy == -5.0 and not result.forces.any()


def test_a_model_in_single_precision():
    """A model of float32 takes the vectors in float32, gives its results in
    float64 and sums them in float64."""

    class Single(Smooth):
        dtype = "float32"

        def forward(self, rij, i, j, types):
            assert rij.dtype == torch.float32
            rij = rij.double()
            energies, gradient = super().forward(rij, i, j, types)
            return energies.float(), gradient.float()

    system = crystal(["Cr", "Co", "Ni"])
    single, double = Torch(Single()), Torch(Smooth())
    assert single.precision == "mixed" and single.dtype == "float32"
    a, b = single.compute(system, ALL), double.compute(system, ALL)
    assert a.forces.dtype == np.float64
    assert_same(a, b, atol=1e-4)


@pytest.mark.parametrize(
    "name", ["plain", "per_type_cutoffs", "one_message", "two_messages"]
)
def test_mirap_through_torch_is_mirap(name):
    """A model of mirap as a module computes what MIRAP computes from its
    model file, message layers and all, in float64."""
    pytest.importorskip("mirap")
    potential, native = Torch(Mirap(FILES / f"{name}.pt")), MIRAP(FILES / f"{name}.txt")
    assert potential.reach == pytest.approx(native.cutoff + native._message_reach)
    for system in (crystal(["Cr", "Co", "Ni"]), triclinic(["Cr", "Co", "Ni"], seed=4)):
        a, b = potential.compute(system, ALL), native.compute(system, ALL)
        assert_same(a, b, atol=1e-8, names=("energy", "atomic_energies", "forces"))
        assert_same(a, b, atol=1e-7, names=("virial",))


@pytest.mark.parametrize("ensemble", ["nvt", "npt"])
def test_the_dynamics_of_a_module_is_that_of_morse(ensemble):
    """MDAPY's dynamics with a module takes its list with the skin, kept
    between builds: the run of Morse."""
    system = copper_nickel()
    options = {"ensemble": ensemble, "temperature": 600}
    if ensemble == "npt":
        options["pressure"] = 0.0
    runs = []
    for potential in (Torch(MorsePair()), morse()):
        with MolecularDynamics(system, potential, timestep=0.002) as md:
            md.velocities(600, seed=1)
            md.run(60, thermo=20, **options)
            runs.append((md.system, md.thermo))
    (a, ta), (b, tb) = runs
    np.testing.assert_allclose(a["positions"], b["positions"], rtol=0, atol=1e-9)
    for column in ("potential_energy", "pressure"):
        np.testing.assert_allclose(
            ta[column].to_numpy(), tb[column].to_numpy(), rtol=0, atol=1e-8
        )


def test_a_magnetic_module_is_the_spin_hamiltonian():
    """The exchange of directions as a magnetic module: the energy, forces,
    virial and fields on the moments of SpinHamiltonian to rounding."""
    from mdapy.calculators import SpinHamiltonian

    potential = Torch(Heisenberg())
    reference = SpinHamiltonian((A, B, DJ), Heisenberg.cutoff)
    every = ("energy", "forces", "virial", "mforces")
    assert potential.magnetic and "mforces" in potential.implemented
    assert repr(potential).endswith("dtype='float64', magnetic=True, device='cpu')")
    for system in (magnetic_crystal(), magnetic_crystal(4, seed=1)):
        a, b = potential.compute(system, every), reference.compute(system, every)
        assert_same(a, b, atol=1e-12, names=every)
    # the fields only when asked
    assert potential.compute(magnetic_crystal()).mforces is None


@pytest.mark.parametrize("model", [Landau, Heisenberg])
def test_the_fields_on_the_moments_are_the_slopes_of_the_energy(model):
    """mforces is minus the derivative of the energy with the moments, by
    central differences, sizes and directions alike; the forces and virials
    pass the calculator checks with the moments as they are."""
    potential = Torch(model())
    system = magnetic_crystal(seed=2)
    result = potential.compute(system, ("energy", "mforces"))
    magmoms, h = np.array(system["magmoms"]), 1e-5
    rng = np.random.default_rng(3)
    for atom in rng.choice(len(system), 6, replace=False):
        for k in range(3):
            energies = []
            for sign in (1.0, -1.0):
                moved = magmoms.copy()
                moved[atom, k] += sign * h
                energies.append(
                    potential.compute(system.with_columns(magmoms=moved)).energy
                )
            slope = (energies[0] - energies[1]) / (2.0 * h)
            assert result.mforces[atom, k] == pytest.approx(-slope, abs=1e-8)
    check_calculator(potential, system)


@pytest.fixture(scope="module")
def magnetic_package(tmp_path_factory):
    """Landau compiled by AOTInductor for the processor, with the moments as
    a fifth input and their derivative as a third output."""
    from torch.export import Dim

    system = magnetic_crystal(2)
    neighbors = NeighborList.build(system, Landau.cutoff)
    args = (
        torch.as_tensor(neighbors.vectors),
        torch.as_tensor(neighbors.i.astype(np.int64)),
        torch.as_tensor(neighbors.j.astype(np.int64)),
        torch.zeros(len(system), dtype=torch.int64),
        torch.as_tensor(np.array(system["magmoms"])),
    )
    pairs, atoms = Dim("pairs", min=0), Dim("atoms", min=1)
    path = tmp_path_factory.mktemp("torch") / "landau.pt2"
    metadata = {
        "elements": "Fe Co",
        "cutoff": str(Landau.cutoff),
        "dtype": "float64",
        "magnetic": "1",
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        warnings.simplefilter("ignore", FutureWarning)
        program = torch.export.export(
            Landau(),
            args,
            dynamic_shapes=({0: pairs}, {0: pairs}, {0: pairs}, {0: atoms}, {0: atoms}),
            strict=False,
        )
        return torch._inductor.aoti_compile_and_package(
            program,
            package_path=str(path),
            inductor_configs={
                "aot_inductor.metadata": metadata,
                "cpp.simdlen": 1,
                "cpp.dynamic_threads": True,
            },
        )


def test_a_magnetic_package_is_its_module(magnetic_package):
    """A magnetic package, ``magnetic`` 1 in its metadata, computes as its
    module, the fields on the moments too."""
    potential = Torch(magnetic_package)
    assert potential.magnetic and "mforces" in potential.implemented
    every = ALL + ("mforces",)
    for system in (magnetic_crystal(), magnetic_crystal(2, seed=1)):
        a, b = potential.compute(system, every), Torch(Landau()).compute(system, every)
        assert_same(a, b, atol=1e-11, names=every)


def test_the_moments_of_a_magnetic_model():
    """A magnetic model with a potential of the atoms in an Overlay adds
    the fields of each part; it needs the moments, and gives fields of the
    right shape; a model that is not magnetic gives none."""
    from mdapy.calculators import Overlay, SpinHamiltonian

    system = magnetic_crystal()
    landau, heisenberg = Torch(Landau()), Torch(Heisenberg())
    both = Overlay([landau, SpinHamiltonian((A, B, DJ), Heisenberg.cutoff)])
    every = ("energy", "forces", "mforces")
    total = both.compute(system, every)
    parts = [landau.compute(system, every), heisenberg.compute(system, every)]
    np.testing.assert_allclose(
        total.mforces, parts[0].mforces + parts[1].mforces, rtol=0, atol=1e-12
    )
    assert total.energy == pytest.approx(parts[0].energy + parts[1].energy, abs=1e-10)
    with pytest.raises(MissingProperty, match="a magmoms column"):
        landau.compute(crystal(["Fe", "Co"]))
    with pytest.raises(InvalidParameter, match="must be finite"):
        bad = np.array(system["magmoms"])
        bad[0, 0] = np.nan
        landau.compute(system.with_columns(magmoms=bad))
    with pytest.raises(InvalidParameter, match=r"does not compute \['mforces'\]"):
        Torch(Smooth()).compute(crystal(["Co"]), ("energy", "mforces"))
    # the moments of a system do not matter to a model that is not magnetic
    assert Torch(MorsePair()).compute(copper_nickel()).mforces is None

    class Short(Landau):
        def forward(self, rij, i, j, types, magmoms):
            energies, gradient, dm = super().forward(rij, i, j, types, magmoms)
            return energies, gradient, dm[:-1]

    with pytest.raises(InvalidParameter, match="derivative with the moments"):
        Torch(Short()).compute(system)
    with pytest.raises(InvalidParameter, match="magnetic must be a bool"):
        Torch(Landau(), magnetic="2")
    empty = mdapy.System(np.zeros((0, 3)), mdapy.Box(np.eye(3) * 10.0)).with_columns(
        element=np.array([], dtype=str), magmoms=np.zeros((0, 3))
    )
    assert landau.compute(empty, every).mforces.shape == (0, 3)


def test_errors(tmp_path, package):
    class Bare(torch.nn.Module):
        def forward(self, rij, i, j, types):  # pragma: no cover
            return None

    with pytest.raises(
        InvalidParameter, match=r"does not give \['elements', 'cutoff'\]"
    ):
        Torch(Bare())
    assert Torch(Bare(), elements=["Cu"], cutoff=3.0).cutoff == 3.0
    for given, match in [
        ({"elements": ["Cu", "Xx"]}, "distinct symbols"),
        ({"elements": ["Cu", "Cu"]}, "distinct symbols"),
        ({"elements": []}, "distinct symbols"),
        ({"cutoff": "far"}, "must be numbers"),
        ({"cutoff": -1.0}, "must be positive"),
        ({"reach": 3.0}, "at least the cutoff"),
        ({"dtype": "float16"}, "float32"),
        ({"device": "tpu"}, 'device must be "cpu" or "cuda"'),
    ]:
        options = {"elements": ["Cu"], "cutoff": 4.0, **given}
        with pytest.raises(InvalidParameter, match=match):
            Torch(Bare(), **options)
    with pytest.raises(InvalidParameter, match="path of a .pt2 package"):
        Torch(object())
    with pytest.raises(FileNotFoundError) as caught:
        Torch(tmp_path / "missing.pt2")
    assert isinstance(caught.value, InvalidParameter)
    (tmp_path / "junk.pt2").write_text("not a package")
    with pytest.raises(FileFormatError, match="not a package of AOTInductor"):
        Torch(tmp_path / "junk.pt2")
    with pytest.raises(InvalidParameter, match=r"no parameters for \['Fe'\]"):
        Torch(Smooth()).compute(crystal(["Fe"]))

    class Wrong(Smooth):
        def forward(self, rij, i, j, types):
            energies, gradient = super().forward(rij, i, j, types)
            return energies[:-1], gradient

    with pytest.raises(InvalidParameter, match="energies of shape"):
        Torch(Wrong()).compute(crystal(["Cr"]))


def test_without_pytorch_or_a_gpu(monkeypatch):
    import builtins

    from mdapy.calculators import _torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(InvalidParameter, match="finds no GPU"):
        Torch(Smooth(), device="cuda")
    real = builtins.__import__

    def without_torch(name, *args, **kwargs):
        if name == "torch":
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_torch)
    with pytest.raises(ImportError, match=r"pip install mdapy\[torch\]"):
        _torch._torch()


def test_the_threads_of_pytorch_are_those_of_mdapy():
    """On the processor PyTorch takes MDAPY's number of threads, when the
    calculator is made and again at a computation after MDAPY's changes."""
    before, own = mdapy.get_num_threads(), torch.get_num_threads()
    try:
        mdapy.set_num_threads(2)
        potential = Torch(MorsePair())
        assert torch.get_num_threads() == 2
        mdapy.set_num_threads(1)
        potential.compute(copper_nickel(2))
        assert torch.get_num_threads() == 1
    finally:
        mdapy.set_num_threads(before)
        torch.set_num_threads(own)


def test_the_gpu_in_the_log(monkeypatch):
    """A model on the GPU names its GPU in the log, which PyTorch finds; the
    steps of the dynamics run on the processor."""
    from mdapy.simulation import _log

    found = SimpleNamespace(
        name="stand-in", total_memory=12 * 2**30, major=8, minor=6,
        multi_processor_count=84,
    )  # fmt: skip
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: found)
    potential = Torch(Smooth())
    potential.device = "cuda"  # computing on the processor all the same
    heading = "stand-in, 12.0 GB, compute capability 8.6, 84 multiprocessors"
    assert _log._on_gpu(potential) == heading
    log = io.StringIO()
    system = crystal(["Cr", "Co", "Ni"])
    with MolecularDynamics(system, potential, timestep=0.002, log=log) as md:
        md.run(2, thermo=1)
    engine = next(line for line in log.getvalue().splitlines() if "# engine:" in line)
    assert engine.startswith("# engine: MDAPY on the processor, ")
    assert engine.endswith(
        f"threads, the forces on the GPU, {heading}; double precision"
    )


def test_the_reach_among_processes():
    """On many processes a model computes the atoms of each with the ghosts
    whole, as MIRAP: ghosts within twice its reach, the neighbors of those
    within the reach and the reach less the cutoff further."""
    from mdapy.simulation._domain import _reach

    assert _reach(Torch(Smooth())) == (9.0, 4.5)
    assert _reach(Torch(Message())) == (16.0, 12.0)


@pytest.mark.parametrize("longitudinal", [None, 100.0])
def test_a_magnetic_model_moves_the_moments_as_the_spin_hamiltonian(longitudinal):
    """In spin-lattice dynamics the moments of a magnetic model and the atoms
    of a potential beside it move as with the SpinHamiltonian that the model
    is: moments of fixed sizes, which turn all together as those of any
    calculator that gives their fields (the SpinHamiltonian hidden in one, as
    its own sweeps are another splitting), and of free sizes in a bath on
    their whole vectors, as with the SpinHamiltonian itself."""
    from mdapy.calculators import Overlay, SpinHamiltonian
    from mdapy.calculators._base import MFORCES, PROPERTIES, Calculator
    from mdapy.simulation.controls import SpinLangevin

    class Hidden(Calculator):
        implemented = PROPERTIES | {MFORCES}
        _takes_wider_lists = True

        def __init__(self, inner):
            self.inner, self.cutoff = inner, inner.cutoff

        def compute(self, system, properties=("energy",), *, neighbors=None):
            wanted = [p for p in properties if p in self.inner.implemented]
            return self.inner.compute(system, wanted, neighbors=neighbors)

    well = (-0.075, 0.075 / (2 * 2.2**2))  # lowest at 2.2 Bohr magnetons
    lattice = Morse({"Fe": (0.4174, 1.3885, 2.845)}, 4.5)
    rng = np.random.default_rng(4)
    base = build_crystal("bcc", 2.8665, elements="Fe", repeat=3)
    u = np.tile([0.0, 0.0, 1.0], (len(base), 1)) + 0.6 * rng.normal(size=(len(base), 3))
    system = base.with_columns(
        magmoms=2.2 * u / np.linalg.norm(u, axis=1, keepdims=True),
        velocities=rng.normal(scale=0.02, size=(len(base), 3)),
    )
    spin = SpinHamiltonian((A, B, DJ), Heisenberg.cutoff, landau=well)
    ends = []
    for other in (
        Torch(Heisenberg(landau=well)),
        spin if longitudinal else Hidden(spin),
    ):
        bath = SpinLangevin(300.0, 0.05, longitudinal=longitudinal, seed=5)
        with MolecularDynamics(system, Overlay([lattice, other]), timestep=1e-3) as md:
            md.run(40, thermo=10, controls=[bath])
            ends.append(md.system)
    model, reference = ends
    np.testing.assert_allclose(model["magmoms"], reference["magmoms"], atol=1e-10)
    np.testing.assert_allclose(model["positions"], reference["positions"], atol=1e-10)
    assert np.abs(model["magmoms"] - system["magmoms"]).max() > 0.1
    sizes = np.linalg.norm(model["magmoms"], axis=1)
    if longitudinal:
        assert np.ptp(sizes) > 0.05  # the bath changed the sizes
    else:
        np.testing.assert_allclose(sizes, 2.2, rtol=1e-12)
