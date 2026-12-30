# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""How thermal_conductivity runs its scattering on a GPU: through a stand-in
for the GPU part that computes with the kernels of the processor, the matrix
kept there or taken row by row, for the results of the processor; and what it
refuses. tests/cuda/test_conductivity.py compares the GPU itself."""

import copy
import types

import numpy as np
import pytest

from mdapy.build import build_crystal
from mdapy.calculators import EAM, _gpu
from mdapy.errors import InvalidParameter
from mdapy.properties import _conductivity, _four_phonons
from mdapy.properties.phonons import displaced_supercells, force_constants
from mdapy.properties.transport import thermal_conductivity
from properties.springs import with_springs


@pytest.fixture(scope="module")
def alloy():
    """L1_2 Cu3Ni on a lattice near that of rest."""
    potential = EAM.zhou(["Cu", "Ni"])
    cell = build_crystal("l1_2", 3.6, elements=("Cu", "Ni"))
    frames = displaced_supercells(cell, supercell=2, method="random", count=3, seed=1)
    frames = [
        f.with_columns(forces=potential.compute(f, ("forces",)).forces) for f in frames
    ]
    return with_springs(force_constants(cell, frames, cutoff_third=2.8), 2.8)


@pytest.fixture
def stand_in(monkeypatch):
    """The GPU part in place of the real one: its options, to change."""
    options = types.SimpleNamespace(keeps_matrix=True, refuses=False, made=[])
    whole = {}  # what the kernels of the processor take and those of the GPU do not
    irreducible, matrix = _conductivity._irreducible, _conductivity._CollisionMatrix

    def seen_irreducible(*args):
        found = irreducible(*args)
        whole["images"] = found[3]
        return found

    def seen_matrix(*args):
        whole["matrix"] = matrix(*args)
        return whole["matrix"]

    class PhononScattering:
        at_once = 5

        def __init__(
            self, *, layout, live, degenerate, most, precision, quartic, **mesh
        ):
            options.made.append(precision)
            self.keeps_matrix = options.keeps_matrix
            self.matrix = None
            if layout is not None:
                assert [part.dtype for part in layout] == [np.int64, float, float]
                self.matrix = copy.copy(whole["matrix"])  # reserves its own
            shape = mesh["frequencies"].shape
            mesh["vectors"] = mesh["vectors"].view(complex).reshape(*shape, -1)
            mesh["sigma"] = mesh["sigma"] or None
            self.scale, self.four_scale = mesh["scale"], 1.0
            if quartic is not None:
                quartic = _four_phonons._Quartic(**quartic)
                self.four_scale = quartic.scale
            self.kernels = _conductivity._OnProcessor(
                **mesh, images=whole["images"], matrix=self.matrix, quartic=quartic
            )

        def scatter(self, slot, second, third, times):
            if options.refuses:
                raise MemoryError("the GPU has 1 MB free")
            assert len(second) <= self.at_once
            self.slot = slot
            self.kernels.by_phonons(slot, second, third, times)

        def scatter_masses(self, slot, points, times, beside):
            assert len(points) == len(times) and beside > 0
            self.kernels.by_masses(slot)

        def scatter_four(self, slot, quadruplets, times):
            assert quadruplets.shape == (len(times), 3)
            self.kernels.by_four_phonons(slot, quadruplets, times)

        def rates(self):
            phonons, four, masses = self.kernels.rates()
            return phonons / self.scale, four / self.four_scale, masses

        @property
        def elements(self):
            return self.matrix._CollisionMatrix__matrix

        def rows(self):
            assert not self.keeps_matrix
            rows = self.elements.reshape(len(self.elements), -1, 36, self.elements.shape[-1])  # fmt: skip
            return rows[:, self.slot].copy()

        def symmetrize(self):
            self.elements[:] = (self.elements + self.elements.transpose(0, 2, 1)) / 2

        def multiply(self, temperature, vector):
            return self.elements[temperature] @ vector

    module = types.SimpleNamespace(PhononScattering=PhononScattering)
    monkeypatch.setattr(_conductivity, "_irreducible", seen_irreducible)
    monkeypatch.setattr(_conductivity, "_CollisionMatrix", seen_matrix)
    monkeypatch.setattr(_gpu, "cuda", lambda: module)
    return options


@pytest.mark.parametrize("keeps_matrix", [True, False])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"sigma": 0.4, "mass_variances": True},
        {"four_phonons": True},
        {"method": "direct"},
        {"method": "direct", "sigma": 0.4, "mass_variances": True},
    ],
)
def test_the_way_to_the_gpu_and_back(alloy, stand_in, options, keeps_matrix):
    stand_in.keeps_matrix = keeps_matrix
    options = dict(mesh=3, **options)
    expected = thermal_conductivity(alloy, [200.0, 500.0], **options)
    steps = []
    found = thermal_conductivity(
        alloy,
        [200.0, 500.0],
        device="cuda",
        progress=lambda *step: steps.append(step),
        **options,
    )
    assert stand_in.made == ["double"]
    assert steps[-1][0] == steps[-1][1] > len(found.q)  # in pieces
    for name in ("gamma", "gamma_four", "gamma_masses", "kappa", "mean_free_paths"):
        there, here = getattr(found, name), getattr(expected, name)
        np.testing.assert_allclose(there, here, atol=1e-11 * np.abs(here).max())


def test_mixed_precision(alloy, stand_in):
    thermal_conductivity(alloy, 300.0, mesh=2, device="cuda", precision="mixed")
    assert stand_in.made == ["mixed"]


def test_memory_of_the_gpu(alloy, stand_in):
    stand_in.refuses = True
    with pytest.raises(MemoryError, match="1 MB free. A coarser mesh"):
        thermal_conductivity(alloy, 300.0, mesh=2, device="cuda")


def test_refusals(alloy, monkeypatch):
    with pytest.raises(InvalidParameter, match="device must be one of"):
        thermal_conductivity(alloy, 300.0, mesh=2, device="gpu")
    with pytest.raises(InvalidParameter, match="double precision only"):
        thermal_conductivity(alloy, 300.0, mesh=2, precision="mixed")
    monkeypatch.setattr(_gpu, "module", lambda: None)
    with pytest.raises(InvalidParameter, match="GPU"):
        thermal_conductivity(alloy, 300.0, mesh=2, device="cuda")
