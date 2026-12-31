# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Diffraction contrast on the GPU: the same as on the processor.
Skipped without the GPU part of MDAPY or a device."""

import numpy as np
import pytest

import mdapy as mp
from mdapy.analysis.microscopy import DiffractionContrast, Lens
from mdapy.build import build_crystal
from mdapy.calculators import _gpu
from mdapy.errors import Cancelled

cuda = _gpu.module()
if cuda is None:
    pytest.skip("no GPU part of MDAPY", allow_module_level=True)
try:
    cuda.device_name()
except RuntimeError:
    pytest.skip("no CUDA device", allow_module_level=True)

IRON = build_crystal("bcc", 2.866, elements="Fe")


def cloud(size, atoms, elements=("Fe", "Al"), seed=3):
    rng = np.random.default_rng(seed)
    return mp.System(
        rng.random((atoms, 3)) * size,
        mp.Box(np.diag(size)),
        elements=np.array(elements)[rng.integers(0, len(elements), atoms)],
    )


@pytest.mark.parametrize("precision, tolerance", [("double", 1e-11), ("mixed", 2e-6)])
@pytest.mark.parametrize(
    "size, atoms, settings",
    [
        # one tile and one element; several of each with absorption; a long grid;
        # more beams than one kernel keeps in its registers; beams of any kind
        ((20.0, 23.0, 30.0), 300, {"beams": (0, 1)}),
        ((71.0, 58.0, 26.0), 3000, {"vibrations": {"Fe": 0.02, "Al": 0.04}}),
        ((900.0, 21.0, 9.0), 4000, {"vibrations": 0.03, "thermal": True}),
        ((60.0, 45.0, 11.0), 1500, {"beams": range(-6, 8), "excitation_error": 0.01}),
        (
            (40.0, 40.0, 20.0),
            1500,
            {"beams": [(0, 0, 0), (1, 1, 0), (1, -1, 0), (0, 2, 0), (2, 0, 0)]},
        ),
    ],
)
def test_beams_as_on_the_processor(size, atoms, settings, precision, tolerance):
    elements = ("Fe", "Al") if isinstance(settings.get("vibrations"), dict) else ("Fe",)
    system = cloud(size, atoms, elements)
    settings = dict(settings, precision=precision, depths=[4.0, size[2]])
    cpu = DiffractionContrast(IRON, (1, 1, 0), **settings).compute(system)
    gpu = DiffractionContrast(IRON, (1, 1, 0), device="cuda", **settings)
    ours = gpu.compute(system)
    assert ours.amplitudes.dtype == cpu.amplitudes.dtype
    np.testing.assert_allclose(ours.amplitudes, cpu.amplitudes, atol=tolerance)
    # the same numbers whenever they are computed
    np.testing.assert_array_equal(gpu.compute(system).amplitudes, ours.amplitudes)
    lens = Lens(aperture=3.0)
    np.testing.assert_allclose(
        ours.dark_field(lens).intensity, cpu.dark_field(lens).intensity, atol=1e-5
    )


def test_frames_gaps_and_cancellation():
    # slabs without atoms between two layers
    system = cloud((30.0, 30.0, 40.0), 400)
    positions = system["positions"].copy()
    positions[:, 2] = np.where(positions[:, 2] < 20, 0.1, 0.95) * positions[:, 2]
    gaps = mp.System(positions, system.box, elements=system["element"])
    frames = [system, gaps]
    ours, cpu = (
        DiffractionContrast(IRON, (1, 1, 0), device=device).compute(frames)
        for device in ("cuda", "cpu")
    )
    np.testing.assert_allclose(ours.amplitudes, cpu.amplitudes, atol=2e-6)
    token = mp.CancelToken()
    token.cancel()
    contrast = DiffractionContrast(IRON, (1, 1, 0), device="cuda")
    with pytest.raises(Cancelled):
        contrast.compute(system, cancel=token)
    empty = contrast.compute(system.gather([]))
    assert empty.intensity()[0, 0] == pytest.approx(1.0)


def test_lines_longer_than_the_memory_of_a_block():
    thin = cloud((60000.0, 25.0, 3.0), 50, ("Fe",))
    contrast = DiffractionContrast(
        IRON, (1, 1, 0), device="cuda", precision="double", k_max=0.12
    )
    with pytest.raises(ValueError, match="too long"):
        contrast.compute(thin)
