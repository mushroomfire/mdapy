# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The picture of the copper foil on the page about EXAFS.

python copper_foil.py cu10.xdi curt.xdi exafs-foil

The first two files are spectra of copper foils at 10 K and at room temperature from
the X-ray Absorption Data Library (github.com/XraySpectroscopy/XASDataLibrary,
data/Cu), whose data are in the public domain (CC0)."""

import sys
from dataclasses import replace

import numpy as np

from mdapy.analysis.xray import EXAFS
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.phonons import phonons
from mdapy.simulation import MolecularDynamics, minimize
from mdapy.visualization import plot

ENERGY = 3.80998  # eV Å^2
WINDOW = (3.0, 15.5)  # 1/Å
SHELLS = (1.2, 5.4)  # Å
potential = EAM.zhou(["Cu"])


def measured(path, edge=8982.0, last=17.0):
    """k and chi of an absorption spectrum: less the line before the edge, less a
    smooth spline whose transform takes what lies below 1 Å, over the edge step."""
    energy, absorption = np.loadtxt(path)[:, [0, -1]].T
    before = (energy > edge - 150) & (energy < edge - 40)
    absorption = absorption - np.polyval(
        np.polyfit(energy[before], absorption[before], 1), energy
    )
    far = energy > edge + 150
    step = np.polyfit(energy[far] - edge, absorption[far], 2)[-1]
    k = np.arange(0.05, last, 0.05)
    values = np.interp(k, np.sqrt(np.maximum(energy - edge, 0) / ENERGY), absorption)
    knots = np.linspace(0, last, int(2 * last / np.pi) + 2)
    u = np.abs(k[:, None] / knots[1] - np.arange(-1, len(knots) + 1))
    basis = np.where(u < 1, 2 / 3 - u**2 + u**3 / 2, np.maximum(2 - u, 0) ** 3 / 6)
    phase = 2 * np.outer(np.arange(0, 1, 0.05), k)
    low = np.concatenate([np.cos(phase), np.sin(phase)]) * k**2
    left = np.vstack([low @ basis, 1e-3 * basis])
    right = np.concatenate([low @ values, 1e-3 * values])
    return k, (values - basis @ np.linalg.lstsq(left, right, rcond=None)[0]) / step


def cold():
    """Atoms with the quantum vibrations of a harmonic crystal at 10 K."""
    crystal = minimize(build_crystal("fcc", 3.603, elements="Cu"), potential).system
    return phonons(crystal, potential, supercell=(6, 6, 6)).thermal_supercells(
        10, count=20, seed=1
    )


def warm():
    """Molecular dynamics at 295 K."""
    crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 6))
    with MolecularDynamics(crystal, potential, timestep=0.002) as md:
        md.velocities(590, seed=1)
        md.run(2500, ensemble="nvt", temperature=295)
        for _ in range(40):
            md.run(150, ensemble="nvt", temperature=295)
            yield md.system


def fit(result, k, chi):
    """The energy of k = 0 of the measurement and the amplitude for which the computed
    transform is closest, and the part of the measured one that is left."""
    r = np.arange(*SHELLS, 0.03)
    low, high = WINDOW
    at = result.k
    inside = (at > low) & (at < high)
    window = np.where(inside, np.sin(np.pi * (at - low) / (high - low)) ** 2, 0) * at**2
    wave = np.exp(2j * np.outer(r, at))

    def transform(values):
        both = wave @ (window * values)
        return np.concatenate([both.real, both.imag])

    ours, best = transform(result.chi), (np.inf,)
    for shift in np.arange(-12, 12, 0.1):
        moved = np.interp(np.sqrt(np.maximum(at**2 + shift / ENERGY, 0)), k, chi)
        theirs = transform(moved)
        size = ours @ theirs / (ours @ ours)
        left = np.linalg.norm(theirs - size * ours) / np.linalg.norm(theirs)
        best = min(best, (left, shift, size, moved), key=lambda one: one[0])
    return best


if __name__ == "__main__":
    with plot.style():
        fig, axes = plot.figure("double", 110, nrows=2, ncols=2)
        for row, path, frames, name in zip(
            axes, sys.argv[1:3], (cold(), warm()), ("10 K", "295 K")
        ):
            result = EXAFS("Cu", cutoff=6.4).compute(frames)
            left, shift, size, chi = fit(result, *measured(path))
            alone = fit(replace(result, chi=result.single), *measured(path))[0]
            print(f"{name}: energy of k = 0 moved by {shift:.1f} eV, S0^2 {size:.2f}")
            print(f"left: {left:.2f}, with single scattering alone {alone:.2f}")
            curves = (("measured", chi, "k"), ("computed", size * result.chi, "C0"),
                      ("single scattering", size * result.single, "C1"))  # fmt: skip
            for label, values, color in curves:
                line = {"color": color, "label": label}
                line["ls"] = "--" if color == "C1" else "-"
                row[0].plot(result.k, result.k**2 * values, **line)
                spectrum = replace(result, chi=values).transform(2, (3.5, 15))
                row[1].plot(spectrum.r, np.abs(spectrum.chi_r), **line)
            inside = (result.k > 3) & (result.k < 15.5)
            most = 1.1 * np.abs(result.k**2 * chi)[inside].max()
            row[0].set(xlim=(3, 15.5), ylim=(-most, most))
            row[0].set_ylabel("k$^2$ χ(k) (Å$^{-2}$)")
            row[1].set(xlim=(0, 6), ylim=(0, None), ylabel="|χ(R)| (Å$^{-3}$)")
            row[1].set_title(name, loc="right")
        axes[1, 0].set_xlabel("k (1/Å)")
        axes[1, 1].set_xlabel("R (Å)")
        axes[0, 1].legend()
        plot.save(fig, sys.argv[3], formats=("png",))
