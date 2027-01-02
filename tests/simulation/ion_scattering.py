# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The scattering of two nuclei with the repulsion of Ziegler, Biersack and Littmark
in closed form and by quadrature, a reference for the flights of ions."""

import numpy as np

COULOMB = 14.399645  # eV Å
WEIGHTS = np.array([0.02817, 0.28022, 0.50986, 0.18175])
RATES = np.array([0.20162, 0.40290, 0.94229, 3.19980])


class Zbl:
    """The repulsion of two nuclei, zero with its force at the cutoff, where it was
    0.3 eV, but at most 4 Å."""

    def __init__(self, first, second):
        self.charge = first * second * COULOMB
        self.rates = RATES * (first**0.23 + second**0.23) / 0.46850
        low, high = 0.1, 4.0
        if self.raw(high)[0] < 0.3:
            for _ in range(60):
                middle = 0.5 * (low + high)
                low, high = (
                    (middle, high) if self.raw(middle)[0] > 0.3 else (low, middle)
                )
        self.cutoff = high
        self.ends = self.raw(high)

    def raw(self, r):
        r = np.asarray(r, float)
        terms = WEIGHTS * np.exp(-np.multiply.outer(r, self.rates))
        energy = self.charge * terms.sum(-1) / r
        return energy, energy / r + self.charge * (terms @ self.rates) / r

    def __call__(self, r):
        """The energy and the force."""
        energy, force = self.raw(r)
        here = np.asarray(r) < self.cutoff
        last, slope = self.ends
        return (
            np.where(here, energy - last + slope * (r - self.cutoff), 0.0),
            np.where(here, force - slope, 0.0),
        )

    def angle(self, energy, ratio, impact):
        """The angle in the centre of mass for an ion of this energy, the mass of the
        atom over its own, and the distance at which it would pass."""
        centre = energy * ratio / (1 + ratio)
        left, right = max(impact, 1e-7), self.cutoff
        for _ in range(70):
            middle = 0.5 * (left + right)
            inside = 1 - self(middle)[0] / centre - (impact / middle) ** 2 < 0
            left, right = (middle, right) if inside else (left, middle)
        x, w = np.polynomial.legendre.leggauss(80)
        s = 0.5 * (x + 1)
        r = right / (1 - s * s)
        root = np.sqrt(1 - self(r)[0] / centre - (impact / r) ** 2)
        return np.pi - 2 * impact / right * np.sum(w * s / root)

    def transfer(self, energy, ratio, impact):
        """The energy that the atom gets."""
        most = 4 * ratio / (1 + ratio) ** 2 * energy
        return most * np.sin(0.5 * self.angle(energy, ratio, impact)) ** 2

    def impact(self, energy, ratio, transfer):
        """The distance at which the atom gets an energy."""
        left, right = 0.0, self.cutoff
        for _ in range(50):
            middle = 0.5 * (left + right)
            far = self.transfer(energy, ratio, middle) < transfer
            left, right = (left, middle) if far else (middle, right)
        return right
