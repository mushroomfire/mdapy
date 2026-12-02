# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The relaxation of the magnetic moments of a field that does not converge,
by proximal steps: a field with the moment M_I of each atom held near the
moment of the field before, t_I, by a penalty lambda (M_I - t_I)^2, which
minimizes E(M) + lambda |M - t|^2, a step downhill of 1/(2 lambda) taken
implicitly, stable along stiff directions whatever its length; at the held
field its field mu_I = 2 lambda (M_I - t_I) is -dE/dM_I of the energy without
it. A weaker hold takes longer steps along the soft directions but leaves the
held field closer to the free one, which wanders: the strength halves after a
held field that converges quickly and doubles after one that does not, which
is then made again from the density before. Hartree atomic units, moments in
Bohr magnetons."""


class Strengths:
    """The strength of the hold, held field after held field.

    Parameters
    ----------
    strength : float64
        The first, hartree per Bohr magneton squared.
    lowest, highest : float64
        Its bounds.
    quick : int32
        The steps of a held field after which it halves.
    """

    def __init__(self, strength: float, lowest: float, highest: float, quick: int = 40):
        self.strength = float(strength)
        self.lowest, self.highest, self.quick = (
            float(lowest),
            float(highest),
            int(quick),
        )

    def after(self, converged: bool, steps: int) -> float:
        """The next strength after a held field that converged (or not) in
        steps."""
        if not converged:
            self.strength = min(2.0 * self.strength, self.highest)
        elif steps <= self.quick:
            self.strength = max(0.5 * self.strength, self.lowest)
        return self.strength
