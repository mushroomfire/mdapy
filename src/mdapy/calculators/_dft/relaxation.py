# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The relaxation of the magnetic moments of a field that does not converge:
fields with the moment M_I of each atom held near a target t_I by a penalty
lambda (M_I - t_I)^2, whose field mu_I = 2 lambda (M_I - t_I) is -dE/dM_I of
the energy without it; the targets then move downhill, t <- M + eta mu, the
steps mixed by Anderson's method over the last few, until the largest field
is below a tolerance: there the field held is one of the free energy, and a
free field from its density converges. Hartree atomic units, moments in Bohr
magnetons."""

import numpy as np


class Targets:
    """The targets of the moments, step after step.

    Parameters
    ----------
    eta : float64
        The step along the fields, Bohr magnetons squared per hartree.
    history : int32
        The steps Anderson's mixing takes, 0 for the plain step.
    largest : float64
        The largest change of a target in one step, Bohr magnetons.
    """

    def __init__(self, eta: float, history: int = 6, largest: float = 0.5):
        self.eta, self.history, self.largest = float(eta), int(history), float(largest)
        self.__t, self.__g = [], []

    def next(
        self, targets: np.ndarray, moments: np.ndarray, fields: np.ndarray
    ) -> np.ndarray:
        """The next targets from the targets of a field, its moments and its
        fields (each (N,))."""
        t = np.asarray(targets, dtype=float)
        m = np.asarray(moments, dtype=float)
        step = np.clip(
            self.eta * np.asarray(fields, dtype=float), -self.largest, self.largest
        )
        if self.history < 1:
            return m + step
        # the residual of the map t -> M + eta mu; minimize |sum c_i g_i| with sum c_i = 1
        self.__t.append(t.copy())
        self.__g.append(m + step - t)
        del self.__t[: -self.history], self.__g[: -self.history]
        if len(self.__g) < 2:
            return m + step
        dg = np.array([b - a for a, b in zip(self.__g[:-1], self.__g[1:])]).T
        dt = np.array([b - a for a, b in zip(self.__t[:-1], self.__t[1:])]).T
        gamma = np.linalg.lstsq(dg, self.__g[-1], rcond=1e-8)[0]
        proposed = self.__t[-1] + self.__g[-1] - (dt + dg) @ gamma
        return self.__t[-1] + np.clip(
            proposed - self.__t[-1], -self.largest, self.largest
        )
