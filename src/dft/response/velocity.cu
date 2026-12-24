// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "dft/response/velocity.h"

namespace mdapy::dft {

std::vector<Complex> velocity_matrices(Hamiltonian& h, Blas& blas, const Complex* psi, const double* energies,
                                       int count) {
    const std::size_t n = h.plane_waves(), m = static_cast<std::size_t>(count);
    const int nn = static_cast<int>(n);
    std::vector<Complex> v(3 * m * m), c(m * m);
    DeviceArray<Complex> work(n * m), product(m * m);
    const Complex one = make_cuDoubleComplex(1.0, 0.0), zero = make_cuDoubleComplex(0.0, 0.0);
    // <n|work_m>, the rows n the fastest on the device
    auto between = [&](std::vector<Complex>& out) {
        blas.gemm(Op::C, Op::N, count, count, nn, one, psi, nn, work.data(), nn, zero, product.data(), count);
        product.download(out.data(), m * m);
    };
    std::vector<Complex> d(m * m);
    for (int a = 0; a < 3; ++a) {
        h.apply_velocity(psi, work.data(), count, a, energies);
        between(d);
        if (h.has_overlap()) {
            h.apply_dipole(psi, work.data(), count, a);
            between(c);
        }
        for (std::size_t j = 0; j < m; ++j)
            for (std::size_t i = 0; i < m; ++i) {
                Complex x = d[j * m + i];
                if (h.has_overlap()) {  // + i (e_i - e_j) C_ij
                    const double e = energies[i] - energies[j];
                    x = make_cuDoubleComplex(x.x - e * c[j * m + i].y, x.y + e * c[j * m + i].x);
                }
                v[(static_cast<std::size_t>(a) * m + i) * m + j] = x;
            }
    }
    return v;
}

void set_atom_dipoles(Hamiltonian& h, const std::vector<SpeciesAugmentation>& species, const std::vector<Atom>& atoms) {
    const std::vector<int>& blocks = h.atom_blocks();
    std::vector<double> dipoles;  // of each atom for x, then y and z, zero without augmentation
    for (std::size_t d = 0; d < 3; ++d)
        for (std::size_t i = 0; i < atoms.size(); ++i) {
            const auto& sp = species[static_cast<std::size_t>(atoms[i].species)];
            const std::size_t w = static_cast<std::size_t>(blocks[2 * i + 1]), size = w * w;
            if (sp.pairs() <= 0) {
                dipoles.insert(dipoles.end(), size, 0.0);
                continue;
            }
            if (sp.dipoles.size() != 3 * size)
                throw std::invalid_argument("the dipoles of the augmentation of each species");
            const auto first = sp.dipoles.begin() + static_cast<std::ptrdiff_t>(d * size);
            dipoles.insert(dipoles.end(), first, first + static_cast<std::ptrdiff_t>(size));
        }
    h.set_dipoles(dipoles);
}

}  // namespace mdapy::dft
