// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// MIRAP on the device: the passes of calculators/mirap.cpp, in the precision
// Real, the energies, forces and virials summed in double. The buffers of the
// atoms are mostly laid out with the atoms fastest, entry k of atom i at
// k * n + i, so that the threads of neighboring atoms read and write
// neighboring places. The vector of a pair is the difference of the
// positions in double, with the step of the cells, rounded to Real, formed
// again by each pass over the neighbor list:
//   descriptor: each atom the sums of its local descriptor from its pairs of
//     the list, held in registers (unrolled to bounds of the degree and of
//     the radial functions), and its angular pairs packed;
//   readout: each atom its features, the input of the fitting net, and back
//     from dE / d input the derivatives of the energy by its sums, by teams
//     of atoms that share their moments in shared memory (a thread for each
//     atom where they do not fit);
//   fitting net: a product over all atoms for each layer
//     (cuda/products.cuh);
//   angular: a group of lanes for each atom, the derivatives of its energy by
//     the vectors of its angular pairs, their sum and each at the place of
//     the reverse pair among the angular pairs of the neighbor;
//   forces: each atom over its pairs of the list, the radial and ZBL terms
//     of both ends, then the angular ones of its own and of the reverse
//     pairs at their places: its force and its virial, no atomics.
// The message layers: the pairs within their cutoff packed by the
// descriptor; the feature nets as products; the moments of each atom from
// its pairs and the features of the neighbors, a warp per atom; backwards,
// the derivatives by the vectors of the pairs (into tm, which the forces
// gather), and dE / dh of each atom gathered from the atoms whose moments it
// enters, no atomics. On many processes h goes to the ghosts and their dE / dh
// back to their atoms, between the steps of a computation (Mirap::step).
// The magnetic moments of the atoms: kernels of their own (Magnetic).
// The equivariant layers of MIRAP-X: cuda/mirap_x.cu, on pairs packed as those
// of the message layers, their derivatives gathered with the forces as theirs.
//
// The kernels in translation units by pass: cuda/mirap_descriptor.cu,
// cuda/mirap_forces.cu, cuda/mirap_message.cu and cuda/mirap_spin.cu; the
// class, the readouts of the local descriptor, the fitting net and the products
// in cuda/mirap_class.cuh. The class and the descriptor, the longest to compile,
// are a unit in each precision (mirap_double.cu, mirap_descriptor_double.cu).
// cuda/mirap_detail.cuh: what the units share.

#include "cuda/mirap_class.cuh"

namespace mdapy::cuda {

std::unique_ptr<Potential> make_mirap(const calculators::MirapModel& model, Precision precision,
                                      int team) {
    // Each precision in a unit of its own: Mirap<double> is that of
    // mirap_double.cu, and not to be named here.
    if (precision == Precision::Mixed) {
        return std::make_unique<Mirap<float>>(model, team);
    }
    return mirap_detail::make_mirap_double(model, team);
}

std::vector<std::string> mirap_generated_readouts(const calculators::MirapModel& model) {
    std::vector<std::string> names;
#if defined(MDAPY_MIRAP_READOUTS)
    if (!generated_launch()) return names;
    for (const mirap_readouts::Readout* g : generated_readouts(model)) {
        names.emplace_back(g != nullptr ? g->name : "");
    }
#else
    (void)model;
#endif
    return names;
}

}  // namespace mdapy::cuda
