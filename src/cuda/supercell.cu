// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The copies of the atoms of a box thinner than the cutoff and the skin, in
// which the potentials compute: the positions, the species and the moments of
// the atoms go to their copies, and the forces, the energies and the virials
// come back, the mean over the copies of each atom.

#include <stdexcept>

#include "cuda/atoms.cuh"
#include "cuda/neighbors.cuh"
#include "cuda/supercell.cuh"

namespace mdapy::cuda {

namespace {

// Copy c of the atom at place i of the box, from 0 to count - 1, is atom
// c n + i of the supercell for its caller; original gives that of each place
// there, null while the order is the caller's.
__device__ inline std::int64_t atom_at(const std::int32_t* original, std::int64_t p) {
    return original != nullptr ? original[p] : p;
}

// The position of each copy: that of its atom, moved by its copy of the box
// less the boxes of the supercell that the wrap at the last build moved it by.
__global__ void place_copies(std::int64_t total, std::int64_t n, int3 copies, Images<double> box,
                             const std::int32_t* original, const int3* images, const double4a* x,
                             double4a* out) {
    const std::int64_t p = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= total) return;
    const std::int64_t at = atom_at(original, p);
    const int c = static_cast<int>(at / n);
    const int3 m = images[p];
    const double s0 = c / (copies.y * copies.z) - static_cast<double>(m.x) * copies.x;
    const double s1 = (c / copies.z) % copies.y - static_cast<double>(m.y) * copies.y;
    const double s2 = c % copies.z - static_cast<double>(m.z) * copies.z;
    double4a a = x[at % n];
    a.x += s0 * box.h[0] + s1 * box.h[3] + s2 * box.h[6];
    a.y += s0 * box.h[1] + s1 * box.h[4] + s2 * box.h[7];
    a.z += s0 * box.h[2] + s1 * box.h[5] + s2 * box.h[8];
    out[p] = a;
}

__global__ void set_w(std::int64_t total, const std::int32_t* species, double4a* x) {
    const std::int64_t p = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p < total) x[p].w = static_cast<double>(species[p]);
}

// width values of each atom to its copies.
template <class T>
__global__ void to_copies(std::int64_t total, std::int64_t n, int width,
                          const std::int32_t* original, const T* in, T* out) {
    const std::int64_t p = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= total) return;
    const std::int64_t i = atom_at(original, p) % n;
    for (int k = 0; k < width; ++k) out[p * width + k] = in[i * width + k];
}

// The place of each atom of the supercell.
__global__ void find_places(std::int64_t total, const std::int32_t* original,
                            std::int32_t* places) {
    const std::int64_t p = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p < total) places[atom_at(original, p)] = static_cast<std::int32_t>(p);
}

// The mean over the copies of each of width values of each atom, in the order
// of the copies, so that it does not change from run to run. Value k of atom i
// of m is at i * width + k, or in columns at k * m + i.
__global__ void mean_of_copies(std::int64_t n, int count, int width, bool columns,
                               const std::int32_t* places, const double* in, double* out) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const std::int64_t total = n * count;
    for (int k = 0; k < width; ++k) {
        double sum = 0.0;
        for (int c = 0; c < count; ++c) {
            const std::int64_t p = places[c * n + i];
            sum += in[columns ? k * total + p : p * width + k];
        }
        out[columns ? k * n + i : i * width + k] = sum / count;
    }
}

}  // namespace

Supercell::Supercell(std::int64_t n, const int* copies, double cutoff, double skin)
    : impl_(std::make_unique<Impl>(n, copies, cutoff, skin)) {}

Supercell::~Supercell() = default;

Supercell::Impl::Impl(std::int64_t atoms_of_box, const int* times, double cutoff, double skin)
    : n(atoms_of_box),
      count(static_cast<std::int64_t>(times[0]) * times[1] * times[2]),
      copies{times[0], times[1], times[2]},
      atoms(n > 0 && times[0] > 0 && times[1] > 0 && times[2] > 0 &&
                    count <= static_cast<std::int64_t>(kIndexMask) / n
                ? n * count
                : throw std::invalid_argument("the GPU holds at most 134217727 atoms")),
      neighbors(cutoff, skin) {}

const std::int32_t* Supercell::Impl::original() const {
    const Atoms::Impl& a = atoms.impl();
    return a.original.size() == static_cast<std::size_t>(a.n) ? a.original.data() : nullptr;
}

void Supercell::Impl::check(const Atoms::Impl& a) const {
    if (a.n != n || a.owned >= 0) {
        throw std::logic_error("the supercell is not that of the atoms");
    }
}

std::int64_t Supercell::size() const { return impl_->n; }

Atoms& Supercell::atoms() { return impl_->atoms; }

Neighbors& Supercell::neighbors() { return impl_->neighbors; }

Box Supercell::box(const Box& box) const {
    Box out = box;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) out.h[3 * r + c] *= impl_->copies[r];
    }
    return out;
}

bool Supercell::update(Atoms& atoms, const Box& small) {
    Impl& s = *impl_;
    Atoms::Impl& a = atoms.impl();
    Atoms::Impl& b = s.atoms.impl();
    s.check(a);
    const Box large = box(small);
    const auto place = [&] {
        Images<double> h{};
        for (int k = 0; k < 9; ++k) h.h[k] = small.h[k];
        place_copies<<<blocks(b.n), kBlock>>>(
            b.n, s.n, make_int3(s.copies[0], s.copies[1], s.copies[2]), h, s.original(),
            b.images.data(), a.x.data(), b.x.data());
        MDAPY_LAUNCHED();
        ++b.version;
    };
    if (s.species_version != a.species_version) set_species(atoms);
    place();
    const bool stale = s.neighbors.stale(s.atoms, large);
    if (stale) {
        // the atoms into their box, as where the list is their own, and the
        // copies anew from there
        atoms.wrap(small.h, small.lo, small.pbc);
        b.images.zero();
        place();
        s.neighbors.build(s.atoms, large);
        s.places.resize(static_cast<std::size_t>(b.n));
        find_places<<<blocks(b.n), kBlock>>>(b.n, s.original(), s.places.data());
        MDAPY_LAUNCHED();
    }
    set_moments(atoms);
    return stale;
}

void Supercell::set_species(const Atoms& atoms) {
    Impl& s = *impl_;
    const Atoms::Impl& a = atoms.impl();
    Atoms::Impl& b = s.atoms.impl();
    s.check(a);
    to_copies<<<blocks(b.n), kBlock>>>(b.n, s.n, 1, s.original(), a.species.data(),
                                       b.species.data());
    MDAPY_LAUNCHED();
    set_w<<<blocks(b.n), kBlock>>>(b.n, b.species.data(), b.x.data());
    MDAPY_LAUNCHED();
    ++b.version;
    ++b.species_version;
    s.species_version = a.species_version;
}

void Supercell::set_moments(const Atoms& atoms) {
    Impl& s = *impl_;
    const Atoms::Impl& a = atoms.impl();
    Atoms::Impl& b = s.atoms.impl();
    s.check(a);
    if (a.spins.size() != static_cast<std::size_t>(3 * a.n)) return;  // none
    const auto size = static_cast<std::size_t>(b.n);
    b.spins.resize(3 * size);
    b.spin_sizes.resize(size);
    b.spin_rates.resize(size);
    to_copies<<<blocks(b.n), kBlock>>>(b.n, s.n, 3, s.original(), a.spins.data(),
                                       b.spins.data());
    to_copies<<<blocks(b.n), kBlock>>>(b.n, s.n, 1, s.original(), a.spin_sizes.data(),
                                       b.spin_sizes.data());
    to_copies<<<blocks(b.n), kBlock>>>(b.n, s.n, 1, s.original(), a.spin_rates.data(),
                                       b.spin_rates.data());
    MDAPY_LAUNCHED();
    if (a.spin_axes.size() != static_cast<std::size_t>(4 * a.n)) return;
    b.spin_axes.resize(4 * size);
    to_copies<<<blocks(b.n), kBlock>>>(b.n, s.n, 4, s.original(), a.spin_axes.data(),
                                       b.spin_axes.data());
    MDAPY_LAUNCHED();
    if (b.bond_list != a.bond_list) {  // between the atoms of each copy: all turn alike
        b.bond_list = a.bond_list;
        b.bonds_placed = false;
    }
}

void Supercell::fold(Atoms& atoms) const {
    const Impl& s = *impl_;
    Atoms::Impl& a = atoms.impl();
    const Atoms::Impl& b = s.atoms.impl();
    s.check(a);
    const int count = static_cast<int>(s.count);
    const auto size = static_cast<std::size_t>(a.n);
    a.forces.resize(3 * size);
    mean_of_copies<<<blocks(a.n), kBlock>>>(a.n, count, 3, false, s.places.data(),
                                            b.forces.data(), a.forces.data());
    MDAPY_LAUNCHED();
    if (b.has_energies) {
        a.energies.resize(size);
        mean_of_copies<<<blocks(a.n), kBlock>>>(a.n, count, 1, false, s.places.data(),
                                                b.energies.data(), a.energies.data());
        MDAPY_LAUNCHED();
    }
    if (b.has_virials) {
        a.virials.resize(9 * size);
        mean_of_copies<<<blocks(a.n), kBlock>>>(a.n, count, 9, true, s.places.data(),
                                                b.virials.data(), a.virials.data());
        MDAPY_LAUNCHED();
    }
    a.has_energies = b.has_energies;
    a.has_virials = b.has_virials;
    a.has_atomic_virials = b.has_atomic_virials;
}

void Supercell::fold_fields(Atoms& atoms) const {
    const Impl& s = *impl_;
    Atoms::Impl& a = atoms.impl();
    const Atoms::Impl& b = s.atoms.impl();
    s.check(a);
    if (b.spin_fields.size() != static_cast<std::size_t>(3 * b.n)) {
        throw std::logic_error("the fields of the moments were not computed");
    }
    a.spin_fields.resize(static_cast<std::size_t>(3 * a.n));
    mean_of_copies<<<blocks(a.n), kBlock>>>(a.n, static_cast<int>(s.count), 3, false,
                                            s.places.data(), b.spin_fields.data(),
                                            a.spin_fields.data());
    MDAPY_LAUNCHED();
}

}  // namespace mdapy::cuda
