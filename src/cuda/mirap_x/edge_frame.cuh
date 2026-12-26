// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The frames of the edges: rotations R that take the direction of an edge to
// z, the kept rows of their Wigner matrices (EdgeShape), and backwards from
// the derivative by the tilt of the frame to that by the vector of the pair.
//
// R is the shortest rotation to z for e_z > -1/2, else that to -z and the half
// turn about x: smooth on each chart, along +z and -z too. The two differ by a
// turn about z, which the maps of the orders commute with.

#pragma once

#include <cstdint>

#include "cuda/mirap_x/edge_shape.h"
#include "cuda/mirap_x/numbers.cuh"
#include "cuda/portable.cuh"

namespace mdapy::cuda {

template <class T>
MDAPY_BOTH inline void edge_frame(T x, T y, T z, T (&R)[3][3]) {
    using R1 = Plain<T>;
    const R1 s = calculators::training::value_of(z) > R1(-0.5) ? R1(1) : R1(-1);
    const T k = R1(1) / (R1(1) + s * z);
    const T vx = s * y, vy = -s * x;
    R[0][0] = R1(1) - vy * vy * k;
    R[0][1] = vx * vy * k;
    R[0][2] = vy;
    R[1][0] = s * (vx * vy * k);
    R[1][1] = s * (R1(1) - vx * vx * k);
    R[1][2] = -s * vx;
    R[2][0] = -s * vy;
    R[2][1] = s * vx;
    R[2][2] = s * (R1(1) - (vx * vx + vy * vy) * k);
}

// D^l from D^(l-1) (last) and D^1 (one, rows and columns in the order y, z,
// x), by the recursion of Ivanic and Ruedenberg, J. Phys. Chem. 100, 6342
// (1996) and 102, 9099 (1998). Matrices of side width, m = 0 at the middle l.
template <class T>
MDAPY_BOTH inline void wigner_next(int l, const T (&one)[3][3], const T* last, T* next) {
    using R = Plain<T>;
    const int w0 = 2 * l - 1, w1 = 2 * l + 1;
    const auto D = [&](int a, int b) { return last[(a + l - 1) * w0 + (b + l - 1)]; };
    const auto P = [&](int i, int a, int b) {
        const T* r = one[i + 1];
        if (b == -l) return r[2] * D(a, 1 - l) + r[0] * D(a, l - 1);
        if (b == l) return r[2] * D(a, l - 1) - r[0] * D(a, 1 - l);
        return r[1] * D(a, b);
    };
    for (int m = -l; m <= l; ++m) {
        const int a = m < 0 ? -m : m;
        for (int n = -l; n <= l; ++n) {
            const R scale = R(1) / R(n == l || n == -l ? 2 * l * (2 * l - 1) : (l + n) * (l - n));
            T sum = 0;
            if (a < l) sum += sqrt(R((l + m) * (l - m)) * scale) * P(0, m, n);
            const R v = sqrt(R((l + a - 1) * (l + a)) * scale);
            if (m == 0) {
                sum -= R(0.5) * R(1.4142135623730951) * v * (P(1, 1, n) + P(-1, -1, n));
            } else if (m > 0) {
                T q = P(1, m - 1, n) * (m == 1 ? R(1.4142135623730951) : R(1));
                if (m != 1) q -= P(-1, 1 - m, n);
                sum += R(0.5) * v * q;
            } else {
                T q = P(-1, -m - 1, n) * (m == -1 ? R(1.4142135623730951) : R(1));
                if (m != -1) q += P(1, m + 1, n);
                sum += R(0.5) * v * q;
            }
            if (m != 0 && l - a - 1 > 0) {
                const R w = R(0.5) * sqrt(R((l - a - 1) * (l - a)) * scale);
                sum -= w * (m > 0 ? P(1, m + 1, n) + P(-1, -m - 1, n)
                                  : P(1, m - 1, n) - P(-1, 1 - m, n));
            }
            next[(m + l) * w1 + n + l] = sum;
        }
    }
}

// The kept rows of the Wigner matrices of the edges, d of ceil(edges / kGroup)
// groups.
template <class S, class T>
__global__ void edge_wigner(int edges, In<T> rij, Out<T> d) {
    for (int e = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); e < edges;
         e += static_cast<int>(gridDim.x * blockDim.x)) {
        const T x = rij[3 * e], y = rij[3 * e + 1], z = rij[3 * e + 2];
        const T s = Plain<T>(1) / sqrt(x * x + y * y + z * z);
        T R[3][3], one[3][3];
        edge_frame<T>(x * s, y * s, z * s, R);
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) one[a][b] = R[(a + 1) % 3][(b + 1) % 3];
        }
        const Out<T> out = d + static_cast<std::int64_t>(e / kGroup) * (S::kWigner * kGroup) + e % kGroup;
        constexpr int side = 2 * S::L + 1;
        T held[2][side * side];
        held[0][0] = T(1);
        out[0] = T(1);
        int at = 1, now = 0;
        for (int l = 1; l <= S::L; ++l) {
            if (l == 1) {
                for (int k = 0; k < 9; ++k) held[1][k] = one[k / 3][k % 3];
            } else {
                wigner_next<T>(l, one, held[now], held[now ^ 1]);
            }
            now ^= 1;
            const int keep = S::kept(l, S::Md), w = 2 * l + 1;
            for (int k = (l - keep) * w; k < (l + keep + 1) * w; ++k) {
                out[kGroup * at++] = held[now][k];
            }
        }
    }
}

// dE / d rij from the derivatives (edges, 2) by the tilts of the frames:
// q = (R de)_xy, and the first two rows of R are normal to the edge.
template <class T>
__global__ void edge_frame_reverse(int edges, const T* rij, const T* tilts, T* grij) {
    for (int e = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); e < edges;
         e += static_cast<int>(gridDim.x * blockDim.x)) {
        const T x = rij[3 * e], y = rij[3 * e + 1], z = rij[3 * e + 2];
        const T s = T(1) / sqrt(x * x + y * y + z * z);
        T R[3][3];
        edge_frame<T>(x * s, y * s, z * s, R);
        const T a = tilts[2 * e] * s, b = tilts[2 * e + 1] * s;
        for (int k = 0; k < 3; ++k) grij[3 * e + k] = a * R[0][k] + b * R[1][k];
    }
}

}  // namespace mdapy::cuda
