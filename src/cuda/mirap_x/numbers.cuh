// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The numbers of the equivariant layers: float or double, or for the gradient
// of a training Jet<Real, 1>, a number with its derivative along a direction
// of the atoms. In memory the values of Jets are one array and the derivatives
// another, each a matrix for a product. The kernels take
//
//   In<T>, Out<T>    where numbers T are read and written: pointers to T, or for
//                    Jets a pair of pointers used as one
//   Only<..>         the same where nothing else points there (__restrict__)
//   Plain<T>         the Real of T: the parameters and all constants, so that no
//                    product takes a derivative that is zero

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "calculators/mirap_gradient_terms.h"
#include "cuda/device.cuh"

namespace mdapy::calculators::training {

// what the kernels need of a Jet beyond mirap_gradient_terms.h; found by its type
template <class R, int N>
MDAPY_HD inline Jet<R, N> operator-(const Jet<R, N>& a) {
    return chain(-a.v, R(-1), a);
}
template <class R, int N>
MDAPY_HD inline Jet<R, N> operator*(real_of<Jet<R, N>> b, const Jet<R, N>& a) {
    return a * b;
}
template <class R, int N>
MDAPY_HD inline Jet<R, N> operator+(real_of<Jet<R, N>> b, const Jet<R, N>& a) {
    return a + b;
}
template <class R, int N>
MDAPY_HD inline Jet<R, N> operator-(real_of<Jet<R, N>> b, const Jet<R, N>& a) {
    return chain(b - a.v, R(-1), a);
}
template <class R, int N, class B>
MDAPY_HD inline Jet<R, N>& operator+=(Jet<R, N>& a, const B& b) {
    a = a + b;
    return a;
}
template <class R, int N, class B>
MDAPY_HD inline Jet<R, N>& operator-=(Jet<R, N>& a, const B& b) {
    a = a - b;
    return a;
}
template <class R, int N, class B>
MDAPY_HD inline Jet<R, N>& operator*=(Jet<R, N>& a, const B& b) {
    a = a * b;
    return a;
}
template <class R, int N>
MDAPY_HD inline Jet<R, N> operator/(real_of<Jet<R, N>> b, const Jet<R, N>& a) {
    const R y = b / a.v;
    return chain(y, -y / a.v, a);
}
template <class R, int N>
MDAPY_HD inline Jet<R, N> sqrt(const Jet<R, N>& a) {
    return root(a);
}

}  // namespace mdapy::calculators::training

namespace mdapy::cuda {

using calculators::training::Jet;
template <class T>
using Plain = calculators::training::real_of<T>;
template <class T>
constexpr bool kIsJet = !std::is_same_v<T, Plain<T>>;

// A place for a Jet: its value and its derivative.
template <class R>
struct JetPlace {
    R *v, *d;
    using Number = Jet<R, 1>;
    MDAPY_HD operator Number() const {  // NOLINT: read as a number
        Number x;
        x.v = *v;
        x.d[0] = *d;
        return x;
    }
    MDAPY_HD const JetPlace& operator=(const Number& x) const {
        *v = x.v;
        *d = x.d[0];
        return *this;
    }
    MDAPY_HD const JetPlace& operator+=(const Number& x) const {
        *v += x.v;
        *d += x.d[0];
        return *this;
    }
};

// Jets in memory, used as a pointer to them.
template <class R>
struct JetsIn {
    const R *v = nullptr, *d = nullptr;
    MDAPY_HD Jet<R, 1> operator[](std::int64_t k) const {
        Jet<R, 1> x;
        x.v = v[k];
        x.d[0] = d[k];
        return x;
    }
    MDAPY_HD JetsIn operator+(std::int64_t k) const { return {v + k, d + k}; }
    MDAPY_HD JetsIn operator-(std::int64_t k) const { return {v - k, d - k}; }
};
template <class R>
struct JetsOut {
    R *v = nullptr, *d = nullptr;
    MDAPY_HD JetPlace<R> operator[](std::int64_t k) const { return {v + k, d + k}; }
    MDAPY_HD JetsOut operator+(std::int64_t k) const { return {v + k, d + k}; }
    MDAPY_HD JetsOut operator-(std::int64_t k) const { return {v - k, d - k}; }
    MDAPY_HD operator JetsIn<R>() const { return {v, d}; }  // NOLINT: as T* to const T*
};

template <class T>
struct Places {
    using In = const T*;
    using Out = T*;
    using OnlyIn = const T* __restrict__;
    using OnlyOut = T* __restrict__;
};
template <class R>
struct Places<Jet<R, 1>> {
    using In = JetsIn<R>;
    using Out = JetsOut<R>;
    using OnlyIn = JetsIn<R>;
    using OnlyOut = JetsOut<R>;
};
template <class T>
using In = typename Places<T>::In;
template <class T>
using Out = typename Places<T>::Out;
template <class T>
using OnlyIn = typename Places<T>::OnlyIn;
template <class T>
using OnlyOut = typename Places<T>::OnlyOut;

template <class T>
__device__ __forceinline__ void add_atomic(T* p, T a) {
    atomicAdd(p, a);
}
template <class R>
__device__ __forceinline__ void add_atomic(JetsOut<R> p, const Jet<R, 1>& a) {
    atomicAdd(p.v, a.v);
    atomicAdd(p.d, a.d[0]);
}

template <class T>
__device__ __forceinline__ T shuffle_down(T a, int by) {
    if constexpr (kIsJet<T>) {
        a.v = MDAPY_SHUFFLE_DOWN(a.v, by);
        a.d[0] = MDAPY_SHUFFLE_DOWN(a.d[0], by);
        return a;
    } else {
        return MDAPY_SHUFFLE_DOWN(a, by);
    }
}
template <class T>
__device__ __forceinline__ T shuffle_from(T a, int lane) {
    if constexpr (kIsJet<T>) {
        a.v = MDAPY_SHUFFLE_FROM(a.v, lane);
        a.d[0] = MDAPY_SHUFFLE_FROM(a.d[0], lane);
        return a;
    } else {
        return MDAPY_SHUFFLE_FROM(a, lane);
    }
}

// Device memory of n numbers.
template <class T>
class Store {
public:
    void resize(std::size_t n) { data_.resize(n); }
    void zero() { data_.zero(); }
    void release() { Buffer<T>().swap(data_); }
    T* data() { return data_.data(); }
    std::size_t size() const { return data_.size(); }

private:
    Buffer<T> data_;
};
template <class R>
class Store<Jet<R, 1>> {
public:
    // Both or, where there is no memory for the second, none.
    void resize(std::size_t n) {
        try {
            v_.resize(n);
            d_.resize(n);
        } catch (const OutOfMemory&) {
            release();
            throw;
        }
    }
    void zero() {
        v_.zero();
        d_.zero();
    }
    void release() {
        Buffer<R>().swap(v_);
        Buffer<R>().swap(d_);
    }
    JetsOut<R> data() { return {v_.data(), d_.data()}; }
    std::size_t size() const { return v_.size(); }

private:
    Buffer<R> v_, d_;
};

// n numbers copied, or set to zero, on the device.
template <class R>
void copy_numbers(R* to, const R* from, std::size_t n) {
    if (n > 0) MDAPY_CUDA(cudaMemcpy(to, from, n * sizeof(R), cudaMemcpyDeviceToDevice));
}
template <class R>
void copy_numbers(JetsOut<R> to, JetsIn<R> from, std::size_t n) {
    copy_numbers(to.v, from.v, n);
    copy_numbers(to.d, from.d, n);
}
template <class R>
void zero_numbers(R* to, std::size_t n) {
    if (n > 0) MDAPY_CUDA(cudaMemset(to, 0, n * sizeof(R)));
}
template <class R>
void zero_numbers(JetsOut<R> to, std::size_t n) {
    zero_numbers(to.v, n);
    zero_numbers(to.d, n);
}

}  // namespace mdapy::cuda
