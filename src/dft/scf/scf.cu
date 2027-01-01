// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "dft/scf/scf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <cstdlib>
#include <mutex>
#include <random>
#include <thread>
#include <unordered_map>
#include <stdexcept>

#include "dft/core/device.h"
#include "dft/core/profile.h"
#include "dft/hamiltonian/gamma.h"
#include "dft/response/dielectric.h"
#include "dft/response/velocity.h"
#include "dft/response/phonon.h"
#include "dft/scf/augmentation.h"
#include "dft/scf/ions.h"
#include "dft/scf/operator_changes.h"
#include "dft/scf/pair_augmentation.h"
#include "dft/scf/potentials.h"
#include "dft/solver/davidson.h"
#include "dft/solver/davidson_single.h"

namespace mdapy::dft {

namespace {

constexpr int kThreads = 256;

unsigned blocks(std::size_t work) { return static_cast<unsigned>((work + kThreads - 1) / kThreads); }

__global__ void add_kernel(std::size_t n, const double* a, const double* b, double* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void difference_kernel(std::size_t n, const double* a, const double* b, double* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < n) out[i] = a[i] - b[i];
}

// out = d (v - c), d clamped at zero
__global__ void screened_kernel(std::size_t n, const double* d, const double* v, double c, double* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < n) out[i] = fmax(d[i], 0.0) * (v[i] - c);
}

__global__ void clamp_kernel(std::size_t n, double* x) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < n && x[i] < 0.0) x[i] = 0.0;
}

// out = |a - b|
__global__ void absolute_difference_kernel(std::size_t n, const double* a, const double* b, double* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < n) out[i] = fabs(a[i] - b[i]);
}

void copy_device(DeviceArray<double>& to, const DeviceArray<double>& from, std::size_t n) {
    to.resize(n);
    check_cuda(cudaMemcpy(to.data(), from.data(), n * sizeof(double), cudaMemcpyDeviceToDevice), "cudaMemcpy");
}

void copy_device(DeviceArray<Complex>& to, const Complex* from, std::size_t n) {
    to.resize(n);
    check_cuda(cudaMemcpy(to.data(), from, n * sizeof(Complex), cudaMemcpyDeviceToDevice), "cudaMemcpy");
}

// the (up, down) components of the density on the sphere (n each) to (total,
// magnetization), and back
__global__ void to_total_kernel(std::size_t n, const Complex* __restrict__ spins, Complex* __restrict__ total) {
    const std::size_t g = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (g >= n) return;
    const Complex up = spins[g], down = spins[n + g];
    total[g] = make_cuDoubleComplex(up.x + down.x, up.y + down.y);
    total[n + g] = make_cuDoubleComplex(up.x - down.x, up.y - down.y);
}

__global__ void to_spins_kernel(std::size_t n, const Complex* __restrict__ total, Complex* __restrict__ spins) {
    const std::size_t g = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (g >= n) return;
    const Complex t = total[g], m = total[n + g];
    spins[g] = make_cuDoubleComplex(0.5 * (t.x + m.x), 0.5 * (t.y + m.y));
    spins[n + g] = make_cuDoubleComplex(0.5 * (t.x - m.x), 0.5 * (t.y - m.y));
}

// out = |m| of the three functions of m
__global__ void length_kernel(std::size_t points, const double* __restrict__ m, double* __restrict__ out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points) return;
    const double x = m[i], y = m[points + i], z = m[2 * points + i];
    out[i] = ::sqrt(x * x + y * y + z * z);
}

// out = a + f b
__global__ void step_along_kernel(std::size_t n, const Complex* a, double f, const Complex* b, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < n) out[i] = make_cuDoubleComplex(a[i].x + f * b[i].x, a[i].y + f * b[i].y);
}

// out = a + f b of real values
__global__ void step_along_kernel(std::size_t n, const double* a, double f, const double* b, double* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < n) out[i] = a[i] + f * b[i];
}

// seconds between laps, the GPU finished
struct Clock {
    std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
    double lap() {
        check_cuda(cudaStreamSynchronize(cudaStreamPerThread), "cudaStreamSynchronize");
        const auto now = std::chrono::steady_clock::now();
        const double seconds = std::chrono::duration<double>(now - last).count();
        last = now;
        return seconds;
    }
};

// splitmix64: a counter to 64 random bits
__device__ unsigned long long mix64(unsigned long long z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// random bands decaying as 1 / (1 + |k+G|^2 / 2), real at Gamma (Im c_0 =
// 0), on the device: of each band its rows [first, first + rows) of the n
// plane waves, each value a function of the seed, the band and the plane
// wave alone, so that every process of a band group draws its own rows of
// the same bands; psi (rows, bands)
__global__ void random_bands_kernel(std::size_t rows, std::size_t n, std::size_t first, int bands,
                                    unsigned long long seed, bool gamma, const double* kinetic, Complex* psi) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= rows * static_cast<std::size_t>(bands)) return;
    const std::size_t b = i / rows, g = first + i % rows;
    const unsigned long long key = mix64(seed ^ mix64(b * n + g));
    const double scale = 1.0 / (1.0 + kinetic[g]), to = 2.0 / 9007199254740992.0;  // 53 bits to [-1, 1)
    const double re = static_cast<double>(mix64(2 * key) >> 11) * to - 1.0;
    const double im = static_cast<double>(mix64(2 * key + 1) >> 11) * to - 1.0;
    psi[i] = make_cuDoubleComplex(scale * re, gamma && g == 0 ? 0.0 : scale * im);
}

// A number uniform in [0, 1) from one draw of the engine: the value of
// std::uniform_real_distribution<double>(0, 1) of libstdc++, bit for bit,
// without the logarithms of long double that its generate_canonical takes at
// each call where the compiler does not fold them. The clang of ROCm does not:
// 80 to 100 ns a number instead of 4 on LUMI, 45 s of host time, the GPU idle,
// for the first bands of Cr2O3 (10 atoms, 455 k-points) of the ACWF set.
double uniform(std::mt19937_64& engine) {
    const double u = static_cast<double>(engine()) * 0x1p-64;
    return u < 1.0 ? u : std::nextafter(1.0, 0.0);
}

// Threads started once for a run, each running job(i) with its index i at
// every call of run, which returns when all are done; job must not throw.
// A thread keeps its default stream for the whole run: the runtime makes that
// stream at the first use in a thread and destroys it when the thread ends,
// and with HIP threads started anew at each step, twice a step, made and
// destroyed streams side by side with the plans of rocFFT, which then crashed
// now and then on LUMI.
class Crew {
public:
    explicit Crew(std::size_t size) {
        for (std::size_t i = 0; i < size; ++i) threads_.emplace_back([this, i] { serve(i); });
    }
    Crew(const Crew&) = delete;
    Crew& operator=(const Crew&) = delete;
    ~Crew() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        for (auto& t : threads_) t.join();
    }
    void run(const std::function<void(std::size_t)>& job) {
        std::unique_lock<std::mutex> lock(mutex_);
        job_ = &job;
        busy_ = threads_.size();
        ++round_;
        wake_.notify_all();
        done_.wait(lock, [this] { return busy_ == 0; });
        job_ = nullptr;
    }

private:
    void serve(std::size_t i) {
        std::size_t seen = 0;
        for (;;) {
            const std::function<void(std::size_t)>* job = nullptr;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock, [&] { return stop_ || round_ != seen; });
                if (stop_) return;
                seen = round_;
                job = job_;
            }
            (*job)(i);
            std::lock_guard<std::mutex> lock(mutex_);
            if (--busy_ == 0) done_.notify_one();
        }
    }
    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable wake_, done_;
    const std::function<void(std::size_t)>* job_ = nullptr;
    std::size_t busy_ = 0, round_ = 0;
    bool stop_ = false;
};

// random bands decaying as 1 / (1 + |k+G|^2 / 2); real at Gamma, Im c_0 = 0
std::vector<Complex> random_bands(const std::vector<double>& kinetic, int bands, unsigned long long seed,
                                  bool gamma) {
    std::mt19937_64 engine(seed);
    std::vector<Complex> psi(kinetic.size() * static_cast<std::size_t>(bands));
    for (int b = 0; b < bands; ++b)
        for (std::size_t g = 0; g < kinetic.size(); ++g) {
            const double scale = 1.0 / (1.0 + kinetic[g]);
            // in [-1, 1), as uniform_real_distribution<double>(-1, 1)
            const double re = uniform(engine) * 2.0 - 1.0, im = uniform(engine) * 2.0 - 1.0;
            psi[static_cast<std::size_t>(b) * kinetic.size() + g] =
                make_cuDoubleComplex(scale * re, gamma && g == 0 ? 0.0 : scale * im);
        }
    return psi;
}

// each coefficient of c times 1 + 0.05 r e^{i a}, r and a / 2 pi uniform in
// [0, 1), as Quantum ESPRESSO's 'atomic+random' starts its bands
void randomize(std::vector<Complex>& c, unsigned long long seed) {
    std::mt19937_64 engine(seed);
    for (auto& x : c) {
        const double r = 0.05 * uniform(engine), a = 6.28318530717958647692 * uniform(engine);
        const double re = 1.0 + r * std::cos(a), im = r * std::sin(a);
        x = make_cuDoubleComplex(x.x * re - x.y * im, x.x * im + x.y * re);
    }
}

// splitmix64's finalizer: a well mixed 64-bit number of x
__device__ inline std::uint64_t mix(std::uint64_t x) {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// of bands (rows, columns) each coefficient times 1 + 0.05 r e^{i a}, its row
// the plane wave first + row
__global__ void jitter_kernel(std::size_t rows, std::size_t first, int columns, unsigned long long seed, bool gamma,
                              Complex* bands) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= rows * static_cast<std::size_t>(columns)) return;
    const std::size_t j = i / rows, g = first + i % rows;
    const std::uint64_t a = mix(seed ^ mix((static_cast<std::uint64_t>(j) << 40) + g));
    const double r = 0.05 * static_cast<double>(a >> 11) * 0x1p-53;
    const double angle = 6.28318530717958647692 * static_cast<double>(mix(a) >> 11) * 0x1p-53;
    double s = 0.0, c = 0.0;
    sincos(angle, &s, &c);
    const double re = 1.0 + r * c, im = gamma && g == 0 ? 0.0 : r * s;
    const Complex x = bands[i];
    bands[i] = make_cuDoubleComplex(x.x * re - x.y * im, x.x * im + x.y * re);
}

// columns bands of the rows [first, first + rows) of the plane waves on the
// device, (rows, columns): each coefficient times 1 + 0.05 r e^{i a} as
// randomize, r and a / 2 pi of a hash of the seed, the column and the plane
// wave, the same whatever rows a process of a band group holds; with the real
// bands of Gamma the factor of the plane wave G = 0 real. On the device: on
// the host it took 1.5 s of the first step of silicon of 216 atoms at Gamma
// on an H100 (864 orbitals), the GPU idle
void jitter(Complex* bands, std::size_t rows, std::size_t first, int columns, unsigned long long seed, bool gamma) {
    const std::size_t total = rows * static_cast<std::size_t>(std::max(columns, 0));
    if (total == 0) return;
    jitter_kernel<<<blocks(total), kThreads>>>(rows, first, columns, seed, gamma, bands);
    check_cuda(cudaGetLastError(), "the random part of the first bands");
}

// (up, down) components on the sphere to (total, magnetization) and back
void to_total(std::vector<Complex>& c, std::size_t n) {
    for (std::size_t g = 0; g < n; ++g) {
        const Complex up = c[g], down = c[n + g];
        c[g] = make_cuDoubleComplex(up.x + down.x, up.y + down.y);
        c[n + g] = make_cuDoubleComplex(up.x - down.x, up.y - down.y);
    }
}

void to_spins(std::vector<Complex>& c, std::size_t n) {
    for (std::size_t g = 0; g < n; ++g) {
        const Complex total = c[g], m = c[n + g];
        c[g] = make_cuDoubleComplex(0.5 * (total.x + m.x), 0.5 * (total.y + m.y));
        c[n + g] = make_cuDoubleComplex(0.5 * (total.x - m.x), 0.5 * (total.y - m.y));
    }
}

// spinors of the functions phi (n, count) of each column: up along the axis
// (unit; z when zero) in the columns 2i, down in 2i + 1, of count 2 columns
// of 2n at most bands of them
std::vector<Complex> spinors(const std::vector<Complex>& phi, std::size_t n, int count, int bands,
                             const std::array<double, 3>& axis,
                             const std::vector<std::array<double, 3>>& axes = {}) {
    // up = (cos t/2, e^{i p} sin t/2), down = (-e^{-i p} sin t/2, cos t/2)
    // along the axis of each function (axes, where not zero) or the one axis
    auto spins_along = [](const std::array<double, 3>& a, Complex* up, Complex* down) {
        double theta = 0.0, phase = 0.0;
        const double size = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
        if (size > 0.0) {
            theta = std::acos(std::clamp(a[2] / size, -1.0, 1.0));
            phase = std::atan2(a[1], a[0]);
        }
        const double c = std::cos(0.5 * theta), s = std::sin(0.5 * theta);
        up[0] = make_cuDoubleComplex(c, 0.0);
        up[1] = make_cuDoubleComplex(s * std::cos(phase), s * std::sin(phase));
        down[0] = make_cuDoubleComplex(-s * std::cos(phase), s * std::sin(phase));
        down[1] = make_cuDoubleComplex(c, 0.0);
    };
    std::vector<Complex> out(2 * n * static_cast<std::size_t>(bands), make_cuDoubleComplex(0.0, 0.0));
    for (int b = 0; b < bands; ++b) {
        const std::size_t f = static_cast<std::size_t>(b / 2);
        if (static_cast<int>(f) >= count) break;
        Complex up[2], down[2];
        const bool own = f < axes.size() && (axes[f][0] != 0.0 || axes[f][1] != 0.0 || axes[f][2] != 0.0);
        spins_along(own ? axes[f] : axis, up, down);
        const Complex* spin = b % 2 == 0 ? up : down;
        for (int half = 0; half < 2; ++half)
            for (std::size_t g = 0; g < n; ++g) {
                const Complex x = phi[f * n + g], a = spin[half];
                out[(2 * static_cast<std::size_t>(b) + static_cast<std::size_t>(half)) * n + g] =
                    make_cuDoubleComplex(a.x * x.x - a.y * x.y, a.x * x.y + a.y * x.x);
            }
    }
    return out;
}

// the index of each Miller index of `to` in `from`, -1 where it is missing
std::vector<std::int64_t> match(const std::vector<Int3>& from, const std::vector<Int3>& to) {
    auto key = [](const Int3& m) {
        return (static_cast<std::int64_t>(m[0] + 4096) << 26) | (static_cast<std::int64_t>(m[1] + 4096) << 13) |
               static_cast<std::int64_t>(m[2] + 4096);
    };
    std::unordered_map<std::int64_t, std::int64_t> where;
    where.reserve(from.size());
    for (std::size_t i = 0; i < from.size(); ++i) where.emplace(key(from[i]), static_cast<std::int64_t>(i));
    std::vector<std::int64_t> out(to.size(), -1);
    for (std::size_t i = 0; i < to.size(); ++i) {
        const auto found = where.find(key(to[i]));
        if (found != where.end()) out[i] = found->second;
    }
    return out;
}

// column b of out (n, count) is column b of in (m, count) at the rows index,
// zero where the index is -1
__global__ void match_kernel(std::size_t n, std::size_t m, int count, const std::int64_t* index, const Complex* in,
                             Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n * count) return;
    const std::size_t b = i / n, g = i % n;
    const std::int64_t from = index[g];
    out[i] = from < 0 ? make_cuDoubleComplex(0.0, 0.0) : in[b * m + static_cast<std::size_t>(from)];
}

// the width of the projector functions of a species
int width_of(const SpeciesProjectors& s) {
    int w = 0;
    for (const int l : s.angular) w += 2 * l + 1;
    return w;
}

// the strengths of a species as a block (width, width), D_pq between the
// functions of one l and m
std::vector<double> species_block(const SpeciesProjectors& s) {
    const int w = width_of(s);
    std::vector<double> out(static_cast<std::size_t>(w) * w, 0.0);
    const int count = static_cast<int>(s.angular.size());
    std::vector<int> first(static_cast<std::size_t>(count));
    for (int p = 0, f = 0; p < count; f += 2 * s.angular[static_cast<std::size_t>(p)] + 1, ++p)
        first[static_cast<std::size_t>(p)] = f;
    for (int p = 0; p < count; ++p)
        for (int q = 0; q < count; ++q) {
            const int l = s.angular[static_cast<std::size_t>(p)];
            if (l != s.angular[static_cast<std::size_t>(q)]) continue;
            for (int m = 0; m < 2 * l + 1; ++m)
                out[static_cast<std::size_t>(first[static_cast<std::size_t>(p)] + m) * w +
                    (first[static_cast<std::size_t>(q)] + m)] = s.dij[static_cast<std::size_t>(p * count + q)];
        }
    return out;
}

// the packed pairs a <= b of a block of width w added to it, symmetric
void add_packed(const double* packed, int w, double* block) {
    int k = 0;
    for (int a = 0; a < w; ++a)
        for (int b = a; b < w; ++b, ++k) {
            block[a * w + b] += packed[k];
            if (b != a) block[b * w + a] += packed[k];
        }
}

// the displacement of an atom from p to q (fractions) in bohr, of the nearest images
Vec3 displacement(const Vec3& q, const Vec3& p, const Lattice& lattice) {
    Vec3 r{};
    for (std::size_t d = 0; d < 3; ++d) {
        const double f = q[d] - p[d] - std::round(q[d] - p[d]);
        for (std::size_t c = 0; c < 3; ++c) r[c] += f * lattice.a[d][c];
    }
    return r;
}

bool fits(const ScfState* state, const ScfInput& input, int spins, int bands) {
    if (state == nullptr || !state->valid || state->atoms != input.atoms.size() || state->spins != spins ||
        state->bands != bands || state->gamma != input.gamma || state->rank != input.rank ||
        state->ranks != input.ranks || state->kpoints.size() != input.kpoints.size())
        return false;
    for (std::size_t k = 0; k < input.kpoints.size(); ++k)
        for (std::size_t d = 0; d < 3; ++d)
            if (std::abs(state->kpoints[k][d] - input.kpoints[k][d]) > 1e-12) return false;
    // the bonds, the magnetization and the bands of the last run where its
    // atoms were are no start for atoms that are elsewhere
    const std::vector<Vec3>& last = state->past.front().positions;
    for (std::size_t i = 0; i < input.atoms.size(); ++i) {
        const Vec3 r = displacement(input.atoms[i].position, last[i], input.lattice);
        if (r[0] * r[0] + r[1] * r[1] + r[2] * r[2] > kFarthestRestart * kFarthestRestart) return false;
    }
    return true;
}

// Whether the bands of the last run are a better start of the exact exchange
// than those of a field of PBE at the atoms of now: the atoms moved by at most
// 0.03 angstrom, root mean square. The error of the last bands goes with the
// displacement, that of PBE's does not; a charged vacancy in 64 atoms of
// diamond took 5 exchanges against 7 after 0.003 angstrom, as many after 0.03
// and 0.1, two atoms of silicon 5 against 6 after 0.014 and 9 against 6 after 0.14.
bool near(const ScfState& state, const ScfInput& input) {
    constexpr double kFar = 0.03 / 0.529177210903;  // bohr
    const std::vector<Vec3>& last = state.past.front().positions;
    double sum = 0.0;
    for (std::size_t i = 0; i < input.atoms.size(); ++i) {
        const Vec3 r = displacement(input.atoms[i].position, last[i], input.lattice);
        sum += r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    }
    return sum <= kFar * kFar * static_cast<double>(input.atoms.size());
}

}  // namespace

// the first kinetic energy density of a meta-GGA, Thomas and Fermi's of the
// density as Quantum ESPRESSO starts it: (3/10) (3 pi^2)^(2/3) |n|^(5/3), of
// each spin that of the density 2 n_s halved
__global__ void thomas_fermi_kernel(std::size_t points, int spins, const double* rho, double* tau) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points) return;
    const double c = 0.3 * ::cbrt(9.0 * 3.14159265358979323846 * 3.14159265358979323846 *
                                  3.14159265358979323846 * 3.14159265358979323846);  // (3/10)(3 pi^2)^(2/3)
    for (int s = 0; s < spins; ++s) {
        const double n = fabs(rho[static_cast<std::size_t>(s) * points + i]) * spins;
        tau[static_cast<std::size_t>(s) * points + i] = c * n * ::cbrt(n * n) / spins;
    }
}

std::array<double, 2> extrapolation_coefficients(const std::vector<Vec3>& before_last, const std::vector<Vec3>& last,
                                                 const std::vector<Vec3>& now, const std::vector<Vec3>& next,
                                                 const Lattice& lattice) {
    const std::size_t n = now.size();
    if (before_last.size() != n || last.size() != n || next.size() != n)
        throw std::invalid_argument("the positions of the same atoms");
    const auto move = [&](const Vec3& q, const Vec3& p) { return displacement(q, p, lattice); };
    double aa = 0.0, ab = 0.0, bb = 0.0, ac = 0.0, bc = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const Vec3 a = move(now[i], last[i]), b = move(last[i], before_last[i]), c = move(next[i], now[i]);
        for (std::size_t d = 0; d < 3; ++d) {
            aa += a[d] * a[d];
            ab += a[d] * b[d];
            bb += b[d] * b[d];
            ac += a[d] * c[d];
            bc += b[d] * c[d];
        }
    }
    const double det = aa * bb - ab * ab;
    if (!(det > 1e-8 * aa * bb)) return {1.0, 0.0};
    return {(ac * bb - bc * ab) / det, (aa * bc - ab * ac) / det};
}

namespace {

// The run itself; keep, the memory of the pool in use at the end of its last
// step, which the next run of a like cell will want again.
ScfResult run(const ScfInput& input, const ScfOptions& options, ScfState* state, std::size_t& keep) {
    const std::size_t points =
        static_cast<std::size_t>(input.grid[0]) * input.grid[1] * input.grid[2];
    const std::size_t nk = input.kpoints.size();
    const int nb = options.bands, ns = options.spins;
    if (ns != 1 && ns != 2 && ns != 4) throw std::invalid_argument("one, two or four spins");
    // noncollinear: one set of bands of spinors at each k-point, and the
    // density and the potentials of four functions, (n, m) and (V, B)
    const bool nc = ns == 4;
    const bool meta = xc::meta(options.functional);  // r2SCAN: of the kinetic energy densities too
    // HSE06: the exact exchange of the bands of the run; or of bands that are
    // held, no part of the field
    const bool with_held = input.held_exchange.any();
    const bool hybrid = xc::hybrid(options.functional) && !with_held;
    if (xc::thermal_functional(options.functional)) {  // a free energy of exchange and correlation
        if (options.smearing != Smearing::FermiDirac || !(options.sigma > 0.0))
            throw std::invalid_argument("a functional of the electron temperature takes the occupations of Fermi and "
                                        "Dirac, of a positive width");
        if (input.onecenter || std::any_of(input.paw.begin(), input.paw.end(), [](const auto& x) { return x.mesh > 0; }))
            throw std::invalid_argument("a functional of the electron temperature takes no PAW dataset yet");
    }
    const std::size_t spins = nc ? 1 : static_cast<std::size_t>(ns), parts = static_cast<std::size_t>(ns);
    const std::size_t bands = static_cast<std::size_t>(nb);
    if (nk == 0 || input.weights.size() != nk) throw std::invalid_argument("k-points and their weights");
    if (input.density.size() != parts * points) throw std::invalid_argument("rho_in of each spin on the grid");
    if (nb < 1) throw std::invalid_argument("at least one band");
    if (input.ranks < 1 || input.rank < 0 || input.rank >= input.ranks || (input.ranks > 1 && !input.allreduce))
        throw std::invalid_argument("a pool of the pools, and their sum");
    // the pairs (s, k) of this pool, and the k-points with any of them
    auto mine = [&](std::size_t s, std::size_t k) {
        return static_cast<int>((s * nk + k) % static_cast<std::size_t>(input.ranks)) == input.rank;
    };
    auto any_mine = [&](std::size_t k) { return mine(0, k) || (ns == 2 && mine(1, k)); };
    auto sum = [&](double* x, std::size_t count) {
        if (input.ranks > 1 && count > 0) input.allreduce(x, count);
    };
    if (options.max_iterations < 1) throw std::invalid_argument("max_iterations must be positive");
    if (options.fixed_magnetization && (ns != 2 || options.phonon || options.dielectric))
        throw std::invalid_argument("a fixed total moment takes collinear spins, without the response");
    const bool excited = !options.followed.empty();
    if (excited && (!options.fixed_magnetization || options.smearing != Smearing::Fixed || nk != 1 ||
                    input.symmetry.any()))
        throw std::invalid_argument("an excited state takes fixed occupations and a fixed total moment at one "
                                    "k-point, without the symmetry of the crystal");
    const double f_max = ns == 1 ? 2.0 : 1.0;
    const Lattice* basis = input.has_basis ? &input.basis : nullptr;
    Clock clock;
    // the bands on the smooth grid, the density and the potentials on the
    // dense one; the smooth sphere is the start of the dense one
    const Int3 smooth = input.smooth_grid[0] > 0 ? input.smooth_grid : input.grid;
    const bool two_grids = smooth != input.grid;
    const std::size_t points_s = static_cast<std::size_t>(smooth[0]) * smooth[1] * smooth[2];
    Hamiltonian h(input.lattice, smooth, input.cutoff, input.species, input.atoms, basis, input.kernels);
    if (input.gamma) {
        const Vec3& k = input.kpoints.front();
        if (nk != 1 || k[0] != 0.0 || k[1] != 0.0 || k[2] != 0.0)
            throw std::invalid_argument("real bands take the one k-point Gamma");
        h.set_gamma(true);
    }
    h.set_spinor(nc);
    const bool spiral = options.spiral[0] != 0.0 || options.spiral[1] != 0.0 || options.spiral[2] != 0.0;
    if (spiral) {
        if (!nc) throw std::invalid_argument("a spin spiral of noncollinear spinors");
        if (hybrid) throw std::invalid_argument("a spin spiral with a hybrid functional");
        if (!input.hubbard_function.empty()) throw std::invalid_argument("a spin spiral with DFT+U");
        if (options.mixed_precision) throw std::invalid_argument("a spin spiral in mixed precision");
        if (meta) throw std::invalid_argument("a spin spiral with a meta-GGA");
        if (input.symmetry.any()) throw std::invalid_argument("a spin spiral without the symmetry of the crystal");
        if (options.phonon || options.dielectric) throw std::invalid_argument("the response of a spin spiral");
        h.set_spiral(options.spiral, options.spiral_centred);
    } else if (options.spiral_flat) {
        throw std::invalid_argument("k and -k as one of a flat spin spiral");
    }
    if (!options.spin_couplings.empty()) {
        if (!nc || h.spin_orbit() || h.split())
            throw std::invalid_argument("spin_couplings of whole spinors without spin-orbit coupling");
        const std::vector<int>& blocks = h.atom_blocks();
        if (options.spin_couplings.size() != input.species.size() || blocks.size() != 2 * input.atoms.size())
            throw std::invalid_argument("spin_couplings of every species");
        for (std::size_t a = 0; a < input.atoms.size(); ++a) {
            const std::size_t width = static_cast<std::size_t>(blocks[2 * a + 1]);
            if (options.spin_couplings[static_cast<std::size_t>(input.atoms[a].species)].size() != 3 * width * width)
                throw std::invalid_argument("spin_couplings (3, w, w) of the projector columns of each species");
        }
    }
    // of a spiral its Cartesian wave vector, for the covariant gradients of GGA
    Vec3 spiral_cartesian{};
    if (spiral)
        for (std::size_t d = 0; d < 3; ++d)
            for (std::size_t i = 0; i < 3; ++i) spiral_cartesian[d] += options.spiral[i] * input.lattice.b[i][d];
    // the potentials of up and down; noncollinear along m (compute_noncollinear)
    const int pot_spins = nc ? 2 : ns;
    const double* axis = input.spin_axis[0] != 0.0 || input.spin_axis[1] != 0.0 || input.spin_axis[2] != 0.0
                             ? input.spin_axis.data()
                             : nullptr;
    // GGA of noncollinear spins takes the multi-collinear gradient
    // correction of exchange, but with spin-orbit coupling and moments that
    // start parallel: m turns off their axis, and the gradient correction
    // takes a smooth signed size of m about it (xc::smooth_signed_size,
    // Potentials::compute_noncollinear, OneCenter::set_axis), where QE's sign
    // |m| would jump by 2 |m_perp| as m . axis changes sign
    const int terms = nc && axis != nullptr && h.spin_orbit() ? xc::kSmoothTerms : -1;
    Potentials pot(input.lattice, input.grid, input.density_cutoff, options.functional, pot_spins,
                   options.xc_threshold, basis, input.kernels);
    pot.set_spiral(spiral_cartesian);
    pot.set_temperature(options.smearing == Smearing::FermiDirac ? options.sigma : 0.0);
    if (input.dipole_axis >= 0)
        pot.set_dipole(input.dipole_axis, input.dipole_start, input.dipole_width, input.dipole_ions);
    if (!input.constraint_targets.empty())
        pot.set_constraint(input.sphere_offsets, input.sphere_points, input.sphere_weights, input.constraint_targets,
                           input.constraint_multipliers, input.constraint_strength);
    std::unique_ptr<Potentials> pot_s;
    std::size_t ng_s = 0;
    if (two_grids) {
        pot_s = std::make_unique<Potentials>(input.lattice, smooth, 4.0 * input.cutoff, options.functional,
                                             pot_spins, options.xc_threshold, basis, input.kernels);
        pot_s->set_spiral(spiral_cartesian);
        ng_s = pot_s->sphere().size();
        if (ng_s > pot.sphere().size()) throw std::invalid_argument("the dense grid is smaller than the smooth one");
        for (std::size_t g = 0; g < ng_s; ++g)
            if (pot_s->sphere().miller[g] != pot.sphere().miller[g])
                throw std::logic_error("the smooth sphere is not the start of the dense one");
    }
    // the functions of the potential of the bands: V, and of spinors B too
    const std::size_t vparts = nc ? 4 : 1;
    DeviceArray<Complex> smooth_g(two_grids ? parts * ng_s : 0);
    DeviceArray<double> veff_s(two_grids ? vparts * points_s : 0), rho_s(two_grids ? parts * points_s : 0);
    DeviceArray<Complex> veff_dense_g(two_grids ? vparts * pot.sphere().size() : 0),
        veff_smooth_g(two_grids ? vparts * ng_s : 0);
    // V on the dense grid to the Hamiltonian, through the smooth sphere with two
    auto set_potential = [&](const DeviceArray<double>& v) {
        if (!two_grids) {
            h.set_potential(v.data());
            return;
        }
        const int c = static_cast<int>(vparts);
        pot.to_sphere(v.data(), veff_dense_g.data(), c);
        const std::size_t ng_d = pot.sphere().size();
        for (std::size_t i = 0; i < vparts; ++i)
            check_cuda(cudaMemcpy(veff_smooth_g.data() + i * ng_s, veff_dense_g.data() + i * ng_d,
                                  ng_s * sizeof(Complex), cudaMemcpyDeviceToDevice),
                       "cudaMemcpy");
        pot_s->from_sphere(veff_smooth_g.data(), veff_s.data(), c);
        h.set_potential(veff_s.data());
    };
    // V_loc and rho_core of the atoms on the grid
    const std::size_t ng = pot.sphere().size();
    Ions ions(input.lattice, pot.sphere(), input.atoms, static_cast<int>(input.species.size()),
              input.local_factors, input.core_factors);
    DeviceArray<Complex> components(parts * ng);
    DeviceArray<double> local(points);
    ions.local_components(components.data());
    pot.from_sphere(components.data(), local.data(), 1);
    if (!input.local_slopes.empty()) ions.set_slopes(input.local_slopes, input.core_slopes);
    if (!input.atom_factors.empty()) ions.set_atom_factors(input.atom_factors);
    if (!input.atom_slopes.empty()) ions.set_atom_slopes(input.atom_slopes);
    if (ions.has_core()) {
        DeviceArray<double> core(points);
        ions.core_components(components.data());
        pot.from_sphere(components.data(), core.data(), 1);
        std::vector<double> host(points);
        core.download(host.data(), points);
        pot.set_core(host.data());
    }
    if (meta && !input.core_tau_factors.empty()) {
        ions.set_core_tau(input.core_tau_factors, input.core_tau_slopes);
        DeviceArray<double> core(points);
        ions.core_tau_components(components.data());
        pot.from_sphere(components.data(), core.data(), 1);
        std::vector<double> host(points);
        core.download(host.data(), points);
        pot.set_core_tau(host.data());
    }
    // V_tau(G) averaged over the spins, what tau of the cores is in
    auto mean_vtau = [&](const DeviceArray<double>& of) {
        pot.to_sphere(of.data(), components.data(), static_cast<int>(spins));
        std::vector<Complex> v(spins * ng);
        components.download(v.data(), v.size());
        if (spins == 2)
            for (std::size_t g = 0; g < ng; ++g)
                v[g] = make_cuDoubleComplex(0.5 * (v[g].x + v[ng + g].x), 0.5 * (v[g].y + v[ng + g].y));
        v.resize(ng);
        return v;
    };
    // ultrasoft species: their augmentation, the overlaps and the strengths of
    // the bare D for each atom
    std::vector<SpeciesAugmentation> augmented = input.augmentation;
    augmented.resize(input.species.size());
    // DFT+U: the block of the pseudo-orbital of each Hubbard atom, where it
    // starts among the projector functions of the atom, its l and U; of an
    // ultrasoft or PAW species its first function, so that the pairs of the
    // projectors follow those of the orbital in becsum
    struct HubbardBlock {
        std::size_t atom;
        int first, l;
        double u;
    };
    std::vector<HubbardBlock> hubbard_blocks;
    std::vector<int> hubbard_width(input.atoms.size(), 0);  // of each atom, the functions of its orbital first
    if (!input.hubbard_function.empty()) {
        if (input.hubbard_function.size() != input.species.size() || input.hubbard_u.size() != input.species.size())
            throw std::invalid_argument("a Hubbard function and U of every species");
        for (std::size_t i = 0; i < input.atoms.size(); ++i) {
            const auto sp = static_cast<std::size_t>(input.atoms[i].species);
            const int f = input.hubbard_function[sp];
            if (f < 0) continue;
            const auto& s = input.species[sp];
            if (f >= static_cast<int>(s.angular.size())) throw std::invalid_argument("the Hubbard function of a species");
            if (augmented[sp].pairs() > 0 && f != 0)
                throw std::invalid_argument("the Hubbard orbital of an ultrasoft or PAW species is its first function");
            int first = 0;
            for (int q = 0; q < f; ++q) first += 2 * s.angular[static_cast<std::size_t>(q)] + 1;
            const int l = s.angular[static_cast<std::size_t>(f)];
            hubbard_blocks.push_back({i, first, l, input.hubbard_u[sp]});
            if (f == 0) hubbard_width[i] = 2 * l + 1;
        }
    }
    // becsum holds the pairs of every atom, those of norm-conserving ones too,
    // of an atom whose orbital comes first those of its projectors after the
    // rows of the orbital: where those of the projectors of each atom start
    std::vector<std::size_t> atom_starts;
    std::size_t becsum_size = 0;
    for (std::size_t i = 0; i < input.atoms.size(); ++i) {
        const int w = width_of(input.species[static_cast<std::size_t>(input.atoms[i].species)]);
        const int mh = hubbard_width[i];
        atom_starts.push_back(becsum_size + static_cast<std::size_t>(mh * w - mh * (mh - 1) / 2));
        becsum_size += static_cast<std::size_t>(w) * (w + 1) / 2;
    }
    Augmentation aug(input.lattice, pot.sphere(), input.atoms, augmented, input.kernels, atom_starts, becsum_size);
    const bool ultrasoft = aug.any();
    const bool hubbard = !hubbard_blocks.empty();
    std::vector<double> bare;  // the blocks of D0 of the atoms
    std::vector<std::size_t> pair_offsets, block_offsets;  // of the packed pairs and of the blocks of each atom
    std::vector<double> overlaps;                          // the blocks of q of the atoms, ultrasoft
    if (ultrasoft || hubbard) {
        std::size_t offset = 0;
        for (std::size_t i = 0; i < input.atoms.size(); ++i) {
            const Atom& atom = input.atoms[i];
            const auto& sp = input.species[static_cast<std::size_t>(atom.species)];
            const int w = width_of(sp);
            const auto block = species_block(sp);
            bare.insert(bare.end(), block.begin(), block.end());
            std::vector<double> q(static_cast<std::size_t>(w) * w, 0.0);
            const auto& sa = augmented[static_cast<std::size_t>(atom.species)];
            if (sa.pairs() > 0) {
                // the projectors after the orbital of DFT+U, which q leaves out
                const int mh = hubbard_width[i], k = w - mh;
                if (sa.functions != k) throw std::invalid_argument("the augmentation and the projectors of a species disagree");
                const auto packed = aug.overlaps(atom.species);
                std::vector<double> qk(static_cast<std::size_t>(k) * k, 0.0);
                add_packed(packed.data(), k, qk.data());
                for (int a = 0; a < k; ++a)
                    for (int b = 0; b < k; ++b)
                        q[static_cast<std::size_t>(mh + a) * w + static_cast<std::size_t>(mh + b)] =
                            qk[static_cast<std::size_t>(a) * k + static_cast<std::size_t>(b)];
            }
            overlaps.insert(overlaps.end(), q.begin(), q.end());
            block_offsets.push_back(bare.size() - block.size());
            pair_offsets.push_back(offset);
            offset += static_cast<std::size_t>(w) * (w + 1) / 2;
        }
        pair_offsets.push_back(offset);
        if (ultrasoft) h.set_overlaps(overlaps);
    }
    // DFT+U with an overlap: the projector columns of the Hubbard orbitals,
    // which then hold S phi
    std::vector<int> hubbard_columns, hubbard_column_atoms;
    if (ultrasoft && !hubbard_blocks.empty()) {
        std::vector<int> first_column(input.atoms.size(), 0);
        int column = 0;
        for (std::size_t i = 0; i < input.atoms.size(); ++i) {
            first_column[i] = column;
            column += width_of(input.species[static_cast<std::size_t>(input.atoms[i].species)]);
        }
        for (const auto& b : hubbard_blocks)
            for (int x = 0; x < 2 * b.l + 1; ++x) {
                hubbard_columns.push_back(first_column[b.atom] + b.first + x);
                hubbard_column_atoms.push_back(static_cast<int>(b.atom));
            }
        h.set_hubbard_columns(hubbard_columns, hubbard_column_atoms);
    }
    const BandGroup group(input.group_rank, input.group_size, input.group_sum, input.group_exchange,
                          input.group_gather, input.group_barrier, input.group_device, input.group_nccl);
    // what does not depend on the bands of a pool, the same on every process
    // (the augmentation, its strengths, forces and strain, the one-center
    // terms): process share_rank of share_ranks, this pool and its place in
    // its band group, takes a part, and the sums over the pools and the group
    // make the whole, each element non-zero on one process alone
    const int share_rank = input.rank * group.size() + group.rank(), share_ranks = input.ranks * group.size();
    auto share_sum = [&](double* x, std::size_t count) {
        sum(x, count);
        if (group.shared() && count > 0) group.sum_host(x, count);
    };
    // the strengths of each spin: D0 + Omega sum_G conj(V_s(G)) Q(G) of a potential;
    // of spinors those of n, x, y, z: D0 + int V Q and int B_a Q
    const std::size_t sets = nc ? 4 : spins;
    std::vector<std::vector<double>> strengths(sets);
    DeviceArray<Complex> veff_g(ng);
    DeviceArray<double> veff_r(ultrasoft ? points : 0);
    auto potential_of = [&](std::size_t s, const DeviceArray<double>& v) {
        add_kernel<<<blocks(points), kThreads>>>(points, local.data(), v.data() + s * points, veff_r.data());
        check_cuda(cudaGetLastError(), "the effective potential");
        pot.to_sphere(veff_r.data(), veff_g.data(), 1);
    };
    // of spinors the function c of v on the sphere: V with the local part, or B_c
    auto spinor_potential_of = [&](std::size_t c, const DeviceArray<double>& v) {
        if (c == 0) {
            potential_of(0, v);
            return;
        }
        pot.to_sphere(v.data() + c * points, veff_g.data(), 1);
    };
    auto update_strengths = [&](const DeviceArray<double>& v) {
        if (!ultrasoft) {
            // of spinors D0 for n alone, which with spin-orbit the
            // Hamiltonian adds itself
            if (hubbard)
                for (std::size_t s = 0; s < sets; ++s)
                    strengths[s] = nc && (s > 0 || h.spin_orbit()) ? std::vector<double>(bare.size(), 0.0) : bare;
            return;
        }
        for (std::size_t s = 0; s < sets; ++s) {
            if (nc)
                spinor_potential_of(s, v);
            else
                potential_of(s, v);
            auto packed = aug.strengths(veff_g.data(), share_rank, share_ranks);  // a part of G each
            share_sum(packed.data(), packed.size());
            // with spin-orbit the Hamiltonian adds D0 on spinors itself
            strengths[s] = nc && (s > 0 || h.spin_orbit()) ? std::vector<double>(bare.size(), 0.0) : bare;
            std::size_t at = 0;
            for (std::size_t i = 0; i < input.atoms.size(); ++i) {
                const int w = width_of(input.species[static_cast<std::size_t>(input.atoms[i].species)]);
                const std::size_t first = pair_offsets[i];
                if (pair_offsets[i + 1] > first && first < packed.size())
                    add_packed(packed.data() + first, w, strengths[s].data() + at);
                at += static_cast<std::size_t>(w) * w;
            }
        }
    };
    // DFT+U of spinors: W = U (1/2 - N) of each Hubbard atom on its orbitals
    // of both spins, added to D on spinors
    std::vector<SpinorBlock> hubbard_spinors;
    // the strengths of the bands of spin s into a Hamiltonian; of spinors all four
    auto set_strengths_of = [&](Hamiltonian& hh, std::size_t s) {
        if (nc)
            hh.set_spinor_strengths(strengths, hubbard_spinors);
        else
            hh.set_strengths(strengths[s]);
    };
    std::vector<std::vector<double>> becsum(sets);
    // the same on the device, during the density: of spinors the four in one
    std::vector<DeviceArray<double>> becsum_d(spins);
    // DFT+U from occupations (spins, pairs) as becsum holds them, n of a spin
    // channel their half with one channel: E_U = sum (U/2) Tr[n (1 - n)]; with
    // add, v = U (1/2 - n) into the strengths of each spin; vn = sum Tr[v n]
    const double channels = ns == 2 ? 1.0 : 2.0;
    auto hubbard_occupation = [&](const std::vector<double>& occ, const HubbardBlock& b, int x, int y) {
        const int w = width_of(input.species[static_cast<std::size_t>(input.atoms[b.atom].species)]);
        const int i = b.first + std::min(x, y), j = b.first + std::max(x, y);
        const std::size_t k = static_cast<std::size_t>(i) * static_cast<std::size_t>(w) -
                              static_cast<std::size_t>(i) * static_cast<std::size_t>(i - 1) / 2 +
                              static_cast<std::size_t>(j - i);
        return occ[pair_offsets[b.atom] + k] * (x == y ? 1.0 : 0.5) / channels;
    };
    // Of spinors the occupations of the orbitals are complex: becsum holds
    // the real parts of (n, x, y, z), and the imaginary parts of the pairs x
    // < y of each block, twice as becsum holds the real ones, come apart, (n,
    // x, y, z) of each block in turn; those of the input are mixed along with
    // becsum_in
    std::vector<std::size_t> imaginary_offsets;
    std::size_t imaginary_size = 0;
    for (const auto& b : hubbard_blocks) {
        imaginary_offsets.push_back(imaginary_size);
        const std::size_t d = static_cast<std::size_t>(2 * b.l + 1);
        if (nc) imaginary_size += 4 * d * (d - 1) / 2;
    }
    std::vector<double> imaginary_in(imaginary_size, 0.0), imaginary_out(imaginary_size, 0.0);
    if (nc && hubbard) h.set_becsum_imaginary(true);
    // where pair (x, y) of the orbital of block b is among the pairs of becsum
    auto pair_index = [&](const HubbardBlock& b, int x, int y) {
        const int w = width_of(input.species[static_cast<std::size_t>(input.atoms[b.atom].species)]);
        const int i = b.first + std::min(x, y), j = b.first + std::max(x, y);
        return pair_offsets[b.atom] + static_cast<std::size_t>(i) * static_cast<std::size_t>(w) -
               static_cast<std::size_t>(i) * static_cast<std::size_t>(i - 1) / 2 + static_cast<std::size_t>(j - i);
    };
    // of block `index` the Hermitian (n, x, y, z), (4, d, d) row by row, of
    // n_xy = sum_s <phi_x s|rho|phi_y s> and m_xy = sum_ss' <phi_x s|rho|phi_y s'> sigma_s's
    auto spinor_parts = [&](const std::vector<std::vector<double>>& occ, const std::vector<double>& imaginary,
                            std::size_t index) {
        const HubbardBlock& b = hubbard_blocks[index];
        const int d = 2 * b.l + 1;
        const std::size_t dd = static_cast<std::size_t>(d * d);
        std::vector<std::complex<double>> parts(4 * dd);
        for (std::size_t c = 0; c < 4; ++c) {
            std::size_t k = imaginary_offsets[index] + c * static_cast<std::size_t>(d * (d - 1) / 2);
            for (int x = 0; x < d; ++x) {
                parts[c * dd + static_cast<std::size_t>(x * d + x)] = occ[c][pair_index(b, x, x)];
                for (int y = x + 1; y < d; ++y, ++k) {
                    const std::complex<double> v(0.5 * occ[c][pair_index(b, x, y)], 0.5 * imaginary[k]);
                    parts[c * dd + static_cast<std::size_t>(x * d + y)] = v;
                    parts[c * dd + static_cast<std::size_t>(y * d + x)] = std::conj(v);
                }
            }
        }
        return parts;
    };
    // and back, into becsum and the imaginary parts
    auto set_spinor_parts = [&](const std::vector<std::complex<double>>& parts, std::vector<std::vector<double>>& occ,
                                std::vector<double>& imaginary, std::size_t index) {
        const HubbardBlock& b = hubbard_blocks[index];
        const int d = 2 * b.l + 1;
        const std::size_t dd = static_cast<std::size_t>(d * d);
        for (std::size_t c = 0; c < 4; ++c) {
            std::size_t k = imaginary_offsets[index] + c * static_cast<std::size_t>(d * (d - 1) / 2);
            for (int x = 0; x < d; ++x) {
                occ[c][pair_index(b, x, x)] = parts[c * dd + static_cast<std::size_t>(x * d + x)].real();
                for (int y = x + 1; y < d; ++y, ++k) {
                    const std::complex<double> v = parts[c * dd + static_cast<std::size_t>(x * d + y)];
                    occ[c][pair_index(b, x, y)] = 2.0 * v.real();
                    imaginary[k] = 2.0 * v.imag();
                }
            }
        }
    };
    // N (2d, 2d) row by row, rows and columns (spin, function) at spin d +
    // function: N^{ss'}_xy = <phi_x s|rho|phi_y s'>, (n + sigma . m) / 2
    auto spinor_matrix = [&](const std::vector<std::vector<double>>& occ, const std::vector<double>& imaginary,
                             std::size_t index) {
        const int d = 2 * hubbard_blocks[index].l + 1;
        const std::size_t dd = static_cast<std::size_t>(d * d), two = static_cast<std::size_t>(2 * d);
        const auto p = spinor_parts(occ, imaginary, index);
        const std::complex<double> i(0.0, 1.0);
        std::vector<std::complex<double>> big(4 * dd);
        for (int x = 0; x < d; ++x)
            for (int y = 0; y < d; ++y) {
                const std::size_t e = static_cast<std::size_t>(x * d + y), r = static_cast<std::size_t>(x),
                                  c = static_cast<std::size_t>(y), dz = static_cast<std::size_t>(d);
                const std::complex<double> n = p[e], mx = p[dd + e], my = p[2 * dd + e], mz = p[3 * dd + e];
                big[r * two + c] = 0.5 * (n + mz);
                big[(dz + r) * two + dz + c] = 0.5 * (n - mz);
                big[r * two + dz + c] = 0.5 * (mx - i * my);
                big[(dz + r) * two + c] = 0.5 * (mx + i * my);
            }
        return big;
    };
    // of spinors E_U = (U/2) Tr[N - N N], with add W = U (1/2 - N) on D,
    // vn = sum Tr[W N]
    auto spinor_hubbard_of = [&](const std::vector<std::vector<double>>& occ, const std::vector<double>& imaginary,
                                 bool add, double* vn) {
        double energy = 0.0, sum_vn = 0.0;
        if (add) hubbard_spinors.clear();
        for (std::size_t index = 0; index < hubbard_blocks.size(); ++index) {
            const HubbardBlock& b = hubbard_blocks[index];
            const std::size_t two = static_cast<std::size_t>(2 * (2 * b.l + 1));
            const auto big = spinor_matrix(occ, imaginary, index);
            SpinorBlock block{static_cast<int>(b.atom), b.first, 2 * b.l + 1, std::vector<Complex>(two * two)};
            for (std::size_t r = 0; r < two; ++r)
                for (std::size_t c = 0; c < two; ++c) {
                    const std::complex<double> n = big[r * two + c], w = b.u * ((r == c ? 0.5 : 0.0) - n);
                    energy += 0.5 * b.u * ((r == c ? n.real() : 0.0) - std::norm(n));  // N Hermitian: N_rc N_cr = |N_rc|^2
                    sum_vn += (w * big[c * two + r]).real();
                    block.values[c * two + r] = make_cuDoubleComplex(w.real(), w.imag());
                }
            if (add) hubbard_spinors.push_back(std::move(block));
        }
        if (vn != nullptr) *vn = sum_vn;
        return energy;
    };
    // of spinors imaginary holds the imaginary parts of occ
    auto hubbard_of = [&](const std::vector<std::vector<double>>& occ, const std::vector<double>& imaginary, bool add,
                          double* vn) {
        if (nc) return spinor_hubbard_of(occ, imaginary, add, vn);
        double energy = 0.0, sum_vn = 0.0;
        for (const auto& b : hubbard_blocks) {
            const int w = width_of(input.species[static_cast<std::size_t>(input.atoms[b.atom].species)]);
            const int d = 2 * b.l + 1;
            for (std::size_t s = 0; s < spins; ++s)
                for (int x = 0; x < d; ++x)
                    for (int y = 0; y < d; ++y) {
                        const double n = hubbard_occupation(occ[s], b, x, y);
                        const double v = b.u * ((x == y ? 0.5 : 0.0) - n);
                        energy += channels * 0.5 * b.u * ((x == y ? n : 0.0) - n * n);
                        sum_vn += channels * v * n;
                        if (add)
                            strengths[s][block_offsets[b.atom] + static_cast<std::size_t>((b.first + x) * w + b.first + y)] += v;
                    }
        }
        if (vn != nullptr) *vn = sum_vn;
        return energy;
    };
    // sum Tr[v(a) n(b)], v of the occupations a on the occupations b; of
    // spinors ia and ib their imaginary parts
    auto hubbard_cross = [&](const std::vector<std::vector<double>>& a, const std::vector<double>& ia,
                             const std::vector<std::vector<double>>& b_, const std::vector<double>& ib) {
        double r = 0.0;
        if (nc) {
            for (std::size_t index = 0; index < hubbard_blocks.size(); ++index) {
                const double u = hubbard_blocks[index].u;
                const std::size_t two = static_cast<std::size_t>(2 * (2 * hubbard_blocks[index].l + 1));
                const auto na = spinor_matrix(a, ia, index), nb_ = spinor_matrix(b_, ib, index);
                for (std::size_t row = 0; row < two; ++row)
                    for (std::size_t c = 0; c < two; ++c)
                        r += (u * ((row == c ? 0.5 : 0.0) - na[row * two + c]) * nb_[c * two + row]).real();
            }
            return r;
        }
        for (const auto& b : hubbard_blocks)
            for (std::size_t s = 0; s < spins; ++s)
                for (int x = 0; x < 2 * b.l + 1; ++x)
                    for (int y = 0; y < 2 * b.l + 1; ++y)
                        r += channels * b.u * ((x == y ? 0.5 : 0.0) - hubbard_occupation(a[s], b, x, y)) *
                             hubbard_occupation(b_[s], b, x, y);
        return r;
    };
    // sum (U/2) |n_out - n_in|^2, the part of the occupations in the accuracy
    auto hubbard_residual = [&](const std::vector<std::vector<double>>& in, const std::vector<double>& iin,
                                const std::vector<std::vector<double>>& out, const std::vector<double>& iout) {
        double r = 0.0;
        if (nc) {
            for (std::size_t index = 0; index < hubbard_blocks.size(); ++index) {
                const auto a = spinor_matrix(in, iin, index), b_ = spinor_matrix(out, iout, index);
                for (std::size_t e = 0; e < a.size(); ++e) r += 0.5 * hubbard_blocks[index].u * std::norm(b_[e] - a[e]);
            }
            return r;
        }
        for (const auto& b : hubbard_blocks)
            for (std::size_t s = 0; s < spins; ++s)
                for (int x = 0; x < 2 * b.l + 1; ++x)
                    for (int y = 0; y < 2 * b.l + 1; ++y) {
                        const double dn = hubbard_occupation(out[s], b, x, y) - hubbard_occupation(in[s], b, x, y);
                        r += channels * 0.5 * b.u * dn * dn;
                    }
        return r;
    };
    // the symmetry of the crystal, on the density and the occupations
    Symmetrizer symmetrizer(input.symmetry, pot.sphere().miller);
    // of spinors the occupations of the orbitals made symmetric, complex, in place
    auto spinor_symmetric = [&](std::vector<std::vector<double>>& occ, std::vector<double>& imaginary) {
        if (!symmetrizer.active() || hubbard_blocks.empty()) return;
        std::vector<std::vector<std::complex<double>>> blocks(input.atoms.size());
        std::vector<int> ell(input.atoms.size(), -1);
        for (std::size_t index = 0; index < hubbard_blocks.size(); ++index) {
            blocks[hubbard_blocks[index].atom] = spinor_parts(occ, imaginary, index);
            ell[hubbard_blocks[index].atom] = hubbard_blocks[index].l;
        }
        symmetrizer.spinor_matrices(blocks, ell);
        for (std::size_t index = 0; index < hubbard_blocks.size(); ++index)
            set_spinor_parts(blocks[hubbard_blocks[index].atom], occ, imaginary, index);
    };
    if (options.dielectric &&
        (nc || hubbard || meta || hybrid || input.gamma || input.group_size > 1 || symmetrizer.active() ||
         input.dipole_axis >= 0))
        throw std::invalid_argument("the dielectric response takes no noncollinear spin, DFT+U, meta-GGA, hybrid, real "
                                    "bands of Gamma, band group, symmetry or dipole correction, for now");
    if (options.velocities &&
        (nc || meta || hybrid || with_held || input.gamma || input.group_size > 1 || (ultrasoft && hubbard)))
        throw std::invalid_argument("the velocity of the bands takes no noncollinear spin, meta-GGA, hybrid, real "
                                    "bands of Gamma, band group or DFT+U with an overlap, for now");
    if (options.phonon &&
        (nc || hubbard || meta || hybrid || with_held || input.gamma || input.group_size > 1 || input.ranks > 1 ||
         symmetrizer.active() || input.dipole_axis >= 0 || !input.constraint_targets.empty()))
        throw std::invalid_argument("the response to displacements takes norm-conserving or ultrasoft "
                                    "pseudopotentials without noncollinear spin, DFT+U, a meta-GGA, a hybrid, the "
                                    "real bands of Gamma, a band group, pools, symmetry, the dipole correction or "
                                    "constrained moments, for now");
    if (options.bands_on_host && (hybrid || input.group_size > 1 || options.dielectric || options.phonon))
        throw std::invalid_argument("the bands kept on the host take no hybrid, band group, dielectric response or "
                                    "response to displacements, for now");
    std::vector<std::vector<int>> atom_angular;
    for (const Atom& atom : input.atoms) atom_angular.push_back(input.species[static_cast<std::size_t>(atom.species)].angular);
    // PAW: the input occupations, mixed, and the one-center strengths of them,
    // of the callable given or of the GPU
    std::unique_ptr<OneCenter> centers;
    std::function<double(const std::vector<std::vector<double>>&, std::vector<std::vector<double>>&)> one =
        input.onecenter;
    if (!one && std::any_of(input.paw.begin(), input.paw.end(), [](const SpeciesOneCenter& x) { return x.mesh > 0; })) {
        std::vector<int> kinds, widths;
        for (std::size_t i = 0; i < input.atoms.size(); ++i) {  // the projectors after the orbital of DFT+U
            kinds.push_back(input.atoms[i].species);
            widths.push_back(width_of(input.species[static_cast<std::size_t>(input.atoms[i].species)]) -
                             hubbard_width[i]);
        }
        std::vector<SpeciesOneCenter> data = input.paw;
        data.resize(input.species.size());
        centers = std::make_unique<OneCenter>(std::move(data), kinds, widths, ns, options.functional,
                                              options.xc_threshold, input.kernels);
        // with spin-orbit coupling the smooth signed size about the axis of
        // the grid; without, the multi-collinear gradient correction
        if (nc && terms >= 0) centers->set_axis(axis, terms);
        // each process a part of the atoms, the sums make the whole
        one = [&centers, &share_sum, share_rank, share_ranks](const std::vector<std::vector<double>>& b,
                                                              std::vector<std::vector<double>>& d) {
            double e = centers->compute(b, d, nullptr, share_rank, share_ranks);
            for (auto& x : d) share_sum(x.data(), x.size());
            share_sum(&e, 1);
            return e;
        };
    }
    if (one && std::any_of(hubbard_width.begin(), hubbard_width.end(), [](int x) { return x > 0; })) {
        // DFT+U: the one-center terms of the projectors alone, of the pairs
        // after the rows of the orbital of each atom, zero on those rows
        std::vector<std::size_t> from, into, count;
        std::size_t full = 0, compact = 0;
        for (std::size_t i = 0; i < input.atoms.size(); ++i) {
            const int w = width_of(input.species[static_cast<std::size_t>(input.atoms[i].species)]);
            const int mh = hubbard_width[i], k = w - mh;
            from.push_back(full + static_cast<std::size_t>(mh * w - mh * (mh - 1) / 2));
            into.push_back(compact);
            count.push_back(static_cast<std::size_t>(k) * (k + 1) / 2);
            full += static_cast<std::size_t>(w) * (w + 1) / 2;
            compact += count.back();
        }
        one = [inner = one, from, into, count, full, compact](const std::vector<std::vector<double>>& b,
                                                              std::vector<std::vector<double>>& d) {
            std::vector<std::vector<double>> bb(b.size(), std::vector<double>(compact, 0.0)), dd;
            for (std::size_t s = 0; s < b.size(); ++s) {
                if (b[s].size() != full) throw std::invalid_argument("the occupations of the projectors of each atom");
                for (std::size_t i = 0; i < from.size(); ++i)
                    std::copy_n(b[s].begin() + static_cast<std::ptrdiff_t>(from[i]), count[i],
                                bb[s].begin() + static_cast<std::ptrdiff_t>(into[i]));
            }
            const double e = inner(bb, dd);
            d.assign(dd.size(), std::vector<double>(full, 0.0));
            for (std::size_t s = 0; s < dd.size(); ++s) {
                if (dd[s].size() != compact) throw std::invalid_argument("the one-center strengths of each spin");
                for (std::size_t i = 0; i < from.size(); ++i)
                    std::copy_n(dd[s].begin() + static_cast<std::ptrdiff_t>(into[i]), count[i],
                                d[s].begin() + static_cast<std::ptrdiff_t>(from[i]));
            }
            return e;
        };
    }
    const bool paw = static_cast<bool>(one);
    if (paw && !ultrasoft) throw std::invalid_argument("PAW without augmentation");
    // of each set: the spins, or n, mx, my, mz of noncollinear ones
    std::vector<std::vector<double>> becsum_in, onecenter(sets);
    double e1 = 0.0;
    auto add_onecenter = [&](const std::vector<std::vector<double>>& d) {
        if (d.size() != sets) throw std::invalid_argument("the one-center strengths of each set");
        for (std::size_t s = 0; s < sets; ++s) {
            if (d[s].size() != pair_offsets.back()) throw std::invalid_argument("the one-center strengths of each spin");
            std::size_t at = 0;
            for (std::size_t i = 0; i < input.atoms.size(); ++i) {
                const int w = width_of(input.species[static_cast<std::size_t>(input.atoms[i].species)]);
                add_packed(d[s].data() + pair_offsets[i], w, strengths[s].data() + at);
                at += static_cast<std::size_t>(w) * w;
            }
        }
    };
    // the one-center strengths made symmetric, those of the magnetization of
    // spinors as an axial vector
    auto symmetric_strengths = [&](std::vector<std::vector<double>>& d) {
        if (nc) {
            symmetrizer.occupations(d[0], pair_offsets, atom_angular, false);
            symmetrizer.magnetic_occupations(d, pair_offsets, atom_angular, false);
        } else {
            for (std::size_t s = 0; s < spins; ++s) symmetrizer.occupations(d[s], pair_offsets, atom_angular, false);
        }
    };
    Davidson davidson(input.kernels);
    davidson.set_group(&group);
    h.set_group(&group);
    // of a band group, the bands whose density (and local density of states)
    // this process adds, the others those of the rest
    const std::size_t share_first = group.first(static_cast<std::size_t>(nb));
    const int share_count = static_cast<int>(group.rows(static_cast<std::size_t>(nb)));
    // the bands of each spin and k-point, (s, k) at s nk + k, random at the
    // start and the same for both spins, so that a density without
    // magnetization keeps none
    BandStore psi(spins * nk, options.bands_on_host);
    // of bands kept on the host, the copy on the device of those of one (s, k)
    // at a time, outside the workers (each has its own)
    DeviceArray<Complex> slot;
    // of a band group, psi holds the rows of this process of every band, and
    // shares the whole columns of its share of the bands, for the density
    std::vector<DeviceArray<Complex>> shares(group.shared() ? spins * nk : 0);
    // the rows of this process of columns whole on the device, (n, columns)
    auto keep_rows = [&](DeviceArray<Complex>& to, const Complex* whole, std::size_t n, std::size_t columns) {
        const std::size_t r = group.rows(n);
        to.resize(r * columns);
        if (r * columns > 0)
            check_cuda(cudaMemcpy2D(to.data(), r * sizeof(Complex), whole + group.first(n), n * sizeof(Complex),
                                    r * sizeof(Complex), columns, cudaMemcpyDeviceToDevice),
                       "cudaMemcpy2D");
    };
    // the bands whose density and the rest this process adds: its share of
    // whole columns, or all of them alone
    auto bands_of = [&](std::size_t row) -> const Complex* {
        return group.shared() ? shares[row].data() : psi.open(row, slot);
    };
    const bool restart = fits(state, input, ns, nb);
    // of a hybrid the bands and occupations of the run before it: those given,
    // or those of the last hybrid run
    const bool from_hybrid = hybrid && input.exchange_occupations.empty();
    if (from_hybrid && !(restart && state->hybrid && near(*state, input)))
        throw NoHybridStart("no hybrid run of these atoms, bands and k-points to start from");
    if (excited && !restart) throw std::invalid_argument("an excited state follows the bands of a run before it");
    // whether the last run had the same orbitals with the same occupations, or
    // as this one none
    const bool same_orbitals =
        restart && std::equal(state->followed.begin(), state->followed.end(), options.followed.begin(),
                              options.followed.end(), [](const FollowedOrbital& a, const FollowedOrbital& b) {
                                  return a.spin == b.spin && a.name == b.name && a.occupation == b.occupation;
                              });
    std::vector<std::vector<Int3>> millers(nk);
    for (std::size_t k = 0; k < nk; ++k) {
        if (!any_mine(k)) continue;
        h.set_k(input.kpoints[k]);
        if (bands > h.rows()) throw std::invalid_argument("more bands than plane waves at a k-point");
        millers[k] = h.sphere().miller;
        if (restart) {
            // the bands of the last run on these plane waves
            const auto index = match(state->millers[k], millers[k]);
            DeviceArray<std::int64_t> where;
            where.upload(index.data(), index.size());
            // a spinor its two components, each as a band
            const std::size_t n = h.plane_waves(), m = state->millers[k].size(), columns = nc ? 2 * bands : bands;
            for (std::size_t s = 0; s < spins; ++s) {
                if (!mine(s, k)) continue;
                DeviceArray<Complex> whole, last;
                if (group.shared()) whole.resize(n * columns);
                Complex* to = group.shared() ? whole.data() : psi.make(s * nk + k, n * columns, slot);
                match_kernel<<<blocks(n * columns), kThreads>>>(n, m, static_cast<int>(columns), where.data(),
                                                                state->psi.open(s * nk + k, last), to);
                check_cuda(cudaGetLastError(), "the bands of the last run");
                if (!group.shared()) h.mask(to, nb);  // of a spiral, rows another sphere held
                if (group.shared())
                    keep_rows(psi.device(s * nk + k), whole.data(), n, columns);
                else
                    psi.keep(s * nk + k, slot);
            }
            continue;
        }
        if (!nc) {
            // drawn on the device, the rows of this process alone
            MDAPY_SPAN("random_bands");
            const std::size_t n = h.plane_waves(), first = group.shared() ? group.first(n) : 0,
                              rows = group.shared() ? group.rows(n) : n;
            for (std::size_t s = 0; s < spins; ++s) {
                if (!mine(s, k)) continue;
                Complex* to = psi.make(s * nk + k, rows * bands, slot);
                random_bands_kernel<<<blocks(rows * bands), kThreads>>>(rows, n, first, nb, options.seed * 1000003ULL + k,
                                                                        input.gamma, h.kinetic().data(), to);
                check_cuda(cudaGetLastError(), "the first random bands");
                psi.keep(s * nk + k, slot);
            }
            continue;
        }
        // of spinors, random functions each up and down along the axis of
        // the first moments: no magnetization across it to begin with
        const auto start = spinors(random_bands(h.sphere().kinetic, (nb + 1) / 2, options.seed * 1000003ULL + k, false),
                                   h.plane_waves(), (nb + 1) / 2, nb, input.band_axis);
        for (std::size_t s = 0; s < spins; ++s) {
            if (!mine(s, k)) continue;
            if (group.shared()) {
                DeviceArray<Complex> whole;
                whole.upload(start.data(), start.size());
                // of a spinor the rows of this process of each component
                keep_rows(psi.device(s * nk + k), whole.data(), h.plane_waves(), (nc ? 2 : 1) * bands);
            } else {
                Complex* to = psi.make(s * nk + k, start.size(), slot);
                check_cuda(cudaMemcpy(to, start.data(), start.size() * sizeof(Complex), cudaMemcpyHostToDevice),
                           "cudaMemcpy of the first bands to the GPU");
                h.mask(to, nb);
                psi.keep(s * nk + k, slot);
            }
        }
    }
    // the exact exchange of the bands of every k-point with occupations
    // (spins, k-points, bands) as fractions of a full band: at Gamma of real
    // bands in the slot of each spin, on k-points in that of each spin and
    // k-point (exchange_slot); the sum over the spins of sum_k w_k sum_b f_b
    // <psi_b|V_x|psi_b>, and with strain its derivative terms, of the pairs
    // of this pool: the bands of every pool on the grid, each pool's own
    // rows summed into the zero rows of the others
    auto exchange_slot = [&](std::size_t s, std::size_t k) { return static_cast<int>(input.gamma ? s : s * nk + k); };
    // of a band group, the bands of a pair whole on every process of it, after
    // set_k of its k-point
    DeviceArray<Complex> gathered;
    auto whole_bands = [&](std::size_t pair) -> const Complex* {
        if (!group.shared()) return psi.device(pair).data();
        gathered.resize(h.rows() * bands);
        group.gather(psi.device(pair).data(), h.rows(), nb, gathered.data());
        return gathered.data();
    };
    // of a hybrid on irreducible k-points: the bands u_k(x) on the grid of the
    // bands of the entries [first, end) of a set, of k-point k, made those of
    // each other wave vector q of the whole mesh it stands for, u_q(x) =
    // exp(-2 pi i G0 . x) u_k(R x + t), conjugated by time reversal
    const auto& mesh = with_held ? input.held_exchange.mesh : input.exchange_mesh;
    if (mesh.any() && (input.gamma || nc))
        throw std::invalid_argument("the whole mesh of the exchange is of collinear bands on k-points");
    auto add_images = [&](ExchangeBands& set, std::size_t first, std::size_t k) {
        const std::size_t end = set.weights.size(), points = set.points;
        const int n[3] = {smooth[0], smooth[1], smooth[2]};
        std::vector<std::size_t> from(points);
        std::vector<Complex> phase(points), image(points);
        for (std::size_t q = 0; q < mesh.kpoints.size(); ++q) {
            if (static_cast<std::size_t>(mesh.owner[q]) != k) continue;
            const auto& r = mesh.rotation[q];
            const Vec3& t = mesh.translation[q];
            const Int3& g0 = mesh.shift[q];
            const bool same = r == std::array<int, 9>{1, 0, 0, 0, 1, 0, 0, 0, 1} && mesh.sign[q] == 1 &&
                              g0 == Int3{0, 0, 0} && t[0] == 0.0 && t[1] == 0.0 && t[2] == 0.0;
            if (same) continue;  // the irreducible k-point itself
            // the point R x + t of each point x of the grid, and the phase there
            for (int i = 0; i < n[0]; ++i)
                for (int j = 0; j < n[1]; ++j)
                    for (int l = 0; l < n[2]; ++l) {
                        const double x[3] = {static_cast<double>(i) / n[0], static_cast<double>(j) / n[1],
                                             static_cast<double>(l) / n[2]};
                        long long at[3];
                        for (int d = 0; d < 3; ++d) {
                            const double y = (r[static_cast<std::size_t>(3 * d)] * x[0] +
                                              r[static_cast<std::size_t>(3 * d + 1)] * x[1] +
                                              r[static_cast<std::size_t>(3 * d + 2)] * x[2] + t[static_cast<std::size_t>(d)]) *
                                             n[d];
                            const double whole = std::round(y);
                            if (std::abs(y - whole) > 1e-6)
                                throw std::invalid_argument("an operation of the symmetry off the grid of the bands");
                            at[d] = ((static_cast<long long>(whole) % n[d]) + n[d]) % n[d];
                        }
                        const std::size_t here = (static_cast<std::size_t>(i) * static_cast<std::size_t>(n[1]) +
                                                  static_cast<std::size_t>(j)) * static_cast<std::size_t>(n[2]) +
                                                 static_cast<std::size_t>(l);
                        from[here] = (static_cast<std::size_t>(at[0]) * static_cast<std::size_t>(n[1]) +
                                      static_cast<std::size_t>(at[1])) * static_cast<std::size_t>(n[2]) +
                                     static_cast<std::size_t>(at[2]);
                        const double angle =
                            -6.28318530717958647692528676655900577 * (g0[0] * x[0] + g0[1] * x[1] + g0[2] * x[2]);
                        phase[here] = make_cuDoubleComplex(std::cos(angle), std::sin(angle));
                    }
            Vec3 qc{};
            for (int d = 0; d < 3; ++d)
                for (int j = 0; j < 3; ++j)
                    qc[static_cast<std::size_t>(d)] += mesh.kpoints[q][static_cast<std::size_t>(j)] *
                                                       input.lattice.b[static_cast<std::size_t>(j)][static_cast<std::size_t>(d)];
            const std::size_t at = set.weights.size();
            for (std::size_t e = first; e < end; ++e) {
                const Complex* u = set.host.data() + e * points;
                for (std::size_t p = 0; p < points; ++p) {
                    Complex v = u[from[p]];
                    if (mesh.sign[q] < 0) v.y = -v.y;
                    image[p] = make_cuDoubleComplex(phase[p].x * v.x - phase[p].y * v.y, phase[p].x * v.y + phase[p].y * v.x);
                }
                set.host.insert(set.host.end(), image.begin(), image.end());
                set.kpoints.push_back(qc);
                set.weights.push_back(set.weights[e]);
            }
            // of augmentation the projections of the images, at their own
            // wave vector
            if (set.augmented && end > first) {
                h.set_k(mesh.kpoints[q]);
                h.add_grid_projections(set.host.data() + at * points, static_cast<int>(end - first), set.projections);
            }
        }
    };
    // of ultrasoft species the augmentation of the pair densities, on the
    // sphere of 4 cutoff (or the density's, if smaller) centred on G = 0, the
    // kernel there alone
    const double exchange_cutoff = ultrasoft ? std::min(4.0 * input.cutoff, input.density_cutoff) : input.density_cutoff;
    std::unique_ptr<PairAugmentation> pair_augmentation;
    int exchange_builds = 0;
    bool exchange_single = hybrid && options.exchange_each_step && options.exchange_single && input.gamma;
    // with forces, of augmentation, those of the pairs moving with the atoms
    // added up in pair_augmentation and the strengths of each slot kept
    // with inside, the part of its sum that PAW's one-center exchange makes,
    // -inside, added up there: the volume of the cell does not scale it
    auto augment_pairs = [&] {
        if (!ultrasoft || input.gamma || pair_augmentation != nullptr) return;
        pair_augmentation = std::make_unique<PairAugmentation>(input.lattice, basis, smooth, exchange_cutoff,
                                                               input.atoms, augmented, h.atom_blocks(), input.kernels);
        // PAW: the exchange inside the spheres of the atoms
        std::vector<std::vector<double>> fock(input.species.size());
        for (std::size_t s = 0; s < input.paw.size() && s < fock.size(); ++s) fock[s] = input.paw[s].fock;
        pair_augmentation->set_fock(std::move(fock));
    };
    auto build_exchange = [&](const double* occupations, std::array<double, 6>* strain, bool forces = false,
                              double* inside = nullptr) {
        augment_pairs();
        ++exchange_builds;
        double total = 0.0;
        for (std::size_t s = 0; s < spins; ++s) {
            if (input.gamma) {
                if (!mine(s, 0)) continue;  // the spin of another pool
                h.set_k(input.kpoints[0]);
                total += h.set_exchange(whole_bands(s), nb, occupations + s * bands, xc::kHseFraction,
                                        xc::kHseScreening, input.density_cutoff, static_cast<int>(s), strain,
                                        exchange_single);
                continue;
            }
            ExchangeBands set;
            set.augmented = ultrasoft;
            std::vector<double> held(bands);
            DeviceArray<Complex> none;  // the bands of another pool, zero here
            // of the irreducible k-points, each band of the whole mesh one
            // share of it, the images of each made from its bands
            const double share = mesh.any() ? 1.0 / static_cast<double>(mesh.kpoints.size()) : 0.0;
            for (std::size_t k = 0; k < nk; ++k) {
                h.set_k(input.kpoints[k]);
                for (std::size_t b = 0; b < bands; ++b)
                    held[b] = (mesh.any() ? share : input.weights[k]) * occupations[(s * nk + k) * bands + b];
                const Complex* of_k = mine(s, k) ? whole_bands(s * nk + k) : nullptr;
                if (!mine(s, k)) {
                    none.resize(h.rows() * bands);
                    none.zero();
                    of_k = none.data();
                }
                const std::size_t before = set.weights.size();
                h.add_exchange_bands(of_k, nb, held.data(), set);
                if (mesh.any()) add_images(set, before, k);
            }
            sum(reinterpret_cast<double*>(set.host.data()), 2 * set.host.size());
            sum(reinterpret_cast<double*>(set.projections.data()), 2 * set.projections.size());
            set.finish();
            if (pair_augmentation != nullptr) pair_augmentation->hold(set);
            for (std::size_t k = 0; k < nk; ++k) {
                if (!mine(s, k)) continue;
                h.set_k(input.kpoints[k]);
                std::array<double, 6> t{};
                if (pair_augmentation != nullptr)
                    pair_augmentation->set_forces(forces ? xc::kHseFraction * f_max * input.weights[k] : 0.0);
                total += input.weights[k] *
                         h.set_exchange_k(whole_bands(s * nk + k), nb, occupations + (s * nk + k) * bands, set,
                                          xc::kHseFraction, xc::kHseScreening, exchange_cutoff,
                                          exchange_slot(s, k), strain != nullptr ? &t : nullptr,
                                          pair_augmentation.get());
                if (inside != nullptr && pair_augmentation != nullptr)
                    *inside += input.weights[k] * pair_augmentation->fixed();
                if (strain != nullptr)
                    for (int d = 0; d < 6; ++d)
                        (*strain)[static_cast<std::size_t>(d)] += input.weights[k] * t[static_cast<std::size_t>(d)];
            }
        }
        return total;
    };
    // the bands of ScfInput::held_exchange of a spin, on the grid of the bands
    auto held_bands = [&](std::size_t s) {
        const auto& from = input.held_exchange;
        const std::size_t count = from.kpoints.size(), parts_ = nc ? 2 : 1;
        ExchangeBands set;
        set.augmented = ultrasoft;
        for (std::size_t k = 0; k < count; ++k) {
            const std::size_t row = s * count + k;
            const auto& miller = from.millers[row];
            const std::size_t m = miller.size(), b = from.occupations[row].size();
            h.set_k(from.kpoints[k]);
            const std::size_t n = h.plane_waves();
            const auto index = match(miller, h.sphere().miller);
            if (n != m || std::find(index.begin(), index.end(), -1) != index.end())
                throw std::invalid_argument("the bands of the exchange held are of other plane waves");
            std::vector<Complex> host(b * parts_ * n);
            for (std::size_t c = 0; c < b * parts_; ++c)
                for (std::size_t g = 0; g < n; ++g)
                    host[c * n + g] = from.bands[row][c * m + static_cast<std::size_t>(index[g])];
            std::vector<double> shares_(from.occupations[row]);
            for (double& f : shares_) f *= mesh.any() ? 1.0 / static_cast<double>(mesh.kpoints.size()) : from.weights[k];
            DeviceArray<Complex> of_k;
            of_k.upload(host.data(), host.size());
            const std::size_t before = set.weights.size();
            h.add_exchange_bands(of_k.data(), static_cast<int>(b), shares_.data(), set);
            if (mesh.any()) add_images(set, before, k);
        }
        set.finish();
        set.host = std::vector<Complex>();
        return set;
    };
    if (with_held) {
        const auto& from = input.held_exchange;
        const std::size_t rows = spins * from.kpoints.size();
        if (!xc::hybrid(options.functional)) throw std::invalid_argument("the exchange of bands held of a hybrid functional");
        if (options.max_iterations != 1 || input.gamma || group.shared() || options.bands_on_host || excited ||
            options.mixed_precision)
            throw std::invalid_argument("the exchange of bands held is of one pass of complex bands, on one GPU each, in "
                                        "double precision");
        if (ultrasoft && (nc || hubbard))
            throw std::invalid_argument("a hybrid functional with ultrasoft or PAW pseudopotentials takes collinear "
                                        "bands without DFT+U, for now");
        if (from.weights.size() != from.kpoints.size() || from.millers.size() != rows || from.occupations.size() != rows ||
            from.bands.size() != rows)
            throw std::invalid_argument("the bands of the exchange held of every spin and k-point");
        for (std::size_t row = 0; row < rows; ++row)
            if (from.bands[row].size() != from.occupations[row].size() * (nc ? 2 : 1) * from.millers[row].size())
                throw std::invalid_argument("the coefficients of each band of the exchange held");
        augment_pairs();
    }
    // the sum of build_exchange over the bands whose exchange H holds
    double operator_exchange = 0.0;
    bool operator_single = exchange_single;  // whether its pairs were made in single precision
    if (state != nullptr && !from_hybrid) state->exchange.clear();
    // of a hybrid, the exact exchange of the bands the run starts from, as
    // the last run occupied them, compressed and fixed through the run
    if (hybrid) {
        if (nc && (input.gamma || group.shared()))
            throw std::invalid_argument("a hybrid functional takes spinors on k-points, without a band group, for now");
        if (options.adaptive_damping) throw std::invalid_argument("a hybrid functional takes no adaptive damping yet");
        if (ultrasoft && (input.gamma || nc || group.shared() || hubbard))
            throw std::invalid_argument("a hybrid functional with ultrasoft or PAW pseudopotentials takes collinear "
                                        "complex bands, without a band group or DFT+U, for now");
        const std::vector<double>& first = from_hybrid ? state->occupations : input.exchange_occupations;
        if (!restart || first.size() != spins * nk * bands)
            throw std::invalid_argument("a hybrid run starts from the bands and occupations of a run before it");
        const auto same_cell = [&] {
            for (std::size_t i = 0; i < 3; ++i)
                for (std::size_t j = 0; j < 3; ++j)
                    if (state->lattice.a[i][j] != input.lattice.a[i][j]) return false;
            return true;
        };
        if (from_hybrid && !state->exchange.empty() && same_cell()) {  // made at the end of the last run
            for (std::size_t slot = 0; slot < state->exchange.size(); ++slot)
                if (state->exchange[slot].size() > 0)
                    h.give_exchange(std::move(state->exchange[slot]), static_cast<int>(slot), nb, xc::kHseFraction);
            state->exchange.clear();  // moved: a run that fails leaves none
            operator_exchange = state->exchange_sum;
            operator_single = false;
        } else {
            operator_exchange = build_exchange(first.data(), nullptr);
            sum(&operator_exchange, 1);
        }
    }
    // the mixer of (total, magnetization) on the sphere of the density
    std::vector<double> g2(ng);
    for (std::size_t g = 0; g < ng; ++g) g2[g] = 2.0 * pot.sphere().kinetic[g];
    MixingOptions mixing = options.mixing;
    // PAW with spin-orbit: the occupations of the projectors of j = l - 1/2
    // and l + 1/2 of an l hardly differ in the density, whose augmentation
    // charges are nearly alike, but do in the energy of the spheres. Their
    // residuals join the least squares of the mixing, an occupation as the
    // charge of an electron spread over a bohr in the density's metric,
    // 1 / ((2 pi)^(3/2) Omega); left out, the mixing stalls, or runs away
    // after the density has converged (platinum, beta 0.7, 0.1 eV of smearing)
    if (paw && h.spin_orbit()) mixing.along_weight = 1.0 / (std::pow(2.0 * 3.14159265358979323846, 1.5) * input.lattice.volume);
    Mixer mixer(g2, input.lattice.volume, ns, mixing);
    DeviceArray<double> rho_in, rho_out, hxc(parts * points), veff(vparts * points), hxc_output;
    // adaptive damping: the step taken last (its input on the sphere, output,
    // potentials of both, output energy and residual), the step of the mixing
    // from it, and the factor on it tried
    const bool adaptive = options.adaptive_damping;
    if (adaptive && !hubbard_blocks.empty()) throw std::invalid_argument("adaptive damping without DFT+U");
    const bool outputs = options.output_energies || adaptive;
    DeviceArray<double> taken_out, taken_hxc, taken_hxc_out, d_out, d_v, d_vo, d_r;
    // of a meta-GGA the same of tau and V_tau, and the input tau taken and its step
    DeviceArray<double> vtau_output, taken_tau_in, taken_tau_out, taken_vtau, taken_vtau_out, delta_tau;
    // the local density of states of the preconditioner (on the grid of the
    // density, and on the smooth one), and the work of its operator
    DeviceArray<double> ldos_r, ldos_s, ldos_v, ldos_out;
    DeviceArray<double> absolute_m;  // |m| of the output of a step on the grid
    // the magnetization of the input held while the total density settles
    // (ScfOptions::hold)
    bool moments_held = ns != 1 && options.hold_steps > 0 && !restart && !adaptive;
    DeviceArray<Complex> ldos_g;
    std::vector<std::vector<double>> taken_becsum, delta_becsum;
    double taken_energy = 0.0, taken_accuracy = 0.0, trial = 1.0, scale = 1.0;
    bool any_taken = false;
    int trials = 0;
    constexpr int kTrials = 5;           // trials of one step, the last taken whatever it gives
    constexpr double kLeastScale = 0.25;  // of the shares of the mixing, Herbst and Levitt's 0.2 of 0.8
    constexpr double kLeastTrial = 0.05;  // the smallest factor on a step
    rho_in.upload(input.density.data(), parts * points);
    rho_out.resize(parts * points);
    std::vector<Complex> in_g(parts * ng), out_g(parts * ng), last_in;
    pot.to_sphere(rho_in.data(), components.data(), ns);
    components.download(in_g.data(), in_g.size());
    if (ns == 2) to_total(in_g, ng);
    const std::vector<Complex> atoms_g = in_g;  // of the free atoms where they are
    if (restart) {
        // the last output density less its free atoms plus these; with more
        // runs kept, their differences extrapolated to the new positions
        // (the runs before that of an excited state are of other electrons)
        const std::size_t used = same_orbitals ? std::min<std::size_t>(state->past.size(),
                                                                       static_cast<std::size_t>(state->steps))
                                               : 1;
        double alpha = 0.0, beta = 0.0;
        if (used >= 2) {
            alpha = 1.0;
            if (used >= 3) {
                std::vector<Vec3> next(input.atoms.size());
                for (std::size_t i = 0; i < next.size(); ++i) next[i] = input.atoms[i].position;
                const auto ab = extrapolation_coefficients(state->past[2].positions, state->past[1].positions,
                                                           state->past[0].positions, next, input.lattice);
                alpha = ab[0];
                beta = ab[1];
            }
        }
        // d(t+1) = (1 + alpha) d(t) + (beta - alpha) d(t-1) - beta d(t-2)
        const double weight[3] = {1.0 + alpha, beta - alpha, -beta};
        for (std::size_t j = 0; j < used; ++j) {
            const auto& p = state->past[j];
            const auto index = match(p.miller, pot.sphere().miller);
            const std::size_t m = p.miller.size();
            for (std::size_t c = 0; c < parts; ++c)
                for (std::size_t g = 0; g < ng; ++g) {
                    const std::int64_t from = index[g];
                    if (from < 0) continue;
                    const Complex d = p.difference[c * m + static_cast<std::size_t>(from)];
                    in_g[c * ng + g] = make_cuDoubleComplex(in_g[c * ng + g].x + weight[j] * d.x,
                                                            in_g[c * ng + g].y + weight[j] * d.y);
                }
        }
        std::vector<Complex> start = in_g;
        if (ns == 2) to_spins(start, ng);
        components.upload(start.data(), start.size());
        pot.from_sphere(components.data(), rho_in.data(), ns);
    }
    // the densities of the steps on the GPU, (total, magnetization) on the
    // sphere: the input, the output, the input of the step (for the forces),
    // and of adaptive damping the input taken and the step from it
    DeviceArray<Complex> in_d, out_d(parts * ng), last_in_d, taken_in_d, delta_d;
    in_d.upload(in_g.data(), in_g.size());
    // the input density of the step from in_d, on the grid
    const auto density_in = [&]() {
        if (ns == 2) {
            to_spins_kernel<<<blocks(ng), kThreads>>>(ng, in_d.data(), components.data());
            check_cuda(cudaGetLastError(), "the spins of the density");
        } else {
            check_cuda(cudaMemcpy(components.data(), in_d.data(), parts * ng * sizeof(Complex),
                                  cudaMemcpyDeviceToDevice),
                       "cudaMemcpy");
        }
        pot.from_sphere(components.data(), rho_in.data(), ns);
    };
    const bool mixes_occupations = paw || hubbard;  // the occupations of the projectors mixed with the density
    // of a meta-GGA, the kinetic energy density of each spin, in and out, the
    // input mixed along with the density as Quantum ESPRESSO mixes it, and
    // V_tau of the input; Thomas and Fermi's first
    if (meta && nc) throw std::invalid_argument("a meta-GGA takes collinear spins");
    if (meta && ultrasoft && !paw)
        throw std::invalid_argument("a meta-GGA takes norm-conserving pseudopotentials or PAW datasets");
    DeviceArray<double> tau_in(meta ? spins * points : 0), tau_out(meta ? spins * points : 0),
        vtau(meta ? spins * points : 0);
    // with two grids that of the bands is made on the smooth one and brought
    // to the dense one through the sphere of the smooth density, as the
    // density, and V_tau back to the bands likewise
    const std::size_t points_b = two_grids ? points_s : points;
    DeviceArray<double> tau_s(meta && two_grids ? spins * points_s : 0), vtau_s(meta && two_grids ? spins * points_s : 0);
    DeviceArray<double>& tau_bands = two_grids ? tau_s : tau_out;  // what the bands add to
    // that of all bands, on the grid of the density: of a band group and of
    // the pools together, symmetric
    const auto finish_tau = [&] {
        if (group.shared()) group.sum(tau_bands.data(), spins * points_b);
        if (input.ranks > 1) {
            std::vector<double> kinetic(spins * points_b);
            tau_bands.download(kinetic.data(), kinetic.size());
            sum(kinetic.data(), kinetic.size());
            tau_bands.upload(kinetic.data(), kinetic.size());
        }
        if (!two_grids && !symmetrizer.active()) return;
        const int c = static_cast<int>(spins);
        DeviceArray<Complex> tau_g(spins * ng);
        if (two_grids) {
            DeviceArray<Complex> coarse(spins * ng_s);
            pot_s->to_sphere(tau_s.data(), coarse.data(), c);
            tau_g.zero();
            for (std::size_t s = 0; s < spins; ++s)
                check_cuda(cudaMemcpy(tau_g.data() + s * ng, coarse.data() + s * ng_s, ng_s * sizeof(Complex),
                                      cudaMemcpyDeviceToDevice),
                           "cudaMemcpy");
        } else {
            pot.to_sphere(tau_out.data(), tau_g.data(), c);
        }
        symmetrizer.density(tau_g.data(), c);  // that of the k-points of the wedge made symmetric
        pot.from_sphere(tau_g.data(), tau_out.data(), c);
    };
    // V_tau of each spin on the grid of the bands
    const auto vtau_of_bands = [&](const DeviceArray<double>& v) -> const double* {
        if (!two_grids) return v.data();
        const int c = static_cast<int>(spins);
        DeviceArray<Complex> dense(spins * ng), coarse(spins * ng_s);
        pot.to_sphere(v.data(), dense.data(), c);
        for (std::size_t s = 0; s < spins; ++s)
            check_cuda(cudaMemcpy(coarse.data() + s * ng_s, dense.data() + s * ng, ng_s * sizeof(Complex),
                                  cudaMemcpyDeviceToDevice),
                       "cudaMemcpy");
        pot_s->from_sphere(coarse.data(), vtau_s.data(), c);
        return vtau_s.data();
    };
    const double* vtau_b = nullptr;  // that of the step
    if (meta && !input.start_tau.empty()) {
        if (input.start_tau.size() != spins * points)
            throw std::invalid_argument("the first kinetic energy density of each spin on the grid");
        tau_in.upload(input.start_tau.data(), input.start_tau.size());
    } else if (meta) {
        thomas_fermi_kernel<<<blocks(points), kThreads>>>(points, static_cast<int>(spins), rho_in.data(),
                                                          tau_in.data());
        check_cuda(cudaGetLastError(), "the first kinetic energy density");
    }
    if (mixes_occupations) {
        const bool from_state = restart && state->becsum.size() == sets;
        becsum_in = from_state ? state->becsum : input.becsum;
        if (becsum_in.size() != sets) throw std::invalid_argument("the first occupations of each spin");
        for (const auto& b : becsum_in)
            if (b.size() != pair_offsets.back()) throw std::invalid_argument("the first occupations of each atom");
        // of spinors the imaginary parts of the orbitals' with them, zero on a cold start
        if (from_state && state->hubbard_imaginary.size() == imaginary_size) imaginary_in = state->hubbard_imaginary;
    }
    ScfResult result;
    result.restarted = restart;
    result.ewald = input.ewald;
    // the k-points of each spin, their weights and eigenvalues
    std::vector<double> weights(spins * nk), eigenvalues(spins * nk * bands), values, w(bands);
    for (std::size_t s = 0; s < spins; ++s)
        std::copy(input.weights.begin(), input.weights.end(), weights.begin() + static_cast<std::ptrdiff_t>(s * nk));
    // the first bands of a cold start: the lowest Ritz vectors of the
    // pseudo-orbitals of the free atoms in the first potential, each with a
    // random part as Quantum ESPRESSO's 'atomic+random', with random
    // bands after them when they are fewer than the bands; the random bands as
    // they are when the orbitals are more than twice the bands (memory) or
    // linearly dependent
    auto start_atomic = [&](std::size_t row) {
        // the plane waves, and the rows of this process of a band group
        const std::size_t n = h.rows(), held_rows = (nc ? 2 : 1) * group.rows(h.plane_waves());
        // of spinors each orbital up and down: (phi, 0) and (0, phi)
        const int m = (nc ? 2 : 1) * h.atomic_functions(), total = std::max(m, nb);
        if (m > 2 * nb || static_cast<std::size_t>(total) > n) return;
        DeviceArray<Complex> start(held_rows * static_cast<std::size_t>(total));
        if (nc) {  // each orbital up and down along the axis of the first moments
            const std::size_t half = h.plane_waves(), a = static_cast<std::size_t>(h.atomic_functions());
            DeviceArray<Complex> orbitals(half * a);
            if (group.shared()) {  // of a band group the rows of each process, gathered
                DeviceArray<Complex> part(std::max<std::size_t>(group.rows(half) * a, 1));
                h.atomic(part.data());
                group.gather(part.data(), half, static_cast<int>(a), orbitals.data());
            } else {
                h.atomic(orbitals.data(), 0);  // of a spiral those of the spin up
            }
            std::vector<Complex> phi(half * a);
            orbitals.download(phi.data(), phi.size());
            // of a spiral, those of the spin down at k + q/2
            std::vector<Complex> phi_down;
            if (spiral) {
                h.atomic(orbitals.data(), 1);
                phi_down.resize(half * a);
                orbitals.download(phi_down.data(), phi_down.size());
            }
            // without spin-orbit coupling a random part in each orbital, the
            // same of its spinors up and down, which stay along the axis of
            // their atom and so do not turn the magnetization. Without it only
            // the rounding of many iterations gives the bands of a kind that
            // no orbital holds: three chromium atoms at 120 degrees, their
            // first bands solved to 1e-4 hartree, lost one below the Fermi
            // level
            if (!h.spin_orbit()) {
                randomize(phi, (options.seed * 1000003ULL + row) ^ 0x9E3779B97F4A7C15ULL);
                if (spiral) randomize(phi_down, (options.seed * 1000003ULL + row) ^ 0x9E3779B97F4A7C15ULL);
            }
            // the axis of the atom of each orbital, in the order of h.atomic
            std::vector<std::array<double, 3>> axes;
            if (!input.atom_axes.empty())
                for (std::size_t i = 0; i < input.atoms.size(); ++i)
                    for (const int l : input.species[static_cast<std::size_t>(input.atoms[i].species)].orbital_angular)
                        for (int q = 0; q < 2 * l + 1; ++q) axes.push_back(input.atom_axes[i]);
            auto both = spinors(phi, half, static_cast<int>(a), m, input.band_axis, axes);
            if (spiral) {  // the spin down of each spinor from the orbitals at k + q/2
                const auto down = spinors(phi_down, half, static_cast<int>(a), m, input.band_axis, axes);
                for (int b = 0; b < m; ++b)
                    std::copy_n(down.begin() + static_cast<std::ptrdiff_t>((2 * static_cast<std::size_t>(b) + 1) * half),
                                half, both.begin() + static_cast<std::ptrdiff_t>((2 * static_cast<std::size_t>(b) + 1) * half));
            }
            // with spin-orbit coupling, the orbitals up and down along the axis
            // of the moments keep the symmetry of space and spin that the
            // coupling conserves where the axis is one of the crystal's (Gamma
            // and Z of iron along [001]): a band of another kind, which none of
            // them holds, the solver never finds (iron along [001] lost one
            // below the Fermi level at Z); a random part in each spinor breaks
            // it. Without the coupling the bands are up and down along the
            // magnetization, as the orbitals start, and a random part of the
            // spin would only turn the magnetization, which nothing holds
            if (h.spin_orbit()) randomize(both, (options.seed * 1000003ULL + row) ^ 0x9E3779B97F4A7C15ULL);
            if (group.shared()) {  // the rows of this process of each component
                DeviceArray<Complex> whole, rows;
                whole.upload(both.data(), both.size());
                keep_rows(rows, whole.data(), half, 2 * static_cast<std::size_t>(m));
                check_cuda(cudaMemcpy(start.data(), rows.data(), held_rows * static_cast<std::size_t>(m) * sizeof(Complex),
                                      cudaMemcpyDeviceToDevice),
                           "cudaMemcpy");
            } else {
                check_cuda(cudaMemcpy(start.data(), both.data(), both.size() * sizeof(Complex), cudaMemcpyHostToDevice),
                           "cudaMemcpy");
            }
        } else {
            h.atomic(start.data());  // of a band group, the rows of this process
            // a random part in each orbital, as Quantum ESPRESSO's
            // 'atomic+random': the orbitals alone keep the symmetry of the
            // crystal, the residuals that grow the basis keep the kind of
            // their band, and a kind none of the lowest orbitals holds the
            // solver never finds (nickel in the diamond structure, GBRV's 13
            // orbitals per atom for 22 bands, lost a band at L and states
            // below the Fermi level in the field); of the k-point alone, as
            // the random bands, so that both spins start alike and a field
            // without moments stays without them
            jitter(start.data(), held_rows, group.first(h.plane_waves()), m,
                   (options.seed * 1000003ULL + row % nk) ^ 0x9E3779B97F4A7C15ULL, input.gamma);
        }
        Complex* work = start.data();
        Complex* random = psi.open(row, slot);
        if (m < nb)
            check_cuda(cudaMemcpy(work + held_rows * static_cast<std::size_t>(m),
                                  random + held_rows * static_cast<std::size_t>(m),
                                  held_rows * static_cast<std::size_t>(nb - m) * sizeof(Complex),
                                  cudaMemcpyDeviceToDevice),
                       "cudaMemcpy");
        try {
            std::vector<double> e, loose(static_cast<std::size_t>(total), 1e-2);
            davidson.solve(h, work, total, e, loose, 1, total);
        } catch (const std::invalid_argument&) {
            return;
        }
        check_cuda(cudaMemcpy(random, work, held_rows * bands * sizeof(Complex), cudaMemcpyDeviceToDevice),
                   "cudaMemcpy");
        psi.keep(row, slot);
    };
    // the residual norm of the bands of the first step: loose from random or
    // atomic bands; from the bands of the last run, tight, as Quantum ESPRESSO
    // starts the steps of dynamics (1e-6 Ry on the eigenvalues), since loose
    // bands there would give an output density worse than the input
    double tolerance = options.first_tolerance > 0.0 ? options.first_tolerance : (restart ? 1e-4 : 1e-2);
    double previous = std::numeric_limits<double>::infinity();
    // of a hybrid, the steps with the operator in use, the residual of the
    // first of them and that expected of the first with the next operator
    int operator_steps = 0;
    OperatorChanges operator_changes;
    double operator_accuracy = 0.0, operator_energy = std::numeric_limits<double>::infinity(),
           expected_accuracy = std::numeric_limits<double>::infinity();
    bool settled = false;
    // and the density of the bands of the operator, or of the mixture it is
    // made of (V_x is linear in their projector), the difference of the last
    // output density from it, and the share of the new bands taken last
    DeviceArray<Complex> operator_density, operator_residual, next_residual;
    double operator_share = 1.0;
    bool swings = false;
    // of a hybrid the sum of build_exchange over the last bands, of this pool
    double last_exchange = std::numeric_limits<double>::quiet_NaN();
    // the single-precision phase, of complex bands and of the real ones of
    // Gamma alike; the residual norms of its bands bounded below by twice
    // the rounding of single precision on the largest |H_GG| (the cutoff),
    // as residuals asked closer to the rounding stall its Davidson (iron on
    // an RTX A2000: 27 iterations a solve instead of 2 to 3, and bands too
    // low); left when the residual of the density is below its tolerance,
    // has not halved in three steps, or after half the steps allowed
    bool single_phase = options.mixed_precision && !group.shared();
    std::unique_ptr<DavidsonSingle> single_solver;  // made at its first use
    const double single_floor = 2.4e-7 * std::max(2.0 * input.cutoff, 1.0);
    std::vector<double> single_accuracies;
    // the memory of the single-precision solver of this thread given back
    // when the steps in double begin, which need it in large cells
    auto release_single = [&] { single_solver.reset(); };
    // the occupations of the step before, which weight the tolerance of each
    // band: tolerance / sqrt(|f|), never above the loose one of empty bands
    std::vector<double> held;
    // from the bands of the last run those of its last step: without them the
    // first step converged every empty band as tightly as the occupied ones,
    // which took more Davidson iterations than the steps a restart saves
    if (restart && options.first_held <= 0 && state->occupations.size() == spins * nk * bands)
        held = state->occupations;
    // of an excited state its own from the first step, those of its orbitals in
    // the bands of the start and not the ones these held there
    if (excited)
        held = occupy_followed(std::vector<double>(spins * bands, 0.0), nb, options.electrons,
                               options.total_magnetization, options.followed)
                   .f;
    for (const auto& o : options.followed)  // the empty ones as tight as the full ones
        held[static_cast<std::size_t>(o.spin) * bands + static_cast<std::size_t>(o.band)] = 1.0;
    // before them, the bands that may hold electrons (all by default)
    const std::size_t first_held = static_cast<std::size_t>(std::max(options.first_held, 0));
    std::vector<double> limits(bands);
    // the highest bands of the pair (s, k) of `row` that the solver may leave
    // open, at most a twentieth of them, whose slow convergence at the top of
    // the window, with nothing above them in the basis, took most of the
    // iterations (W250 at Gamma: the top 30 to 70 of 2100 bands, 2.8 eV above
    // the Fermi level, held 40 to 60 Rayleigh-Ritz of a step at 1 to 2.5
    // times their tolerance): in the first step of a cold start (before any
    // occupations) those above the electrons and four more; later those above
    // the last band that held electrons in the step before and four more,
    // whose eigenvalues lie above that of a converged band without electrons,
    // so that they hold none either. Without a cold start and occupations,
    // every band to its tolerance.
    auto buffer_of = [&](bool cold, std::size_t row) -> int {
        const int most = nb / 20;
        if (most < 1) return 0;
        if (held.empty()) {
            if (!cold) return 0;
            // of a fixed total moment the electrons of the spin of the row
            double filled = options.electrons / f_max;
            if (options.fixed_magnetization)
                filled = 0.5 * (options.electrons + (row < nk ? 1.0 : -1.0) * options.total_magnetization);
            const int occupied = static_cast<int>(std::ceil(filled - 1e-9));
            const int above = first_held > 0 ? nb - static_cast<int>(first_held) : nb - occupied - 4;
            return std::max(0, std::min(most, above));
        }
        int last = -1;  // the last band with electrons
        for (int b = nb - 1; b >= 0 && last < 0; --b)
            if (std::abs(held[row * bands + static_cast<std::size_t>(b)]) > 1e-10) last = b;
        return std::max(0, std::min(most, nb - last - 1 - 4));
    };
    // the pairs (s, k) of this pool, and the host threads that take them side
    // by side: small cells of many k-points, whose bands alone leave the GPU
    // idle; each thread its own Hamiltonian, solver, density and occupations
    std::vector<std::pair<std::size_t, std::size_t>> tasks;
    for (std::size_t k = 0; k < nk; ++k)
        for (std::size_t s = 0; s < spins; ++s)
            if (mine(s, k)) tasks.emplace_back(s, k);
    std::size_t largest = 0;
    for (const auto& m : millers) largest = std::max(largest, m.size());
    int threads = options.kpoint_threads;
    if (threads == 0) threads = (input.gamma || tasks.size() < 4 || largest * bands > 500000) ? 1 : 8;
    threads = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(std::max(threads, 1)), tasks.size()));
    if (input.gamma || nc || group.shared() || hybrid || with_held || excited) threads = 1;
    struct Worker {
        Hamiltonian h;
        Davidson davidson;
        std::unique_ptr<DavidsonSingle> single;  // made at its first use
        DeviceArray<double> rho, tau;  // its share of the density, and of a meta-GGA of tau
        std::vector<DeviceArray<double>> becsum;
        DeviceArray<Complex> slot;  // of bands kept on the host, those of its (s, k) on the device
        std::vector<double> values, limits, w;
        int iterations = 0, unconverged = 0;
        double band = 0.0;
        std::exception_ptr error;
        Worker(const Lattice& lattice, const Int3& grid, double cutoff, const std::vector<SpeciesProjectors>& species,
               const std::vector<Atom>& atoms, const Lattice* basis_, Kernels kernels)
            : h(lattice, grid, cutoff, species, atoms, basis_, kernels), davidson(kernels) {}
    };
    std::vector<std::unique_ptr<Worker>> workers;
    std::vector<DeviceArray<double>> veff_spin;  // the effective potential of each spin on the grid of the bands
    if (threads > 1) {
        for (int i = 0; i < threads; ++i) {
            workers.push_back(std::make_unique<Worker>(input.lattice, smooth, input.cutoff, input.species,
                                                       input.atoms, basis, input.kernels));
            if (ultrasoft) workers.back()->h.set_overlaps(overlaps);
            if (!hubbard_columns.empty()) workers.back()->h.set_hubbard_columns(hubbard_columns, hubbard_column_atoms);
            workers.back()->becsum.resize(spins);
            workers.back()->limits.resize(bands);
            workers.back()->w.resize(bands);
        }
        veff_spin.resize(spins);
        for (auto& v : veff_spin) v.resize(two_grids ? points_s : points);
        check_cuda(cudaStreamSynchronize(cudaStreamPerThread), "cudaStreamSynchronize");
    }
    // the threads of the workers, for the whole run (ended before the workers)
    std::unique_ptr<Crew> crew;
    if (threads > 1) crew = std::make_unique<Crew>(workers.size());
    // each task of tasks by one of the workers, f(worker, s, k); the work of
    // this thread done first, the errors of the workers raised here. The
    // tasks go to the worker that is free (the bands, of which the k-points
    // take different times) or, fixed, worker w takes the tasks w, w +
    // workers, ... in their order (the density, which each worker adds up:
    // the same sums in the same order at each run)
    auto side_by_side = [&](const std::function<void(Worker&, std::size_t, std::size_t)>& f, bool fixed) {
        check_cuda(cudaStreamSynchronize(cudaStreamPerThread), "cudaStreamSynchronize");
        // the GPU of this thread for the workers: a thread starts on the
        // first GPU, and a process on another GPU of its node had its workers
        // run there on the memory of its own (processes of a node sharing its
        // GPUs: the bands of ElectronicStructure hung)
        int device = 0;
        check_cuda(cudaGetDevice(&device), "cudaGetDevice");
        std::atomic<std::size_t> next{0};
        const std::size_t count = workers.size();
        for (auto& worker : workers) worker->error = nullptr;
        crew->run([&](std::size_t index) {
            Worker* wk = workers[index].get();
            try {
                check_cuda(cudaSetDevice(device), "cudaSetDevice");
                if (fixed)
                    for (std::size_t i = index; i < tasks.size(); i += count) f(*wk, tasks[i].first, tasks[i].second);
                else
                    for (std::size_t i = next++; i < tasks.size(); i = next++) f(*wk, tasks[i].first, tasks[i].second);
                check_cuda(cudaStreamSynchronize(cudaStreamPerThread), "cudaStreamSynchronize");
            } catch (...) {
                wk->error = std::current_exception();
                // the work of its stream done before the run goes on, as
                // without an error: a worker that failed with work left on
                // its stream (the first bands of the atoms) left the run
                // waiting for ever instead of raising
                static_cast<void>(cudaStreamSynchronize(cudaStreamPerThread));
            }
        });
        for (auto& worker : workers)
            if (worker->error) std::rethrow_exception(worker->error);
    };
    // the orbitals of an excited state, their bands those of now, and of each
    // spin S times them (rows of this process, its orbitals) at the start, and
    // those the bands of a level of partners are turned to (turn_partners):
    // the field settles with these held, a smooth function of the density for
    // the mixer, then they are taken anew from the orbitals found
    std::vector<FollowedOrbital> followed = options.followed;
    std::vector<double> followed_overlaps(followed.size(), 1.0);
    std::vector<DeviceArray<Complex>> references(spins), before(spins);
    bool in_partners = false;   // some level of partners was turned in this step
    std::vector<std::size_t> partners;  // the bands (s nb + b) of the levels turned, of this pool
    int steps_before = 0;       // steps with before as it is
    double first_before = 0.0;  // the residual of the first of them
    // of each spin, on the host: of the orbitals in partners the products <r|S|psi>
    // (r, orbital) of the bands found with before, of those of one subspace,
    // zero for the others; before and its residual where it was last changed
    std::vector<std::vector<std::complex<double>>> found_before(spins), last_before(spins), last_change(spins);
    Blas blas_followed(input.kernels);
    const std::size_t followed_rows = excited ? group.rows(h.plane_waves()) : 0;
    auto take_references = [&](std::vector<DeviceArray<Complex>>& into) {  // the bands of now
        for (std::size_t s = 0; s < spins; ++s) {
            std::vector<int> columns;
            for (const auto& o : followed)
                if (o.spin == static_cast<int>(s)) columns.push_back(o.band);
            if (columns.empty() || !mine(s, 0)) continue;
            const std::size_t n = followed_rows, m = columns.size();
            h.set_k(input.kpoints[0]);
            DeviceArray<Complex> taken(n * m);
            const Complex* of_s = psi.open(s, slot);
            for (std::size_t c = 0; c < m; ++c)
                check_cuda(cudaMemcpy(taken.data() + c * n, of_s + static_cast<std::size_t>(columns[c]) * n,
                                      n * sizeof(Complex), cudaMemcpyDeviceToDevice),
                           "cudaMemcpy of the orbitals followed");
            into[s].resize(n * m);
            if (!group.shared()) {
                h.apply_overlap(taken.data(), into[s].data(), static_cast<int>(m));
                continue;
            }
            copy_device(into[s], taken.data(), n * m);
            if (!h.has_overlap()) continue;
            const std::size_t np = static_cast<std::size_t>(h.projections());
            DeviceArray<Complex> p(np * m);
            h.project_part(taken.data(), static_cast<int>(m), p.data());
            group.sum(reinterpret_cast<double*>(p.data()), np * m * (input.gamma ? 1 : 2));
            h.add_overlap_part(p.data(), static_cast<int>(m), into[s].data());
        }
    };
    // <r|S|psi_b> of the references r (orbitals of spin s, bands) with bands
    auto products_with = [&](const DeviceArray<Complex>& of_references, std::size_t m, const Complex* of_s) {
        const std::size_t parts_ = input.gamma ? 1 : 2;
        const int ni = static_cast<int>(followed_rows), mi = static_cast<int>(m);
        DeviceArray<double> products(parts_ * m * bands);
        if (input.gamma)
            gamma_inner(blas_followed, followed_rows, of_references.data(), mi, of_s, nb, products.data(), mi, 0.0,
                        group.first(h.plane_waves()) == 0);
        else
            blas_followed.gemm(Op::C, Op::N, mi, nb, ni, make_cuDoubleComplex(1.0, 0.0), of_references.data(), ni,
                               of_s, ni, make_cuDoubleComplex(0.0, 0.0), reinterpret_cast<Complex*>(products.data()),
                               mi);
        if (group.shared()) group.sum(products.data(), products.size());
        std::vector<double> host(products.size());
        products.download(host.data(), host.size());
        std::vector<std::complex<double>> out(m * bands);
        for (std::size_t i = 0; i < out.size(); ++i)
            out[i] = input.gamma ? std::complex<double>(host[i]) : std::complex<double>(host[2 * i], host[2 * i + 1]);
        return out;
    };
    // the bands of now that are the orbitals: of largest overlap with those of
    // the start, and in a level of partners, whose bands are turned here, with
    // before
    auto follow_orbitals = [&]() {
        double turned = 0.0;
        partners.clear();
        std::vector<std::vector<std::complex<double>>> products_before(spins);
        std::vector<std::vector<char>> inside(spins);
        std::vector<double> squares(followed.size() * bands, 0.0), of_start(followed.size() * bands, 0.0);
        for (std::size_t s = 0; s < spins; ++s) {
            const auto row = eigenvalues.begin() + static_cast<std::ptrdiff_t>(s * bands);
            if (!mine(s, 0)) {
                std::fill_n(row, bands, 0.0);
                continue;
            }
            std::vector<std::size_t> own;
            std::vector<FollowedOrbital> of_spin;
            for (std::size_t i = 0; i < followed.size(); ++i)
                if (followed[i].spin == static_cast<int>(s)) {
                    own.push_back(i);
                    of_spin.push_back(followed[i]);
                }
            if (own.empty()) continue;
            const std::size_t n = followed_rows, m = own.size();
            Complex* of_s = psi.open(s, slot);
            auto products = products_with(before[s], m, of_s);
            std::vector<double> energies(row, row + static_cast<std::ptrdiff_t>(bands));
            std::vector<char> in_level;
            const double held_ = 0.5 * (options.electrons + (s == 0 ? 1.0 : -1.0) * options.total_magnetization);
            const auto levels =
                turn_partners(energies, products, of_spin, static_cast<int>(std::lround(held_)), in_level);
            for (const auto& level : levels) {
                for (int b = level.first; b < level.first + level.count; ++b)
                    partners.push_back(s * bands + static_cast<std::size_t>(b));
                const std::size_t c = static_cast<std::size_t>(level.count);
                DeviceArray<Complex> turn(c * c), old(n * c);
                turn.upload(reinterpret_cast<const Complex*>(level.turn.data()), c * c);
                Complex* const at = of_s + static_cast<std::size_t>(level.first) * n;
                check_cuda(cudaMemcpy(old.data(), at, n * c * sizeof(Complex), cudaMemcpyDeviceToDevice),
                           "cudaMemcpy of the partners");
                blas_followed.gemm(Op::N, Op::N, static_cast<int>(n), level.count, level.count,
                                   make_cuDoubleComplex(1.0, 0.0), old.data(), static_cast<int>(n), turn.data(),
                                   level.count, make_cuDoubleComplex(0.0, 0.0), at, static_cast<int>(n));
            }
            if (!levels.empty()) {
                turned = 1.0;
                std::copy(energies.begin(), energies.end(), row);
                psi.keep(s, slot);
                if (group.shared())
                    group.to_columns(psi.device(s).data(), h.plane_waves(), nb, shares[s].data(), 1);
            }
            products_before[s] = std::move(products);
            inside[s] = std::move(in_level);
            const auto with_start = products_with(references[s], m, of_s);
            for (std::size_t c = 0; c < m; ++c)
                for (std::size_t b = 0; b < bands; ++b) {
                    of_start[own[c] * bands + b] = std::norm(with_start[b * m + c]);
                    squares[own[c] * bands + b] =
                        inside[s][c] ? std::norm(products_before[s][b * m + c]) : of_start[own[c] * bands + b];
                }
        }
        sum(eigenvalues.data(), eigenvalues.size());
        sum(squares.data(), squares.size());
        sum(of_start.data(), of_start.size());
        sum(&turned, 1);
        in_partners = turned > 0.0;
        const auto found = assign_followed(followed, squares, nb, followed_overlaps);
        auto together = [&](std::size_t i, std::size_t j) {  // in one subspace
            return followed[j].spin == followed[i].spin &&
                   std::abs(followed[j].occupation - followed[i].occupation) < 1e-12;
        };
        for (std::size_t i = 0; i < followed.size(); ++i) {
            followed[i].band = found[i];
            // its weight in the subspace of the start
            followed_overlaps[i] = 0.0;
            for (std::size_t j = 0; j < followed.size(); ++j)
                if (together(i, j)) followed_overlaps[i] += of_start[j * bands + static_cast<std::size_t>(found[i])];
        }
        for (std::size_t s = 0; s < spins; ++s) {
            found_before[s].clear();
            std::vector<std::size_t> own;
            for (std::size_t i = 0; i < followed.size(); ++i)
                if (followed[i].spin == static_cast<int>(s)) own.push_back(i);
            const std::size_t m = own.size();
            if (products_before[s].empty()) continue;
            found_before[s].assign(m * m, 0.0);
            for (std::size_t r = 0; r < m; ++r)
                for (std::size_t c = 0; c < m; ++c)
                    if (inside[s][r] && inside[s][c] && together(own[r], own[c]))
                        found_before[s][c * m + r] =
                            products_before[s][static_cast<std::size_t>(followed[own[c]].band) * m + r];
        }
    };
    // before for the next steps: the orbitals found; in partners they are
    // y(x) of those held, x, and the change y - x turns them, step by step, in
    // the direction in which the energy falls, slowly where it hardly depends
    // on it. So with the last two changes d the step along d is that of the
    // secant, -<dx|dd> / <dd|dd>
    auto renew_before = [&](bool plain) {
        const auto held_before = [&]() {
            std::vector<std::vector<std::complex<double>>> out(spins);
            for (std::size_t s = 0; s < spins; ++s) {
                out[s].resize(before[s].size());
                if (!out[s].empty()) before[s].download(reinterpret_cast<Complex*>(out[s].data()), out[s].size());
            }
            return out;
        };
        const auto x = plain ? std::vector<std::vector<std::complex<double>>>(spins) : held_before();
        take_references(before);
        const auto now = plain ? x : held_before();
        for (std::size_t s = 0; s < spins; ++s) {
            const auto& of_found = found_before[s];
            if (plain || x[s].empty() || of_found.empty()) {
                last_before[s].clear();
                last_change[s].clear();
                continue;
            }
            const std::size_t n = followed_rows, m = x[s].size() / n;
            auto next = now[s];
            std::vector<std::complex<double>> change(n * m, 0.0);
            std::vector<char> in(m, 0);
            for (std::size_t r = 0; r < m; ++r) {
                double norm = 0.0;
                for (std::size_t c = 0; c < m; ++c) norm += std::norm(of_found[c * m + r]);
                if (!(norm > 0.0)) continue;
                in[r] = 1;
                // the part of the held orbital in the subspace found, of norm one
                for (std::size_t c = 0; c < m; ++c) {
                    const std::complex<double> u = std::conj(of_found[c * m + r]) / std::sqrt(norm);
                    if (std::norm(u) > 0.0)
                        for (std::size_t g = 0; g < n; ++g) change[r * n + g] += u * now[s][c * n + g];
                }
                for (std::size_t g = 0; g < n; ++g) change[r * n + g] -= x[s][r * n + g];
            }
            double products[4] = {0.0, 0.0, 0.0, 0.0};  // <dx|dd>, <dd|dd>, <d|d>, <x|x>
            const bool twice = last_change[s].size() == change.size();
            for (std::size_t r = 0; r < m; ++r)
                for (std::size_t g = r * n; g < (r + 1) * n && in[r]; ++g) {
                    products[2] += std::norm(change[g]);
                    products[3] += std::norm(x[s][g]);
                    if (!twice) continue;
                    const std::complex<double> dd = change[g] - last_change[s][g], dx = x[s][g] - last_before[s][g];
                    products[0] += std::real(std::conj(dx) * dd);
                    products[1] += std::norm(dd);
                }
            if (group.shared()) group.sum_host(products, 4);
            double share = 1.0;
            if (twice && products[1] > 0.0) {
                share = -products[0] / products[1];
                share = share > 0.0 ? std::min(std::max(share, 0.3), 50.0) : 1.0;
                // no more than some 0.3 of the orbital at once
                if (products[2] > 0.0)
                    share = std::min(share, std::max(1.0, 0.3 * std::sqrt(products[3] / products[2])));
            }
            for (std::size_t r = 0; r < m; ++r)
                for (std::size_t g = r * n; g < (r + 1) * n && in[r]; ++g) next[g] = x[s][g] + share * change[g];
            before[s].upload(reinterpret_cast<const Complex*>(next.data()), next.size());
            last_before[s] = x[s];
            last_change[s] = std::move(change);
        }
        steps_before = 0;
    };
    if (excited && options.follow) {
        take_references(references);
        take_references(before);
    }
    double last_field = 0.0;  // of the dipole correction, of the last rho_in
    // the checks of the window of bands once converged (check_window), each
    // run at most so many times
    constexpr int kWindowChecks = 8;
    int window_checks = 0;
    // the step to which a field goes on whose two energies do not agree, and
    // the steps it goes on at most (below): of 36 fields of hydrogen above aluminium
    // that ever agreed the last did after 15
    constexpr int kPatience = 15;
    int patience = -1;
    // the most rounds of the exchange of bands held at a k-point
    constexpr int kHeldRounds = 30;
    for (int iteration = 1; iteration <= options.max_iterations; ++iteration) {
        // the potential of rho_in
        if (iteration == 1) result.times.setup += clock.lap();
        const PotentialEnergies e = nc ? pot.compute_noncollinear(rho_in.data(), hxc.data(), axis, terms)
                                       : pot.compute(rho_in.data(), hxc.data(), meta ? tau_in.data() : nullptr,
                                                     meta ? vtau.data() : nullptr);
        last_field = e.field;
        if (meta) vtau_b = vtau_of_bands(vtau);
        update_strengths(hxc);
        double paw_energy = 0.0, hubbard_energy = 0.0, hubbard_vn = 0.0;
        if (paw) {
            e1 = one(becsum_in, onecenter);
            // the one-center strengths made symmetric too, as QE does: its
            // quadrature of directions is not
            symmetric_strengths(onecenter);
            add_onecenter(onecenter);
            paw_energy = e1;
            for (std::size_t s = 0; s < sets; ++s)
                for (std::size_t i = 0; i < becsum_in[s].size(); ++i) paw_energy -= onecenter[s][i] * becsum_in[s][i];
        }
        if (hubbard) result.hubbard = hubbard_of(becsum_in, imaginary_in, true, &hubbard_vn);
        result.times.potentials += clock.lap();
        copy_device(last_in_d, in_d.data(), in_d.size());
        // the bands
        ScfStep step;
        step.tolerance = tolerance;
        if (threads > 1) {
            // the potential of each spin once, then the k-points on the workers
            for (std::size_t s = 0; s < spins; ++s) {
                add_kernel<<<blocks(points), kThreads>>>(points, local.data(), hxc.data() + s * points, veff.data());
                check_cuda(cudaGetLastError(), "the effective potential");
                if (two_grids) {
                    pot.to_sphere(veff.data(), veff_dense_g.data(), 1);
                    pot_s->from_sphere(veff_dense_g.data(), veff_spin[s].data(), 1);
                } else {
                    check_cuda(cudaMemcpy(veff_spin[s].data(), veff.data(), points * sizeof(double),
                                          cudaMemcpyDeviceToDevice),
                               "cudaMemcpy");
                }
            }
            for (auto& worker : workers) worker->iterations = worker->unconverged = 0;
            side_by_side([&](Worker& wk, std::size_t s, std::size_t k) {
                wk.h.set_k(input.kpoints[k]);
                wk.h.set_potential(veff_spin[s].data());
                if (meta) wk.h.set_tau_potential(vtau_b + s * points_b);
                if (ultrasoft || hubbard) set_strengths_of(wk.h, s);
                const double loose = std::max(tolerance, 1e-2);
                for (std::size_t b = 0; b < bands; ++b) {
                    const double f = held.empty() ? (first_held > 0 && b >= first_held ? 0.0 : 1.0)
                                                   : std::abs(held[(s * nk + k) * bands + b]);
                    wk.limits[b] = f > 1e-10 ? std::min(loose, tolerance / std::sqrt(std::min(f, 1.0))) : loose;
                    if (single_phase) wk.limits[b] = std::max(wk.limits[b], single_floor);
                }
                const std::size_t row = s * nk + k;
                Complex* of_k = psi.open(row, wk.slot);
                if (iteration == 1 && !restart && wk.h.atomic_functions() > 0) {
                    // the lowest Ritz vectors of the pseudo-orbitals, as start_atomic
                    const std::size_t n = wk.h.plane_waves();
                    const int m = wk.h.atomic_functions(), total = std::max(m, nb);
                    if (m <= 2 * nb && static_cast<std::size_t>(total) <= n) {
                        DeviceArray<Complex> start(n * static_cast<std::size_t>(total));
                        wk.h.atomic(start.data());
                        // with a random part of the k-point, as start_atomic
                        jitter(start.data(), n, 0, m, (options.seed * 1000003ULL + k) ^ 0x9E3779B97F4A7C15ULL,
                               input.gamma);
                        if (m < nb)
                            check_cuda(cudaMemcpy(start.data() + n * static_cast<std::size_t>(m),
                                                  of_k + n * static_cast<std::size_t>(m),
                                                  n * static_cast<std::size_t>(nb - m) * sizeof(Complex),
                                                  cudaMemcpyDeviceToDevice),
                                       "cudaMemcpy");
                        bool solved = true;
                        try {
                            std::vector<double> ev, first(static_cast<std::size_t>(total), 1e-2);
                            wk.davidson.solve(wk.h, start.data(), total, ev, first, 1, total);
                        } catch (const std::invalid_argument&) {
                            solved = false;
                        }
                        if (solved)
                            check_cuda(cudaMemcpy(of_k, start.data(), n * bands * sizeof(Complex),
                                                  cudaMemcpyDeviceToDevice),
                                       "cudaMemcpy");
                        if (single_phase) wk.davidson.release();  // as after start_atomic
                    }
                }
                const auto r = single_phase
                                   ? (wk.single ? *wk.single : *(wk.single = std::make_unique<DavidsonSingle>(input.kernels)))
                                         .solve(wk.h, of_k, nb, wk.values, wk.limits,
                                                     options.davidson_iterations, options.davidson_basis * nb)
                                   : wk.davidson.solve(wk.h, of_k, nb, wk.values, wk.limits,
                                                       options.davidson_iterations, options.davidson_basis * nb,
                                                       buffer_of(iteration == 1 && !restart, row));
                psi.keep(row, wk.slot);
                wk.iterations += r.iterations;
                wk.unconverged += nb - r.converged;
                std::copy(wk.values.begin(), wk.values.end(),
                          eigenvalues.begin() + static_cast<std::ptrdiff_t>(row * bands));
            }, false);
            for (auto& worker : workers) {
                step.davidson += worker->iterations;
                step.unconverged += worker->unconverged;
            }
        }
        // the bands of (s, k), H at k; with a set, in the exact exchange of its
        // bands (ScfInput::held_exchange)
        auto solve_bands = [&](std::size_t s, std::size_t k, const ExchangeBands* set) {
            add_kernel<<<blocks(points), kThreads>>>(points, local.data(), hxc.data() + s * points, veff.data());
            check_cuda(cudaGetLastError(), "the effective potential");
            if (nc)  // and B
                check_cuda(cudaMemcpy(veff.data() + points, hxc.data() + points, 3 * points * sizeof(double),
                                      cudaMemcpyDeviceToDevice),
                           "cudaMemcpy");
            set_potential(veff);
            if (meta) h.set_tau_potential(vtau_b + s * points_b);
            if (hybrid) h.use_exchange(exchange_slot(s, k));
            if (ultrasoft || hubbard) set_strengths_of(h, s);
            const double loose = std::max(tolerance, 1e-2);
            for (std::size_t b = 0; b < bands; ++b) {
                const double f = held.empty() ? (first_held > 0 && b >= first_held ? 0.0 : 1.0)
                                               : std::abs(held[(s * nk + k) * bands + b]);
                limits[b] = f > 1e-10 ? std::min(loose, tolerance / std::sqrt(std::min(f, 1.0))) : loose;
                if (single_phase) limits[b] = std::max(limits[b], single_floor);
            }
            if (iteration == 1 && !restart && h.atomic_functions() > 0) {
                start_atomic(s * nk + k);
                // the double-precision solver of the start not kept beside
                // the single-precision one (250 tungsten atoms: 29 GB)
                if (single_phase) davidson.release();
            }
            Complex* of_k = psi.open(s * nk + k, slot);
            if (set != nullptr)  // the first bands without the exchange, for the first round
                for (double& limit : limits) limit = std::max(limit, 1e-4);
            auto r = single_phase
                         ? (single_solver ? *single_solver
                                          : *(single_solver = std::make_unique<DavidsonSingle>(input.kernels)))
                               .solve(h, of_k, nb, values, limits, options.davidson_iterations,
                                      options.davidson_basis * nb)
                         : davidson.solve(h, of_k, nb, values, limits, options.davidson_iterations,
                                          options.davidson_basis * nb,
                                          buffer_of(iteration == 1 && !restart, s * nk + k));
            if (set != nullptr) {
                // V_x of the bands held is a fixed linear operator. Lin's
                // compression of it on the bands is exact on their span
                // and above V_x elsewhere: the bands found with it, V_x
                // compressed on them, and so on, the eigenvalues from
                // above to those of V_x itself
                const std::size_t wanted = first_held > 0 ? std::min(first_held, bands) : bands;
                const std::vector<double> none(bands, 0.0);
                for (std::size_t b = 0; b < bands; ++b) limits[b] = b < wanted ? tolerance : std::max(tolerance, 1e-2);
                double change = std::numeric_limits<double>::infinity();
                int rounds = 0;
                for (; rounds < kHeldRounds && change > options.held_tolerance; ++rounds) {
                    step.davidson += r.iterations;
                    h.set_exchange_k(of_k, nb, none.data(), *set, xc::kHseFraction, xc::kHseScreening, exchange_cutoff,
                                     0, nullptr, pair_augmentation.get());
                    const std::vector<double> last = values;
                    r = davidson.solve(h, of_k, nb, values, limits, options.davidson_iterations,
                                       options.davidson_basis * nb, 0);
                    change = 0.0;
                    for (std::size_t b = 0; b < wanted; ++b) change = std::max(change, std::abs(values[b] - last[b]));
                }
                if (change > options.held_tolerance) step.unconverged += static_cast<int>(wanted);
                result.held_rounds = std::max(result.held_rounds, rounds);
                h.clear_exchange();
            }
            psi.keep(s * nk + k, slot);
            step.davidson += r.iterations;
            step.unconverged += nb - r.converged;
            std::copy(values.begin(), values.end(),
                      eigenvalues.begin() + static_cast<std::ptrdiff_t>((s * nk + k) * bands));
            if (group.shared()) {  // the share of whole columns of this process
                shares[s * nk + k].resize(h.rows() * static_cast<std::size_t>(share_count));
                group.to_columns(psi.device(s * nk + k).data(), h.plane_waves(), nb, shares[s * nk + k].data(),
                                 nc ? 2 : 1);
            }
        };
        for (std::size_t s = 0; s < spins && with_held; ++s) {
            const ExchangeBands set = held_bands(s);
            if (pair_augmentation != nullptr) {
                pair_augmentation->hold(set);
                pair_augmentation->set_forces(0.0);
            }
            for (std::size_t k = 0; k < nk; ++k) {
                if (!mine(s, k)) continue;
                h.set_k(input.kpoints[k]);
                solve_bands(s, k, &set);
            }
        }
        for (std::size_t k = 0; k < nk && threads == 1 && !with_held; ++k) {
            if (!any_mine(k)) continue;
            h.set_k(input.kpoints[k]);
            for (std::size_t s = 0; s < spins; ++s)
                if (mine(s, k)) solve_bands(s, k, nullptr);
        }
        if (input.ranks > 1) {  // the eigenvalues of every pool
            for (std::size_t s = 0; s < spins; ++s)
                for (std::size_t k = 0; k < nk; ++k)
                    if (!mine(s, k))
                        std::fill_n(eigenvalues.begin() + static_cast<std::ptrdiff_t>((s * nk + k) * bands), bands, 0.0);
            sum(eigenvalues.data(), eigenvalues.size());
            double count = step.davidson;
            sum(&count, 1);
            step.davidson = static_cast<int>(std::lround(count));
            count = step.unconverged;
            sum(&count, 1);
            step.unconverged = static_cast<int>(std::lround(count));
        }
        result.times.bands += clock.lap();
        if (excited && options.follow) {
            follow_orbitals();
            // the references of the later steps: orthonormal at the atoms of now
            if (iteration == 1) take_references(references);
        }
        // one Fermi level, or with a fixed total moment one of each spin
        Occupation occ =
            excited ? occupy_followed(eigenvalues, nb, options.electrons, options.total_magnetization, followed)
            : options.fixed_magnetization
                ? occupy_fixed_moment(eigenvalues, weights, nb, options.electrons, options.total_magnetization,
                                      options.smearing, options.sigma)
                : occupy(eigenvalues, weights, nb, options.electrons, f_max, options.smearing, options.sigma);
        if (options.window) {  // the states of a window in place of the electrons
            const std::size_t counted = options.first_held > 0
                                            ? std::min(bands, static_cast<std::size_t>(options.first_held))
                                            : bands;
            const auto step_at = [&](double from) {  // the part of the states below an edge, from hartree above it
                if (options.window_width > 0.0)
                    return smeared_occupation(Smearing::Gaussian, from / options.window_width);
                return from <= 0.0 ? 1.0 : 0.0;
            };
            for (std::size_t i = 0; i < occ.f.size(); ++i)
                occ.f[i] = i % bands < counted ? std::abs(step_at(eigenvalues[i] - options.window_high) -
                                                          step_at(eigenvalues[i] - options.window_low))
                                               : 0.0;
            DeviceArray<double> of_bands;
            copy_device(of_bands, hxc, parts * points);
            result.potential.resize(parts * points);
            for (std::size_t s = 0; s < spins; ++s) {  // V_loc is in V alone of spinors
                add_kernel<<<blocks(points), kThreads>>>(points, local.data(), hxc.data() + s * points,
                                                         of_bands.data() + s * points);
                check_cuda(cudaGetLastError(), "the effective potential");
            }
            of_bands.download(result.potential.data(), result.potential.size());
        }
        // the output density and the energy
        rho_out.zero();
        if (two_grids) rho_s.zero();
        if (meta) tau_bands.zero();
        if (ultrasoft || hubbard) {
            for (auto& b : becsum) b.assign(pair_offsets.back(), 0.0);
            for (auto& b : becsum_d) b.resize((nc ? (hubbard ? 8 : 4) : 1) * pair_offsets.back());
        }
        double band = 0.0, ace = 0.0;  // of a hybrid, sum f <psi|V_x|psi> / f_max of the operator of the run
        if (ultrasoft || hubbard)  // the occupations of the projectors gathered on the device
            for (auto& b : becsum_d) b.zero();
        if (threads > 1) {
            // each worker its share of the density and of the occupations,
            // added here
            const std::size_t per = two_grids ? points_s : points;
            for (auto& worker : workers) {
                worker->band = 0.0;
                worker->rho.resize(spins * per);
                worker->rho.zero();
                if (meta) {
                    worker->tau.resize(spins * points_b);
                    worker->tau.zero();
                }
                if (ultrasoft || hubbard)
                    for (auto& b : worker->becsum) {
                        b.resize(pair_offsets.back());
                        b.zero();
                    }
            }
            side_by_side([&](Worker& wk, std::size_t s, std::size_t k) {
                wk.h.set_k(input.kpoints[k]);
                const std::size_t row = (s * nk + k) * bands;
                for (std::size_t b = 0; b < bands; ++b) {
                    wk.w[b] = weights[s * nk + k] * f_max * occ.f[row + b];
                    wk.band += wk.w[b] * eigenvalues[row + b];
                }
                const Complex* of_k = psi.open(s * nk + k, wk.slot);
                wk.h.add_density(of_k, nb, wk.w.data(), wk.rho.data() + s * per);
                if (meta) wk.h.add_tau(of_k, nb, wk.w.data(), wk.tau.data() + s * points_b);
                if (ultrasoft || hubbard) wk.h.add_becsum_device(of_k, nb, wk.w.data(), wk.becsum[s].data());
            }, true);
            DeviceArray<double>& target = two_grids ? rho_s : rho_out;
            for (auto& worker : workers) {
                band += worker->band;
                add_kernel<<<blocks(spins * per), kThreads>>>(spins * per, target.data(), worker->rho.data(),
                                                             target.data());
                check_cuda(cudaGetLastError(), "the density of the workers");
                if (meta) {
                    add_kernel<<<blocks(spins * points_b), kThreads>>>(spins * points_b, tau_bands.data(),
                                                                       worker->tau.data(), tau_bands.data());
                    check_cuda(cudaGetLastError(), "the kinetic energy density of the workers");
                }
                if (ultrasoft || hubbard)
                    for (std::size_t s = 0; s < spins; ++s) {
                        add_kernel<<<blocks(pair_offsets.back()), kThreads>>>(
                            pair_offsets.back(), becsum_d[s].data(), worker->becsum[s].data(), becsum_d[s].data());
                        check_cuda(cudaGetLastError(), "the occupations of the workers");
                    }
            }
        }
        for (std::size_t k = 0; k < nk && threads == 1; ++k) {
            if (!any_mine(k)) continue;
            h.set_k(input.kpoints[k]);
            for (std::size_t s = 0; s < spins; ++s) {
                if (!mine(s, k)) continue;
                const std::size_t row = (s * nk + k) * bands;
                for (std::size_t b = 0; b < bands; ++b) {
                    w[b] = weights[s * nk + k] * f_max * occ.f[row + b];
                    band += w[b] * eigenvalues[row + b];
                }
                // of a band group, the density of a share of the bands on each
                // process, the occupations of the projectors whole on each
                // from the rows of every band
                // (of bands kept on the host, copied to the device once)
                const Complex* share = bands_of(s * nk + k);
                const Complex* of_k = group.shared() ? psi.device(s * nk + k).data() : share;
                h.add_density(share, share_count, w.data() + share_first,
                              two_grids ? rho_s.data() + s * points_s : rho_out.data() + s * points);
                if (meta) h.add_tau(share, share_count, w.data() + share_first, tau_bands.data() + s * points_b);
                if (hybrid) {
                    h.use_exchange(exchange_slot(s, k));
                    ace += weights[s * nk + k] * h.exchange_expectation(of_k, nb, occ.f.data() + row);
                }
                if (ultrasoft || hubbard) h.add_becsum_device(of_k, nb, w.data(), becsum_d[s].data());
            }
        }
        if (group.shared()) {  // the shares of the band group, every component (of spinors n and m)
            if (!ultrasoft)  // with augmentation on the sphere, once each process has added a part of it
                group.sum(two_grids ? rho_s.data() : rho_out.data(), parts * (two_grids ? points_s : points));
        }
        if ((ultrasoft || hubbard) && nc) {  // n, x, y, z of spinors in one
            const std::size_t pairs = pair_offsets.back();
            std::vector<double> all(becsum_d[0].size());
            becsum_d[0].download(all.data(), all.size());
            for (std::size_t c = 0; c < 4; ++c)
                std::copy(all.begin() + static_cast<std::ptrdiff_t>(c * pairs),
                          all.begin() + static_cast<std::ptrdiff_t>((c + 1) * pairs), becsum[c].begin());
            // with DFT+U the imaginary parts of the orbitals' after them
            for (std::size_t index = 0; index < hubbard_blocks.size(); ++index) {
                const HubbardBlock& b = hubbard_blocks[index];
                const int d = 2 * b.l + 1;
                for (std::size_t c = 0; c < 4; ++c) {
                    std::size_t k = imaginary_offsets[index] + c * static_cast<std::size_t>(d * (d - 1) / 2);
                    for (int x = 0; x < d; ++x)
                        for (int y = x + 1; y < d; ++y, ++k) imaginary_out[k] = all[(4 + c) * pairs + pair_index(b, x, y)];
                }
            }
        } else if (ultrasoft || hubbard) {
            for (std::size_t s = 0; s < spins; ++s) becsum_d[s].download(becsum[s].data(), becsum[s].size());
        }
        if (input.ranks > 1) {  // the densities and occupations of every pool
            sum(&band, 1);
            if (hybrid) sum(&ace, 1);
            if (!ultrasoft) {  // with augmentation on the sphere, once each pool has added a part of it
                DeviceArray<double>& partial = two_grids ? rho_s : rho_out;
                std::vector<double> host(parts * (two_grids ? points_s : points));
                partial.download(host.data(), host.size());
                sum(host.data(), host.size());
                partial.upload(host.data(), host.size());
            }
            if (ultrasoft || hubbard)
                for (auto& b : becsum) sum(b.data(), b.size());
            if (!imaginary_out.empty()) sum(imaginary_out.data(), imaginary_out.size());
        }
        if (nc && !options.magnetization) {  // held at zero: the charge alone
            double* target = two_grids ? rho_s.data() : rho_out.data();
            const std::size_t at = two_grids ? points_s : points;
            check_cuda(cudaMemset(target + at, 0, 3 * at * sizeof(double)), "no magnetization");
        }
        if (options.spiral_flat) {  // that of k and -k together
            double* target = two_grids ? rho_s.data() : rho_out.data();
            const std::size_t at = two_grids ? points_s : points;
            check_cuda(cudaMemset(target + 3 * at, 0, at * sizeof(double)), "no magnetization along z");
        }
        if (hubbard) {
            // the occupations of the orbitals, symmetric; on a cold start the
            // first output ones are taken as input, as Quantum ESPRESSO does
            // (of spinors complex, the imaginary parts with them)
            if (nc)
                spinor_symmetric(becsum, imaginary_out);
            else
                for (std::size_t s = 0; s < spins; ++s)
                    if (!ultrasoft) symmetrizer.occupations(becsum[s], pair_offsets, atom_angular);
            if (iteration == 1 && !restart) {
                // the strengths of the bands on what comes in
                hubbard_vn = hubbard_cross(becsum_in, imaginary_in, becsum, imaginary_out);
                for (const auto& b : hubbard_blocks)
                    for (int x = 0; x < 2 * b.l + 1; ++x)
                        for (int y = x; y < 2 * b.l + 1; ++y) {
                            const std::size_t k = pair_index(b, x, y);
                            for (std::size_t s = 0; s < sets; ++s) becsum_in[s][k] = becsum[s][k];
                        }
                imaginary_in = imaginary_out;
                result.hubbard = hubbard_of(becsum_in, imaginary_in, false, nullptr);
            }
            hubbard_energy = result.hubbard - hubbard_vn;
        }
        // of a hybrid the band energy counts the exact exchange twice. With
        // the operator of other bands P0, 1/2 Tr P V[P] of these is Tr P V[P0]
        // - 1/2 Tr P0 V[P0] to second order in P - P0
        double exchange_ace = hybrid ? xc::kHseFraction * 0.5 * f_max * ace : 0.0;
        if (hybrid && options.exchange_each_step) exchange_ace = xc::kHseFraction * 0.5 * f_max * operator_exchange;
        // what the energy of the step holds as the exchange energy
        result.exchange_ace = hybrid ? xc::kHseFraction * f_max * ace - exchange_ace : 0.0;
        const double energy = band - exchange_ace - e.hxc_density + e.hartree + e.xc + e.dipole_energy + e.constraint_energy +
                              input.ewald + occ.entropy + paw_energy + hubbard_energy;
        if (two_grids) {
            // the smooth density on the start of the dense sphere
            pot_s->to_sphere(rho_s.data(), smooth_g.data(), ns);
            components.zero();
            for (std::size_t s = 0; s < parts; ++s)
                check_cuda(cudaMemcpy(components.data() + s * ng, smooth_g.data() + s * ng_s, ng_s * sizeof(Complex),
                                      cudaMemcpyDeviceToDevice),
                           "cudaMemcpy");
        } else {
            pot.to_sphere(rho_out.data(), components.data(), ns);
        }
        // of pools and band groups, each process the density of its bands and
        // the augmentation of a part of the sphere, then their sum
        if (ultrasoft && nc) {  // n as a scalar, (x, y, z) as an axial vector, each augmented
            symmetrizer.occupations(becsum[0], pair_offsets, atom_angular);
            symmetrizer.magnetic_occupations(becsum, pair_offsets, atom_angular);
            for (std::size_t c = 0; c < 4; ++c)
                aug.add_density(becsum[c], components.data() + c * ng, share_rank, share_ranks);
        } else if (ultrasoft) {  // the occupations made symmetric, the augmentation of each spin
            for (std::size_t s = 0; s < spins; ++s) {
                symmetrizer.occupations(becsum[s], pair_offsets, atom_angular);
                aug.add_density(becsum[s], components.data() + s * ng, share_rank, share_ranks);
            }
        }
        if (ultrasoft && group.shared()) group.sum(reinterpret_cast<double*>(components.data()), 2 * parts * ng);
        if (ultrasoft && input.ranks > 1) {
            std::vector<Complex> host(parts * ng);
            components.download(host.data(), host.size());
            sum(reinterpret_cast<double*>(host.data()), 2 * host.size());
            components.upload(host.data(), host.size());
        }
        if (nc) {  // the charge as a scalar, the magnetization as an axial vector
            symmetrizer.density(components.data(), 1);
            symmetrizer.magnetization(components.data() + ng);
        } else {
            symmetrizer.density(components.data(), ns);
        }
        if (ultrasoft || two_grids || symmetrizer.active()) pot.from_sphere(components.data(), rho_out.data(), ns);
        if (meta) finish_tau();
        if (ns == 2) {
            to_total_kernel<<<blocks(ng), kThreads>>>(ng, components.data(), out_d.data());
            check_cuda(cudaGetLastError(), "the total density");
        } else {
            check_cuda(cudaMemcpy(out_d.data(), components.data(), parts * ng * sizeof(Complex),
                                  cudaMemcpyDeviceToDevice),
                       "cudaMemcpy");
        }
        result.times.density += clock.lap();
        const double accuracy =
            mixer.residual_energy(in_d.data(), out_d.data()) +
            (hubbard ? hubbard_residual(becsum_in, imaginary_in, becsum, imaginary_out) : 0.0);
        if (!std::isfinite(energy) || !std::isfinite(accuracy))
            throw std::runtime_error("the energy or the density is not finite");
        step.energy = energy;
        step.accuracy = accuracy;
        // the free energy of Kohn and Sham of the output: band - int V_Hxc[rho_in]
        // rho_out + E_Hxc[rho_out], with PAW E^1 of the output occupations less
        // the strengths of the input on them, with DFT+U E_U of them less the
        // same. Of a hybrid the exchange is that of the operator in both
        // energies, whose change operator_changes follows
        const auto energy_of_output = [&] {
            hxc_output.resize(parts * points);
            vtau_output.resize(meta ? spins * points : 0);
            const PotentialEnergies e_o =
                nc ? pot.compute_noncollinear(rho_out.data(), hxc_output.data(), axis, terms)
                   : pot.compute(rho_out.data(), hxc_output.data(), meta ? tau_out.data() : nullptr,
                                 meta ? vtau_output.data() : nullptr);
            double of_atoms = 0.0;
            if (paw) {
                std::vector<std::vector<double>> strengths_o(sets);
                of_atoms = one(becsum, strengths_o);
                for (std::size_t s = 0; s < sets; ++s)
                    for (std::size_t i = 0; i < becsum[s].size(); ++i) of_atoms -= onecenter[s][i] * becsum[s][i];
            }
            // (at the first step of a cold start the strengths of the bands are
            // no longer those of becsum_in, and hubbard_vn is of the output)
            if (hubbard)
                of_atoms += hubbard_of(becsum, imaginary_out, false, nullptr) -
                            (iteration == 1 && !restart
                                 ? hubbard_vn
                                 : hubbard_cross(becsum_in, imaginary_in, becsum, imaginary_out));
            double of_output = band - exchange_ace - pot.integral(hxc.data(), rho_out.data(), static_cast<int>(parts)) +
                               e_o.hartree + e_o.xc + e_o.dipole_energy + e_o.constraint_energy + input.ewald +
                               occ.entropy + of_atoms;
            if (meta) of_output -= pot.integral(vtau.data(), tau_out.data(), static_cast<int>(spins));
            return of_output;
        };
        step.output_energy = outputs ? energy_of_output() : std::numeric_limits<double>::quiet_NaN();
        step.fermi = occ.fermi;
        step.magnetization = 0.0;
        if (ns == 2) {  // the component G = 0 of the magnetization
            Complex m0{};
            check_cuda(cudaMemcpy(&m0, out_d.data() + ng, sizeof(Complex), cudaMemcpyDeviceToHost), "cudaMemcpy");
            step.magnetization = m0.x * input.lattice.volume;
            // and the integral of |m| over the cell, on the grid
            absolute_m.resize(points);
            absolute_difference_kernel<<<blocks(points), kThreads>>>(points, rho_out.data(), rho_out.data() + points,
                                                                    absolute_m.data());
            check_cuda(cudaGetLastError(), "the absolute magnetization");
            step.absolute_magnetization = pot.integral(absolute_m.data(), nullptr, 1);
        } else if (nc) {  // the vector, and the integral of |m|
            Complex m0[3];
            for (int c = 0; c < 3; ++c)
                check_cuda(cudaMemcpy(m0 + c, out_d.data() + static_cast<std::size_t>(c + 1) * ng, sizeof(Complex),
                                      cudaMemcpyDeviceToHost),
                           "cudaMemcpy");
            for (int c = 0; c < 3; ++c) step.moment[static_cast<std::size_t>(c)] = m0[c].x * input.lattice.volume;
            step.magnetization = std::sqrt(step.moment[0] * step.moment[0] + step.moment[1] * step.moment[1] +
                                           step.moment[2] * step.moment[2]);
            absolute_m.resize(points);
            length_kernel<<<blocks(points), kThreads>>>(points, rho_out.data() + points, absolute_m.data());
            check_cuda(cudaGetLastError(), "the absolute magnetization");
            step.absolute_magnetization = pot.integral(absolute_m.data(), nullptr, 1);
        }
        step.memory = pool_memory();
        result.steps.push_back(step);
        result.iterations = iteration;
        result.energy = energy;
        result.band = band;
        result.one_electron = band - e.hxc_density;
        result.hartree = e.hartree;
        result.xc = e.xc;
        result.xc_entropy = e.xc_entropy;
        result.dipole_energy = e.dipole_energy;
        result.constraint_energy = e.constraint_energy;
        result.entropy = occ.entropy;
        result.fermi = occ.fermi;
        result.lowest_empty = occ.lowest_empty;
        result.fermi_levels = occ.levels;
        result.eigenvalues = eigenvalues;
        result.occupations = occ.f;
        if (adaptive && any_taken) {
            // Herbst and Levitt, J. Comput. Phys. 459, 111127 (2022): this step
            // tried the input taken + trial delta; along delta, in u = 1 at this
            // trial, the energy phi(u) = E + u a - u^2 b / 2 with
            // a = <d rho_out, V_out - V> of the step taken (its residual in
            // potential) and b = <d rho_out, d V_in - d V_out>, d of this trial
            // from the step taken; a good model (its prediction within a tenth
            // of the change, convex) places the next trial at its minimum
            const std::size_t n = parts * points;
            d_out.resize(n);
            d_v.resize(n);
            d_vo.resize(n);
            d_r.resize(n);
            difference_kernel<<<blocks(n), kThreads>>>(n, rho_out.data(), taken_out.data(), d_out.data());
            difference_kernel<<<blocks(n), kThreads>>>(n, hxc.data(), taken_hxc.data(), d_v.data());
            difference_kernel<<<blocks(n), kThreads>>>(n, hxc_output.data(), taken_hxc_out.data(), d_vo.data());
            difference_kernel<<<blocks(n), kThreads>>>(n, taken_hxc_out.data(), taken_hxc.data(), d_r.data());
            check_cuda(cudaGetLastError(), "the differences of a step");
            const int c = static_cast<int>(parts);
            double a = pot.integral(d_out.data(), d_r.data(), c);
            double b = pot.integral(d_out.data(), d_v.data(), c) - pot.integral(d_out.data(), d_vo.data(), c);
            if (meta) {  // tau and V_tau alike
                const std::size_t m = spins * points;  // of collinear spins that of the density
                if (m != n) throw std::logic_error("tau of as many components as the density");
                difference_kernel<<<blocks(m), kThreads>>>(m, tau_out.data(), taken_tau_out.data(), d_out.data());
                difference_kernel<<<blocks(m), kThreads>>>(m, vtau.data(), taken_vtau.data(), d_v.data());
                difference_kernel<<<blocks(m), kThreads>>>(m, vtau_output.data(), taken_vtau_out.data(), d_vo.data());
                difference_kernel<<<blocks(m), kThreads>>>(m, taken_vtau_out.data(), taken_vtau.data(), d_r.data());
                check_cuda(cudaGetLastError(), "the differences of tau of a step");
                const int t = static_cast<int>(spins);
                a += pot.integral(d_out.data(), d_r.data(), t);
                b += pot.integral(d_out.data(), d_v.data(), t) - pot.integral(d_out.data(), d_vo.data(), t);
            }
            const double change = step.output_energy - taken_energy;
            const double ratio = std::abs(change - (a - 0.5 * b)) / std::max(std::abs(change), 1e-300);
            const bool good = ratio < 0.1 && b < 0.0;
            const double best = good ? a / b : 0.0;  // u of the minimum
            const bool take = step.output_energy < taken_energy || accuracy < taken_accuracy || trials >= kTrials;
            result.steps.back().damping = trial * scale;
            if (!take) {
                double u = 0.5;
                if (good && (best > 0.0 || ratio < 0.01)) u = std::copysign(std::min(std::abs(best), 0.95), best);
                if (std::abs(u * trial) < kLeastTrial) u = std::copysign(kLeastTrial / std::abs(trial), u);
                trial *= u;
                ++trials;
                result.steps.back().accepted = false;
                result.steps.back().single = single_phase;
                if (input.on_step) input.on_step(result.steps.back(), iteration);
                step_along_kernel<<<blocks(in_d.size()), kThreads>>>(in_d.size(), taken_in_d.data(), trial,
                                                                    delta_d.data(), in_d.data());
                if (meta)
                    step_along_kernel<<<blocks(tau_in.size()), kThreads>>>(tau_in.size(), taken_tau_in.data(), trial,
                                                                          delta_tau.data(), tau_in.data());
                check_cuda(cudaGetLastError(), "a trial of adaptive damping");
                if (mixes_occupations)  // of spinors n, x, y, z
                    for (std::size_t s = 0; s < sets; ++s)
                        for (std::size_t i = 0; i < becsum_in[s].size(); ++i)
                            becsum_in[s][i] = taken_becsum[s][i] + trial * delta_becsum[s][i];
                density_in();
                result.times.mixing += clock.lap();
                continue;
            }
            // the shares of the mixing: those of the trial taken after trials
            // back, or up to 1.1 times the minimum of a good model after none
            if (trials > 0)
                scale = std::max(kLeastScale, scale * std::abs(trial));
            else if (good && best > 0.0)
                scale = std::min(1.0, std::max(scale, 1.1 * best * scale));
            mixer.set_scale(scale);
        }
        result.steps.back().single = single_phase;
        bool done = accuracy < options.density_tolerance && std::abs(energy - previous) < options.energy_tolerance;
        if (excited && options.follow) {
            // the end only where orbitals held anew leave the field as it is;
            // before that they are, each time the field has settled
            if (++steps_before == 1) {
                first_before = accuracy;
                // the residuals of the steps before are those of other orbitals:
                // with one of them the least squares take the change for that of
                // the density, and leave it where it is
                if (in_partners) mixer.reset();
            }
            if (in_partners && steps_before > 1) done = false;
            if (iteration == 1 || !in_partners) {
                renew_before(true);
            } else if (!done && accuracy < std::max(options.density_tolerance, 0.01 * first_before)) {
                renew_before(false);
            }
        }
        // the magnetization of the input kept while the total density
        // settles: in the potential of superposed atoms the bands do not
        // carry the moments they are given, however tightly they are solved,
        // and a magnetization mixed from them has lost the start. Held, a
        // step mixes the total density alone, and the tolerance of the
        // bands follows its residual.
        bool holding = false;
        double reached = accuracy;  // what the tolerance of the next bands follows
        if (moments_held) {
            const double charge = mixer.residual_energy(in_d.data(), out_d.data(), true);
            if (iteration > options.hold_steps || charge < options.hold * static_cast<double>(input.atoms.size())) {
                moments_held = false;
                mixer.reset();  // its history holds no residual of the magnetization
            } else {
                holding = true;
                done = false;
                reached = charge;
            }
        }
        result.steps.back().held = holding;
        if (input.on_step) input.on_step(result.steps.back(), iteration);
        if (single_phase) {
            // no end in single precision: the next steps in double once its
            // residual is small enough, stalls, or the steps run out
            done = false;
            single_accuracies.push_back(reached);
            const std::size_t m = single_accuracies.size();
            const bool stalled = m >= 4 && !(single_accuracies[m - 1] < 0.5 * single_accuracies[m - 4]);
            if (reached < options.density_tolerance || stalled || iteration >= options.max_iterations / 2) {
                single_phase = false;
                release_single();
                if (std::getenv("MDAPY_DFT_KEEP_HISTORY") == nullptr) mixer.reset();
            }
        }
        // of a hybrid whose exchange is made again from its bands: the density
        // converged in the field of one operator, its residual a tenth of that
        // of the first step with it (or ten steps), before the next one is
        // made. Made at each step instead, it took more operators, by far the
        // most expensive part, as the residuals that the mixing combines were
        // then of different operators (64 atoms of diamond with a vacancy: 8
        // against 5). Done at the first step of an operator in double
        // precision, whose bands then hardly differ from those it is made of
        bool renew = false;
        if (hybrid && options.exchange_each_step) {
            result.steps.back().exchange_single = operator_single;
            if (++operator_steps == 1) {
                // what the operators to come may still change (see
                // operator_changes.h), with the last two changes where both
                // are of whole operators. The energy, of second order in it,
                // is off by as much; its own change is not extrapolated, as
                // at the floor of rounding it no longer falls
                OperatorChanges::Pair pair;
                const bool two = operator_residual.size() > 0 && operator_share == 1.0;
                if (two) {
                    const std::size_t size = out_d.size();
                    next_residual.resize(size);
                    step_along_kernel<<<blocks(size), kThreads>>>(size, out_d.data(), -1.0, operator_density.data(),
                                                                  next_residual.data());
                    check_cuda(cudaGetLastError(), "the residual of the exchange");
                    DeviceArray<Complex> none(size);
                    none.zero();
                    pair.now = mixer.residual_energy(none.data(), next_residual.data());
                    pair.before = mixer.residual_energy(none.data(), operator_residual.data());
                    pair.apart = mixer.residual_energy(operator_residual.data(), next_residual.data());
                }
                settled = operator_changes.remaining(accuracy, two ? &pair : nullptr) < options.density_tolerance &&
                          std::abs(energy - operator_energy) < options.energy_tolerance;
                // the operator, of one or of several fields, that of the bands
                if (settled && swings)
                    settled = mixer.residual_energy(operator_density.data(), out_d.data()) < options.density_tolerance;
                expected_accuracy = operator_changes.expected();
                operator_accuracy = accuracy;
                operator_energy = energy;
            }
            if (done && (operator_steps > 1 || operator_single || !settled)) {
                renew = true;
                done = false;
            } else if (!done) {
                renew = accuracy < 0.1 * operator_accuracy || operator_steps >= 10;
            }
            if (input.ranks > 1) {  // every pool makes it together
                double count = renew ? 1.0 : 0.0;
                sum(&count, 1);
                renew = count > 0.5;
            }
        }
        if (input.ranks > 1) {  // all pools stop together, when every one has converged
            double count = done ? 1.0 : 0.0;
            sum(&count, 1);
            done = count > input.ranks - 0.5;
        }
        // About to stop, the energy of the output has to agree with that of the
        // input too. The estimate is of second order in the change of the
        // density, and so are the errors of both energies, but for the gradient
        // functionals where one spin is all but empty: what the mixing leaves
        // of it in the input changes the energy almost to first order (1e-5
        // electrons of the other spin around a hydrogen atom by 1e-6 hartree,
        // of an estimate of 1e-9), and the change from step to step can be small
        // by chance. A field that would have stopped goes on for kPatience
        // steps, but not into the last kPatience, which it may need to meet the
        // tolerances once more, and then ends as it is: some, next to a state of
        // another moment, never bring the two together. A hybrid ends at once,
        // as every further end costs it another exchange: 46 of them instead of
        // 38 changed the energy of hydrogen above aluminium by 1e-8 hartree
        if (done) {
            if (!outputs) {
                result.steps.back().output_energy = energy_of_output();
                // given back, as the forces and the stress take no more than the steps
                hxc_output.resize(0);
                vtau_output.resize(0);
                result.steps.back().memory = pool_memory();  // with this energy, a part of the step
            }
            const double apart = result.steps.back().output_energy - energy;
            const double rounding = 1e-14 * (std::abs(band) + std::abs(e.hxc_density) + std::abs(e.hartree) +
                                             std::abs(e.xc) + std::abs(input.ewald));
            bool agree = std::abs(apart) < std::max(options.energy_tolerance, rounding);
            if (input.ranks > 1) {
                double count = agree ? 1.0 : 0.0;
                sum(&count, 1);
                agree = count > input.ranks - 0.5;
            }
            result.energy_difference = apart;
            result.energies_agree = agree;
            if (!agree) {
                if (patience < 0)
                    patience = hybrid ? iteration
                                      : iteration + std::clamp(options.max_iterations - iteration - kPatience, 0, kPatience);
                done = iteration >= patience;
            }
        }
        // the largest occupation of the highest band, a fraction of a full band
        double top = 0.0;
        for (std::size_t row = 0; row < spins * nk; ++row)
            top = std::max(top, std::abs(occ.f[row * bands + bands - 1]));
        result.top_occupation = top;
        result.electrons_above = top > 1e-8 ? std::numeric_limits<double>::quiet_NaN() : 0.0;
        // Converged, with electrons in the highest band, the window of bands is
        // checked: its top cuts states at the Fermi level (the seven f states
        // of a lanthanide oxide at the default count, of which 22 bands hold
        // six), whose order changes from step to step, and a state that comes
        // in from above, of a kind of the symmetry of its k-point that none of
        // the bands has, never enters through their residuals once they are
        // eigenvectors of a symmetric Hamiltonian (Eu-XO3 of the ACWF set lost
        // one of the f states below the Fermi level at many k-points, 0.3
        // meV/atom too high, and where it ended depended on the start). A
        // pass with more bands in the potential of this step, the extra ones
        // random, finds such a state; where it lowers the occupied bands, the
        // run goes on from the lowest bands of the pass. Not of band groups,
        // spinors or hybrids, which keep the window as it is. The electrons that
        // belong in the bands above are counted by the same pass, also when the
        // checks are used up and at the last step allowed, where the bands stay
        // as they are.
        const bool repairs = done && window_checks < kWindowChecks;
        const bool ends = done || (iteration == options.max_iterations && iteration > 1);
        if (ends && top > 1e-8 && !group.shared() && !nc && !hybrid) {
            if (repairs) ++window_checks;
            double repaired = 0.0, above = 0.0;
            const int extra = std::max(4, (nb + 9) / 10), wide_count = nb + extra;
            std::vector<double> wide_values, wide_limits(static_cast<std::size_t>(wide_count));
            for (std::size_t k = 0; k < nk; ++k) {
                if (!any_mine(k)) continue;
                h.set_k(input.kpoints[k]);
                const std::size_t n = h.plane_waves();
                if (static_cast<std::size_t>(wide_count) > n) continue;
                for (std::size_t s = 0; s < spins; ++s) {
                    if (!mine(s, k)) continue;
                    const std::size_t row = s * nk + k;
                    add_kernel<<<blocks(points), kThreads>>>(points, local.data(), hxc.data() + s * points, veff.data());
                    check_cuda(cudaGetLastError(), "the effective potential");
                    set_potential(veff);
                    if (meta) h.set_tau_potential(vtau_b + s * points_b);
                    if (ultrasoft || hubbard) set_strengths_of(h, s);
                    DeviceArray<Complex> wide(n * static_cast<std::size_t>(wide_count));
                    Complex* of_k = psi.open(row, slot);
                    check_cuda(cudaMemcpy(wide.data(), of_k, n * bands * sizeof(Complex), cudaMemcpyDeviceToDevice),
                               "cudaMemcpy");
                    random_bands_kernel<<<blocks(n * static_cast<std::size_t>(extra)), kThreads>>>(
                        n, n, 0, extra, (options.seed * 1000003ULL + row) ^ (0xD1B54A32D192ED03ULL + window_checks),
                        input.gamma, h.kinetic().data(), wide.data() + n * bands);
                    check_cuda(cudaGetLastError(), "the random bands of the check");
                    // the bands to their tolerance of this step, the extra ones
                    // as tightly, so that a state below the window is found
                    for (int b = 0; b < wide_count; ++b) {
                        const double f = b < nb ? std::abs(occ.f[row * bands + static_cast<std::size_t>(b)]) : 1.0;
                        wide_limits[static_cast<std::size_t>(b)] =
                            f > 1e-10 ? tolerance / std::sqrt(std::min(f, 1.0)) : std::max(tolerance, 1e-2);
                    }
                    davidson.solve(h, wide.data(), wide_count, wide_values, wide_limits, options.davidson_iterations,
                                   options.davidson_basis * wide_count);
                    // what the occupied bands of the pass lie below those of the step
                    double drop = 0.0;
                    for (std::size_t b = 0; b < bands; ++b)
                        drop += std::abs(occ.f[row * bands + b]) * (eigenvalues[row * bands + b] - wide_values[b]);
                    // the electrons that belong in the bands above
                    const double level = options.fixed_magnetization ? occ.levels[s] : occ.fermi;
                    for (std::size_t b = bands; b < wide_values.size() && options.sigma > 0.0 && !std::isnan(level); ++b)
                        above += weights[row] * f_max *
                                 std::abs(smeared_occupation(options.smearing, (wide_values[b] - level) / options.sigma));
                    if (repairs && drop > 1e-7) {
                        check_cuda(cudaMemcpy(of_k, wide.data(), n * bands * sizeof(Complex), cudaMemcpyDeviceToDevice),
                                   "cudaMemcpy");
                        psi.keep(row, slot);
                        repaired += 1.0;
                    }
                }
            }
            if (input.ranks > 1) {
                sum(&repaired, 1);
                sum(&above, 1);
            }
            result.electrons_above = above;
            if (repaired > 0.5) {
                result.window_repairs += static_cast<int>(std::lround(repaired));
                done = false;
            }
        }
        previous = energy;
        if (done) {
            result.converged = true;
            break;
        }
        if (options.mixing.ldos) {
            // the local density of states at the Fermi level, both spins, by a
            // Gaussian of the width of the smearing, on the grid of the density
            // and symmetric; P = 1 - chi0 v_c with chi0 = -D(r) + D(r) D(r') / D
            ldos_r.resize(points);
            DeviceArray<double>& acc = two_grids ? ldos_s : ldos_r;
            acc.resize(parts == 4 ? 4 * (two_grids ? points_s : points) : (two_grids ? points_s : points));
            acc.zero();  // of spinors the magnetization too, not taken
            const double width = options.sigma;
            std::vector<double> wd(bands);
            for (std::size_t k = 0; k < nk && width > 0.0; ++k) {
                if (!any_mine(k)) continue;
                h.set_k(input.kpoints[k]);
                for (std::size_t s = 0; s < spins; ++s) {
                    if (!mine(s, k)) continue;
                    const std::size_t row = (s * nk + k) * bands;
                    // the level of the spin, one of each with a fixed total
                    // moment; a spin without electrons has no states there
                    const double level = options.fixed_magnetization ? occ.levels[s] : occ.fermi;
                    if (std::isnan(level)) continue;
                    for (std::size_t b = 0; b < bands; ++b) {
                        const double x = (eigenvalues[row + b] - level) / width;
                        wd[b] = weights[s * nk + k] * f_max * std::exp(-x * x) / (std::sqrt(3.14159265358979323846) * width);
                    }
                    h.add_density(bands_of(s * nk + k), share_count, wd.data() + share_first, acc.data());
                }
            }
            group.sum(acc.data(), acc.size());
            if (input.ranks > 1) {
                std::vector<double> host(acc.size());
                acc.download(host.data(), host.size());
                sum(host.data(), host.size());
                acc.upload(host.data(), host.size());
            }
            if (two_grids) {
                pot_s->to_sphere(ldos_s.data(), smooth_g.data(), 1);
                components.zero();
                check_cuda(cudaMemcpy(components.data(), smooth_g.data(), ng_s * sizeof(Complex), cudaMemcpyDeviceToDevice),
                           "cudaMemcpy");
            } else {
                pot.to_sphere(ldos_r.data(), components.data(), 1);
            }
            symmetrizer.density(components.data(), 1);
            pot.from_sphere(components.data(), ldos_r.data(), 1);
            clamp_kernel<<<blocks(points), kThreads>>>(points, ldos_r.data());
            check_cuda(cudaGetLastError(), "the local density of states");
            const double d_total = pot.integral(ldos_r.data(), nullptr, 1);
            if (d_total > 1e-8) {
                mixer.set_preconditioner([&, d_total](std::vector<Complex>& r) {
                    const auto apply = [&, d_total](const std::vector<Complex>& x) {
                        // x + D v_c x - D int D v_c x / D, on the sphere
                        std::vector<Complex> y(ng);
                        for (std::size_t g = 0; g < ng; ++g) {
                            const double g2_ = 2.0 * pot.sphere().kinetic[g];
                            const double f = g2_ > 0.0 ? 4.0 * 3.14159265358979323846 / g2_ : 0.0;
                            y[g] = make_cuDoubleComplex(f * x[g].x, f * x[g].y);
                        }
                        ldos_g.resize(ng);
                        ldos_v.resize(points);
                        ldos_out.resize(points);
                        ldos_g.upload(y.data(), ng);
                        pot.from_sphere(ldos_g.data(), ldos_v.data(), 1);
                        const double c = pot.integral(ldos_r.data(), ldos_v.data(), 1) / d_total;
                        screened_kernel<<<blocks(points), kThreads>>>(points, ldos_r.data(), ldos_v.data(), c,
                                                                       ldos_out.data());
                        check_cuda(cudaGetLastError(), "the screening of the local density of states");
                        pot.to_sphere(ldos_out.data(), ldos_g.data(), 1);
                        std::vector<Complex> z(ng);
                        ldos_g.download(z.data(), ng);
                        for (std::size_t g = 0; g < ng; ++g) z[g] = make_cuDoubleComplex(x[g].x + z[g].x, x[g].y + z[g].y);
                        z[0] = make_cuDoubleComplex(0.0, 0.0);
                        return z;
                    };
                    r = gmres(apply, r, 30, 1e-4);
                });
            } else {
                mixer.set_preconditioner([](std::vector<Complex>&) {});  // no states at the Fermi level: P = 1
            }
        }
        if (adaptive) {  // this step taken: what the next trials start from
            const std::size_t n = parts * points;
            copy_device(taken_out, rho_out, n);
            copy_device(taken_hxc, hxc, n);
            copy_device(taken_hxc_out, hxc_output, n);
            copy_device(taken_in_d, in_d.data(), in_d.size());
            taken_becsum = becsum_in;
            if (meta) {
                const std::size_t m = spins * points;
                copy_device(taken_tau_in, tau_in, m);
                copy_device(taken_tau_out, tau_out, m);
                copy_device(taken_vtau, vtau, m);
                copy_device(taken_vtau_out, vtau_output, m);
            }
            taken_energy = step.output_energy;
            taken_accuracy = accuracy;
            any_taken = true;
            trials = 0;
            trial = 1.0;
        }
        if (holding)  // every component of the magnetization
            check_cuda(cudaMemcpy(out_d.data() + ng, in_d.data() + ng, (parts - 1) * ng * sizeof(Complex),
                                  cudaMemcpyDeviceToDevice),
                       "cudaMemcpy");
        // the next input density, and along it the occupations of the
        // projectors (PAW, DFT+U) of (total, magnetization) and a meta-GGA's
        // tau, (total, up - down) with spin on the grid; both together by
        // channel, the occupations of each before its tau
        const std::size_t occupied = mixes_occupations ? pair_offsets.back() : 0, extra = imaginary_in.size();
        std::vector<double> x, x_out, ti, to;
        if (mixes_occupations) {
            // of spinors with DFT+U the imaginary parts of the orbitals' after them
            const std::size_t n = occupied;
            x.assign(sets * n + extra, 0.0);
            x_out.assign(sets * n + extra, 0.0);
            std::copy(imaginary_in.begin(), imaginary_in.end(), x.begin() + static_cast<std::ptrdiff_t>(sets * n));
            std::copy(imaginary_out.begin(), imaginary_out.end(), x_out.begin() + static_cast<std::ptrdiff_t>(sets * n));
            for (std::size_t i = 0; i < n; ++i) {
                if (nc) {  // n and the magnetization as they are
                    for (std::size_t c = 0; c < 4; ++c) {
                        x[c * n + i] = becsum_in[c][i];
                        x_out[c * n + i] = holding && c > 0 ? x[c * n + i] : becsum[c][i];
                    }
                } else if (ns == 2) {
                    x[i] = becsum_in[0][i] + becsum_in[1][i];
                    x[n + i] = becsum_in[0][i] - becsum_in[1][i];
                    x_out[i] = becsum[0][i] + becsum[1][i];
                    x_out[n + i] = holding ? x[n + i] : becsum[0][i] - becsum[1][i];
                } else {
                    x[i] = becsum_in[0][i];
                    x_out[i] = becsum[0][i];
                }
            }
            if (holding)  // the imaginary parts of the magnetization of the orbitals held too
                for (std::size_t index = 0; index < hubbard_blocks.size() && extra > 0; ++index) {
                    const std::size_t d = static_cast<std::size_t>(2 * hubbard_blocks[index].l + 1), m = d * (d - 1) / 2;
                    const std::size_t from = sets * n + imaginary_offsets[index] + m;
                    std::copy(x.begin() + static_cast<std::ptrdiff_t>(from),
                              x.begin() + static_cast<std::ptrdiff_t>(from + 3 * m),
                              x_out.begin() + static_cast<std::ptrdiff_t>(from));
                }
        }
        if (meta) {
            ti.resize(spins * points);
            to.resize(spins * points);
            tau_in.download(ti.data(), ti.size());
            tau_out.download(to.data(), to.size());
            if (spins == 2)
                for (std::size_t i = 0; i < points; ++i) {
                    const double a = ti[i], b = ti[points + i], c = to[i], d = to[points + i];
                    ti[i] = a + b;
                    ti[points + i] = a - b;
                    to[i] = c + d;
                    to[points + i] = c - d;
                }
        }
        // tau joins the least squares of Pulay's mixing, as Quantum ESPRESSO
        // puts it in its metric (tauk_ddot), at a tenth of the weight of the
        // density per point, so that the tau extrapolated follows the density:
        // left out, the mixing of r2SCAN in a sheared cell of two iron atoms
        // wandered at a residual of 2e-2 for twenty steps, and adaptive
        // damping did not converge in 100 (with it 25 steps, and bcc iron,
        // nickel, silicon and a slab of sixteen aluminium atoms as many give or
        // take one). Not while the moments are held: its magnetization would
        // steer the least squares that the hold keeps from the magnetization
        // (39 steps instead of 29 in that cell)
        constexpr double kTauWeight = 0.1;
        const double tau_weight = meta && !holding ? kTauWeight / static_cast<double>(points) : 0.0;
        if (mixes_occupations && meta) {
            // a meta-GGA takes collinear spins: no imaginary parts, a channel a spin
            if (nc || extra > 0 || sets != spins) throw std::logic_error("the occupations and tau of collinear spins");
            const std::size_t width = occupied + points;
            std::vector<double> y(spins * width), y_out(spins * width);
            for (std::size_t c = 0; c < spins; ++c) {
                const auto at = static_cast<std::ptrdiff_t>(c * width), occupations = static_cast<std::ptrdiff_t>(c * occupied),
                           grid = static_cast<std::ptrdiff_t>(c * points);
                std::copy(x.begin() + occupations, x.begin() + occupations + static_cast<std::ptrdiff_t>(occupied), y.begin() + at);
                std::copy(x_out.begin() + occupations, x_out.begin() + occupations + static_cast<std::ptrdiff_t>(occupied),
                          y_out.begin() + at);
                std::copy(ti.begin() + grid, ti.begin() + grid + static_cast<std::ptrdiff_t>(points),
                          y.begin() + at + static_cast<std::ptrdiff_t>(occupied));
                std::copy(to.begin() + grid, to.begin() + grid + static_cast<std::ptrdiff_t>(points),
                          y_out.begin() + at + static_cast<std::ptrdiff_t>(occupied));
            }
            std::vector<double> weights;  // the occupations outside the least squares, as alone
            if (tau_weight > 0.0) {
                weights.assign(spins * width, 0.0);
                for (std::size_t c = 0; c < spins; ++c)
                    std::fill(weights.begin() + static_cast<std::ptrdiff_t>(c * width + occupied),
                              weights.begin() + static_cast<std::ptrdiff_t>((c + 1) * width), tau_weight);
            }
            mixer.set_along_weights(std::move(weights));
            mixer.mix(in_d.data(), out_d.data(), in_d.data(), &y, &y_out);
            for (std::size_t c = 0; c < spins; ++c) {
                const auto at = static_cast<std::ptrdiff_t>(c * width);
                std::copy(y.begin() + at, y.begin() + at + static_cast<std::ptrdiff_t>(occupied),
                          x.begin() + static_cast<std::ptrdiff_t>(c * occupied));
                std::copy(y.begin() + at + static_cast<std::ptrdiff_t>(occupied), y.begin() + at + static_cast<std::ptrdiff_t>(width),
                          ti.begin() + static_cast<std::ptrdiff_t>(c * points));
            }
        } else if (mixes_occupations) {
            mixer.mix(in_d.data(), out_d.data(), in_d.data(), &x, &x_out);
        } else if (meta) {
            mixer.set_along_weights(tau_weight > 0.0 ? std::vector<double>(ti.size(), tau_weight) : std::vector<double>{});
            mixer.mix(in_d.data(), out_d.data(), in_d.data(), &ti, &to);
        } else {
            mixer.mix(in_d.data(), out_d.data(), in_d.data());
        }
        if (mixes_occupations) {
            const std::size_t n = occupied;
            std::copy(x.begin() + static_cast<std::ptrdiff_t>(sets * n), x.end(), imaginary_in.begin());
            for (std::size_t i = 0; i < n; ++i) {
                if (nc) {
                    for (std::size_t c = 0; c < 4; ++c) becsum_in[c][i] = x[c * n + i];
                } else if (ns == 2) {
                    becsum_in[0][i] = 0.5 * (x[i] + x[n + i]);
                    becsum_in[1][i] = 0.5 * (x[i] - x[n + i]);
                } else {
                    becsum_in[0][i] = x[i];
                }
            }
        }
        if (meta) {
            if (spins == 2)
                for (std::size_t i = 0; i < points; ++i) {
                    const double a = ti[i], b = ti[points + i];
                    ti[i] = 0.5 * (a + b);
                    ti[points + i] = 0.5 * (a - b);
                }
            tau_in.upload(ti.data(), ti.size());
        }
        if (adaptive) {  // the step of the mixing, of which the trials take a share
            delta_d.resize(in_d.size());
            step_along_kernel<<<blocks(in_d.size()), kThreads>>>(in_d.size(), in_d.data(), -1.0, taken_in_d.data(),
                                                                delta_d.data());
            if (meta) {
                delta_tau.resize(tau_in.size());
                difference_kernel<<<blocks(tau_in.size()), kThreads>>>(tau_in.size(), tau_in.data(), taken_tau_in.data(),
                                                                      delta_tau.data());
            }
            check_cuda(cudaGetLastError(), "the step of adaptive damping");
            delta_becsum = becsum_in;
            for (std::size_t s = 0; s < delta_becsum.size(); ++s)
                for (std::size_t i = 0; i < delta_becsum[s].size(); ++i) delta_becsum[s][i] -= taken_becsum[s][i];
        }
        result.times.mixing += clock.lap();
        if (renew) {
            // in double precision once it is expected to be the last
            if (accuracy < options.density_tolerance || expected_accuracy < 3.0 * options.density_tolerance)
                exchange_single = false;
            // Whole operators, except in a field that swings between two states:
            // the change of the density that a whole operator made comes back
            // turned over and no smaller with the next, so that whole ones
            // never end, as with a hole and an electron in levels close to each
            // other. That of a field that ends comes back smaller; one below
            // the tolerance is rounding. From there on Aitken's relaxation
            // (Irons and Tuck 1969): the share that takes most of the change of
            // the last two away, the whole where it says nothing. Changes that
            // grow without turning, as next to a crossing of the two levels, no
            // share stops
            const std::size_t size = out_d.size();
            const bool first = operator_density.size() == 0;
            double share = 1.0;
            if (first) {
                operator_density.resize(size);
            } else {
                next_residual.resize(size);
                step_along_kernel<<<blocks(size), kThreads>>>(size, out_d.data(), -1.0, operator_density.data(),
                                                              next_residual.data());
                check_cuda(cudaGetLastError(), "the residual of the exchange");
                if (operator_residual.size() > 0) {
                    DeviceArray<Complex> none(size);
                    none.zero();
                    const double before = mixer.residual_energy(none.data(), operator_residual.data()),
                                 now = mixer.residual_energy(none.data(), next_residual.data()),
                                 change = mixer.residual_energy(operator_residual.data(), next_residual.data());
                    if (change > 0.0) share = 0.5 * operator_share * (before + change - now) / change;
                    // (r, r') <= -(r, r) of the residuals r and r'
                    swings = swings || (before > options.density_tolerance && change >= now + 3.0 * before);
                    share = !swings || share <= 0.0 ? 1.0 : std::clamp(share, 0.02, 1.0);
                }
                std::swap(operator_residual, next_residual);
            }
            sum(&share, 1);  // the same in every pool
            share /= static_cast<double>(input.ranks);
            h.keep_exchange(1.0 - share);
            double made = build_exchange(occ.f.data(), nullptr);
            sum(&made, 1);
            h.keep_exchange(0.0);
            if (first) {
                check_cuda(cudaMemcpy(operator_density.data(), out_d.data(), size * sizeof(Complex),
                                      cudaMemcpyDeviceToDevice),
                           "cudaMemcpy");
            } else {
                step_along_kernel<<<blocks(size), kThreads>>>(size, operator_density.data(), share,
                                                              operator_residual.data(), operator_density.data());
                check_cuda(cudaGetLastError(), "the density of the exchange");
            }
            operator_share = share;
            result.exchange_shares.push_back(share);
            // of a mixture with its own exchange: its square in the projectors
            operator_exchange = share * made + (1.0 - share) * (1.0 - share) * operator_exchange;
            operator_steps = 0;
            operator_single = exchange_single;
            mixer.reset();  // its residuals were of the operator before
            result.times.bands += clock.lap();
        }
        density_in();
        // the occupations and the tolerance of the next step
        held = occ.f;
        // the empty orbitals of an excited state as tight as the full ones, and
        // the empty partners the filled one turns into
        for (const std::size_t b : partners) held[b] = 1.0;
        for (const auto& o : followed)
            held[static_cast<std::size_t>(o.spin) * bands + static_cast<std::size_t>(o.band)] = 1.0;
        tolerance = std::clamp(0.01 * std::sqrt(reached), 1e-9, tolerance);
        // single precision no further than its bands can go: the next step
        // in double once it asks for residuals below the floor; Pulay's
        // history of rounded densities then cleared (MDAPY_DFT_KEEP_HISTORY
        // keeps it, to compare)
        if (single_phase && tolerance < single_floor) {
            single_phase = false;
            release_single();
            if (std::getenv("MDAPY_DFT_KEEP_HISTORY") == nullptr) mixer.reset();
        }
    }
    // the memory of the solvers back to the pool before the forces and the
    // stress, which take arrays of the size of the bands and of the
    // projectors (250 tungsten atoms at Gamma ran out of the 80 GB of an A100
    // there, with 39 GB of bases of Davidson held)
    davidson.release();
    for (auto& worker : workers) {
        worker->davidson.release();
        worker->single.reset();
    }
    release_single();
    exchange_single = false;  // the energy and the stress of the last bands in double
    clock.lap();
    // the densities of the last step on the host: for the forces, the stress
    // and the state of the next run
    out_d.download(out_g.data(), out_g.size());
    last_in.resize(last_in_d.size());
    last_in_d.download(last_in.data(), last_in.size());
    keep = result.steps.empty() ? 0 : result.steps.back().memory.in_use;
    // the forces: the local term of rho_out, the core charge in V_xc of the
    // last rho_in (V_Hxc of each spin, averaged, less V_H), the projectors
    {
        DeviceArray<Complex> rho_g, vxc_g;
        rho_g.upload(out_g.data(), ng);
        // without the sawtooth of the dipole correction, which acts on the
        // electrons and not on the core charge (its force on the ions the
        // caller adds); the augmentation below keeps it
        // of noncollinear spins the potential of the charge, V, alone (as
        // Quantum ESPRESSO with nspin = 4)
        const int vp = nc ? 1 : ns;
        pot.add_dipole(hxc.data(), vp, -last_field);
        pot.to_sphere(hxc.data(), components.data(), ns);
        pot.add_dipole(hxc.data(), vp, last_field);
        std::vector<Complex> v(parts * ng);
        components.download(v.data(), v.size());
        for (std::size_t g = 0; g < ng; ++g) {
            Complex x = v[g];
            if (ns == 2) x = make_cuDoubleComplex(0.5 * (x.x + v[ng + g].x), 0.5 * (x.y + v[ng + g].y));
            const double g2_ = 2.0 * pot.sphere().kinetic[g];
            if (g2_ > 0.0) {
                const double f = 4.0 * 3.14159265358979323846 / g2_;
                x = make_cuDoubleComplex(x.x - f * last_in[g].x, x.y - f * last_in[g].y);
            }
            v[g] = x;
        }
        vxc_g.upload(v.data(), ng);
        result.forces = ions.forces(rho_g.data(), vxc_g.data());
        if (ions.has_core_tau()) {
            vxc_g.upload(mean_vtau(vtau).data(), ng);
            const auto f = ions.core_tau_forces(vxc_g.data());
            for (std::size_t i = 0; i < f.size(); ++i) result.forces[i] += f[i];
        }
        if (ultrasoft)  // the augmentation in the potential of the bands, V of rho_in (and B of spinors)
            for (std::size_t s = 0; s < sets; ++s) {
                if (nc)
                    spinor_potential_of(s, hxc);
                else
                    potential_of(s, hxc);
                auto f = aug.forces(veff_g.data(), becsum[s], share_rank, share_ranks);  // a part of G each
                share_sum(f.data(), f.size());
                for (std::size_t i = 0; i < f.size(); ++i) result.forces[i] += f[i];
            }
        std::vector<double> nonlocal(result.forces.size(), 0.0);
        // of a hybrid with augmentation, its exchange made of the last bands:
        // the forces of the pairs moving with the atoms, and the strengths of
        // the projectors in it, which the nonlocal forces take
        if (hybrid && ultrasoft) {
            last_exchange = build_exchange(result.occupations.data(), nullptr, true);
            auto f = pair_augmentation->forces();
            pair_augmentation->set_forces(0.0);
            for (std::size_t i = 0; i < f.size(); ++i) nonlocal[i] += f[i];
        }
        for (std::size_t k = 0; k < nk; ++k) {
            if (!any_mine(k)) continue;
            h.set_k(input.kpoints[k]);
            for (std::size_t s = 0; s < spins; ++s) {
                if (!mine(s, k)) continue;
                const std::size_t row = (s * nk + k) * bands;
                for (std::size_t b = 0; b < bands; ++b) w[b] = weights[s * nk + k] * f_max * result.occupations[row + b];
                if (ultrasoft || hubbard) set_strengths_of(h, s);
                if (hybrid) h.use_exchange(exchange_slot(s, k));
                // of a band group, whole on each process from the rows of every band
                h.nonlocal_forces(psi.open(s * nk + k, slot), nb, w.data(), nonlocal, eigenvalues.data() + row);
            }
        }
        sum(nonlocal.data(), nonlocal.size());
        for (std::size_t i = 0; i < nonlocal.size(); ++i) result.forces[i] += nonlocal[i];
    }
    result.times.forces += clock.lap();
    // V_Hxc of rho_out, for the correction of the forces and the stress (the
    // last potentials computed, whose gradients the stress of GGA takes)
    DeviceArray<double> hxc_out(parts * points), vtau_out(meta ? spins * points : 0);
    const PotentialEnergies e_out = nc ? pot.compute_noncollinear(rho_out.data(), hxc_out.data(), axis, terms)
                                       : pot.compute(rho_out.data(), hxc_out.data(), meta ? tau_out.data() : nullptr,
                                                     meta ? vtau_out.data() : nullptr);
    result.dipole = e_out.dipole;
    result.dipole_field = e_out.field;
    result.constraint_moments = e_out.moments;
    result.constraint_fields = e_out.fields;
    // for the stress: V_out - V_in of the charge and of the moment on the
    // sphere, and the polarization of each atom for the latter
    std::vector<std::vector<Complex>> change_g;
    std::vector<std::vector<double>> polarization;
    if (ions.has_atom_factors()) {
        // dV + p.dB of dV and dB = V_Hxc[rho_out] - V_Hxc[rho_in], of the charge
        // and of the moment (V_up,down = V +- B): each atom's density moves with
        // it, polarized by p = <a|m> / <a|n>, the moment and the charge of
        // rho_out seen by the density a of the free atom. So the potential of a
        // spin without electrons, which nothing converges, has no part, and no
        // ratio of the small densities of a vacuum enters
        const std::size_t axes = nc ? 3 : parts - 1;
        std::vector<double> a(parts * points), b(parts * points), n(axes > 0 ? parts * points : 0);
        hxc_out.download(a.data(), a.size());
        hxc.download(b.data(), b.size());
        for (std::size_t i = 0; i < a.size(); ++i) a[i] -= b[i];
        if (axes > 0) rho_out.download(n.data(), n.size());
        if (parts == 2)
            for (std::size_t i = 0; i < points; ++i) {
                const double up = a[i], down = a[points + i], n_up = n[i], n_down = n[points + i];
                a[i] = 0.5 * (up + down);
                a[points + i] = 0.5 * (up - down);
                n[i] = n_up + n_down;
                n[points + i] = n_up - n_down;
            }
        DeviceArray<double> field;
        DeviceArray<Complex> field_g(ng);
        const auto on_sphere = [&](const std::vector<double>& of, std::size_t part) {
            field.upload(of.data() + part * points, points);
            pot.to_sphere(field.data(), field_g.data(), 1);
            return field_g.data();
        };
        const auto keep_change = [&] {  // the last on_sphere
            if (!ions.has_atom_slopes()) return;
            change_g.emplace_back(ng);
            field_g.download(change_g.back().data(), ng);
        };
        const auto of_charge = ions.correction_forces(on_sphere(a, 0));
        keep_change();
        for (std::size_t i = 0; i < of_charge.size(); ++i) result.forces[i] += of_charge[i];
        if (axes > 0) {
            const std::size_t atoms = of_charge.size() / 3;
            const auto charge = ions.atom_overlaps(on_sphere(n, 0));
            std::vector<double> p(axes * atoms), size(atoms, 0.0);
            for (std::size_t c = 0; c < axes; ++c) {
                const auto moment = ions.atom_overlaps(on_sphere(n, c + 1));
                for (std::size_t i = 0; i < atoms; ++i) {
                    p[c * atoms + i] = charge[i] > 0.0 ? moment[i] / charge[i] : 0.0;
                    size[i] += p[c * atoms + i] * p[c * atoms + i];
                }
            }
            for (std::size_t c = 0; c < axes; ++c) {
                const auto of_moment = ions.correction_forces(on_sphere(a, c + 1));
                keep_change();
                polarization.emplace_back(atoms);  // |p| <= 1, whatever the density rings
                for (std::size_t i = 0; i < atoms; ++i)
                    polarization[c][i] = p[c * atoms + i] / std::max(1.0, std::sqrt(size[i]));
                for (std::size_t i = 0; i < of_moment.size(); ++i)
                    result.forces[i] += polarization[c][i / 3] * of_moment[i];
            }
        }
    }
    result.times.forces += clock.lap();
    // the strain derivative of the energy of Kohn and Sham of the last bands,
    // corrected for their potential, that of rho_in (scf.h)
    if (ions.has_slopes()) {
        const bool corrected = ions.has_atom_slopes() && !change_g.empty();
        const auto& sphere = pot.sphere();
        const double omega = input.lattice.volume, pi = 3.14159265358979323846;
        const int pairs[6][2] = {{0, 0}, {1, 1}, {2, 2}, {1, 2}, {0, 2}, {0, 1}};
        std::vector<double> gv(3 * ng);
        for (std::size_t g = 0; g < ng; ++g)
            for (int d = 0; d < 3; ++d) {
                double x = 0.0;
                for (int j = 0; j < 3; ++j)
                    x += sphere.miller[g][static_cast<std::size_t>(j)] *
                         input.lattice.b[static_cast<std::size_t>(j)][static_cast<std::size_t>(d)];
                gv[3 * g + static_cast<std::size_t>(d)] = x;
            }
        auto download = [&](void (Ions::*f)(Complex*) const) {
            (ions.*f)(components.data());
            std::vector<Complex> out(ng);
            components.download(out.data(), ng);
            return out;
        };
        std::array<double, 6> st{};
        auto add_diagonal = [&](double x) {
            for (int d = 0; d < 3; ++d) st[static_cast<std::size_t>(d)] += x;
        };
        // sum_G w(G) G_a G_b, G = 0 left out
        auto add_shells = [&](const std::function<double(std::size_t)>& weight) {
            for (std::size_t g = 1; g < ng; ++g) {
                const double w_ = weight(g);
                for (int d = 0; d < 6; ++d)
                    st[static_cast<std::size_t>(d)] += w_ * gv[3 * g + static_cast<std::size_t>(pairs[d][0])] *
                                                       gv[3 * g + static_cast<std::size_t>(pairs[d][1])];
            }
        };
        const std::vector<Complex>& rho = out_g;  // the total density first
        auto g2_of = [&](std::size_t g) { return 2.0 * sphere.kinetic[g]; };
        // Hartree: -delta E_H + 4 pi Omega sum |rho|^2 G_a G_b / G^4
        double hartree = 0.0;
        for (std::size_t g = 1; g < ng; ++g)
            hartree += (rho[g].x * rho[g].x + rho[g].y * rho[g].y) / g2_of(g);
        hartree *= 2.0 * pi * omega;
        add_diagonal(-hartree);
        add_shells([&](std::size_t g) {
            const double x = g2_of(g);
            return 4.0 * pi * omega * (rho[g].x * rho[g].x + rho[g].y * rho[g].y) / (x * x);
        });
        // local: -delta E_loc - Omega sum Re[conj(rho) S V'] G_a G_b / |G|
        const auto vloc = download(&Ions::local_components);
        const auto vslope = download(&Ions::local_slope_components);
        double eloc = 0.0;
        for (std::size_t g = 0; g < ng; ++g) eloc += rho[g].x * vloc[g].x + rho[g].y * vloc[g].y;
        add_diagonal(-omega * eloc);
        add_shells([&](std::size_t g) {
            return -omega * (rho[g].x * vslope[g].x + rho[g].y * vslope[g].y) / std::sqrt(g2_of(g));
        });
        // exchange and correlation of rho_out: delta [E_xc - int V_xc (rho + rho_core)]
        // - Omega sum Re[conj(V_xc) S c'] G_a G_b / |G| + the gradients of GGA
        const PotentialEnergies& e = e_out;
        // V_xc alone, without the sawtooth of the dipole correction, whose
        // strain derivative the caller adds; the ultrasoft terms below keep it
        const int vp = nc ? 1 : ns;
        pot.add_dipole(hxc_out.data(), vp, -e.field);
        pot.to_sphere(hxc_out.data(), components.data(), ns);
        pot.add_dipole(hxc_out.data(), vp, e.field);
        std::vector<Complex> v(parts * ng);
        components.download(v.data(), v.size());
        for (std::size_t g = 0; g < ng; ++g) {
            Complex x = v[g];
            if (ns == 2) x = make_cuDoubleComplex(0.5 * (x.x + v[ng + g].x), 0.5 * (x.y + v[ng + g].y));
            if (g > 0) {
                const double f = 4.0 * pi / g2_of(g);
                x = make_cuDoubleComplex(x.x - f * rho[g].x, x.y - f * rho[g].y);
            }
            v[g] = x;
        }
        double vxc_core = 0.0;
        if (ions.has_core()) {
            const auto core = download(&Ions::core_components);
            const auto cslope = download(&Ions::core_slope_components);
            for (std::size_t g = 0; g < ng; ++g) vxc_core += v[g].x * core[g].x + v[g].y * core[g].y;
            vxc_core *= omega;
            add_shells([&](std::size_t g) {
                return -omega * (v[g].x * cslope[g].x + v[g].y * cslope[g].y) / std::sqrt(g2_of(g));
            });
        }
        if (ions.has_core_tau()) {  // tau of the cores in V_tau, as the core charge in V_xc
            const auto vt = mean_vtau(vtau_out);
            const auto core = download(&Ions::core_tau_components);
            const auto cslope = download(&Ions::core_tau_slope_components);
            for (std::size_t g = 0; g < ng; ++g) vxc_core += omega * (vt[g].x * core[g].x + vt[g].y * core[g].y);
            add_shells([&](std::size_t g) {
                return -omega * (vt[g].x * cslope[g].x + vt[g].y * cslope[g].y) / std::sqrt(g2_of(g));
            });
        }
        add_diagonal(e.xc - (e.hxc_density - e.dipole_density - e.constraint_density - 2.0 * e.hartree) - vxc_core);
        const auto gga = pot.gga_strain();
        for (int d = 0; d < 6; ++d) st[static_cast<std::size_t>(d)] += gga[static_cast<std::size_t>(d)];
        for (std::size_t c = 0; c < change_g.size() && corrected; ++c) {
            // the free atoms carried by the strain in V_out - V_in
            ions.atom_slope_components(components.data(), c > 0 ? polarization[c - 1] : std::vector<double>{});
            std::vector<Complex> slope(ng);
            components.download(slope.data(), ng);
            const auto& dv = change_g[c];
            add_shells([&](std::size_t g) {
                return -omega * (dv[g].x * slope[g].x + dv[g].y * slope[g].y) / std::sqrt(g2_of(g));
            });
        }
        if (ultrasoft || hubbard) {
            // the strengths of the projectors and the augmentation moving with
            // the strain in the potential of the bands, V of rho_in, whose
            // strengths the forces left; without the correction in V of rho_out
            const DeviceArray<double>& v_bands = corrected ? hxc : hxc_out;
            if (!corrected) {
                update_strengths(hxc_out);
                if (hubbard) hubbard_of(becsum, imaginary_out, true, nullptr);  // v of the output occupations
                if (paw) {
                    // the one-center strengths of the output occupations
                    std::vector<std::vector<double>> d(sets);
                    one(becsum, d);
                    symmetric_strengths(d);
                    add_onecenter(d);
                }
            }
            if (ultrasoft)
                for (std::size_t s = 0; s < sets; ++s) {
                    if (nc)
                        spinor_potential_of(s, v_bands);
                    else
                        potential_of(s, v_bands);
                    auto a = aug.strain(veff_g.data(), becsum[s], share_rank, share_ranks);
                    share_sum(a.data(), a.size());
                    for (int d = 0; d < 6; ++d) st[static_cast<std::size_t>(d)] += a[static_cast<std::size_t>(d)];
                }
        }
        // the kinetic energy and the projectors of the bands
        std::array<double, 6> of_bands{};
        for (std::size_t k = 0; k < nk; ++k) {
            if (!any_mine(k)) continue;
            h.set_k(input.kpoints[k]);
            for (std::size_t s = 0; s < spins; ++s) {
                if (!mine(s, k)) continue;
                const std::size_t row = (s * nk + k) * bands;
                for (std::size_t b = 0; b < bands; ++b) w[b] = weights[s * nk + k] * f_max * result.occupations[row + b];
                if (ultrasoft || hubbard) set_strengths_of(h, s);
                // of a hybrid with augmentation, the strengths of its exchange
                // of the last bands (made for the forces)
                if (hybrid) h.use_exchange(exchange_slot(s, k));
                // of a band group, whole on each process from the rows of every band
                h.strain_derivative(psi.open(s * nk + k, slot), nb, w.data(), of_bands, eigenvalues.data() + row);
            }
        }
        if (meta) {  // V_tau of rho_out on the gradients of the bands, a share of them on each process of a group
            std::array<double, 6> of_meta{};
            vtau_b = vtau_of_bands(vtau_out);
            for (std::size_t k = 0; k < nk; ++k) {
                if (!any_mine(k)) continue;
                h.set_k(input.kpoints[k]);
                for (std::size_t s = 0; s < spins; ++s) {
                    if (!mine(s, k)) continue;
                    const std::size_t row = (s * nk + k) * bands;
                    for (std::size_t b = 0; b < bands; ++b)
                        w[b] = weights[s * nk + k] * f_max * result.occupations[row + b];
                    h.set_tau_potential(vtau_b + s * points_b);
                    h.meta_strain(bands_of(s * nk + k), share_count, w.data() + share_first, of_meta);
                }
            }
            group.sum_host(of_meta.data(), of_meta.size());
            for (int d = 0; d < 6; ++d) of_bands[static_cast<std::size_t>(d)] += of_meta[static_cast<std::size_t>(d)];
        }
        if (hybrid) {
            // the exact exchange of the last bands: f_max (-delta E + T) times the fraction
            // (-delta E of the plane waves alone: PAW's one-center exchange
            // keeps its value as the volume changes)
            std::array<double, 6> t{};
            double inside = 0.0;
            last_exchange = build_exchange(result.occupations.data(), &t, false, &inside);
            const double sum = last_exchange + inside;
            for (int d = 0; d < 6; ++d)
                of_bands[static_cast<std::size_t>(d)] +=
                    xc::kHseFraction * f_max * (t[static_cast<std::size_t>(d)] - (d < 3 ? 0.5 * sum : 0.0));
        }
        sum(of_bands.data(), of_bands.size());
        for (int d = 0; d < 6; ++d) st[static_cast<std::size_t>(d)] += of_bands[static_cast<std::size_t>(d)];
        result.has_strain = true;
        result.strain = st;
    }
    result.times.stress += clock.lap();
    if (hybrid) {  // the exact exchange of the last bands, whose run held that of the first
        // made of these bands already in the last step or with the stress
        if (std::isnan(last_exchange)) last_exchange = build_exchange(result.occupations.data(), nullptr);
        double exact = last_exchange;
        sum(&exact, 1);
        result.exchange_energy = xc::kHseFraction * 0.5 * f_max * exact;
        result.exchange_builds = exchange_builds;
        if (state != nullptr) {
            state->exchange.clear();
            // of augmentation the operator depends on where the atoms are
            if (!ultrasoft && !options.bands_on_host) {
                state->exchange_sum = exact;
                state->lattice = input.lattice;
                state->exchange.resize(spins * nk);
                for (std::size_t k = 0; k < nk; ++k)
                    for (std::size_t s = 0; s < spins; ++s)
                        if (mine(s, k))
                            state->exchange[static_cast<std::size_t>(exchange_slot(s, k))] =
                                h.take_exchange(exchange_slot(s, k));
            }
        }
    }
    if (meta || options.kinetic) {
        // tau of the last bands: that of the last step with a meta-GGA, made
        // now otherwise, a share of the bands on each process of a group
        if (!meta) {  // of spinors that of the charge
            tau_out.resize(spins * points);
            if (two_grids) tau_s.resize(spins * points_s);
            tau_bands.zero();
            for (std::size_t k = 0; k < nk; ++k) {
                if (!any_mine(k)) continue;
                h.set_k(input.kpoints[k]);
                for (std::size_t s = 0; s < spins; ++s) {
                    if (!mine(s, k)) continue;
                    const std::size_t row = (s * nk + k) * bands;
                    for (std::size_t b = 0; b < bands; ++b)
                        w[b] = weights[s * nk + k] * f_max * result.occupations[row + b];
                    h.add_tau(bands_of(s * nk + k), share_count, w.data() + share_first, tau_bands.data() + s * points_b);
                }
            }
            finish_tau();
        }
        result.kinetic_density.resize(spins * points);
        tau_out.download(result.kinetic_density.data(), result.kinetic_density.size());
    }
    if (!options.spin_couplings.empty()) {
        const std::vector<int>& blocks = h.atom_blocks();
        const std::size_t np = static_cast<std::size_t>(h.projectors()), atoms = input.atoms.size();
        result.band_couplings.assign(nk * bands * atoms * 3, 0.0);
        DeviceArray<Complex> p(2 * np * bands);
        std::vector<Complex> host(2 * np * bands);
        for (std::size_t k = 0; k < nk && np > 0; ++k) {
            if (!any_mine(k)) continue;
            h.set_k(input.kpoints[k]);
            h.project(psi.open(k, slot), nb, p.data());
            p.download(host.data(), host.size());
            for (std::size_t b = 0; b < bands; ++b) {
                const Complex *up = host.data() + 2 * np * b, *down = up + np;
                for (std::size_t a = 0; a < atoms; ++a) {
                    const std::size_t first = static_cast<std::size_t>(blocks[2 * a]),
                                      width = static_cast<std::size_t>(blocks[2 * a + 1]);
                    const double* x = options.spin_couplings[static_cast<std::size_t>(input.atoms[a].species)].data();
                    double* out = result.band_couplings.data() + 3 * (atoms * (bands * k + b) + a);
                    // (1/2) sum_ij i x_ij conj(p_i) p_j = sum_{i<j} x_ij Im(p_i conj(p_j)), up less down
                    for (std::size_t i = 0; i < width; ++i)
                        for (std::size_t j = i + 1; j < width; ++j) {
                            const Complex ui = up[first + i], uj = up[first + j];
                            const Complex di = down[first + i], dj = down[first + j];
                            const double t = ui.y * uj.x - ui.x * uj.y - (di.y * dj.x - di.x * dj.y);
                            for (std::size_t c = 0; c < 3; ++c) out[c] += x[(c * width + i) * width + j] * t;
                        }
                }
            }
        }
        sum(result.band_couplings.data(), result.band_couplings.size());
    }
    if (options.velocities) {
        const std::size_t held = options.first_held > 0 ? std::min(bands, static_cast<std::size_t>(options.first_held))
                                                        : bands;
        const std::size_t size = 3 * held * held;
        result.velocities.assign(2 * spins * nk * size, 0.0);
        if (ultrasoft) set_atom_dipoles(h, augmented, input.atoms);
        Blas blas(input.kernels);
        for (std::size_t k = 0; k < nk; ++k) {
            if (!any_mine(k)) continue;
            h.set_k(input.kpoints[k]);
            for (std::size_t s = 0; s < spins; ++s) {
                if (!mine(s, k)) continue;
                // the strengths the bands were solved with
                if (ultrasoft || hubbard) set_strengths_of(h, s);
                const std::size_t row = s * nk + k;
                const auto v = velocity_matrices(h, blas, psi.open(row, slot), eigenvalues.data() + row * bands,
                                                 static_cast<int>(held));
                double* out = result.velocities.data() + 2 * row * size;
                for (std::size_t i = 0; i < size; ++i) {
                    out[2 * i] = v[i].x;
                    out[2 * i + 1] = v[i].y;
                }
            }
        }
        sum(result.velocities.data(), result.velocities.size());
    }
    result.onecenter = e1;
    for (const auto& o : followed) result.followed_bands.push_back(o.band);
    result.followed_overlaps = followed_overlaps;
    if (mixes_occupations) result.becsum = becsum;
    result.hubbard_imaginary = imaginary_out;
    result.density.resize(parts * points);
    rho_out.download(result.density.data(), result.density.size());
    if (options.dielectric) {
        // the occupied bands of an insulator: of each spin every band full or
        // empty alike at every k-point
        std::vector<int> occupied(spins, 0);
        for (std::size_t s = 0; s < spins; ++s) {
            const double* o = result.occupations.data() + s * nk * bands;
            for (std::size_t b = 0; b < bands; ++b)
                if (o[b] > 0.5) ++occupied[s];
            for (std::size_t k = 0; k < nk; ++k)
                for (std::size_t b = 0; b < bands; ++b)
                    if (std::abs(o[k * bands + b] - (static_cast<int>(b) < occupied[s] ? 1.0 : 0.0)) > 1e-8)
                        throw std::invalid_argument(
                            "the dielectric response is of an insulator: every band full or empty");
            if (static_cast<std::size_t>(occupied[s]) >= bands)
                throw std::invalid_argument("the dielectric response needs full bands and an empty one above them");
        }
        // one spin may hold no electron, as in a hydrogen atom
        if (*std::max_element(occupied.begin(), occupied.end()) == 0)
            throw std::invalid_argument("the dielectric response needs full bands and an empty one above them");
        DeviceArray<double> rho_last(spins * points);  // the density of each spin of the potential of the last bands
        if (ns == 2) {
            to_spins_kernel<<<blocks(ng), kThreads>>>(ng, last_in_d.data(), components.data());
            check_cuda(cudaGetLastError(), "the spins of the density");
            pot.from_sphere(components.data(), rho_last.data(), 2);
        } else {
            pot.from_sphere(last_in_d.data(), rho_last.data(), 1);
        }
        DielectricInput response;
        response.h = &h;
        response.pot = &pot;
        response.ions = &ions;
        response.psi = &psi.device_rows();
        response.kpoints = input.kpoints;
        response.weights = input.weights;
        response.eigenvalues = eigenvalues;
        response.bands = static_cast<int>(bands);
        response.occupied = occupied;
        response.density = rho_last.data();
        response.local = local.data();
        response.lattice = input.lattice;
        response.atoms = input.atoms;
        response.smooth = pot_s.get();
        if (ultrasoft) {
            response.augmentation = &augmented;
            response.pair_offsets = pair_offsets;
            response.bare = bare;
            response.overlaps = overlaps;
        }
        if (paw) {  // the one-center strengths the bands were solved with
            response.one_center = one;
            response.one_center_strengths = onecenter;
        }
        response.mine = mine;
        if (input.ranks > 1) response.sum = sum;
        DielectricOptions settings;
        settings.tolerance = options.dielectric_tolerance;
        const DielectricResult r = dielectric(response, settings);
        result.dielectric.assign(r.epsilon.begin(), r.epsilon.end());
        result.force_derivatives = r.force_derivatives;
        result.dielectric_iterations = r.iterations;
        result.dielectric_residual = r.residual;
        result.dielectric_converged = r.converged;
    }
    if (options.phonon) {
        DeviceArray<double> rho_last(spins * points);  // the density of each spin of the potential of the last bands
        if (ns == 2) {
            to_spins_kernel<<<blocks(ng), kThreads>>>(ng, last_in_d.data(), components.data());
            check_cuda(cudaGetLastError(), "the spins of the density");
            pot.from_sphere(components.data(), rho_last.data(), 2);
        } else {
            pot.from_sphere(last_in_d.data(), rho_last.data(), 1);
        }
        const bool at_gamma = options.phonon_q[0] == 0.0 && options.phonon_q[1] == 0.0 && options.phonon_q[2] == 0.0;
        std::unique_ptr<Hamiltonian> hk;
        if (!at_gamma)
            hk = std::make_unique<Hamiltonian>(input.lattice, smooth, input.cutoff, input.species, input.atoms, basis,
                                               input.kernels);
        PhononInput response;
        response.h = &h;
        response.hk = at_gamma ? &h : hk.get();
        response.pot = &pot;
        response.smooth = pot_s.get();
        response.lattice = input.lattice;
        response.atoms = input.atoms;
        response.q = options.phonon_q;
        response.psi = &psi.device_rows();
        response.kpoints = input.kpoints;
        response.weights = input.weights;
        response.eigenvalues = eigenvalues;
        response.bands = static_cast<int>(bands);
        response.tight = options.first_held;
        response.smearing = options.smearing;
        response.sigma = options.sigma;
        response.fermi = result.fermi;
        response.occupations = result.occupations;
        response.density = rho_last.data();
        response.local = local.data();
        response.local_factors = input.local_factors;
        response.core_factors = input.core_factors;
        response.local_q = options.phonon_local;
        response.grid = input.grid;
        response.smooth_grid = smooth;
        response.density_cutoff = input.density_cutoff;
        response.smooth_cutoff = std::min(4.0 * input.cutoff, input.density_cutoff);
        response.core_q = options.phonon_core;
        response.solve = options.phonon_atoms;
        response.symmetry = options.phonon_symmetry;
        response.symmetry.angular = atom_angular;
        response.time_reversal = options.phonon_time_reversal;
        response.sphere_offsets = options.phonon_sphere_offsets;
        response.sphere_points = options.phonon_sphere_points;
        response.sphere_weights = options.phonon_sphere_weights;
        response.screened = options.phonon_screened;
        if (ultrasoft) {
            response.augmentation = &augmented;
            response.pair_offsets = pair_offsets;
            response.bare = bare;
            response.overlaps = overlaps;
            if (hk) hk->set_overlaps(overlaps);
        }
        if (paw) {  // the one-center strengths the bands were solved with
            response.one_center = one;
            response.one_center_strengths = onecenter;
        }
        PhononOptions settings;
        settings.tolerance = options.phonon_tolerance;
        settings.batch = options.phonon_batch;
        settings.solver = options.phonon_solver;
        settings.mixing = options.phonon_mixing;
        settings.history = options.phonon_history;
        settings.together = options.phonon_together;
        settings.keep = options.phonon_keep;
        PhononResult r = phonon(response, settings);
        result.phonon_potential = std::move(r.potential);
        result.phonon_elements = std::move(r.elements);
        result.phonon_moments = std::move(r.moments);
        result.dynamical = r.dynamical;
        result.phonon_iterations = r.iterations;
        result.phonon_solver_iterations = r.solver_iterations;
        result.phonon_residual = r.residual;
        result.phonon_crossing = r.crossing;
        result.phonon_residuals = r.residuals;
        result.phonon_converged = r.converged;
        result.phonon_one_center_asymmetry = r.one_center_asymmetry;
    }
    if (nc) {
        const double dv = input.lattice.volume / static_cast<double>(points);
        for (std::size_t i = 0; i < points; ++i) {
            const double x = result.density[points + i], y = result.density[2 * points + i],
                         z = result.density[3 * points + i];
            result.moment[0] += x * dv;
            result.moment[1] += y * dv;
            result.moment[2] += z * dv;
            result.absolute_magnetization += std::sqrt(x * x + y * y + z * z) * dv;
        }
        result.magnetization = std::sqrt(result.moment[0] * result.moment[0] + result.moment[1] * result.moment[1] +
                                         result.moment[2] * result.moment[2]);
    }
    if (ns == 2) {
        const double dv = input.lattice.volume / static_cast<double>(points);
        for (std::size_t i = 0; i < points; ++i) {
            const double m = result.density[i] - result.density[points + i];
            result.magnetization += m * dv;
            result.absolute_magnetization += std::abs(m) * dv;
        }
    }
    // last, as the bands move into it: the kinetic energy density and the
    // responses above take them
    if (state != nullptr) {
        state->valid = result.converged;
        state->atoms = input.atoms.size();
        state->spins = ns;
        state->bands = nb;
        state->gamma = input.gamma;
        state->rank = input.rank;
        state->ranks = input.ranks;
        state->kpoints = input.kpoints;
        if (group.shared())  // whole on every process of the group
            for (std::size_t k = 0; k < nk; ++k)
                for (std::size_t s = 0; s < spins; ++s) {
                    if (!mine(s, k)) continue;
                    const std::size_t n = millers[k].size();
                    DeviceArray<Complex> whole((nc ? 2 : 1) * n * bands);
                    group.gather(psi.device(s * nk + k).data(), n, nb, whole.data(), nc ? 2 : 1);
                    psi.set(s * nk + k, std::move(whole));
                }
        state->millers = std::move(millers);
        state->psi = std::move(psi);
        // this run's difference first, then those kept from the runs before
        // it when this one started from them
        ScfState::Past latest;
        latest.miller = pot.sphere().miller;
        latest.difference.resize(out_g.size());
        for (std::size_t i = 0; i < out_g.size(); ++i)
            latest.difference[i] = make_cuDoubleComplex(out_g[i].x - atoms_g[i].x, out_g[i].y - atoms_g[i].y);
        for (const auto& atom : input.atoms) latest.positions.push_back(atom.position);
        std::vector<ScfState::Past> past;
        past.push_back(std::move(latest));
        if (restart && same_orbitals)
            for (auto& earlier : state->past)
                if (past.size() < static_cast<std::size_t>(state->steps)) past.push_back(std::move(earlier));
        state->past = std::move(past);
        state->occupations = result.occupations;
        state->hybrid = hybrid;
        state->becsum = mixes_occupations ? becsum : std::vector<std::vector<double>>{};
        state->hubbard_imaginary = imaginary_out;
        state->followed = followed;
    }
    return result;
}

}  // namespace

ScfResult run_scf(const ScfInput& input, const ScfOptions& options, ScfState* state) {
    // the arrays of the run freed, the pool gives back to the device what it
    // holds beyond the use of the run's steps (all it holds unused when the
    // run fails), so that a process holds what its runs use and not the most
    // they ever did
    std::size_t keep = 0;
    ScfResult result;
    try {
        result = run(input, options, state, keep);
    } catch (...) {
        give_back(0);
        throw;
    }
    give_back(keep);
    return result;
}

}  // namespace mdapy::dft
