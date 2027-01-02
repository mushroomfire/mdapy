// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The flights of ions/flight.h on the device, in double precision: single precision
// made them 4 to 7 % faster on a V100 and the balance of the energy up to 8 times
// worse.
//
// A group of 32 threads, a warp of NVIDIA, flies one ion, and its lanes share the
// atoms near it. With a thread for each ion the threads of a warp, whose ions do
// different things at the same time, mostly waited for one another. A group whose
// ion has ended takes the next one. A kernel ends after kTurns steps, for the host
// to report, and what each group holds then goes on in the next kernel.
//
// An ion asks for room before it gives atoms up. Once the buffer of the recoils is
// full, no ion gets any, and each waits at the same point for the next kernel. The
// host empties the buffer and puts the recoils in order, by the ion and by the
// place among those of it.

#include "cuda/ion_ranges.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <vector>

#include "cuda/device.cuh"
#include "ions/flight.h"

namespace mdapy::cuda {

namespace {

using ions::Account;
using ions::Flight;
using ions::Ion;
using ions::Near;
using ions::Recoil;
using ions::TargetView;

constexpr int kTurns = 2000;  // steps and new lists of a group in a kernel
constexpr int kGroupsAtOnce = 1 << 13;
// Threads of a block. HIP has no barrier of a group but that of the block.
#ifdef MDAPY_GPU_HIP
constexpr int kTeamBlock = kLanes;
#else
constexpr int kTeamBlock = 4 * kLanes;
#endif
constexpr std::size_t kRoom = std::size_t{1} << 20;  // recoils between two kernels
constexpr int kGroups = static_cast<int>(ions::kGroups);
constexpr int kBins = static_cast<int>(ions::kMostBins);
// The levels of the width of the bins: each doubles it, and the last reaches
// beyond the longest path of an ion.
constexpr int kLevels = 12;
static_assert(ions::kFirstWidth * kBins * (1 << (kLevels - 1)) >
              ions::kLongestStep * static_cast<double>(ions::kMostSteps));

// The team of the lanes of a group; the members are those of ions::Alone.
struct Lanes {
    static constexpr int kSize = kLanes;
    int lane;

    __device__ double sum(double value) const {
        double one[1] = {value};
        sum(one);
        return one[0];
    }
    template <int N>
    __device__ void sum(double (&values)[N]) const {
        for (int offset = kLanes / 2; offset > 0; offset /= 2) {
            double others[N];
            for (int k = 0; k < N; ++k) others[k] = MDAPY_SHUFFLE_DOWN(values[k], offset);
            for (int k = 0; k < N; ++k) values[k] += others[k];
        }
        for (double& value : values) value = MDAPY_SHUFFLE_FROM(value, 0);
    }
    __device__ bool any(bool value) const { return MDAPY_BALLOT(value) != 0u; }
    __device__ int sum(int value) const {
        int all;
        before(value, all);
        return all;
    }
    __device__ double most(double value) const {
        for (int offset = kLanes / 2; offset > 0; offset /= 2) {
            const double other = MDAPY_SHUFFLE_DOWN(value, offset);
            if (other > value) value = other;
        }
        return MDAPY_SHUFFLE_FROM(value, 0);
    }
    // bit by bit, for the numbers are small
    __device__ int before(int n, int& all) const {
        const unsigned lower = (1u << lane) - 1u;
        int mine = 0;
        all = 0;
        for (int bit = 0; MDAPY_BALLOT((n >> bit) != 0) != 0u; ++bit) {
            const unsigned set = MDAPY_BALLOT(((n >> bit) & 1) != 0);
            all += __popc(set) << bit;
            mine += __popc(set & lower) << bit;
        }
        return mine;
    }
    __device__ void wait() const { MDAPY_SYNC_LANES(); }
};

// Energy given to electrons in the bin where the ion is, not yet in the sums, as
// otherwise each step would add to them.
struct Pending {
    double energy;
    int bin;  // of all levels, -1 for none
};

// What lane 0 alone writes at each step, in one line of memory.
struct alignas(128) Kept {
    Account account;
    Pending pending;
};

struct Pool {
    Flight* flights;
    Kept* kept;
    double* numbers;
    std::uint64_t* images;
    std::int32_t* names;
    int capacity;

    __device__ Near list(int place) const {
        const std::int64_t first = static_cast<std::int64_t>(place) * capacity;
        return {numbers + Near::kNumbers * first, images + first, names + Near::kNames * first,
                capacity};
    }
};

// The ions of a call and where what they leave goes.
struct Starts {
    const double* positions;
    const double* directions;
    const double* energies;
    Ion* ends;
    std::uint64_t first;
    int count;
};

enum Counter : int {
    kAsked = 0,    // room for recoils
    kRefused = 1,  // the recoils before the first that found no room
    kTaken = 2,    // ions by groups
    kEnded = 3,
    kShort = 4,  // lists
    kCounters = 5,
};

struct Sums {
    unsigned long long* values;  // (levels, groups, bins, 2)
    double scale;                // of the integers, a power of 2
    Recoil* recoils;
    unsigned long long room;
    unsigned long long* counters;
};

class DeviceBook {
public:
    __device__ DeviceBook(const Sums& sums, const Account& account, Pending& pending)
        : sums_(sums), account_(account), pending_(pending) {}

    __device__ bool room(const Lanes& team, int n) {
        if (n == 0) return true;
        const auto more = static_cast<unsigned long long>(n);
        if (team.lane == 0) {
            next_ = atomicAdd(sums_.counters + kAsked, more);
            if (next_ + more > sums_.room) atomicMin(sums_.counters + kRefused, next_);
        }
        next_ = MDAPY_SHUFFLE_FROM(next_, 0);
        return next_ + more <= sums_.room;
    }
    __device__ void hit(int place, const Recoil& recoil) { sums_.recoils[next_ + place] = recoil; }
    __device__ void lose(double depth, double electronic, double nuclear) {
        const double deep = depth > 0.0 ? depth : 0.0;
        double reach = ions::kFirstWidth * kBins;
        int level = 0;
        while (deep >= reach && level < kLevels - 1) {
            reach *= 2.0;
            ++level;
        }
        int bin = static_cast<int>(deep * (kBins / reach));
        bin = level * kBins + (bin < kBins ? bin : kBins - 1);
        if (nuclear != 0.0) add(bin, 1, nuclear);
        if (electronic == 0.0) return;
        if (bin != pending_.bin) {
            settle();
            pending_.bin = bin;
        }
        pending_.energy += electronic;
    }
    __device__ void settle() {
        if (pending_.bin >= 0) add(pending_.bin, 0, pending_.energy);
        pending_.bin = -1;
        pending_.energy = 0.0;
    }

private:
    __device__ void add(int bin, int column, double energy) {
        const int level = bin / kBins;
        const int group = static_cast<int>(account_.number % kGroups);
        const std::int64_t place =
            static_cast<std::int64_t>(level * kGroups + group) * kBins + bin % kBins;
        atomicAdd(sums_.values + 2 * place + column,
                  static_cast<unsigned long long>(llrint(energy * sums_.scale)));
    }

    const Sums& sums_;
    const Account& account_;
    Pending& pending_;  // lane 0 alone uses it
    unsigned long long next_ = 0;
};

// The next ion for a group; false if there is none.
__device__ bool take(const TargetView& target, const Starts& starts, const Sums& sums,
                     const Lanes& team, Flight& f, Account& account) {
    int ion = 0;
    if (team.lane == 0) ion = static_cast<int>(atomicAdd(sums.counters + kTaken, 1ull));
    ion = MDAPY_SHUFFLE_FROM(ion, 0);
    if (ion >= starts.count) return false;
    const double* position = starts.positions + 3 * static_cast<std::int64_t>(ion);
    const double* direction = starts.directions + 3 * static_cast<std::int64_t>(ion);
    f = ions::begin(target, position, direction, starts.energies[ion]);
    if (team.lane == 0) {
        account = ions::open(starts.first + static_cast<std::uint64_t>(ion), position,
                             starts.energies[ion]);
    }
    team.wait();
    return true;
}

// The lanes keep the flight in registers, and the account stays in memory: the fewer
// registers a thread has, the more groups run at once. The bound of three blocks
// at once on a multiprocessor limits them on NVIDIA.
__global__ __launch_bounds__(kTeamBlock, 3) void fly_kernel(
    const TargetView target, const Pool pool, const Starts starts, const Sums sums,
    const unsigned long long seed, const double threshold, const int places) {
    const int thread = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int place = thread / kLanes;
    if (place >= places) return;
    const Lanes team{thread % kLanes};
    Flight f = pool.flights[place];
    Account& account = pool.kept[place].account;
    const Near near = pool.list(place);
    DeviceBook book(sums, account, pool.kept[place].pending);
    for (int turn = 0; turn < kTurns; ++turn) {
        if (f.stage == ions::kDone && !take(target, starts, sums, team, f, account)) break;
        if (f.stage == ions::kStep) {
            ions::advance(target, team, seed, f, account, near, book);
        } else if (f.stage == ions::kRenew) {
            if (!ions::renew(target, team, seed, threshold, f, account, near, book)) break;
        } else if (f.stage == ions::kSettle) {
            if (!ions::settle(target, team, threshold, f, account, near, book)) break;
            if (team.lane == 0) {
                book.settle();
                starts.ends[account.number - starts.first] = ions::end(target, f, account);
                atomicAdd(sums.counters + kEnded, 1ull);
            }
        } else {
            if (team.lane == 0) atomicAdd(sums.counters + kShort, 1ull);
            break;
        }
    }
    if (team.lane == 0) pool.flights[place] = f;
}

// The tables of a target in one piece of memory.
class Tables {
public:
    explicit Tables(const IonTarget& target) {
        std::size_t bytes = 0;
        static_cast<void>(target.view([&]<class T>(std::span<const T> values) -> const T* {
            bytes = padded(bytes) + values.size_bytes();
            return nullptr;
        }));
        std::vector<char> host(bytes);
        device_.resize(bytes);
        std::size_t at = 0;
        view_ = target.view([&]<class T>(std::span<const T> values) -> const T* {
            at = padded(at);
            if (!values.empty()) std::memcpy(host.data() + at, values.data(), values.size_bytes());
            const char* there = device_.data() + at;
            at += values.size_bytes();
            return reinterpret_cast<const T*>(there);
        });
        device_.upload(host.data(), host.size());
    }
    const TargetView& view() const { return view_; }

private:
    static std::size_t padded(std::size_t n) { return (n + 15) / 16 * 16; }
    Buffer<char> device_;
    TargetView view_;
};

struct Work {
    std::uint64_t seed;
    std::int64_t first;
    std::span<const double> positions, directions, energies;
    double threshold;
};

// The sums of the device on the bins of the widest level that it used.
ions::GroupLosses losses_of(const std::vector<unsigned long long>& sums, double scale) {
    const auto at = [&](int level, int group, int bin, int column) {
        const std::size_t row =
            static_cast<std::size_t>(level * kGroups + group) * static_cast<std::size_t>(kBins);
        return sums[2 * (row + static_cast<std::size_t>(bin)) + static_cast<std::size_t>(column)];
    };
    const auto used = [&](int level, int bin) {
        for (int group = 0; group < kGroups; ++group) {
            if (at(level, group, bin, 0) != 0 || at(level, group, bin, 1) != 0) return true;
        }
        return false;
    };
    int widest = 0, bins = 1;
    std::vector<int> ends(kLevels, 0);  // of the bins used in each level
    for (int level = 0; level < kLevels; ++level) {
        int& end = ends[static_cast<std::size_t>(level)];
        end = kBins;
        while (end > 0 && !used(level, end - 1)) --end;
        if (end > 0) widest = level;
    }
    for (int level = 0; level <= widest; ++level) {
        const int end = ends[static_cast<std::size_t>(level)];
        if (end > 0) bins = std::max(bins, ((end - 1) >> (widest - level)) + 1);
    }
    ions::GroupLosses out{.width = std::ldexp(ions::kFirstWidth, widest),
                          .bins = static_cast<std::size_t>(bins),
                          .sums = {}};
    std::vector<unsigned long long> joined(ions::kGroups * out.bins * 2);
    for (int level = 0; level <= widest; ++level) {
        for (int group = 0; group < kGroups; ++group) {
            for (int bin = 0; bin < ends[static_cast<std::size_t>(level)]; ++bin) {
                const std::size_t to = static_cast<std::size_t>(group) * out.bins +
                                       static_cast<std::size_t>(bin >> (widest - level));
                joined[2 * to] += at(level, group, bin, 0);
                joined[2 * to + 1] += at(level, group, bin, 1);
            }
        }
    }
    for (const unsigned long long sum : joined) {
        out.sums.push_back(static_cast<double>(sum) / scale);
    }
    return out;
}

// The flights with lists of `capacity` atoms; false if one of them needs more.
bool fly(const TargetView& target, const Work& work, int capacity, const Control& control,
         ions::Flights& out) {
    const auto count = static_cast<std::int64_t>(work.energies.size());
    const std::size_t levels = static_cast<std::size_t>(kLevels * kGroups) * kBins * 2;
    Buffer<double> positions, directions, energies;
    positions.upload(work.positions.data(), work.positions.size());
    directions.upload(work.directions.data(), work.directions.size());
    energies.upload(work.energies.data(), work.energies.size());
    Buffer<Ion> ends(static_cast<std::size_t>(count));
    Buffer<unsigned long long> sums(levels);
    sums.zero();
    Buffer<Recoil> recoils(
        std::clamp(static_cast<std::size_t>(count) * 64, std::size_t{1} << 14, kRoom));
    const Starts starts{positions.data(), directions.data(), energies.data(),
                        ends.data(),      static_cast<std::uint64_t>(work.first),
                        static_cast<int>(count)};

    const int places = static_cast<int>(std::min<std::int64_t>(count, kGroupsAtOnce));
    const std::size_t atoms = static_cast<std::size_t>(places) * static_cast<std::size_t>(capacity);
    Flight vacant{};
    vacant.stage = ions::kDone;
    const std::vector<Flight> none(static_cast<std::size_t>(places), vacant);
    const std::vector<Kept> nothing(static_cast<std::size_t>(places), {{}, {0.0, -1}});
    Buffer<Flight> flights;
    Buffer<Kept> kept;
    flights.upload(none.data(), none.size());
    kept.upload(nothing.data(), nothing.size());
    Buffer<double> numbers(atoms * Near::kNumbers);
    Buffer<std::uint64_t> images(atoms);
    Buffer<std::int32_t> names(atoms * Near::kNames);
    const Pool pool{flights.data(), kept.data(),  numbers.data(),
                    images.data(),  names.data(), capacity};

    // the largest power of 2 with which all the energy is below 2^62
    const double energy = std::reduce(work.energies.begin(), work.energies.end());
    const double scale = std::ldexp(1.0, 61 - std::ilogb(energy));
    std::array<unsigned long long, kCounters> counts{};
    counts[kRefused] = std::numeric_limits<unsigned long long>::max();
    Buffer<unsigned long long> counters;
    counters.upload(counts.data(), counts.size());
    const Sums shared{sums.data(), scale, recoils.data(), recoils.size(), counters.data()};

    std::vector<Recoil> given;  // in the order in which they came
    const unsigned blocks = static_cast<unsigned>((places * kLanes + kTeamBlock - 1) / kTeamBlock);
    while (counts[kEnded] < static_cast<unsigned long long>(count)) {
        fly_kernel<<<blocks, kTeamBlock>>>(target, pool, starts, shared, work.seed, work.threshold,
                                           places);
        MDAPY_LAUNCHED();
        counters.download(counts.data(), counts.size());
        if (counts[kShort] > 0) return false;
        const bool over = counts[kEnded] == static_cast<unsigned long long>(count);
        if (over || counts[kAsked] > recoils.size() / 2) {
            const auto n = static_cast<std::size_t>(std::min(counts[kAsked], counts[kRefused]));
            const std::size_t before = given.size();
            given.resize(before + n);
            recoils.download(given.data() + before, n);
            counts[kAsked] = 0;
            counts[kRefused] = std::numeric_limits<unsigned long long>::max();
            counters.upload(counts.data(), counts.size());
        }
        if (control.monitor && !control.monitor(static_cast<std::int64_t>(counts[kEnded]), count)) {
            throw Cancelled();
        }
    }

    out.ions.resize(static_cast<std::size_t>(count));
    ends.download(out.ions.data(), out.ions.size());
    std::vector<std::size_t> offsets(static_cast<std::size_t>(count) + 1);
    for (const Recoil& recoil : given) {
        ++offsets[static_cast<std::size_t>(recoil.ion - work.first) + 1];
    }
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    out.recoils.resize(given.size());
    for (const Recoil& recoil : given) {
        out.recoils[offsets[static_cast<std::size_t>(recoil.ion - work.first)] +
                    static_cast<std::size_t>(recoil.place)] = recoil;
    }
    std::vector<unsigned long long> all(levels);
    sums.download(all.data(), levels);
    out.losses = losses_of(all, scale);
    return true;
}

}  // namespace

ions::Flights ion_flights(const IonTarget& target, std::uint64_t seed, std::int64_t first,
                          std::span<const double> positions, std::span<const double> directions,
                          std::span<const double> energies, double threshold,
                          const Control& control) {
    const Tables tables(target);
    const Work work{seed, first, positions, directions, energies, threshold};
    // half more than the mean, for the lists differ
    int capacity = static_cast<int>(
        std::min(1.5 * target.atoms_within(target.radius()) + 16.0, 1.0 * ions::kMostAtoms));
    ions::Flights out;
    while (!fly(tables.view(), work, capacity, control, out)) {
        if (capacity == ions::kMostAtoms) {
            throw InvalidInput("the target has too many atoms near one place");
        }
        capacity = std::min(2 * capacity, ions::kMostAtoms);
    }
    return out;
}

}  // namespace mdapy::cuda
