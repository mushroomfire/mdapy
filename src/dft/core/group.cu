// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "dft/core/group.h"

#include "dft/core/nccl.h"
#include "dft/core/profile.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

namespace mdapy::dft {

namespace {

constexpr std::size_t kComplex = sizeof(Complex);
constexpr std::size_t kParts = kComplex / sizeof(double);  // doubles of a Complex
constexpr std::size_t kHandle = sizeof(cudaIpcMemHandle_t);
constexpr std::size_t kHandleDoubles = (kHandle + sizeof(double) - 1) / sizeof(double);
constexpr int kThreads = 256;

void copy_2d(void* to, std::size_t to_pitch, const void* from, std::size_t from_pitch, std::size_t width,
             std::size_t height, cudaMemcpyKind kind) {
    if (width == 0 || height == 0) return;
    check_cuda(cudaMemcpy2D(to, to_pitch, from, from_pitch, width, height, kind), "cudaMemcpy2D");
}

// device to device, also into the mailbox of another process, on a stream
// (that of this thread by default)
void send_2d(void* to, std::size_t to_pitch, const void* from, std::size_t from_pitch, std::size_t width,
             std::size_t height, cudaStream_t stream = cudaStreamPerThread) {
    if (width == 0 || height == 0) return;
    check_cuda(cudaMemcpy2DAsync(to, to_pitch, from, from_pitch, width, height, cudaMemcpyDefault, stream),
               "cudaMemcpy2DAsync");
}

void send(void* to, const void* from, std::size_t bytes) {
    if (bytes == 0) return;
    check_cuda(cudaMemcpyAsync(to, from, bytes, cudaMemcpyDefault, cudaStreamPerThread), "cudaMemcpyAsync");
}

// out[(i / per) pitch + i % per] = the parts of every rank, slots of count
// doubles every slot doubles in the mailbox, added in the order of the ranks
__global__ void add_slots_kernel(std::size_t count, std::size_t per, std::size_t pitch, int slots, std::size_t slot,
                                 const double* box, double* out) {
    const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < count; i += stride) {
        double s = box[i];
        for (int r = 1; r < slots; ++r) s += box[static_cast<std::size_t>(r) * slot + i];
        out[(i / per) * pitch + i % per] = s;
    }
}

unsigned grid_of(std::size_t count) {
    return static_cast<unsigned>(std::max<std::size_t>(1, std::min<std::size_t>((count + kThreads - 1) / kThreads, 4096)));
}

// the smallest block that the mailboxes sum in two passes, of more than two
// ranks (set_group_scatter)
std::size_t scatter_from = std::size_t{1} << 20;

nccl::Communicator communicator(void* comm) { return static_cast<nccl::Communicator>(comm); }

const nccl::Table& library() {
    std::string why;
    const nccl::Table* t = nccl::table(&why);
    if (t == nullptr) throw std::runtime_error("NCCL could not be loaded: " + why);
    return *t;
}

}  // namespace

void set_group_scatter(long long bytes) {
    scatter_from = bytes < 0 ? std::size_t{1} << 20 : static_cast<std::size_t>(bytes);
}

BandGroup::Pinned::~Pinned() {
    if (data_ != nullptr) static_cast<void>(cudaFreeHost(data_));
}

double* BandGroup::Pinned::reserve(std::size_t count) {
    if (count > size_) {
        if (data_ != nullptr) static_cast<void>(cudaFreeHost(data_));
        data_ = nullptr;
        size_ = 0;
        void* memory = nullptr;
        check_cuda(cudaMallocHost(&memory, count * sizeof(double)), "cudaMallocHost");
        data_ = static_cast<double*>(memory);
        size_ = count;
    }
    return data_;
}

BandGroup::BandGroup(int rank, int size, Sum sum, Exchange exchange, Gather gather, Barrier barrier, bool device,
                     const std::vector<char>& nccl)
    : rank_(rank), size_(size), sum_(std::move(sum)), exchange_(std::move(exchange)), gather_(std::move(gather)),
      barrier_(std::move(barrier)), device_(device && size > 1) {
    if (size_ < 1 || rank_ < 0 || rank_ >= size_) throw std::invalid_argument("a rank of the band group");
    if (size_ > 1 && (!sum_ || !exchange_ || !gather_))
        throw std::invalid_argument("a band group of several processes needs its sum, exchange and gather");
    if (!nccl.empty() && size_ > 1) {
        if (nccl.size() != sizeof(nccl::UniqueId)) throw std::invalid_argument("the identifier of an NCCL communicator");
        nccl::UniqueId id{};
        std::memcpy(id.internal, nccl.data(), sizeof id.internal);
        nccl::Communicator comm = nullptr;
        nccl::check(library().comm_init_rank(&comm, size_, id, rank_), "ncclCommInitRank");
        comm_ = comm;
        device_ = false;
    }
    if (device_ && !barrier_) throw std::invalid_argument("a band group of one node needs its barrier");
}

BandGroup::~BandGroup() {
    if (comm_ != nullptr) {
        static_cast<void>(cudaStreamSynchronize(cudaStreamPerThread));
        static_cast<void>(library().comm_destroy(communicator(comm_)));
        comm_ = nullptr;
    }
    if (own_ == nullptr) return;
    // done with the mailboxes of the others; this one is freed once they are
    // done with it, unless the run fails here alone, when waiting for them
    // could hang
    static_cast<void>(cudaStreamSynchronize(cudaStreamPerThread));
    close();
    if (std::uncaught_exceptions() == 0) {
        try {
            barrier_();
        } catch (...) {
        }
    }
    release();
}

void BandGroup::close() const noexcept {
    for (std::size_t q = 0; q < mailboxes_.size(); ++q)
        if (static_cast<int>(q) != rank_ && mailboxes_[q] != nullptr) {
            static_cast<void>(cudaIpcCloseMemHandle(mailboxes_[q]));
            mailboxes_[q] = nullptr;
        }
}

void BandGroup::release() const noexcept {
    close();
    mailboxes_.clear();
    if (own_ != nullptr) cudaFree(own_);
    own_ = nullptr;
    half_ = 0;
    phase_ = 0;
}

bool BandGroup::reserve(std::size_t bytes) const {
    if (!device_) return false;
    if (bytes <= half_) return true;
    MDAPY_SPAN("group_mailbox");
    // nothing may still pass through the old ones
    if (own_ != nullptr) {
        check_cuda(cudaStreamSynchronize(cudaStreamPerThread), "cudaStreamSynchronize");
        barrier_();
        close();
        barrier_();
        release();
    }
    // room to grow, in steps of 256 bytes
    const std::size_t half = ((std::max<std::size_t>(bytes + bytes / 4, std::size_t{1} << 20) + 255) / 256) * 256;
    double failed = 0.0;
    void* memory = nullptr;
    cudaIpcMemHandle_t handle{};
    if (cudaMalloc(&memory, 2 * half) != cudaSuccess || cudaIpcGetMemHandle(&handle, memory) != cudaSuccess) {
        static_cast<void>(cudaGetLastError());
        failed = 1.0;
    }
    own_ = static_cast<char*>(memory);
    std::vector<double> mine(kHandleDoubles, 0.0), all(kHandleDoubles * static_cast<std::size_t>(size_), 0.0);
    std::memcpy(mine.data(), &handle, kHandle);
    gather_(mine.data(), kHandleDoubles, all.data(), std::vector<std::size_t>(static_cast<std::size_t>(size_), kHandleDoubles));
    sum_(&failed, 1);
    if (failed == 0.0) {
        mailboxes_.assign(static_cast<std::size_t>(size_), nullptr);
        mailboxes_[static_cast<std::size_t>(rank_)] = own_;
        for (int q = 0; q < size_; ++q) {
            if (q == rank_) continue;
            cudaIpcMemHandle_t theirs{};
            std::memcpy(&theirs, all.data() + kHandleDoubles * static_cast<std::size_t>(q), kHandle);
            void* opened = nullptr;
            if (cudaIpcOpenMemHandle(&opened, theirs, cudaIpcMemLazyEnablePeerAccess) != cudaSuccess) {
                static_cast<void>(cudaGetLastError());
                failed = 1.0;
                continue;
            }
            mailboxes_[static_cast<std::size_t>(q)] = static_cast<char*>(opened);
        }
        sum_(&failed, 1);
    }
    if (failed != 0.0) {  // through the host from now on, on every rank
        close();
        barrier_();
        release();
        device_ = false;
        return false;
    }
    half_ = half;
    phase_ = 0;
    return true;
}

double* BandGroup::scratch(std::size_t doubles) const {
    scratch_.reserve(std::max<std::size_t>(doubles, 1));
    return scratch_.data();
}

void BandGroup::post() const {
    check_cuda(cudaStreamSynchronize(cudaStreamPerThread), "cudaStreamSynchronize");
    barrier_();
}

void BandGroup::sum_host(double* host, std::size_t count) const {
    if (size_ > 1 && count > 0) sum_(host, count);
}

void BandGroup::share_host(double* host, std::size_t count) const {
    if (size_ == 1 || count == 0) return;
    if (rank_ != 0) std::fill(host, host + count, 0.0);
    sum_(host, count);  // x + 0 + ... = x exactly
}

void BandGroup::share(void* device, std::size_t bytes) const {
    if (size_ == 1 || bytes == 0) return;
    MDAPY_SPAN("group_share");
    if (bytes % sizeof(double) != 0) throw std::invalid_argument("a share of doubles");
    if (comm_ != nullptr) {
        nccl::check(library().broadcast(device, device, bytes, nccl::kUint8, 0, communicator(comm_), cudaStreamPerThread),
                    "ncclBroadcast");
        return;
    }
    if (reserve(bytes)) {
        // into the mailbox of rank 0, from which every other copies it at once
        if (rank_ == 0) send(box(0), device, bytes);
        post();
        if (rank_ != 0) send(device, box(0), bytes);
        next();
        return;
    }
    const std::size_t count = bytes / sizeof(double);
    double* host = send_.reserve(count);
    if (rank_ == 0)
        check_cuda(cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy");
    else
        std::fill(host, host + count, 0.0);
    sum_(host, count);
    check_cuda(cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice), "cudaMemcpy");
}

void BandGroup::sum(double* device, std::size_t count) const {
    sum(device, count, 1, count, sizeof(double));
}

void BandGroup::sum(void* device, std::size_t rows, std::size_t columns, std::size_t ld, std::size_t bytes) const {
    if (size_ == 1 || rows == 0 || columns == 0) return;
    MDAPY_SPAN("group_sum");
    if (bytes % sizeof(double) != 0) throw std::invalid_argument("a sum of doubles");
    const std::size_t width = rows * bytes, block = width * columns, count = block / sizeof(double);
    if (comm_ != nullptr) {
        // in place where the block is whole, else packed
        const bool whole = ld == rows;
        double* x = whole ? static_cast<double*>(device) : scratch(count);
        if (!whole) send_2d(x, width, device, ld * bytes, width, columns);
        nccl::check(library().all_reduce(x, x, count, nccl::kFloat64, nccl::kSum, communicator(comm_), cudaStreamPerThread),
                    "ncclAllReduce");
        if (!whole) send_2d(device, ld * bytes, x, width, width, columns);
        return;
    }
    const std::size_t ranks = static_cast<std::size_t>(size_);
    // a large block in two passes: each rank adds its share of the elements of
    // every rank, in the order of the ranks as below, and passes it to the
    // others: 2 (size - 1) / size of the block out of each rank instead of
    // size - 1 blocks, the same bits
    const std::size_t span = (count + ranks - 1) / ranks;  // doubles of the largest share
    if (size_ > 2 && block >= scatter_from && reserve((ranks * span + count) * sizeof(double))) {
        const double* x = static_cast<const double*>(device);
        if (ld != rows) {  // packed first
            double* packed = scratch(count);
            send_2d(packed, width, device, ld * bytes, width, columns);
            x = packed;
        }
        for (int q = 0; q < size_; ++q)
            send(box(q) + static_cast<std::size_t>(rank_) * span * sizeof(double), x + first(count, q),
                 this->rows(count, q) * sizeof(double));
        post();
        auto* slots = reinterpret_cast<double*>(box(rank_));
        double* whole = slots + ranks * span;  // the sums of every share, in place
        const std::size_t own = first(count), mine = this->rows(count);
        add_slots_kernel<<<grid_of(mine), kThreads>>>(mine, mine, mine, size_, span, slots, whole + own);
        check_cuda(cudaGetLastError(), "the sum of the band group");
        for (int q = 0; q < size_; ++q)
            if (q != rank_)
                send(reinterpret_cast<double*>(box(q)) + ranks * span + own, whole + own, mine * sizeof(double));
        post();
        send_2d(device, ld * bytes, whole, width, width, columns);
        next();
        return;
    }
    if (reserve(block * ranks)) {
        for (int q = 0; q < size_; ++q)
            send_2d(box(q) + block * static_cast<std::size_t>(rank_), width, device, ld * bytes, width, columns);
        post();
        add_slots_kernel<<<grid_of(count), kThreads>>>(count, width / sizeof(double), ld * bytes / sizeof(double),
                                                       size_, count, reinterpret_cast<const double*>(box(rank_)),
                                                       static_cast<double*>(device));
        check_cuda(cudaGetLastError(), "the sum of the band group");
        next();
        return;
    }
    double* host = send_.reserve(count);
    copy_2d(host, width, device, ld * bytes, width, columns, cudaMemcpyDeviceToHost);
    sum_(host, count);
    copy_2d(device, ld * bytes, host, width, width, columns, cudaMemcpyHostToDevice);
}

// Of components c (2, the spinors), a column of the rows of a rank is c
// blocks of its rows of each component, and a whole column c blocks of n:
// each component moves as the rows of one.
void BandGroup::to_columns(const Complex* part, std::size_t n, int m, Complex* whole, int components,
                           cudaStream_t stream) const {
    MDAPY_SPAN("to_columns");
    const std::size_t columns = static_cast<std::size_t>(m), mine = rows(n), c = static_cast<std::size_t>(components);
    if (size_ == 1) {
        if (n * columns > 0)
            check_cuda(cudaMemcpy(whole, part, c * n * columns * kComplex, cudaMemcpyDeviceToDevice), "cudaMemcpy");
        return;
    }
    const std::size_t own = rows(columns, rank_);
    if (comm_ != nullptr) {
        // to rank q the rows of this rank of its columns, which follow each
        // other; from each rank r the block (its rows, own), then into place
        const nccl::Table& t = library();
        double* in = scratch(c * n * own * kParts);
        nccl::check(t.group_start(), "ncclGroupStart");
        std::size_t offset = 0;
        for (int q = 0; q < size_; ++q) {
            const std::size_t out = c * mine * rows(columns, q) * kParts, back = c * rows(n, q) * own * kParts;
            if (out > 0)
                nccl::check(t.send(part + c * mine * first(columns, q), out, nccl::kFloat64, q, communicator(comm_),
                                   stream), "ncclSend");
            if (back > 0)
                nccl::check(t.recv(in + offset, back, nccl::kFloat64, q, communicator(comm_), stream),
                            "ncclRecv");
            offset += back;
        }
        nccl::check(t.group_end(), "ncclGroupEnd");
        offset = 0;
        for (int r = 0; r < size_; ++r) {
            const std::size_t height = rows(n, r);
            for (std::size_t j = 0; j < c; ++j)
                send_2d(whole + j * n + first(n, r), c * n * kComplex, in + offset + j * height * kParts,
                        c * height * kComplex, height * kComplex, own, stream);
            offset += c * height * own * kParts;
        }
        return;
    }
    std::size_t widest = 0;
    for (int q = 0; q < size_; ++q) widest = std::max(widest, rows(columns, q));
    if (reserve(c * n * widest * kComplex)) {
        // into the mailbox of rank q its columns as they will be, the rows of
        // this rank in place
        for (int q = 0; q < size_; ++q)
            for (std::size_t j = 0; j < c; ++j)
                send_2d(box(q) + (j * n + first(n, rank_)) * kComplex, c * n * kComplex,
                        part + j * mine + c * mine * first(columns, q), c * mine * kComplex, mine * kComplex,
                        rows(columns, q));
        post();
        send(whole, box(rank_), c * n * own * kComplex);
        next();
        return;
    }
    // to rank q the rows of this rank of its columns, which follow each other
    std::vector<std::size_t> sends(static_cast<std::size_t>(size_)), recvs(sends.size());
    for (int q = 0; q < size_; ++q) {
        sends[static_cast<std::size_t>(q)] = c * mine * rows(columns, q) * kParts;
        recvs[static_cast<std::size_t>(q)] = c * rows(n, q) * own * kParts;
    }
    double* send_host = send_.reserve(std::max<std::size_t>(c * mine * columns * kParts, 1));
    double* recv = recv_.reserve(std::max<std::size_t>(c * n * own * kParts, 1));
    if (mine * columns > 0)
        check_cuda(cudaMemcpy(send_host, part, c * mine * columns * kComplex, cudaMemcpyDeviceToHost), "cudaMemcpy");
    exchange_(send_host, sends, recv, recvs);
    // the block (rows of r, own) of each rank r into its rows of the columns
    std::size_t offset = 0;
    for (int r = 0; r < size_; ++r) {
        const std::size_t height = rows(n, r);
        for (std::size_t j = 0; j < c; ++j)
            copy_2d(whole + j * n + first(n, r), c * n * kComplex, recv + offset + j * height * kParts,
                    c * height * kComplex, height * kComplex, own, cudaMemcpyHostToDevice);
        offset += c * height * own * kParts;
    }
}

void BandGroup::to_rows(const Complex* whole, std::size_t n, int m, Complex* part, int components,
                        cudaStream_t stream) const {
    MDAPY_SPAN("to_rows");
    const std::size_t columns = static_cast<std::size_t>(m), mine = rows(n), c = static_cast<std::size_t>(components);
    if (size_ == 1) {
        if (n * columns > 0)
            check_cuda(cudaMemcpy(part, whole, c * n * columns * kComplex, cudaMemcpyDeviceToDevice), "cudaMemcpy");
        return;
    }
    const std::size_t own = rows(columns, rank_);
    if (comm_ != nullptr) {
        // to rank r its rows of the own columns, packed; from each rank q
        // the own rows of its columns, straight into place
        const nccl::Table& t = library();
        double* out = scratch(c * n * own * kParts);
        std::size_t offset = 0;
        for (int r = 0; r < size_; ++r) {
            const std::size_t height = rows(n, r);
            for (std::size_t j = 0; j < c; ++j)
                send_2d(out + offset + j * height * kParts, c * height * kComplex, whole + j * n + first(n, r),
                        c * n * kComplex, height * kComplex, own, stream);
            offset += c * height * own * kParts;
        }
        nccl::check(t.group_start(), "ncclGroupStart");
        offset = 0;
        for (int q = 0; q < size_; ++q) {
            const std::size_t there = c * rows(n, q) * own * kParts, back = c * mine * rows(columns, q) * kParts;
            if (there > 0)
                nccl::check(t.send(out + offset, there, nccl::kFloat64, q, communicator(comm_), stream),
                            "ncclSend");
            if (back > 0)
                nccl::check(t.recv(part + c * mine * first(columns, q), back, nccl::kFloat64, q, communicator(comm_),
                                   stream), "ncclRecv");
            offset += there;
        }
        nccl::check(t.group_end(), "ncclGroupEnd");
        return;
    }
    std::size_t tallest = 0;
    for (int q = 0; q < size_; ++q) tallest = std::max(tallest, rows(n, q));
    if (reserve(c * tallest * columns * kComplex)) {
        // into the mailbox of rank q its rows of the own columns, where they
        // stand among all the columns
        for (int q = 0; q < size_; ++q) {
            const std::size_t height = rows(n, q);
            for (std::size_t j = 0; j < c; ++j)
                send_2d(box(q) + (c * height * first(columns, rank_) + j * height) * kComplex, c * height * kComplex,
                        whole + j * n + first(n, q), c * n * kComplex, height * kComplex, own);
        }
        post();
        send(part, box(rank_), c * mine * columns * kComplex);
        next();
        return;
    }
    std::vector<std::size_t> sends(static_cast<std::size_t>(size_)), recvs(sends.size());
    double* send_host = send_.reserve(std::max<std::size_t>(c * n * own * kParts, 1));
    // to rank r the rows of r of the own columns
    std::size_t offset = 0;
    for (int r = 0; r < size_; ++r) {
        const std::size_t height = rows(n, r);
        for (std::size_t j = 0; j < c; ++j)
            copy_2d(send_host + offset + j * height * kParts, c * height * kComplex, whole + j * n + first(n, r),
                    c * n * kComplex, height * kComplex, own, cudaMemcpyDeviceToHost);
        sends[static_cast<std::size_t>(r)] = c * height * own * kParts;
        recvs[static_cast<std::size_t>(r)] = c * mine * rows(columns, r) * kParts;
        offset += c * height * own * kParts;
    }
    double* recv = recv_.reserve(std::max<std::size_t>(c * mine * columns * kParts, 1));
    exchange_(send_host, sends, recv, recvs);
    // from each rank the own rows of its columns, which follow each other
    if (mine * columns > 0)
        check_cuda(cudaMemcpy(part, recv, c * mine * columns * kComplex, cudaMemcpyHostToDevice), "cudaMemcpy");
}

void BandGroup::gather(const Complex* part, std::size_t n, int count, Complex* whole, int components) const {
    MDAPY_SPAN("gather");
    const std::size_t columns = static_cast<std::size_t>(count), mine = rows(n), c = static_cast<std::size_t>(components);
    if (size_ == 1) {
        if (n * columns > 0)
            check_cuda(cudaMemcpy(whole, part, c * n * columns * kComplex, cudaMemcpyDeviceToDevice), "cudaMemcpy");
        return;
    }
    if (comm_ != nullptr) {
        // the own rows to every rank; from each rank r its rows, then into place
        const nccl::Table& t = library();
        double* in = scratch(c * n * columns * kParts);
        const std::size_t out = c * mine * columns * kParts;
        nccl::check(t.group_start(), "ncclGroupStart");
        std::size_t offset = 0;
        for (int q = 0; q < size_; ++q) {
            const std::size_t back = c * rows(n, q) * columns * kParts;
            if (out > 0)
                nccl::check(t.send(part, out, nccl::kFloat64, q, communicator(comm_), cudaStreamPerThread), "ncclSend");
            if (back > 0)
                nccl::check(t.recv(in + offset, back, nccl::kFloat64, q, communicator(comm_), cudaStreamPerThread),
                            "ncclRecv");
            offset += back;
        }
        nccl::check(t.group_end(), "ncclGroupEnd");
        offset = 0;
        for (int r = 0; r < size_; ++r) {
            const std::size_t height = rows(n, r);
            for (std::size_t j = 0; j < c; ++j)
                send_2d(whole + j * n + first(n, r), c * n * kComplex, in + offset + j * height * kParts,
                        c * height * kComplex, height * kComplex, columns);
            offset += c * height * columns * kParts;
        }
        return;
    }
    if (reserve(c * n * columns * kComplex)) {
        for (int q = 0; q < size_; ++q)
            for (std::size_t j = 0; j < c; ++j)
                send_2d(box(q) + (j * n + first(n, rank_)) * kComplex, c * n * kComplex, part + j * mine,
                        c * mine * kComplex, mine * kComplex, columns);
        post();
        send(whole, box(rank_), c * n * columns * kComplex);
        next();
        return;
    }
    std::vector<std::size_t> counts(static_cast<std::size_t>(size_));
    for (int r = 0; r < size_; ++r) counts[static_cast<std::size_t>(r)] = c * rows(n, r) * columns * kParts;
    double* send_host = send_.reserve(std::max<std::size_t>(c * mine * columns * kParts, 1));
    double* recv = recv_.reserve(std::max<std::size_t>(c * n * columns * kParts, 1));
    if (mine * columns > 0)
        check_cuda(cudaMemcpy(send_host, part, c * mine * columns * kComplex, cudaMemcpyDeviceToHost), "cudaMemcpy");
    gather_(send_host, c * mine * columns * kParts, recv, counts);
    std::size_t offset = 0;
    for (int r = 0; r < size_; ++r) {
        const std::size_t height = rows(n, r);
        for (std::size_t j = 0; j < c; ++j)
            copy_2d(whole + j * n + first(n, r), c * n * kComplex, recv + offset + j * height * kParts,
                    c * height * kComplex, height * kComplex, columns, cudaMemcpyHostToDevice);
        offset += c * height * columns * kParts;
    }
}

}  // namespace mdapy::dft
