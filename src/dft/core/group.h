// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// A band group: processes, one GPU each, that share the bands of one k-point
// by their plane waves. Of n plane waves, rank r holds the rows [first(n, r),
// first(n, r + 1)) of every band, so that the products of bands over the plane
// waves are sums of the products of each part; the FFT of a band needs its
// whole column, which the transposes give: m columns of the rows of each rank
// become the whole columns [first(m, r), first(m, r + 1)) of rank r, and
// back.
//
// What passes between the processes goes one of three ways. By NCCL, when
// the run gives the identifier of a communicator (nccl.h): its collectives
// and its sends and receives on the stream of this thread, the GPUs passing
// the data between them as NCCL finds best (NVLink, PCIe, the network), with
// no wait on the host. Between processes of one node, device to device: each holds a mailbox on its GPU, which the
// others open by CUDA's handles for other processes (IPC), and each sends by
// copying straight into the mailboxes of the others, then waits for its
// copies and for the others (a barrier) before it reads its own. The mailbox
// has two halves, used in turn, so that one barrier an exchange is enough: a
// process writes into a half again only after a barrier the reader passed when
// it had read it. A large sum of more than two ranks takes two: each rank
// sends each other the share of the elements that it adds, then the sum of
// its own share to all; what rank 0 shares the others copy out of its
// mailbox, all at once. Otherwise through the host, by the functions the run is
// given (mpi4py's), in pinned buffers that they write into in place. Either
// way every rank gets the same bits, as the solvers of every rank then take
// the same steps: a sum adds the parts in the order of the ranks on every
// process.

#pragma once

#include "dft/core/portable.h"

#include <cstddef>
#include <functional>
#include <vector>

#include "dft/core/device.h"

namespace mdapy::dft {

// The smallest block (bytes) that the mailboxes of more than two ranks sum in
// two passes, each rank adding a share of the elements and passing it to the
// others; negative for the default, 1 MiB. Of the process, for the tests.
void set_group_scatter(long long bytes);

class BandGroup {
public:
    // sum: x (count doubles) summed over the group in place, the same on every
    // rank; exchange: all-to-all, send[sends[q]...] to rank q and into recv
    // from each rank r recvs[r] doubles, in the order of the ranks; gather:
    // each rank's count doubles into recv, in the order of the ranks; barrier:
    // returns on each rank once every rank has called it
    using Sum = std::function<void(double*, std::size_t)>;
    using Exchange = std::function<void(const double*, const std::vector<std::size_t>&, double*,
                                        const std::vector<std::size_t>&)>;
    using Gather = std::function<void(const double*, std::size_t, double*, const std::vector<std::size_t>&)>;
    using Barrier = std::function<void()>;

    BandGroup() = default;
    // device: the processes share a node, so that their GPUs pass the data
    // between them directly (needs barrier); through the host otherwise, and
    // when a GPU cannot open the mailbox of another
    // nccl: the identifier of an NCCL communicator (128 bytes, the same on
    // every rank), empty for none
    BandGroup(int rank, int size, Sum sum, Exchange exchange, Gather gather, Barrier barrier = {},
              bool device = false, const std::vector<char>& nccl = {});
    ~BandGroup();
    BandGroup(const BandGroup&) = delete;
    BandGroup& operator=(const BandGroup&) = delete;

    int rank() const noexcept { return rank_; }
    int size() const noexcept { return size_; }
    bool shared() const noexcept { return size_ > 1; }
    // whether the data passes device to device (by NCCL or the mailboxes)
    bool direct() const noexcept { return device_ || comm_ != nullptr; }
    // whether it passes by NCCL
    bool nccl() const noexcept { return comm_ != nullptr; }
    // room for the transposes of NCCL of up to doubles on this thread's
    // stream, before another stream takes them
    void prepare(std::size_t doubles) const { scratch(doubles); }

    // the first of the rows (or columns) of rank r of n
    std::size_t first(std::size_t n, int r) const noexcept {
        return n * static_cast<std::size_t>(r) / static_cast<std::size_t>(size_);
    }
    std::size_t rows(std::size_t n) const noexcept { return first(n, rank_ + 1) - first(n, rank_); }
    std::size_t first(std::size_t n) const noexcept { return first(n, rank_); }
    std::size_t rows(std::size_t n, int r) const noexcept { return first(n, r + 1) - first(n, r); }

    // count doubles on the device summed over the group in place
    void sum(double* device, std::size_t count) const;
    // the same of a (rows, columns) block of leading dimension ld (elements of
    // size bytes, doubles or Complex)
    void sum(void* device, std::size_t rows, std::size_t columns, std::size_t ld, std::size_t bytes) const;
    // host doubles summed in place
    void sum_host(double* host, std::size_t count) const;
    // the values of rank 0 on every rank, in place: what rank 0 alone decides
    // (the eigenvectors and the factors of the small matrices) is the same
    // everywhere, whatever the GPUs
    void share(void* device, std::size_t bytes) const;
    void share_host(double* host, std::size_t count) const;

    // m columns of the rows of this rank, (rows(n), m) on the device, to the
    // whole columns of this rank, (n, columns of this rank of m). Of
    // components c, the spinors (2), a column of the rows of a rank is c
    // blocks of its rows of each component, (c rows(n), m), and a whole
    // column c blocks of n, (c n, columns of this rank).
    // By NCCL on stream (the others wait on this thread's stream first).
    void to_columns(const Complex* part, std::size_t n, int m, Complex* whole, int components = 1,
                    cudaStream_t stream = cudaStreamPerThread) const;
    // and back: the rows of this rank of the whole columns of every rank
    void to_rows(const Complex* whole, std::size_t n, int m, Complex* part, int components = 1,
                 cudaStream_t stream = cudaStreamPerThread) const;
    // (c n, count) whole on every rank from the rows of each, part (c
    // rows(n), count) on the device
    void gather(const Complex* part, std::size_t n, int count, Complex* whole, int components = 1) const;

private:
    // doubles of the host in pinned memory, kept and grown
    class Pinned {
    public:
        Pinned() = default;
        ~Pinned();
        Pinned(const Pinned&) = delete;
        Pinned& operator=(const Pinned&) = delete;
        double* reserve(std::size_t count);

    private:
        double* data_ = nullptr;
        std::size_t size_ = 0;
    };

    // the mailboxes: halves of at least bytes on every rank, made again (on
    // every rank at once, as every rank asks for the same) when they are
    // smaller; false when a GPU could not open those of the others, after
    // which the data passes through the host
    bool reserve(std::size_t bytes) const;
    void release() const noexcept;  // the mailbox of this rank, after close
    void close() const noexcept;    // those of the others
    // the half in turn of the mailbox of rank q
    char* box(int q) const noexcept { return mailboxes_[static_cast<std::size_t>(q)] + phase_ * half_; }
    // after the copies into the others: they are done here, and everywhere
    // once the barrier returns; then the next half
    void post() const;
    void next() const noexcept { phase_ ^= 1; }

    // by NCCL: the scratch on the device of the blocks in and out
    double* scratch(std::size_t doubles) const;

    int rank_ = 0, size_ = 1;
    void* comm_ = nullptr;  // ncclComm_t
    mutable DeviceArray<double> scratch_;
    Sum sum_;
    Exchange exchange_;
    Gather gather_;
    Barrier barrier_;
    mutable bool device_ = false;
    mutable Pinned send_, recv_;
    mutable char* own_ = nullptr;                // this rank's mailbox, two halves
    mutable std::vector<char*> mailboxes_;       // those of every rank, opened
    mutable std::size_t half_ = 0;
    mutable std::size_t phase_ = 0;
};

}  // namespace mdapy::dft
