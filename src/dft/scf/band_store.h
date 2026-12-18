// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The bands of each spin and k-point of a run, (s, k) at s nk + k: each an
// array on the device, or, kept on the host (ScfOptions::bands_on_host), in
// pinned memory of the host, copied to a slot on the device while it is
// solved or used. A slot is the caller's: one for each host thread that
// works on the bands, on its own stream (cudaStreamPerThread).
#pragma once

#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

#include "dft/core/device.h"

namespace mdapy::dft {

class BandStore {
public:
    BandStore() = default;
    BandStore(std::size_t rows, bool host) : host_(host), device_(host ? 0 : rows), pinned_(host ? rows : 0) {}
    BandStore(const BandStore&) = delete;
    BandStore& operator=(const BandStore&) = delete;
    BandStore(BandStore&&) = default;
    BandStore& operator=(BandStore&&) = default;

    bool on_host() const noexcept { return host_; }
    std::size_t rows() const noexcept { return host_ ? pinned_.size() : device_.size(); }
    // the values of a row
    std::size_t size(std::size_t row) const { return host_ ? pinned_.at(row).size() : device_.at(row).size(); }

    // of bands on the device: the array of a row, and all of them
    DeviceArray<Complex>& device(std::size_t row) {
        if (host_) throw std::logic_error("the bands are kept on the host");
        return device_.at(row);
    }
    std::vector<DeviceArray<Complex>>& device_rows() {
        if (host_) throw std::logic_error("the bands are kept on the host");
        return device_;
    }

    // The bands of a row on the device: its array, or slot holding a copy.
    Complex* open(std::size_t row, DeviceArray<Complex>& slot) {
        if (!host_) return device_.at(row).data();
        const Pinned& from = pinned_.at(row);
        slot.resize(from.size());
        if (from.size() > 0)
            check_cuda(cudaMemcpy(slot.data(), from.data(), from.size() * sizeof(Complex), cudaMemcpyHostToDevice),
                       "cudaMemcpy of the bands to the GPU");
        return slot.data();
    }
    // Room for count values of a row on the device, to be written and then
    // kept: its array, or slot.
    Complex* make(std::size_t row, std::size_t count, DeviceArray<Complex>& slot) {
        if (!host_) {
            device_.at(row).resize(count);
            return device_.at(row).data();
        }
        pinned_.at(row).resize(count);
        slot.resize(count);
        return slot.data();
    }
    // The values of a row written in slot (open or make) kept: copied to the
    // host; nothing of bands on the device, whose array was written.
    void keep(std::size_t row, const DeviceArray<Complex>& slot) {
        if (!host_) return;
        Pinned& to = pinned_.at(row);
        if (slot.size() != to.size()) throw std::logic_error("a slot of another row of the bands");
        if (to.size() > 0)
            check_cuda(cudaMemcpy(to.data(), slot.data(), to.size() * sizeof(Complex), cudaMemcpyDeviceToHost),
                       "cudaMemcpy of the bands from the GPU");
    }
    // A row replaced by values on the device.
    void set(std::size_t row, DeviceArray<Complex>&& values) {
        if (!host_) {
            device_.at(row) = std::move(values);
            return;
        }
        Pinned& to = pinned_.at(row);
        to.resize(values.size());
        if (to.size() > 0)
            check_cuda(cudaMemcpy(to.data(), values.data(), to.size() * sizeof(Complex), cudaMemcpyDeviceToHost),
                       "cudaMemcpy of the bands from the GPU");
    }
    // The values of a row to the processor.
    void download(std::size_t row, Complex* to) const {
        if (!host_) {
            device_.at(row).download(to, device_.at(row).size());
            return;
        }
        const Pinned& from = pinned_.at(row);
        if (from.size() > 0) std::memcpy(to, from.data(), from.size() * sizeof(Complex));
    }

private:
    // complex values in pinned memory of the host
    class Pinned {
    public:
        Pinned() = default;
        ~Pinned() { release(); }
        Pinned(const Pinned&) = delete;
        Pinned& operator=(const Pinned&) = delete;
        Pinned(Pinned&& other) noexcept
            : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)) {}
        Pinned& operator=(Pinned&& other) noexcept {
            if (this != &other) {
                release();
                data_ = std::exchange(other.data_, nullptr);
                size_ = std::exchange(other.size_, 0);
            }
            return *this;
        }
        // size values, those before lost when the size changes
        void resize(std::size_t size) {
            if (size == size_) return;
            release();
            if (size > 0) {
                void* memory = nullptr;
                check_cuda(cudaMallocHost(&memory, size * sizeof(Complex)), "cudaMallocHost of the bands");
                data_ = static_cast<Complex*>(memory);
                size_ = size;
            }
        }
        Complex* data() noexcept { return data_; }
        const Complex* data() const noexcept { return data_; }
        std::size_t size() const noexcept { return size_; }

    private:
        void release() noexcept {
            if (data_ != nullptr) static_cast<void>(cudaFreeHost(data_));
            data_ = nullptr;
            size_ = 0;
        }
        Complex* data_ = nullptr;
        std::size_t size_ = 0;
    };

    bool host_ = false;
    std::vector<DeviceArray<Complex>> device_;
    std::vector<Pinned> pinned_;
};

}  // namespace mdapy::dft
