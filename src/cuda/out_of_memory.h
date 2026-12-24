// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// What the potentials and the training of models say when the GPU has too little
// memory. No CUDA syntax.

#pragma once

#include <cstddef>
#include <cstdio>
#include <new>
#include <string>
#include <utility>

namespace mdapy::cuda {

// Thrown when the device has too little memory: MemoryError in Python.
class OutOfMemory : public std::bad_alloc {
public:
    explicit OutOfMemory(std::string message) : message_(std::move(message)) {}
    const char* what() const noexcept override { return message_.c_str(); }

private:
    std::string message_;
};

inline std::string mebibytes(std::size_t bytes) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.1f", static_cast<double>(bytes) / (1 << 20));
    return text;
}

// The end of the message, of a device with total bytes; 0 where it cannot tell.
inline std::string memory_left(std::size_t free, std::size_t total) {
    if (total == 0) return "";
    return ", and " + mebibytes(free) + " of its " + mebibytes(total) + " MiB are free";
}

// The facts alone: what takes less depends on who asked for the bytes.
inline std::string out_of_memory(std::size_t bytes, std::size_t free, std::size_t total) {
    std::string message = "the GPU ran out of memory: " + mebibytes(bytes) + " MiB were asked for" +
                          memory_left(free, total);
    if (total > 0 && free >= bytes) message += ", but not in one piece, or not when it was asked";
    return message;
}

}  // namespace mdapy::cuda
