// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// NCCL (RCCL with HIP), the collective communication of NVIDIA between the
// GPUs of a node, loaded (dlopen) when a band group first asks for it: the
// module names it nowhere and runs without it, its processes passing their
// data by their own mailboxes or through the host. It is found as the
// libraries of the vendor are (vendor.h): in nvidia/nccl/lib beside the
// package of the module, where NVIDIA's package nvidia-nccl-cu12 installs
// it, else where the loader of the system finds it. The few types and
// functions the band groups take are declared here by NCCL's stable ABI, so
// that the build needs no header of NCCL.

#pragma once

#include "dft/core/portable.h"

#include <cstddef>
#include <string>

namespace mdapy::dft::nccl {

struct Comm;  // ncclComm
using Communicator = Comm*;
struct UniqueId {
    char internal[128];
};
enum Result : int { kSuccess = 0 };
enum DataType : int { kUint8 = 1, kFloat64 = 8 };
enum ReduceOp : int { kSum = 0 };

struct Table {
    Result (*get_unique_id)(UniqueId*);
    Result (*comm_init_rank)(Communicator*, int, UniqueId, int);
    Result (*comm_destroy)(Communicator);
    Result (*all_reduce)(const void*, void*, std::size_t, DataType, ReduceOp, Communicator, cudaStream_t);
    Result (*broadcast)(const void*, void*, std::size_t, DataType, int, Communicator, cudaStream_t);
    Result (*send)(const void*, std::size_t, DataType, int, Communicator, cudaStream_t);
    Result (*recv)(void*, std::size_t, DataType, int, Communicator, cudaStream_t);
    Result (*group_start)();
    Result (*group_end)();
    const char* (*error_string)(Result);
};

// The table, loaded once; null if the library cannot be loaded (why in why).
const Table* table(std::string* why = nullptr);
// Whether NCCL can be loaded here.
bool available();
// A new identifier of a communicator (on one process, passed to the others).
UniqueId unique_id();
// throws with what failed and NCCL's own words
void check(Result result, const char* what);

}  // namespace mdapy::dft::nccl
