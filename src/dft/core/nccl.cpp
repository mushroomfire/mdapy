// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "dft/core/nccl.h"

#include "dft/core/vendor.h"

#include <mutex>
#include <stdexcept>
#include <string>

namespace mdapy::dft::nccl {

namespace {

#if defined(MDAPY_GPU_HIP)
constexpr const char* kSoname = "librccl.so.1";
#else
constexpr const char* kSoname = "libnccl.so.2";
#endif

struct Loaded {
    std::once_flag once;
    Table table{};
    bool ok = false;
    std::string why;
};

Loaded& loaded() {
    static Loaded state;
    std::call_once(state.once, [] {
        using namespace vendor::detail;
        void* handle = open(kSoname, folders_of("nccl"), state.why);
        if (handle == nullptr) return;
        try {
            Table& t = state.table;
            find(handle, kSoname, "ncclGetUniqueId", t.get_unique_id);
            find(handle, kSoname, "ncclCommInitRank", t.comm_init_rank);
            find(handle, kSoname, "ncclCommDestroy", t.comm_destroy);
            find(handle, kSoname, "ncclAllReduce", t.all_reduce);
            find(handle, kSoname, "ncclBroadcast", t.broadcast);
            find(handle, kSoname, "ncclSend", t.send);
            find(handle, kSoname, "ncclRecv", t.recv);
            find(handle, kSoname, "ncclGroupStart", t.group_start);
            find(handle, kSoname, "ncclGroupEnd", t.group_end);
            find(handle, kSoname, "ncclGetErrorString", t.error_string);
            state.ok = true;
        } catch (const std::exception& error) {
            state.why = error.what();
        }
    });
    return state;
}

}  // namespace

const Table* table(std::string* why) {
    Loaded& state = loaded();
    if (!state.ok && why != nullptr) *why = state.why;
    return state.ok ? &state.table : nullptr;
}

bool available() { return table() != nullptr; }

void check(Result result, const char* what) {
    if (result == kSuccess) return;
    const Table* t = table();
    throw std::runtime_error(std::string(what) + ": NCCL error " + std::to_string(static_cast<int>(result)) +
                             (t != nullptr ? std::string(" (") + t->error_string(result) + ")" : std::string()));
}

UniqueId unique_id() {
    std::string why;
    const Table* t = table(&why);
    if (t == nullptr) throw std::runtime_error(std::string(kSoname) + " could not be loaded: " + why);
    UniqueId id{};
    check(t->get_unique_id(&id), "ncclGetUniqueId");
    return id;
}

}  // namespace mdapy::dft::nccl
