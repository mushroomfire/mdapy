// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The gemm of cuBLAS, opened when it is there: in this process already (that
// of PyTorch), on the library path (the toolkit) or in NVIDIA's packages for
// Python beside this one. MDAPY does not link it.

#pragma once

#include <memory>
#include <string>

#include "cuda/portable.cuh"

#if defined(__linux__) && !defined(MDAPY_GPU_HIP)
#include <dlfcn.h>
#endif

namespace mdapy::cuda {

struct BlasLibrary {
    void* handle = nullptr;
    int (*create)(void**) = nullptr;
    int (*destroy)(void*) = nullptr;
    int (*mode)(void*, int) = nullptr;
    int (*sgemm)(void*, int, int, int, int, int, const float*, const float*, int, const float*,
                 int, const float*, float*, int) = nullptr;
    int (*dgemm)(void*, int, int, int, int, int, const double*, const double*, int, const double*,
                 int, const double*, double*, int) = nullptr;
    int failed = 0;  // the first status that is not 0

    BlasLibrary() = default;
    BlasLibrary(const BlasLibrary&) = delete;
    BlasLibrary& operator=(const BlasLibrary&) = delete;
    ~BlasLibrary() {
        if (handle != nullptr && destroy != nullptr) destroy(handle);
    }

    // The functions of the library of a name or path and a handle for the
    // device of now; whether they are there. The library stays open.
    bool open(const char* name) {
#if defined(__linux__) && !defined(MDAPY_GPU_HIP)
        void* library = dlopen(name, RTLD_NOW | RTLD_LOCAL);
        if (library == nullptr) return false;
        const auto get = [&](auto& function, const char* symbol) {
            function = reinterpret_cast<std::decay_t<decltype(function)>>(dlsym(library, symbol));
            return function != nullptr;
        };
        return get(create, "cublasCreate_v2") && get(destroy, "cublasDestroy_v2") &&
               get(mode, "cublasSetMathMode") && get(sgemm, "cublasSgemm_v2") &&
               get(dgemm, "cublasDgemm_v2") && create(&handle) == 0;
#else
        static_cast<void>(name);
        return false;
#endif
    }

    // The products of single precision through TF32 (CUBLAS_TF32_TENSOR_OP_MATH,
    // 10 bits of mantissa) or in full (CUBLAS_DEFAULT_MATH).
    void tensor_cores(bool on) { failed = mode(handle, on ? 3 : 0); }
};

// cuBLAS, or null.
inline std::unique_ptr<BlasLibrary> find_blas() {
#if defined(__linux__) && !defined(MDAPY_GPU_HIP)
    std::string beside;
    Dl_info info;
    static const int here = 0;
    if (dladdr(&here, &info) != 0 && info.dli_fname != nullptr) {
        beside = info.dli_fname;
        for (int up = 0; up < 2; ++up) {
            const std::size_t slash = beside.find_last_of('/');
            beside = slash == std::string::npos ? "." : beside.substr(0, slash);
        }
        beside += "/nvidia/";
    }
    for (const char* major : {"12", "13"}) {
        const std::string name = std::string("libcublas.so.") + major;
        for (const std::string& path :
             {name, beside + "cublas/lib/" + name, beside + "cu" + major + "/lib/" + name}) {
            auto library = std::make_unique<BlasLibrary>();
            if (library->open(path.c_str())) return library;
        }
    }
#endif
    return nullptr;
}

}  // namespace mdapy::cuda
