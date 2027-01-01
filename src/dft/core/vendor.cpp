// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "dft/core/portable.h"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <filesystem>
#else
#include <dlfcn.h>
#include <link.h>
#endif

namespace mdapy::dft::vendor::detail {

#if defined(_WIN32)
namespace fs = std::filesystem;

static fs::path module_path(HMODULE module) {
    std::wstring path(32768, L'\0');
    DWORD size = GetModuleFileNameW(module, path.data(), static_cast<DWORD>(path.size()));
    if (size == 0 || size >= path.size()) return {};
    path.resize(size);
    return path;
}

static std::string utf8(const fs::path& path) {
    const std::u8string text = path.generic_u8string();
    return {text.begin(), text.end()};
}

std::string folder() {
    HMODULE module;
    static const int anchor = 0;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(&anchor), &module)) return {};
    return utf8(module_path(module).parent_path());
}

void* open(const char* soname, const std::vector<std::string>& folders, std::string& why) {
    for (const auto& where : folders) {
        const auto file = fs::path(std::u8string(where.begin(), where.end())) / soname;
        DWORD flags = LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
        if (file.is_absolute()) flags |= LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR;
        HMODULE handle = LoadLibraryExW(file.c_str(), nullptr, flags);
        if (handle) {
            Opened& state = opened();
            const std::lock_guard<std::mutex> lock(state.mutex);
            state.files.push_back(utf8(module_path(handle)));
            return handle;
        }
        DWORD error = GetLastError();
        if (why.empty()) why = utf8(file) + " (Windows error " + std::to_string(error) + ")";
    }
    return nullptr;
}

void* symbol_address(void* handle, const char* name) {
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle), name));
}
#else
// any address of the module, for the folder of its file
static const int anchor = 0;

// The folder of the file of this module, from which NVIDIA's packages lie at
// ../nvidia; empty if the loader does not tell.
std::string folder() {
    Dl_info info{};
    if (dladdr(&anchor, &info) == 0 || info.dli_fname == nullptr) return {};
    const std::string file(info.dli_fname);
    const std::size_t slash = file.rfind('/');
    return slash == std::string::npos ? std::string(".") : file.substr(0, slash);
}

void* open(const char* soname, const std::vector<std::string>& folders, std::string& why) {
    void* handle = nullptr;
    for (const std::string& where : folders) {
        const std::string file = where.empty() ? std::string(soname) : where + "/" + soname;
        handle = dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (handle != nullptr) break;
        const char* error = dlerror();
        if (where.empty() || why.empty()) why = error != nullptr ? error : soname;
    }
    if (handle == nullptr) return nullptr;
    link_map* map = nullptr;
    if (dlinfo(handle, RTLD_DI_LINKMAP, &map) == 0 && map != nullptr && map->l_name != nullptr) {
        Opened& state = opened();
        const std::lock_guard<std::mutex> lock(state.mutex);
        state.files.emplace_back(map->l_name);
    }
    return handle;
}

void* symbol_address(void* handle, const char* name) {
    return dlsym(handle, name);
}
#endif

}  // namespace mdapy::dft::vendor::detail
