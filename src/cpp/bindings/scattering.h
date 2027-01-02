// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The measured curves of calculators/_scattering.py, as Python gives them to
// the processor and to the GPU, and the errors of both as those of mdapy.

#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>

#include "calculators/scattering.h"

namespace mdapy::bindings {

namespace nb = nanobind;

using ScatteringFlat = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ScatteringTable = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using ScatteringLongs =
    nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// A curve of its arrays, checked: used the q of an S(q) that are compared, or
// transform (points, q) of a G(r).
inline calculators::ScatteringCurve scattering_curve(
    const std::string& name, const ScatteringFlat& uniform, const ScatteringLongs& used,
    const std::optional<ScatteringTable>& transform, const ScatteringFlat& target,
    const ScatteringFlat& error, bool scale, bool offset) {
    const std::size_t rows = uniform.size(), points = target.size();
    const auto inside = [rows](std::int64_t q) {
        return q >= 0 && static_cast<std::size_t>(q) < rows;
    };
    const bool good =
        transform ? transform->shape(0) == points && transform->shape(1) == rows
                  : used.size() == points &&
                        std::all_of(used.data(), used.data() + used.size(), inside);
    if (!good || rows == 0 || points == 0 || error.size() != points) {
        throw std::invalid_argument("inconsistent sizes of a measured curve");
    }
    calculators::ScatteringCurve curve{
        .name = name,
        .uniform = {uniform.data(), uniform.data() + rows},
        .used = {used.data(), used.data() + used.size()},
        .transform = {},
        .target = {target.data(), target.data() + points},
        .error = {error.data(), error.data() + points},
        .scale = scale,
        .offset = offset,
    };
    if (transform) curve.transform.assign(transform->data(), transform->data() + rows * points);
    return curve;
}

// The errors of the scattering as CalculationFailed and InvalidParameter.
inline void translate_scattering_errors() {
    nb::register_exception_translator([](const std::exception_ptr& thrown, void*) {
        const auto raise = [](const char* type, const char* what) {
            PyErr_SetString(nb::module_::import_("mdapy.errors").attr(type).ptr(), what);
        };
        try {
            std::rethrow_exception(thrown);
        } catch (const calculators::NothingInCommon& error) {
            raise("CalculationFailed", error.what());
        } catch (const calculators::NotScattering& error) {
            raise("InvalidParameter", error.what());
        }
    });
}

}  // namespace mdapy::bindings
