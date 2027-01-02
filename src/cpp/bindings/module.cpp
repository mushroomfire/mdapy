// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The single compiled extension module mdapy._core. Each functional area
// registers its own submodule.

#include <nanobind/nanobind.h>

#include "bindings/control.h"
#include "core/index.h"
#include "core/parallel.h"

namespace nb = nanobind;

#ifndef MDAPY_COMMIT
#define MDAPY_COMMIT "unknown"
#endif

NB_MODULE(_core, m) {
    m.doc() = "Compiled kernels of mdapy (internal; use the Python API).";
    // 32, or 64 when built with MDAPY_INDEX64
    m.attr("index_bits") = 8 * sizeof(mdapy::index_t);
    // the commit of the sources (cmake/commit.cmake)
    m.attr("commit") = MDAPY_COMMIT;

    nb::register_exception_translator([](const std::exception_ptr& p, void*) {
        try {
            std::rethrow_exception(p);
        } catch (const mdapy::Cancelled& e) {
            nb::object cls = nb::module_::import_("mdapy.errors").attr("Cancelled");
            PyErr_SetString(cls.ptr(), e.what());
        } catch (const mdapy::InvalidInput& e) {
            nb::object cls = nb::module_::import_("mdapy.errors").attr("InvalidParameter");
            PyErr_SetString(cls.ptr(), e.what());
        }
    });

    nb::module_ core = m.def_submodule("core", "Thread pool control.");
    mdapy::bindings::bind_core(core);

    nb::module_ io = m.def_submodule("io", "Text table parsing and formatting.");
    mdapy::bindings::bind_io(io);

    nb::module_ neighbor = m.def_submodule("neighbor", "Neighbor search.");
    mdapy::bindings::bind_neighbor(neighbor);

    nb::module_ calculators = m.def_submodule("calculators", "Compiled calculators.");
    mdapy::bindings::bind_calculators(calculators);
    mdapy::bindings::bind_vacancy(calculators);

    nb::module_ training = m.def_submodule("training", "Frames of the training of potentials.");
    mdapy::bindings::bind_training(training);

    nb::module_ analysis = m.def_submodule("analysis", "Analyses of the properties of systems.");
    mdapy::bindings::bind_analysis(analysis);

    nb::module_ build = m.def_submodule("build", "Structure builder.");
    mdapy::bindings::bind_build(build);

    nb::module_ identify = m.def_submodule("identify", "Structure identification.");
    mdapy::bindings::bind_identify(identify);

    nb::module_ visualization = m.def_submodule("visualization", "Rendering of pictures.");
    mdapy::bindings::bind_visualization(visualization);

    nb::module_ orbital_free = m.def_submodule("orbital_free", "Orbital-free DFT on the processor.");
    mdapy::bindings::bind_orbital_free_host(orbital_free);

    nb::module_ ions = m.def_submodule("ions", "Ranges of ions.");
    mdapy::bindings::bind_ions(ions);

    nb::module_ rate_theory = m.def_submodule("rate_theory", "Cluster dynamics.");
    mdapy::bindings::bind_rate_theory(rate_theory);

    nb::module_ testing = m.def_submodule("testing", "Kernels used only by the test suite.");
    mdapy::bindings::bind_testing(testing);
}
