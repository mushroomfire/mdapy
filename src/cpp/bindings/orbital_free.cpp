// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "bindings/control.h"
#include "dft/orbital_free/bindings.h"
#include "orbital_free/host.h"

namespace mdapy::bindings {

namespace {

dft::Functional functional_of(const std::string& name) {
    if (name == "lda_pw") return dft::Functional::LdaPw;
    if (name == "lda_pw_mod") return dft::Functional::LdaPwMod;
    if (name == "pbe") return dft::Functional::Pbe;
    if (name == "pbe_pw") return dft::Functional::PbePw;
    if (name == "pbesol") return dft::Functional::PbeSol;
    if (name == "pbesol_pw") return dft::Functional::PbeSolPw;
    if (name == "lda_gdsmfb") return dft::Functional::LdaGdsmfb;
    if (name == "kdt16") return dft::Functional::Kdt16;
    throw InvalidInput("no functional named " + name + " for the orbital-free DFT");
}

}  // namespace

void bind_orbital_free_host(nb::module_& m) {
    bind_orbital_free<&mdapy::orbital_free::make_host>(m, &functional_of);
}

}  // namespace mdapy::bindings
