// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// cuda/mirap_descriptor.cuh in double precision.

#include "cuda/mirap_descriptor.cuh"

namespace mdapy::cuda::mirap_detail {

template void launch_count<double>(std::int64_t, const Tables<double>&, const Lists&, double,
                              double, int*);
template void launch_descriptor<double>(const Run<double>&, const Tables<double>&, const Lists&,
                              int*, int, int);
template void launch_ghosts<double>(const Run<double>&, const Tables<double>&, const Lists&, int*);

}  // namespace mdapy::cuda::mirap_detail
