// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// cuda/mirap_descriptor.cuh in single precision.

#include "cuda/mirap_descriptor.cuh"

namespace mdapy::cuda::mirap_detail {

template void launch_count<float>(std::int64_t, const Tables<float>&, const Lists&, float, float,
                              int*);
template void launch_descriptor<float>(const Run<float>&, const Tables<float>&, const Lists&, int*,
                              int, int);
template void launch_ghosts<float>(const Run<float>&, const Tables<float>&, const Lists&, int*);

}  // namespace mdapy::cuda::mirap_detail
