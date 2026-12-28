// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The products of the DFT that take its time, from whole calculations run with
// the profile of Blas (-DMDAPY_DFT_BLAS_PROFILE): c (m, n) = op(a) (m, k) op(b)
// (k, n) in double (z complex, d real, the bands of Gamma) and single (c, s).

namespace {

struct Shape {
    const char* what;
    char type;  // z c d s
    Op ta, tb;
    int m, n, k;
};

const std::vector<Shape>& dft_shapes() {
    static const std::vector<Shape> shapes = {
        {"Al32 15 Ha: projections of the bands", 'z', Op::C, Op::N, 576, 58, 9890},
        {"Al32 15 Ha: projections of the bands", 'c', Op::C, Op::N, 576, 58, 9890},
        {"Al32: projected back on the bands", 'z', Op::N, Op::N, 9890, 58, 576},
        {"Al32: projected back on the bands", 'c', Op::N, Op::N, 9890, 58, 576},
        {"Al32: rotation of the basis", 'z', Op::N, Op::N, 9890, 58, 116},
        {"Al32: rotation of the basis", 'c', Op::N, Op::N, 9890, 58, 116},
        {"Al32: overlaps of the bands", 'z', Op::C, Op::N, 58, 58, 9890},
        {"Al32: overlaps of the bands", 'c', Op::C, Op::N, 58, 58, 9890},
        {"Al32: subspace of two blocks", 'z', Op::C, Op::N, 116, 58, 9890},
        {"Al32: subspace of two blocks", 'c', Op::C, Op::N, 116, 58, 9890},
        {"Fe16 45 Ha: projections", 'z', Op::C, Op::N, 288, 154, 17640},
        {"Fe16 45 Ha: projections", 'c', Op::C, Op::N, 288, 154, 17640},
        {"Fe16: overlaps of the bands", 'z', Op::C, Op::N, 154, 154, 17640},
        {"Fe16: overlaps of the bands", 'c', Op::C, Op::N, 154, 154, 17640},
        {"Fe16: rotation of the basis", 'z', Op::N, Op::N, 17640, 154, 154},
        {"Fe16: rotation of the basis", 'c', Op::N, Op::N, 17640, 154, 154},
        {"Fe16: rotation of two blocks", 'z', Op::N, Op::N, 17640, 154, 308},
        {"Fe16: rotation of two blocks", 'c', Op::N, Op::N, 17640, 154, 308},
        {"Fe16: projected back", 'z', Op::N, Op::N, 17640, 154, 288},
        {"Fe16: projected back", 'c', Op::N, Op::N, 17640, 154, 288},
        {"Si64 Gamma (real): projections", 'd', Op::T, Op::N, 1152, 141, 31462},
        {"Si64 Gamma (real): projections", 's', Op::T, Op::N, 1152, 141, 31462},
        {"Si64 Gamma: projected back", 'd', Op::N, Op::N, 31464, 141, 1152},
        {"Si64 Gamma: projected back", 's', Op::N, Op::N, 31464, 141, 1152},
        {"Si64 Gamma: rotation of two blocks", 'd', Op::N, Op::N, 31464, 141, 282},
        {"Si64 Gamma: rotation of two blocks", 's', Op::N, Op::N, 31464, 141, 282},
        {"Si64 Gamma: overlaps of the bands", 'd', Op::T, Op::N, 141, 141, 31462},
        {"Si64 Gamma: overlaps of the bands", 's', Op::T, Op::N, 141, 141, 31462},
        {"Al108 Gamma (real): projections", 'd', Op::T, Op::N, 1944, 195, 33370},
        {"Al108 Gamma (real): projections", 's', Op::T, Op::N, 1944, 195, 33370},
        {"Al108 Gamma: projected back", 'd', Op::N, Op::N, 33372, 195, 1944},
        {"Al108 Gamma: projected back", 's', Op::N, Op::N, 33372, 195, 1944},
        {"Al108 Gamma: rotation of two blocks", 'd', Op::N, Op::N, 33372, 195, 390},
        {"Al108 Gamma: rotation of two blocks", 's', Op::N, Op::N, 33372, 195, 390},
        {"Al108 Gamma: overlaps of the bands", 'd', Op::T, Op::N, 195, 195, 33370},
        {"Al108 Gamma: overlaps of the bands", 's', Op::T, Op::N, 195, 195, 33370},
        {"Al108 Gamma: strengths on the projections", 'd', Op::N, Op::N, 1944, 195, 1944},
        {"Al108 Gamma: strengths on the projections", 's', Op::N, Op::N, 1944, 195, 1944},
        {"few bands: projections", 'z', Op::C, Op::N, 576, 13, 9890},
        {"few bands: projections", 'd', Op::C, Op::N, 576, 13, 9890},
        {"few bands: rotation", 'z', Op::N, Op::N, 9890, 13, 576},
        {"few bands: rotation", 'd', Op::N, Op::N, 9890, 13, 576},
    };
    return shapes;
}

// A product of a training: batch of them, aligned as time_training says, how
// often 15 steps take it. Those that take the most time, of the sizes M and X.
struct TrainingShape {
    int batch;
    std::string aligned;
    Op ta, tb;
    int m, n, k, calls;
};

const std::vector<TrainingShape>& training_shapes() {
    static const std::vector<TrainingShape> shapes = {
        {97, "11110", Op::N, Op::N, 640, 320, 320, 75},
        {97, "11110", Op::T, Op::N, 320, 320, 640, 75},
        {97, "11110", Op::N, Op::N, 320, 320, 320, 75},
        {8, "11110", Op::N, Op::N, 384, 384, 384, 375},
        {8, "11110", Op::T, Op::N, 384, 384, 384, 150},
        {1, "11110", Op::T, Op::N, 64, 864, 64, 1308},
        {1, "11110", Op::N, Op::N, 64, 864, 64, 684},
        {1, "11110", Op::T, Op::N, 64, 7776, 64, 739},
        {1, "11110", Op::T, Op::N, 64, 6048, 64, 739},
        {1, "11110", Op::T, Op::N, 64, 4320, 64, 739},
        {1, "11110", Op::T, Op::N, 64, 2592, 64, 739},
        {1, "11110", Op::T, Op::N, 64, 2, 32, 423},
        {1, "11110", Op::T, Op::N, 64, 864, 411, 71},
        {1, "11110", Op::T, Op::N, 256, 864, 260, 455},
        {1, "11110", Op::N, Op::N, 512, 65500, 256, 39},
        {1, "11110", Op::T, Op::N, 640, 32750, 68, 114},
        {1, "11110", Op::T, Op::N, 256, 65500, 512, 39},
        {1, "11110", Op::N, Op::T, 512, 256, 65500, 36},
        {1, "11110", Op::N, Op::N, 640, 32750, 320, 39},
        {1, "11110", Op::T, Op::N, 320, 32732, 640, 39},
        {15, "01010", Op::N, Op::N, 425, 256, 256, 75},
        {15, "00110", Op::T, Op::N, 256, 256, 425, 75},
        {15, "11110", Op::N, Op::N, 256, 256, 256, 75},
        {1, "11110", Op::N, Op::N, 256, 864, 425, 43},
        {1, "11110", Op::T, Op::N, 425, 864, 256, 43},
        {1, "11110", Op::T, Op::N, 256, 864, 256, 43},
        {1, "11110", Op::N, Op::T, 256, 425, 864, 28},
        {1, "11110", Op::N, Op::T, 256, 1, 864, 28},
        {1, "11110", Op::N, Op::N, 256, 1, 1, 94},
        {1, "11110", Op::N, Op::T, 6, 6, 7776, 28},
        {1, "11110", Op::N, Op::T, 10, 10, 4320, 28},
        {1, "11110", Op::N, Op::N, 108800, 1, 1, 47},
        {1, "11111", Op::T, Op::N, 64, 33000, 68, 512},
        {1, "11111", Op::T, Op::N, 64, 66000, 128, 171},
        {1, "11111", Op::T, Op::N, 320, 3700, 640, 150},
        {1, "11111", Op::N, Op::N, 128, 66000, 64, 129},
        {1, "11111", Op::T, Op::N, 128, 33000, 68, 128},
        {1, "11111", Op::N, Op::N, 64, 33000, 64, 228},
        {1, "11111", Op::N, Op::N, 640, 3700, 320, 81},
        {1, "11110", Op::N, Op::T, 128, 64, 66000, 60},
        {1, "11110", Op::N, Op::T, 256, 128, 66000, 60},
        {1, "11110", Op::N, Op::T, 384, 192, 66000, 60},
        {1, "11110", Op::N, Op::T, 640, 320, 33000, 60},
        {1, "11110", Op::N, Op::T, 65, 640, 33000, 84},
        {1, "11111", Op::T, Op::N, 256, 7400, 512, 90},
        {1, "11111", Op::T, Op::N, 64, 33000, 8, 512},
        {1, "11111", Op::T, Op::N, 640, 3700, 68, 123},
        {1, "11111", Op::N, Op::N, 64, 33000, 640, 171},
        {1, "11111", Op::T, Op::N, 320, 14000, 640, 12},
        {1, "11110", Op::N, Op::T, 256, 256, 864, 28},
        {1, "11111", Op::N, Op::N, 256, 7400, 128, 30},
        {1, "11111", Op::N, Op::N, 640, 1000, 320, 30},
        {1, "11111", Op::T, Op::N, 128, 1000, 256, 30},
        {1, "11111", Op::T, Op::N, 640, 1500, 640, 30},
    };
    return shapes;
}

}  // namespace
