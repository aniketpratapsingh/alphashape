// Shared declarations for the TGV^2 Chambolle-Pock kernels (tgv_dual.comp,
// tgv_primal.comp, tgv_reduce.comp): the push-constant block and the plane
// layout of the packed field buffers.
//
// No `#version` line here: this file is included after each kernel's own
// `#version 450`.

// Byte-for-byte TgvParams in src/common/algorithm/elevation/tgv_gpu.cpp
// (48 bytes). Keep the order and types in step with that struct.
layout(push_constant) uniform TgvParams {
    uint width;
    uint height;
    uint n;            // width * height; the stride between field planes
    uint check;        // nonzero: the primal kernel also writes convergence partials
    float tau;         // primal step
    float sigma;       // dual step
    float alpha1;      // first-order dual ball radius
    float alpha0;      // second-order dual ball radius
    float data_weight; // tau * lambda
    uint l2;           // nonzero: squared-L2 data term, zero: L1
    uint group_count;  // primal workgroups, the reduction's loop bound
    uint reserved;
} pc;

// Plane indices (multiples of pc.n) inside the packed buffers.
//   U: x, x_bar, f, c                       (4 planes)
//   W: w1, w2, w1_old, w2_old, w1_bar, w2_bar (6 planes)
//   P: p1, p2                               (2 planes)
//   Q: q11, q22, q12                        (3 planes)
const uint U_X = 0u;
const uint U_XBAR = 1u;
const uint U_F = 2u;
const uint U_C = 3u;
const uint W_1 = 0u;
const uint W_2 = 1u;
const uint W_1_OLD = 2u;
const uint W_2_OLD = 3u;
const uint W_1_BAR = 4u;
const uint W_2_BAR = 5u;
