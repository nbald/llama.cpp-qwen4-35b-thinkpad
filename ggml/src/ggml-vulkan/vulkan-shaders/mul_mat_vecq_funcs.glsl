#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require

#include "types.glsl"

#if defined(DATA_A_Q2_0)
FLOAT_TYPE get_dm(uint ib) {
    return FLOAT_TYPE(data_a[ib / 2].d);
}
#elif defined(DATA_A_Q4_0) || defined(DATA_A_Q5_0) || defined(DATA_A_Q8_0) || defined(DATA_A_IQ1_S) || defined(DATA_A_IQ2_XXS) || defined(DATA_A_IQ2_XS) || defined(DATA_A_IQ2_S) || defined(DATA_A_IQ3_XXS) || defined(DATA_A_IQ3_S) || defined(DATA_A_IQ4_XS) || defined(DATA_A_IQ4_NL)
FLOAT_TYPE get_dm(uint ib) {
    return FLOAT_TYPE(data_a[ib].d);
}
#endif

#if defined(DATA_A_Q4_1) || defined(DATA_A_Q5_1)
FLOAT_TYPEV2 get_dm(uint ib) {
    return FLOAT_TYPEV2(data_a_packed32[ib].dm);
}
#endif

#if defined(DATA_A_MXFP4)
FLOAT_TYPE get_dm(uint ib) {
    return FLOAT_TYPE(e8m0_to_fp32(data_a[ib].e));
}
#endif

#if defined(DATA_A_Q2_K)
FLOAT_TYPEV2 get_dm(uint ib) {
    const uint ib_k = ib / 8;
    return FLOAT_TYPEV2(data_a_packed32[ib_k].dm);
}
#endif

// Each iqs value maps to a 32-bit integer
#if defined(DATA_A_Q2_0)
uint unpack_q2_0(uint bits) {
    // Move bit pairs [1:0], [3:2], [5:4], [7:6] to [1:0], [9:8], [17:16], [25:24].
    bits &= 0xffu;
    bits = (bits | (bits << 12u)) & 0x000f000fu;
    return (bits | (bits << 6u)) & 0x03030303u;
}

i32vec4 repack4(uint ib, uint iqs) {
    const uint qs_idx = (ib & 1u) * 4u + iqs * 2u;
    const uint bits = pack32(u16vec2(data_a_packed16[ib / 2].qs[qs_idx],
                                     data_a_packed16[ib / 2].qs[qs_idx + 1]));
    return i32vec4(unpack_q2_0(bits), unpack_q2_0(bits >> 8u),
                   unpack_q2_0(bits >> 16u), unpack_q2_0(bits >> 24u));
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(da * (float(q_sum) * dsb.x - dsb.y / float(sum_divisor)));
}
#endif

#if defined(DATA_A_Q4_0)
// 2-byte loads for Q4_0 blocks (18 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const u16vec2 quants = u16vec2(data_a_packed16[ib].qs[iqs * 2    ],
                                   data_a_packed16[ib].qs[iqs * 2 + 1]);
    const uint32_t vui = pack32(quants);
    return i32vec2( vui       & 0x0F0F0F0F,
                   (vui >> 4) & 0x0F0F0F0F);
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(da * (float(q_sum) * dsb.x - (8 / sum_divisor) * dsb.y));
}
#endif

#if defined(DATA_A_Q4_1)
// 4-byte loads for Q4_1 blocks (20 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const uint32_t vui = data_a_packed32[ib].qs[iqs];
    return i32vec2( vui       & 0x0F0F0F0F,
                   (vui >> 4) & 0x0F0F0F0F);
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const vec2 dma, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(float(q_sum) * dma.x * dsb.x + dma.y * dsb.y / sum_divisor);
}
#endif

#if defined(DATA_A_Q5_0)
// 2-byte loads for Q5_0 blocks (22 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const u16vec2 quants = u16vec2(data_a_packed16[ib].qs[iqs * 2    ],
                                   data_a_packed16[ib].qs[iqs * 2 + 1]);
    const uint32_t vui = pack32(quants);
    const int32_t qh = int32_t((uint32_t(data_a_packed16[ib].qh[1]) << 16 | data_a_packed16[ib].qh[0]) >> (4 * iqs));
    const int32_t v0 = int32_t(vui & 0x0F0F0F0F)
                     | ((qh & 0xF) * 0x02040810) & 0x10101010; // (0,1,2,3) -> (4,12,20,28)

    const int32_t v1 = int32_t((vui >> 4) & 0x0F0F0F0F)
                     | (((qh >> 16) & 0xF) * 0x02040810) & 0x10101010; // (16,17,18,19) -> (4,12,20,28)

    return i32vec2(v0, v1);
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(da * (float(q_sum) * dsb.x - (16 / sum_divisor) * dsb.y));
}
#endif

#if defined(DATA_A_Q5_1)
// 4-byte loads for Q5_1 blocks (24 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const u16vec2 quants = u16vec2(data_a_packed16[ib].qs[iqs * 2    ],
                                   data_a_packed16[ib].qs[iqs * 2 + 1]);
    const uint32_t vui = pack32(quants);
    const int32_t qh = int32_t(data_a_packed32[ib].qh >> (4 * iqs));
    const int32_t v0 = int32_t(vui & 0x0F0F0F0F)
                     | ((qh & 0xF) * 0x02040810) & 0x10101010; // (0,1,2,3) -> (4,12,20,28)

    const int32_t v1 = int32_t((vui >> 4) & 0x0F0F0F0F)
                     | (((qh >> 16) & 0xF) * 0x02040810) & 0x10101010; // (16,17,18,19) -> (4,12,20,28)

    return i32vec2(v0, v1);
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const vec2 dma, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(float(q_sum) * dma.x * dsb.x + dma.y * dsb.y / sum_divisor);
}
#endif

#if defined(DATA_A_Q8_0)
// 4-byte aligned loads for Q8_0 blocks (34 bytes = 17 uint16_t words)
struct a_tile {
    i32vec4 qs0;
    i32vec4 qs1;
    float d;
};

a_tile load_a_tile(const uint ib_a, const uint iqs) {
    const uint w_base = (ib_a >> 1) * 17u;
    a_tile t;
    if ((ib_a & 1u) != 0u) {
        t.d = unpackHalf2x16(data_a_u32[w_base + 8u]).y;
        t.qs0 = i32vec4(
            int32_t(data_a_u32[w_base +  9u]), int32_t(data_a_u32[w_base + 10u]),
            int32_t(data_a_u32[w_base + 11u]), int32_t(data_a_u32[w_base + 12u]));
        t.qs1 = i32vec4(
            int32_t(data_a_u32[w_base + 13u]), int32_t(data_a_u32[w_base + 14u]),
            int32_t(data_a_u32[w_base + 15u]), int32_t(data_a_u32[w_base + 16u]));
    } else {
        const uint u0 = data_a_u32[w_base + 0u];
        const uint u1 = data_a_u32[w_base + 1u];
        const uint u2 = data_a_u32[w_base + 2u];
        const uint u3 = data_a_u32[w_base + 3u];
        const uint u4 = data_a_u32[w_base + 4u];
        const uint u5 = data_a_u32[w_base + 5u];
        const uint u6 = data_a_u32[w_base + 6u];
        const uint u7 = data_a_u32[w_base + 7u];
        const uint tail = uint(uint16_t(data_a_packed16[ib_a].qs[15]));
        t.d = unpackHalf2x16(u0).x;
        t.qs0 = i32vec4(
            int32_t((u0 >> 16) | (u1 << 16)), int32_t((u1 >> 16) | (u2 << 16)),
            int32_t((u2 >> 16) | (u3 << 16)), int32_t((u3 >> 16) | (u4 << 16)));
        t.qs1 = i32vec4(
            int32_t((u4 >> 16) | (u5 << 16)), int32_t((u5 >> 16) | (u6 << 16)),
            int32_t((u6 >> 16) | (u7 << 16)), int32_t((u7 >> 16) | (tail << 16)));
    }
    return t;
}

FLOAT_TYPE dot_a_tile(const a_tile t) {
    int32_t q_sum = 0;
    q_sum += dotPacked4x8EXT(t.qs0.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(t.qs0.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(t.qs0.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(t.qs0.w, cache_b_qs[3]);
    q_sum += dotPacked4x8EXT(t.qs1.x, cache_b_qs[4]);
    q_sum += dotPacked4x8EXT(t.qs1.y, cache_b_qs[5]);
    q_sum += dotPacked4x8EXT(t.qs1.z, cache_b_qs[6]);
    q_sum += dotPacked4x8EXT(t.qs1.w, cache_b_qs[7]);
    return FLOAT_TYPE(float(q_sum) * t.d * float(cache_b_ds.x));
}
#endif

#if defined(DATA_A_MXFP4)
// 1-byte loads for mxfp4 blocks (17 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const uint32_t qs = pack32(u8vec4(data_a[ib].qs[iqs * 4    ],
                                      data_a[ib].qs[iqs * 4 + 1],
                                      data_a[ib].qs[iqs * 4 + 2],
                                      data_a[ib].qs[iqs * 4 + 3]));

    const u8vec4 i_a0 = unpack8( qs       & 0x0F0F0F0F);
    const u8vec4 i_a1 = unpack8((qs >> 4) & 0x0F0F0F0F);

    return i32vec2(pack32(i8vec4(kvalues_mxfp4[i_a0.x], kvalues_mxfp4[i_a0.y], kvalues_mxfp4[i_a0.z], kvalues_mxfp4[i_a0.w])),
                   pack32(i8vec4(kvalues_mxfp4[i_a1.x], kvalues_mxfp4[i_a1.y], kvalues_mxfp4[i_a1.z], kvalues_mxfp4[i_a1.w])));
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(da * dsb.x * float(q_sum) * 0.5);
}
#endif

#if defined(DATA_A_Q2_0)
struct a_tile {
    i32vec4 qs;
    FLOAT_TYPE dm;
};

a_tile load_a_tile(const uint ib_a, const uint iqs) {
    return a_tile(repack4(ib_a, iqs), get_dm(ib_a));
}

FLOAT_TYPE dot_a_tile(const a_tile t) {
    int32_t q_sum = 0;
    q_sum += dotPacked4x8EXT(t.qs.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(t.qs.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(t.qs.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(t.qs.w, cache_b_qs[3]);

    // 16 quants per call => divide sums by 32/16 = 2
    return mul_q8_1(q_sum, t.dm, cache_b_ds, 2);
}
#elif (defined(DATA_A_QUANT_LEGACY) && !defined(DATA_A_Q8_0)) || defined(DATA_A_MXFP4)
#if defined(DATA_A_Q4_1) || defined(DATA_A_Q5_1)
#define A_TILE_DM_TYPE FLOAT_TYPEV2
#else
// Q4_0/Q5_0/Q8_0/MXFP4 only need the scale. Keeping a scalar here avoids
// broadcasting it to a vec2 and carrying the unused component across the
// column loop.
#define A_TILE_DM_TYPE FLOAT_TYPE
#endif
struct a_tile {
    int32_t qs0;
    int32_t qs1;
    A_TILE_DM_TYPE dm;
};

a_tile load_a_tile(const uint ib_a, const uint iqs) {
    a_tile t;
#if QUANT_R == 2
    const i32vec2 data_a_qs = repack(ib_a, iqs);
    t.qs0 = data_a_qs.x;
    t.qs1 = data_a_qs.y;
#else
    t.qs0 = repack(ib_a, iqs * 2);
    t.qs1 = repack(ib_a, iqs * 2 + 1);
#endif
    t.dm = get_dm(ib_a);
    return t;
}

FLOAT_TYPE dot_a_tile(const a_tile t) {
    int32_t q_sum = 0;
    q_sum += dotPacked4x8EXT(t.qs0, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(t.qs1, cache_b_qs[1]);

    // 2 quants per call => divide sums by 8/2 = 4
    return mul_q8_1(q_sum, t.dm, cache_b_ds, 4);
}
#undef A_TILE_DM_TYPE
#endif

#if defined(DATA_A_Q2_K)
// 4-byte loads for Q2_K blocks (84 bytes)
i32vec4 repack4(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;

    const uint qs_idx = (iqs_k / 32) * 8 + (iqs_k % 8);
    const uint qs_shift = ((iqs_k % 32) / 8) * 2;

    return i32vec4((data_a_packed32[ib_k].qs[qs_idx    ] >> qs_shift) & 0x03030303,
                   (data_a_packed32[ib_k].qs[qs_idx + 1] >> qs_shift) & 0x03030303,
                   (data_a_packed32[ib_k].qs[qs_idx + 2] >> qs_shift) & 0x03030303,
                   (data_a_packed32[ib_k].qs[qs_idx + 3] >> qs_shift) & 0x03030303);
}

uint8_t get_scale(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;

    return data_a[ib_k].scales[iqs_k / 4];
}

struct a_tile {
    i32vec4 qs;
    int32_t scale;
    vec2 dm;
};

a_tile load_a_tile(const uint ib_a, const uint iqs) {
    return a_tile(repack4(ib_a, iqs * 4), int32_t(get_scale(ib_a, iqs * 4)), vec2(get_dm(ib_a)));
}

FLOAT_TYPE dot_a_tile(const a_tile t) {
    int32_t sum_d = 0;
    int32_t sum_m = 0;

    const int32_t scale_m = int32_t(t.scale >> 4) * 0x01010101; // Duplicate 8-bit value across 32-bits.

    sum_d += dotPacked4x8EXT(t.qs.x, cache_b_qs[0]) * (t.scale & 0xF);
    sum_m += dotPacked4x8EXT(scale_m, cache_b_qs[0]);

    sum_d += dotPacked4x8EXT(t.qs.y, cache_b_qs[1]) * (t.scale & 0xF);
    sum_m += dotPacked4x8EXT(scale_m, cache_b_qs[1]);

    sum_d += dotPacked4x8EXT(t.qs.z, cache_b_qs[2]) * (t.scale & 0xF);
    sum_m += dotPacked4x8EXT(scale_m, cache_b_qs[2]);

    sum_d += dotPacked4x8EXT(t.qs.w, cache_b_qs[3]) * (t.scale & 0xF);
    sum_m += dotPacked4x8EXT(scale_m, cache_b_qs[3]);

    return FLOAT_TYPE(float(cache_b_ds.x) * (float(t.dm.x) * float(sum_d) - float(t.dm.y) * float(sum_m)));
}
#endif

#if defined(DATA_A_Q3_K)
// 2-byte loads for Q3_K blocks (110 bytes)
i32vec4 repack4(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;

    const uint qs_idx = (iqs_k / 32) * 8 + (iqs_k % 8);
    const uint qs_shift = ((iqs_k % 32) / 8) * 2;
    const uint hm_shift = iqs_k / 8;

    const uvec4 qs = uvec4( uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2    ]) |
                           (uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2 + 1]) << 16),
                            uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2 + 2]) |
                           (uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2 + 3]) << 16),
                            uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2 + 4]) |
                           (uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2 + 5]) << 16),
                            uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2 + 6]) |
                           (uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2 + 7]) << 16));

    const uvec4 hmask = uvec4( uint32_t(data_a_packed16[ib_k].hmask[iqs * 2    ]) |
                              (uint32_t(data_a_packed16[ib_k].hmask[iqs * 2 + 1]) << 16),
                               uint32_t(data_a_packed16[ib_k].hmask[iqs * 2 + 2]) |
                              (uint32_t(data_a_packed16[ib_k].hmask[iqs * 2 + 3]) << 16),
                               uint32_t(data_a_packed16[ib_k].hmask[iqs * 2 + 4]) |
                              (uint32_t(data_a_packed16[ib_k].hmask[iqs * 2 + 5]) << 16),
                               uint32_t(data_a_packed16[ib_k].hmask[iqs * 2 + 6]) |
                              (uint32_t(data_a_packed16[ib_k].hmask[iqs * 2 + 7]) << 16));

    // bitwise OR to add 4 if hmask is set, subtract later
    const uint vals0 = ((    qs.x >> qs_shift) & 0x03030303) |
                       (((hmask.x >> hm_shift) & 0x01010101) << 2);
    const uint vals1 = ((    qs.y >> qs_shift) & 0x03030303) |
                       (((hmask.y >> hm_shift) & 0x01010101) << 2);
    const uint vals2 = ((    qs.z >> qs_shift) & 0x03030303) |
                       (((hmask.z >> hm_shift) & 0x01010101) << 2);
    const uint vals3 = ((    qs.w >> qs_shift) & 0x03030303) |
                       (((hmask.w >> hm_shift) & 0x01010101) << 2);

    // Subtract 4 by twiddling bits rather than using re-packing as mesa
    // compiles repacking poorly.
    return i32vec4(int32_t(((vals0 ^ 0x80808080) - 0x04040404) ^ 0x80808080),
                   int32_t(((vals1 ^ 0x80808080) - 0x04040404) ^ 0x80808080),
                   int32_t(((vals2 ^ 0x80808080) - 0x04040404) ^ 0x80808080),
                   int32_t(((vals3 ^ 0x80808080) - 0x04040404) ^ 0x80808080));
}

float get_d_scale(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;
    const uint is = iqs_k / 4;

    const int8_t scale = int8_t(((data_a[ib_k].scales[is % 8      ] >> (4 * (is / 8))) & 0x0F0F) |
                               (((data_a[ib_k].scales[8 + (is % 4)] >> (2 * (is / 4))) & 0x0303) << 4));
    return float(data_a[ib_k].d) * float(scale - 32);
}

struct a_tile {
    i32vec4 qs;
    float d_scale;
};

a_tile load_a_tile(const uint ib_a, const uint iqs) {
    return a_tile(repack4(ib_a, iqs * 4), get_d_scale(ib_a, iqs * 4));
}

FLOAT_TYPE dot_a_tile(const a_tile t) {
    int32_t q_sum = 0;

    q_sum += dotPacked4x8EXT(t.qs.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(t.qs.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(t.qs.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(t.qs.w, cache_b_qs[3]);

    return FLOAT_TYPE(float(cache_b_ds.x) * t.d_scale * float(q_sum));
}
#endif

#if defined(DATA_A_Q4_K) || defined(DATA_A_Q5_K)
// 4-byte loads for Q4_K blocks (144 bytes) and Q5_K blocks (176 bytes)
i32vec4 repack4(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;

    const uint qs_idx = (iqs_k / 16) * 8 + (iqs_k % 8);
    const uint qs_shift = ((iqs_k % 16) / 8) * 4;

#if defined(DATA_A_Q4_K)
    const uint32_t vals0 = (data_a_packed32[ib_k].qs[qs_idx    ] >> qs_shift) & 0x0F0F0F0F;
    const uint32_t vals1 = (data_a_packed32[ib_k].qs[qs_idx + 1] >> qs_shift) & 0x0F0F0F0F;
    const uint32_t vals2 = (data_a_packed32[ib_k].qs[qs_idx + 2] >> qs_shift) & 0x0F0F0F0F;
    const uint32_t vals3 = (data_a_packed32[ib_k].qs[qs_idx + 3] >> qs_shift) & 0x0F0F0F0F;

    return i32vec4(vals0, vals1, vals2, vals3);
#else // defined(DATA_A_Q5_K)
    const uint qh_idx = iqs;
    const uint qh_shift = iqs_k / 8;

    return i32vec4(((data_a_packed32[ib_k].qs[qs_idx    ] >> qs_shift) & 0x0F0F0F0F) |
                  (((data_a_packed32[ib_k].qh[qh_idx    ] >> qh_shift) & 0x01010101) << 4),
                   ((data_a_packed32[ib_k].qs[qs_idx + 1] >> qs_shift) & 0x0F0F0F0F) |
                  (((data_a_packed32[ib_k].qh[qh_idx + 1] >> qh_shift) & 0x01010101) << 4),
                   ((data_a_packed32[ib_k].qs[qs_idx + 2] >> qs_shift) & 0x0F0F0F0F) |
                  (((data_a_packed32[ib_k].qh[qh_idx + 2] >> qh_shift) & 0x01010101) << 4),
                   ((data_a_packed32[ib_k].qs[qs_idx + 3] >> qs_shift) & 0x0F0F0F0F) |
                  (((data_a_packed32[ib_k].qh[qh_idx + 3] >> qh_shift) & 0x01010101) << 4));
#endif
}

vec2 get_dm_scale(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;
    const uint is = iqs_k / 8;

    const uvec3 scales = uvec3(data_a_packed32[ib_k].scales[0],
                               data_a_packed32[ib_k].scales[1],
                               data_a_packed32[ib_k].scales[2]);
    const uint scalesoffs = (is & 3) * 8;

    const uint scidx0 = (is < 4) ? 0 : 2;
    const uint scidxshift0 = scalesoffs;
    const uint scidxshift1 = (is < 4) ? scalesoffs : scalesoffs + 2;
    const uint mbidx0 = (is < 4) ? 1 : 2;
    const uint mbidxshift0 = (is < 4) ? scalesoffs : scalesoffs + 4;
    const uint mbidxshift1 = (is < 4) ? scalesoffs : scalesoffs + 2;

    const uint8_t sc    = uint8_t(((scales[scidx0] >> scidxshift0) & 0xF) | ((scales[0] >> scidxshift1) & 0x30));
    const uint8_t mbyte = uint8_t(((scales[mbidx0] >> mbidxshift0) & 0xF) | ((scales[1] >> mbidxshift1) & 0x30));
    u8vec2 scale_dm = u8vec2(sc, mbyte);

    return FLOAT_TYPEV2(data_a_packed32[ib_k].dm) * FLOAT_TYPEV2(scale_dm);
}

struct a_tile {
    i32vec4 qs;
    vec2 dm_scale;
};

a_tile load_a_tile(const uint ib_a, const uint iqs) {
    return a_tile(repack4(ib_a, iqs * 4), get_dm_scale(ib_a, iqs * 4));
}

FLOAT_TYPE dot_a_tile(const a_tile t) {
    int32_t q_sum = 0;

    q_sum += dotPacked4x8EXT(t.qs.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(t.qs.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(t.qs.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(t.qs.w, cache_b_qs[3]);

    return FLOAT_TYPE(float(cache_b_ds.x) * float(t.dm_scale.x) * float(q_sum) - float(t.dm_scale.y) * float(cache_b_ds.y / 2));
}
#endif

#if defined(DATA_A_Q6_K)
// 4-byte aligned loads for Q6_K blocks (210 bytes = 105 uint16_t words)
// Avoids 16 separate uncoalesced 16-bit LSC loads per tile on Intel Xe-LPG/ANV.
struct a_tile {
    i32vec4 qs;
    float d_scale;
};

a_tile load_a_tile(const uint ib_a, const uint iqs_in) {
    const uint ib_k = ib_a / 8;
    const uint iqs = iqs_in * 4;
    const uint iqs_k = (ib_a % 8) * 8 + iqs;

    const uint ql_idx = (iqs_k / 32) * 16 + iqs_k % 16;
    const uint ql_shift = ((iqs_k % 32) / 16) * 4;

    const uint qh_idx = (iqs_k / 32) * 8 + iqs;
    const uint qh_shift = ((iqs_k % 32) / 8) * 2;

    const uint odd = ib_k & 1u;
    const uint w_base = (ib_k >> 1) * 105u + odd * 52u;
    const uint w_ql = w_base + ql_idx;
    const uint w_qh = w_base + 32u + qh_idx;

    uvec4 ql;
    uvec4 qh;
    float d_val;
    if (odd == 0u) {
        ql = uvec4(data_a_u32[w_ql + 0u], data_a_u32[w_ql + 1u], data_a_u32[w_ql + 2u], data_a_u32[w_ql + 3u]);
        qh = uvec4(data_a_u32[w_qh + 0u], data_a_u32[w_qh + 1u], data_a_u32[w_qh + 2u], data_a_u32[w_qh + 3u]);
        d_val = float(data_a_packed16[ib_k].d);
    } else {
        const uint l0 = data_a_u32[w_ql + 0u];
        const uint l1 = data_a_u32[w_ql + 1u];
        const uint l2 = data_a_u32[w_ql + 2u];
        const uint l3 = data_a_u32[w_ql + 3u];
        const uint l4 = data_a_u32[w_ql + 4u];
        ql = uvec4((l0 >> 16) | (l1 << 16), (l1 >> 16) | (l2 << 16), (l2 >> 16) | (l3 << 16), (l3 >> 16) | (l4 << 16));
        const uint h0 = data_a_u32[w_qh + 0u];
        const uint h1 = data_a_u32[w_qh + 1u];
        const uint h2 = data_a_u32[w_qh + 2u];
        const uint h3 = data_a_u32[w_qh + 3u];
        const uint h4 = data_a_u32[w_qh + 4u];
        qh = uvec4((h0 >> 16) | (h1 << 16), (h1 >> 16) | (h2 << 16), (h2 >> 16) | (h3 << 16), (h3 >> 16) | (h4 << 16));
        d_val = unpackHalf2x16(data_a_u32[w_base + 52u]).y;
    }

    const uint vals0 = (( ql.x >> ql_shift) & 0x0F0F0F0F) | (((qh.x >> qh_shift) & 0x03030303) << 4);
    const uint vals1 = (( ql.y >> ql_shift) & 0x0F0F0F0F) | (((qh.y >> qh_shift) & 0x03030303) << 4);
    const uint vals2 = (( ql.z >> ql_shift) & 0x0F0F0F0F) | (((qh.z >> qh_shift) & 0x03030303) << 4);
    const uint vals3 = (( ql.w >> ql_shift) & 0x0F0F0F0F) | (((qh.w >> qh_shift) & 0x03030303) << 4);

    const uint sc_byte = odd * 2u + (iqs_k >> 2);
    const int sc = bitfieldExtract(int(data_a_u32[w_base + 48u + (sc_byte >> 2)]), int((sc_byte & 3u) * 8u), 8);

    // Subtract 32 by twiddling bits rather than using re-packing as mesa
    // compiles repacking poorly.
    return a_tile(
        i32vec4(int32_t(((vals0 ^ 0x80808080) - 0x20202020) ^ 0x80808080),
                int32_t(((vals1 ^ 0x80808080) - 0x20202020) ^ 0x80808080),
                int32_t(((vals2 ^ 0x80808080) - 0x20202020) ^ 0x80808080),
                int32_t(((vals3 ^ 0x80808080) - 0x20202020) ^ 0x80808080)),
        d_val * float(sc));
}

FLOAT_TYPE dot_a_tile(const a_tile t) {
    int32_t q_sum = 0;

    q_sum += dotPacked4x8EXT(t.qs.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(t.qs.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(t.qs.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(t.qs.w, cache_b_qs[3]);

    return FLOAT_TYPE(float(cache_b_ds.x) * float(t.d_scale) * float(q_sum));
}
#endif

#if defined(DATA_A_IQ4_XS)
struct a_tile {
    uvec4 qs;
    float d;
};

a_tile load_a_tile(const uint ib_a, const uint iqs) {
    const uint ib = ib_a / 8;
    const uint ib32 = ib_a % 8;

    a_tile t;
    t.qs.x = data_a_packed32[ib].qs[4 * ib32 + 0];
    t.qs.y = data_a_packed32[ib].qs[4 * ib32 + 1];
    t.qs.z = data_a_packed32[ib].qs[4 * ib32 + 2];
    t.qs.w = data_a_packed32[ib].qs[4 * ib32 + 3];

    const uint sl = (data_a_packed32[ib].scales_l >> (4 * ib32)) & 0xF;
    const uint sh = (data_a_packed32[ib].scales_h >> (2 * ib32)) & 3;
    t.d = float(data_a[ib].d) * float(int(sl | (sh << 4)) - 32);

    return t;
}

FLOAT_TYPE dot_a_tile(const a_tile t) {
    int32_t q_sum = 0;
    const i32vec2 qs_a0 = iq4nl_to_i8x8(t.qs.x);
    const i32vec2 qs_a1 = iq4nl_to_i8x8(t.qs.y);
    const i32vec2 qs_a2 = iq4nl_to_i8x8(t.qs.z);
    const i32vec2 qs_a3 = iq4nl_to_i8x8(t.qs.w);

    q_sum += dotPacked4x8EXT(qs_a0.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(qs_a0.y, cache_b_qs[4]);
    q_sum += dotPacked4x8EXT(qs_a1.x, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(qs_a1.y, cache_b_qs[5]);
    q_sum += dotPacked4x8EXT(qs_a2.x, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(qs_a2.y, cache_b_qs[6]);
    q_sum += dotPacked4x8EXT(qs_a3.x, cache_b_qs[3]);
    q_sum += dotPacked4x8EXT(qs_a3.y, cache_b_qs[7]);

    return FLOAT_TYPE(float(cache_b_ds.x) * t.d * float(q_sum));
}
#endif

#if defined(DATA_A_IQ1_S)
void repack8(uint ib, uint iqs, out i32vec4 out0, out i32vec4 out1) {
    const uint ib32 = iqs / 32;

    const uint qh = data_a[ib].qh[ib32];

    const uint qs16_0 = data_a_packed16[ib].qs[(4 * ib32 + 0) / 2];
    const uint qs16_1 = data_a_packed16[ib].qs[(4 * ib32 + 2) / 2];

    const uint qs0 = qs16_0 & 0xFF;
    const uint qs1 = qs16_0 >> 8;
    const uint qs2 = qs16_1 & 0xFF;
    const uint qs3 = qs16_1 >> 8;

    const uint hi0 = bitfieldExtract(qh, 3 * int(0), 3);
    const uint hi1 = bitfieldExtract(qh, 3 * int(1), 3);
    const uint hi2 = bitfieldExtract(qh, 3 * int(2), 3);
    const uint hi3 = bitfieldExtract(qh, 3 * int(3), 3);

    const int32_t grid0 = int32_t(iq1s_grid_gpu[qs0 | (hi0 << 8)]);
    const int32_t grid1 = int32_t(iq1s_grid_gpu[qs1 | (hi1 << 8)]);
    const int32_t grid2 = int32_t(iq1s_grid_gpu[qs2 | (hi2 << 8)]);
    const int32_t grid3 = int32_t(iq1s_grid_gpu[qs3 | (hi3 << 8)]);

    out0 = i32vec4((grid0 >> 0) & 0x0F0F0F0F,
                   (grid0 >> 4) & 0x0F0F0F0F,
                   (grid1 >> 0) & 0x0F0F0F0F,
                   (grid1 >> 4) & 0x0F0F0F0F);
    out1 = i32vec4((grid2 >> 0) & 0x0F0F0F0F,
                   (grid2 >> 4) & 0x0F0F0F0F,
                   (grid3 >> 0) & 0x0F0F0F0F,
                   (grid3 >> 4) & 0x0F0F0F0F);
}

vec2 get_dm(uint ib, uint iqs) {
    const uint ib32 = iqs / 32;

    const uint qh = data_a[ib].qh[ib32];
    const float delta = ((qh & 0x8000) != 0) ? -IQ1S_DELTA : IQ1S_DELTA;

    const float d = float(data_a[ib].d);
    const float dl = d * float(2 * bitfieldExtract(qh, 12, 3) + 1);

    // the -1 cancels out the bias in iq1s_grid_gpu
    return FLOAT_TYPEV2(dl, dl * (delta - 1));
}

struct a_tile {
    i32vec4 qs0;
    i32vec4 qs1;
    vec2 dm;
};

a_tile load_a_tile(const uint ib_a, const uint iqs) {
    const uint ib_k = ib_a / 8;
    const uint iqs_k = (ib_a % 8) * 32 + iqs * 32;

    a_tile t;
    repack8(ib_k, iqs_k, t.qs0, t.qs1);
    t.dm = get_dm(ib_k, iqs_k);
    return t;
}

FLOAT_TYPE dot_a_tile(const a_tile t) {
    int32_t q_sum = 0;

    q_sum += dotPacked4x8EXT(t.qs0.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(t.qs0.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(t.qs0.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(t.qs0.w, cache_b_qs[3]);
    q_sum += dotPacked4x8EXT(t.qs1.x, cache_b_qs[4]);
    q_sum += dotPacked4x8EXT(t.qs1.y, cache_b_qs[5]);
    q_sum += dotPacked4x8EXT(t.qs1.z, cache_b_qs[6]);
    q_sum += dotPacked4x8EXT(t.qs1.w, cache_b_qs[7]);

    return FLOAT_TYPE(float(cache_b_ds.x) * float(t.dm.x) * float(q_sum) + float(t.dm.y) * float(cache_b_ds.y));
}
#endif

#if defined(DATA_A_IQ1_M)
struct a_tile {
    float dl0;
    float dl1;
    int32_t grid0;
    int32_t grid1;
    int32_t grid2;
    int32_t grid3;
    uint qh16;
};

a_tile load_a_tile(const uint ib_a, const uint iqs) {
    const uint ib_k = ib_a / 8;
    const uint iqs_k = (ib_a % 8) * 32 + iqs * 32;

    const uint ib32 = iqs_k / 32;
    const uint ib64 = ib32 / 2;

    const uint16_t[4] scales = data_a[ib_k].scales;
    const u16vec4 s = u16vec4(scales[0], scales[1], scales[2], scales[3]) >> 12;
    const float d = float(unpackHalf2x16(s.x | (s.y << 4) | (s.z << 8) | (s.w << 12)).x);

    const uint qs32 = data_a_packed32[ib_k].qs[ib32];
    const uint qh16 = data_a_packed16[ib_k].qh[ib32];
    const uint sc = data_a[ib_k].scales[ib64];

    a_tile t;
    t.dl0 = d * (2 * bitfieldExtract(sc, 3 * int((2 * ib32) & 3), 3) + 1);
    t.dl1 = d * (2 * bitfieldExtract(sc, 3 * int((2 * ib32 + 1) & 3), 3) + 1);
    t.qh16 = qh16;
    t.grid0 = int32_t(iq1s_grid_gpu[(qs32 & 0xFF) | ((qh16 & 7) << 8)]);
    t.grid1 = int32_t(iq1s_grid_gpu[((qs32 >> 8) & 0xFF) | (((qh16 >> 4) & 7) << 8)]);
    t.grid2 = int32_t(iq1s_grid_gpu[((qs32 >> 16) & 0xFF) | (((qh16 >> 8) & 7) << 8)]);
    t.grid3 = int32_t(iq1s_grid_gpu[((qs32 >> 24) & 0xFF) | (((qh16 >> 12) & 7) << 8)]);
    return t;
}

FLOAT_TYPE dot_a_tile(const a_tile t) {
    float sum = 0;
    [[unroll]] for (int l = 0; l < 4; ++l) {
        const float dl = (l < 2) ? t.dl0 : t.dl1;
        const int32_t grid = (l == 0) ? t.grid0 : (l == 1) ? t.grid1 : (l == 2) ? t.grid2 : t.grid3;
        const float delta = (((t.qh16 >> (4 * l)) & 8) != 0) ? -IQ1M_DELTA : IQ1M_DELTA;

        int32_t q_sum = 0;
        q_sum += dotPacked4x8EXT((grid >> 0) & 0x0F0F0F0F, cache_b_qs[2 * l + 0]);
        q_sum += dotPacked4x8EXT((grid >> 4) & 0x0F0F0F0F, cache_b_qs[2 * l + 1]);

        int32_t y_sum = 0;
        y_sum += dotPacked4x8EXT(int(0x01010101), cache_b_qs[2 * l + 0]);
        y_sum += dotPacked4x8EXT(int(0x01010101), cache_b_qs[2 * l + 1]);

        // the -1 cancels out the bias in iq1s_grid_gpu
        sum += dl * (q_sum + y_sum * (delta - 1));
    }
    sum *= float(cache_b_ds.x);

    return sum;
}
#endif

#if defined(DATA_A_IQ2_XXS) || defined(DATA_A_IQ2_XS) || defined(DATA_A_IQ2_S) || defined(DATA_A_IQ3_XXS)
// All byte entries in iq2xxs_grid, iq2xs_grid, iq2s_grid, and iq3xxs_grid lie strictly in [4, 62]
// (non-zero and < 128), so two's complement packed negation never overflows or carries across bytes.
int32_t iq_apply_sign4(const uint g, const uint s4) {
    const uint b = (s4 & 1u) | ((s4 & 2u) << 7) | ((s4 & 4u) << 14) | ((s4 & 8u) << 21);
    return int32_t((g ^ (b * 0xFFu)) + b);
}
#endif

#if defined(DATA_A_IQ2_XXS)
struct a_tile {
    i32vec4 qs0;
    i32vec4 qs1;
    float d;
};

a_tile load_a_tile(const uint ib_a, const uint iqs) {
    const uint ib = ib_a / 8;
    const uint ib32 = ib_a % 8;
    const uint odd = ib & 1u;
    const uint w_base = (ib >> 1) * 33u + odd * 16u;
    uint qs4, signscale;
    float d_val;
    if (odd != 0u) {
        d_val = unpackHalf2x16(data_a_u32[w_base]).y;
        qs4 = data_a_u32[w_base + 1u + 2u * ib32];
        signscale = data_a_u32[w_base + 2u + 2u * ib32];
    } else {
        const uint u0 = data_a_u32[w_base + 2u * ib32];
        const uint u1 = data_a_u32[w_base + 2u * ib32 + 1u];
        const uint u2 = (ib32 < 7u) ? data_a_u32[w_base + 2u * ib32 + 2u] : uint(data_a_packed16[ib].qs[31]);
        d_val = unpackHalf2x16(data_a_u32[w_base]).x;
        qs4 = (u0 >> 16) | (u1 << 16);
        signscale = (u1 >> 16) | (u2 << 16);
    }

    const uint s7_0 = bitfieldExtract(signscale,  0, 7);
    const uint s7_1 = bitfieldExtract(signscale,  7, 7);
    const uint s7_2 = bitfieldExtract(signscale, 14, 7);
    const uint s7_3 = bitfieldExtract(signscale, 21, 7);
    const uint s8_0 = s7_0 | ((bitCount(s7_0) & 1u) << 7);
    const uint s8_1 = s7_1 | ((bitCount(s7_1) & 1u) << 7);
    const uint s8_2 = s7_2 | ((bitCount(s7_2) & 1u) << 7);
    const uint s8_3 = s7_3 | ((bitCount(s7_3) & 1u) << 7);

    const uvec2 g0 = iq_grid[IQ2XXS_GRID_OFFSET / 8 + ((qs4 >>  0) & 0xFFu)];
    const uvec2 g1 = iq_grid[IQ2XXS_GRID_OFFSET / 8 + ((qs4 >>  8) & 0xFFu)];
    const uvec2 g2 = iq_grid[IQ2XXS_GRID_OFFSET / 8 + ((qs4 >> 16) & 0xFFu)];
    const uvec2 g3 = iq_grid[IQ2XXS_GRID_OFFSET / 8 + ((qs4 >> 24) & 0xFFu)];

    a_tile t;
    t.qs0 = i32vec4(
        iq_apply_sign4(g0.x, s8_0 & 0xFu), iq_apply_sign4(g0.y, s8_0 >> 4),
        iq_apply_sign4(g1.x, s8_1 & 0xFu), iq_apply_sign4(g1.y, s8_1 >> 4));
    t.qs1 = i32vec4(
        iq_apply_sign4(g2.x, s8_2 & 0xFu), iq_apply_sign4(g2.y, s8_2 >> 4),
        iq_apply_sign4(g3.x, s8_3 & 0xFu), iq_apply_sign4(g3.y, s8_3 >> 4));
    t.d = d_val * 0.25f * (0.5f + float(signscale >> 28));
    return t;
}

FLOAT_TYPE dot_a_tile(const a_tile t) {
    int32_t q_sum = 0;
    q_sum += dotPacked4x8EXT(t.qs0.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(t.qs0.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(t.qs0.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(t.qs0.w, cache_b_qs[3]);
    q_sum += dotPacked4x8EXT(t.qs1.x, cache_b_qs[4]);
    q_sum += dotPacked4x8EXT(t.qs1.y, cache_b_qs[5]);
    q_sum += dotPacked4x8EXT(t.qs1.z, cache_b_qs[6]);
    q_sum += dotPacked4x8EXT(t.qs1.w, cache_b_qs[7]);
    return FLOAT_TYPE(float(cache_b_ds.x) * t.d * float(q_sum));
}
#endif

#if defined(DATA_A_IQ2_XS)
struct a_tile {
    i32vec4 qs0;
    i32vec4 qs1;
    float d0;
    float d1;
};

a_tile load_a_tile(const uint ib_a, const uint iqs) {
    const uint ib = ib_a / 8;
    const uint ib32 = ib_a % 8;
    const uint odd = ib & 1u;
    const uint w_base = (ib >> 1) * 37u + odd * 18u;
    uint q01, q23, sr;
    float d;
    if (odd != 0u) {
        d = unpackHalf2x16(data_a_u32[w_base]).y;
        q01 = data_a_u32[w_base + 1u + 2u * ib32];
        q23 = data_a_u32[w_base + 2u + 2u * ib32];
        sr = (data_a_u32[w_base + 17u + (ib32 >> 2)] >> ((ib32 & 3u) * 8u)) & 0xFFu;
    } else {
        const uint u0 = data_a_u32[w_base + 2u * ib32];
        const uint u1 = data_a_u32[w_base + 2u * ib32 + 1u];
        const uint u2 = data_a_u32[w_base + 2u * ib32 + 2u];
        d = unpackHalf2x16(data_a_u32[w_base]).x;
        q01 = (u0 >> 16) | (u1 << 16);
        q23 = (u1 >> 16) | (u2 << 16);
        sr = (ib32 < 6u)
            ? ((data_a_u32[w_base + 16u + ((2u + ib32) >> 2)] >> (((2u + ib32) & 3u) * 8u)) & 0xFFu)
            : uint(data_a[ib].scales[ib32]);
    }

    const uint q0 = q01 & 0xFFFFu;
    const uint q1 = q01 >> 16;
    const uint q2 = q23 & 0xFFFFu;
    const uint q3 = q23 >> 16;

    const uint s7_0 = q0 >> 9;
    const uint s7_1 = q1 >> 9;
    const uint s7_2 = q2 >> 9;
    const uint s7_3 = q3 >> 9;
    const uint s8_0 = s7_0 | ((bitCount(s7_0) & 1u) << 7);
    const uint s8_1 = s7_1 | ((bitCount(s7_1) & 1u) << 7);
    const uint s8_2 = s7_2 | ((bitCount(s7_2) & 1u) << 7);
    const uint s8_3 = s7_3 | ((bitCount(s7_3) & 1u) << 7);

    const uvec2 g0 = iq_grid[IQ2XS_GRID_OFFSET / 8 + (q0 & 511u)];
    const uvec2 g1 = iq_grid[IQ2XS_GRID_OFFSET / 8 + (q1 & 511u)];
    const uvec2 g2 = iq_grid[IQ2XS_GRID_OFFSET / 8 + (q2 & 511u)];
    const uvec2 g3 = iq_grid[IQ2XS_GRID_OFFSET / 8 + (q3 & 511u)];

    a_tile t;
    t.qs0 = i32vec4(
        iq_apply_sign4(g0.x, s8_0 & 0xFu), iq_apply_sign4(g0.y, s8_0 >> 4),
        iq_apply_sign4(g1.x, s8_1 & 0xFu), iq_apply_sign4(g1.y, s8_1 >> 4));
    t.qs1 = i32vec4(
        iq_apply_sign4(g2.x, s8_2 & 0xFu), iq_apply_sign4(g2.y, s8_2 >> 4),
        iq_apply_sign4(g3.x, s8_3 & 0xFu), iq_apply_sign4(g3.y, s8_3 >> 4));
    t.d0 = d * (0.125f + float(sr & 0xFu) * 0.25f);
    t.d1 = d * (0.125f + float(sr >> 4) * 0.25f);
    return t;
}

FLOAT_TYPE dot_a_tile(const a_tile t) {
    int32_t q_sum0 = 0;
    q_sum0 += dotPacked4x8EXT(t.qs0.x, cache_b_qs[0]);
    q_sum0 += dotPacked4x8EXT(t.qs0.y, cache_b_qs[1]);
    q_sum0 += dotPacked4x8EXT(t.qs0.z, cache_b_qs[2]);
    q_sum0 += dotPacked4x8EXT(t.qs0.w, cache_b_qs[3]);

    int32_t q_sum1 = 0;
    q_sum1 += dotPacked4x8EXT(t.qs1.x, cache_b_qs[4]);
    q_sum1 += dotPacked4x8EXT(t.qs1.y, cache_b_qs[5]);
    q_sum1 += dotPacked4x8EXT(t.qs1.z, cache_b_qs[6]);
    q_sum1 += dotPacked4x8EXT(t.qs1.w, cache_b_qs[7]);

    return FLOAT_TYPE(float(cache_b_ds.x) * (t.d0 * float(q_sum0) + t.d1 * float(q_sum1)));
}
#endif

#if defined(DATA_A_IQ2_S)
struct a_tile {
    i32vec4 qs0;
    i32vec4 qs1;
    float d0;
    float d1;
};

a_tile load_a_tile(const uint ib_a, const uint iqs) {
    const uint ib = ib_a / 8;
    const uint ib32 = ib_a % 8;
    const uint odd = ib & 1u;
    const uint w_base = (ib >> 1) * 41u + odd * 20u;
    uint qs4, sg4, qh, sr;
    float d;
    if (odd != 0u) {
        d = unpackHalf2x16(data_a_u32[w_base]).y;
        qs4 = data_a_u32[w_base + 1u + ib32];
        sg4 = data_a_u32[w_base + 9u + ib32];
        qh = (data_a_u32[w_base + 17u + (ib32 >> 2)] >> ((ib32 & 3u) * 8u)) & 0xFFu;
        sr = (data_a_u32[w_base + 19u + (ib32 >> 2)] >> ((ib32 & 3u) * 8u)) & 0xFFu;
    } else {
        const uint q0 = data_a_u32[w_base + ib32];
        const uint q1 = data_a_u32[w_base + ib32 + 1u];
        const uint s0 = data_a_u32[w_base + 8u + ib32];
        const uint s1 = data_a_u32[w_base + 9u + ib32];
        d = unpackHalf2x16(data_a_u32[w_base]).x;
        qs4 = (q0 >> 16) | (q1 << 16);
        sg4 = (s0 >> 16) | (s1 << 16);
        qh = (data_a_u32[w_base + 16u + ((2u + ib32) >> 2)] >> (((2u + ib32) & 3u) * 8u)) & 0xFFu;
        sr = (ib32 < 6u)
            ? ((data_a_u32[w_base + 18u + ((2u + ib32) >> 2)] >> (((2u + ib32) & 3u) * 8u)) & 0xFFu)
            : uint(data_a[ib].scales[ib32]);
    }

    const uint i0 = ((qs4 >>  0) & 0xFFu) | (((qh >> 0) & 3u) << 8);
    const uint i1 = ((qs4 >>  8) & 0xFFu) | (((qh >> 2) & 3u) << 8);
    const uint i2 = ((qs4 >> 16) & 0xFFu) | (((qh >> 4) & 3u) << 8);
    const uint i3 = ((qs4 >> 24) & 0xFFu) | (((qh >> 6) & 3u) << 8);

    const uvec2 g0 = iq_grid[IQ2S_GRID_OFFSET / 8 + i0];
    const uvec2 g1 = iq_grid[IQ2S_GRID_OFFSET / 8 + i1];
    const uvec2 g2 = iq_grid[IQ2S_GRID_OFFSET / 8 + i2];
    const uvec2 g3 = iq_grid[IQ2S_GRID_OFFSET / 8 + i3];

    a_tile t;
    t.qs0 = i32vec4(
        iq_apply_sign4(g0.x, (sg4 >>  0) & 0xFu), iq_apply_sign4(g0.y, (sg4 >>  4) & 0xFu),
        iq_apply_sign4(g1.x, (sg4 >>  8) & 0xFu), iq_apply_sign4(g1.y, (sg4 >> 12) & 0xFu));
    t.qs1 = i32vec4(
        iq_apply_sign4(g2.x, (sg4 >> 16) & 0xFu), iq_apply_sign4(g2.y, (sg4 >> 20) & 0xFu),
        iq_apply_sign4(g3.x, (sg4 >> 24) & 0xFu), iq_apply_sign4(g3.y, (sg4 >> 28) & 0xFu));
    t.d0 = d * (0.125f + float(sr & 0xFu) * 0.25f);
    t.d1 = d * (0.125f + float(sr >> 4) * 0.25f);
    return t;
}

FLOAT_TYPE dot_a_tile(const a_tile t) {
    int32_t q_sum0 = 0;
    q_sum0 += dotPacked4x8EXT(t.qs0.x, cache_b_qs[0]);
    q_sum0 += dotPacked4x8EXT(t.qs0.y, cache_b_qs[1]);
    q_sum0 += dotPacked4x8EXT(t.qs0.z, cache_b_qs[2]);
    q_sum0 += dotPacked4x8EXT(t.qs0.w, cache_b_qs[3]);

    int32_t q_sum1 = 0;
    q_sum1 += dotPacked4x8EXT(t.qs1.x, cache_b_qs[4]);
    q_sum1 += dotPacked4x8EXT(t.qs1.y, cache_b_qs[5]);
    q_sum1 += dotPacked4x8EXT(t.qs1.z, cache_b_qs[6]);
    q_sum1 += dotPacked4x8EXT(t.qs1.w, cache_b_qs[7]);

    return FLOAT_TYPE(float(cache_b_ds.x) * (t.d0 * float(q_sum0) + t.d1 * float(q_sum1)));
}
#endif

#if defined(DATA_A_IQ3_XXS)
struct a_tile {
    i32vec4 qs0;
    i32vec4 qs1;
    float d;
};

a_tile load_a_tile(const uint ib_a, const uint iqs) {
    const uint ib = ib_a / 8;
    const uint ib32 = ib_a % 8;
    const uint odd = ib & 1u;
    const uint w_base = (ib >> 1) * 49u + odd * 24u;
    uint qs_lo, qs_hi, signscale;
    float d_val;
    if (odd != 0u) {
        d_val = unpackHalf2x16(data_a_u32[w_base]).y;
        qs_lo = data_a_u32[w_base + 1u + 2u * ib32];
        qs_hi = data_a_u32[w_base + 2u + 2u * ib32];
        signscale = data_a_u32[w_base + 17u + ib32];
    } else {
        const uint u0 = data_a_u32[w_base + 2u * ib32];
        const uint u1 = data_a_u32[w_base + 2u * ib32 + 1u];
        const uint u2 = data_a_u32[w_base + 2u * ib32 + 2u];
        const uint s0 = data_a_u32[w_base + 16u + ib32];
        const uint s1 = (ib32 < 7u) ? data_a_u32[w_base + 17u + ib32] : uint(data_a_packed16[ib].qs[47]);
        d_val = unpackHalf2x16(data_a_u32[w_base]).x;
        qs_lo = (u0 >> 16) | (u1 << 16);
        qs_hi = (u1 >> 16) | (u2 << 16);
        signscale = (s0 >> 16) | (s1 << 16);
    }

    const uint s7_0 = bitfieldExtract(signscale,  0, 7);
    const uint s7_1 = bitfieldExtract(signscale,  7, 7);
    const uint s7_2 = bitfieldExtract(signscale, 14, 7);
    const uint s7_3 = bitfieldExtract(signscale, 21, 7);
    const uint s8_0 = s7_0 | ((bitCount(s7_0) & 1u) << 7);
    const uint s8_1 = s7_1 | ((bitCount(s7_1) & 1u) << 7);
    const uint s8_2 = s7_2 | ((bitCount(s7_2) & 1u) << 7);
    const uint s8_3 = s7_3 | ((bitCount(s7_3) & 1u) << 7);

    const uint g0 = iq_grid[IQ3XXS_GRID_OFFSET / 4 + ((qs_lo >>  0) & 0xFFu)];
    const uint g1 = iq_grid[IQ3XXS_GRID_OFFSET / 4 + ((qs_lo >>  8) & 0xFFu)];
    const uint g2 = iq_grid[IQ3XXS_GRID_OFFSET / 4 + ((qs_lo >> 16) & 0xFFu)];
    const uint g3 = iq_grid[IQ3XXS_GRID_OFFSET / 4 + ((qs_lo >> 24) & 0xFFu)];
    const uint g4 = iq_grid[IQ3XXS_GRID_OFFSET / 4 + ((qs_hi >>  0) & 0xFFu)];
    const uint g5 = iq_grid[IQ3XXS_GRID_OFFSET / 4 + ((qs_hi >>  8) & 0xFFu)];
    const uint g6 = iq_grid[IQ3XXS_GRID_OFFSET / 4 + ((qs_hi >> 16) & 0xFFu)];
    const uint g7 = iq_grid[IQ3XXS_GRID_OFFSET / 4 + ((qs_hi >> 24) & 0xFFu)];

    a_tile t;
    t.qs0 = i32vec4(
        iq_apply_sign4(g0, s8_0 & 0xFu), iq_apply_sign4(g1, s8_0 >> 4),
        iq_apply_sign4(g2, s8_1 & 0xFu), iq_apply_sign4(g3, s8_1 >> 4));
    t.qs1 = i32vec4(
        iq_apply_sign4(g4, s8_2 & 0xFu), iq_apply_sign4(g5, s8_2 >> 4),
        iq_apply_sign4(g6, s8_3 & 0xFu), iq_apply_sign4(g7, s8_3 >> 4));
    t.d = d_val * 0.5f * (0.5f + float(signscale >> 28));
    return t;
}

FLOAT_TYPE dot_a_tile(const a_tile t) {
    int32_t q_sum = 0;
    q_sum += dotPacked4x8EXT(t.qs0.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(t.qs0.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(t.qs0.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(t.qs0.w, cache_b_qs[3]);
    q_sum += dotPacked4x8EXT(t.qs1.x, cache_b_qs[4]);
    q_sum += dotPacked4x8EXT(t.qs1.y, cache_b_qs[5]);
    q_sum += dotPacked4x8EXT(t.qs1.z, cache_b_qs[6]);
    q_sum += dotPacked4x8EXT(t.qs1.w, cache_b_qs[7]);
    return FLOAT_TYPE(float(cache_b_ds.x) * t.d * float(q_sum));
}
#endif

// Non-hoisted path (legacy 4/8-bit types): reproduce the base per-column
// load+dot without an indexed a_tile array.
FLOAT_TYPE mmvq_dot_product(const uint ib_a, const uint iqs) {
    return dot_a_tile(load_a_tile(ib_a, iqs));
}
