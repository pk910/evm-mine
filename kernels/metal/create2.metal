/*
 * create2.metal - Apple Silicon (Metal) kernels for CREATE2 salt mining.
 *
 * Line-by-line port of kernels/common/{keccak,match,create2}.h. Arguments
 * (all little-endian, see kernels/cuda/create2.cu for the contract):
 *
 *   create2_mine
 *     buffer(0) lanes          17 ulong: padded CREATE2 preimage, counter bytes zeroed
 *     buffer(1) lane_mask      6 ulong: mask[3], value[3]
 *     buffer(2) start_counter  ulong (setBytes)
 *     buffer(3) hits           uint hit buffer (8-byte header + 32 x 32-byte slots)
 *
 *   create2_guarded_mine
 *     buffer(0) guard_lanes       17 ulong: padded guard preimage, counter bytes zeroed
 *     buffer(1) guard_counter_off uint (setBytes): byte offset of the BE counter
 *     buffer(2) lanes             17 ulong: padded CREATE2 preimage, salt bytes zeroed
 *     buffer(3) lane_mask
 *     buffer(4) start_counter
 *     buffer(5) hits
 *
 * Thread gid handles counter start_counter + gid; the host dispatches exactly
 * `batch` threads.
 */
#include <metal_stdlib>
using namespace metal;

typedef ulong u64;
typedef uint  u32;
typedef uchar u8;

#define NI __attribute__((noinline))

inline u64 bswap64(u64 x) {
    x = ((x & 0x00000000ffffffffUL) << 32) | ((x & 0xffffffff00000000UL) >> 32);
    x = ((x & 0x0000ffff0000ffffUL) << 16) | ((x & 0xffff0000ffff0000UL) >> 16);
    x = ((x & 0x00ff00ff00ff00ffUL) << 8)  | ((x & 0xff00ff00ff00ff00UL) >> 8);
    return x;
}

/* ---- Keccak-f[1600], fully unrolled rho/pi, state in registers ---- */

inline u64 rotl64(u64 x, u32 n) { return (x << n) | (x >> (64 - n)); }

constant u64 KECCAK_RC[24] = {
    0x0000000000000001UL, 0x0000000000008082UL, 0x800000000000808aUL, 0x8000000080008000UL,
    0x000000000000808bUL, 0x0000000080000001UL, 0x8000000080008081UL, 0x8000000000008009UL,
    0x000000000000008aUL, 0x0000000000000088UL, 0x0000000080008009UL, 0x000000008000000aUL,
    0x000000008000808bUL, 0x800000000000008bUL, 0x8000000000008089UL, 0x8000000000008003UL,
    0x8000000000008002UL, 0x8000000000000080UL, 0x000000000000800aUL, 0x800000008000000aUL,
    0x8000000080008081UL, 0x8000000000008080UL, 0x0000000080000001UL, 0x8000000080008008UL};

inline void keccak_f1600(thread u64 *st) {
    for (int round = 0; round < 24; round++) {
        u64 bc0, bc1, bc2, bc3, bc4, t, b;
        bc0 = st[0] ^ st[5] ^ st[10] ^ st[15] ^ st[20];
        bc1 = st[1] ^ st[6] ^ st[11] ^ st[16] ^ st[21];
        bc2 = st[2] ^ st[7] ^ st[12] ^ st[17] ^ st[22];
        bc3 = st[3] ^ st[8] ^ st[13] ^ st[18] ^ st[23];
        bc4 = st[4] ^ st[9] ^ st[14] ^ st[19] ^ st[24];
        t = bc4 ^ rotl64(bc1, 1); st[0] ^= t; st[5] ^= t; st[10] ^= t; st[15] ^= t; st[20] ^= t;
        t = bc0 ^ rotl64(bc2, 1); st[1] ^= t; st[6] ^= t; st[11] ^= t; st[16] ^= t; st[21] ^= t;
        t = bc1 ^ rotl64(bc3, 1); st[2] ^= t; st[7] ^= t; st[12] ^= t; st[17] ^= t; st[22] ^= t;
        t = bc2 ^ rotl64(bc4, 1); st[3] ^= t; st[8] ^= t; st[13] ^= t; st[18] ^= t; st[23] ^= t;
        t = bc3 ^ rotl64(bc0, 1); st[4] ^= t; st[9] ^= t; st[14] ^= t; st[19] ^= t; st[24] ^= t;

        t = st[1];
        b = st[10]; st[10] = rotl64(t, 1);  t = b;
        b = st[7];  st[7]  = rotl64(t, 3);  t = b;
        b = st[11]; st[11] = rotl64(t, 6);  t = b;
        b = st[17]; st[17] = rotl64(t, 10); t = b;
        b = st[18]; st[18] = rotl64(t, 15); t = b;
        b = st[3];  st[3]  = rotl64(t, 21); t = b;
        b = st[5];  st[5]  = rotl64(t, 28); t = b;
        b = st[16]; st[16] = rotl64(t, 36); t = b;
        b = st[8];  st[8]  = rotl64(t, 45); t = b;
        b = st[21]; st[21] = rotl64(t, 55); t = b;
        b = st[24]; st[24] = rotl64(t, 2);  t = b;
        b = st[4];  st[4]  = rotl64(t, 14); t = b;
        b = st[15]; st[15] = rotl64(t, 27); t = b;
        b = st[23]; st[23] = rotl64(t, 41); t = b;
        b = st[19]; st[19] = rotl64(t, 56); t = b;
        b = st[13]; st[13] = rotl64(t, 8);  t = b;
        b = st[12]; st[12] = rotl64(t, 25); t = b;
        b = st[2];  st[2]  = rotl64(t, 43); t = b;
        b = st[20]; st[20] = rotl64(t, 62); t = b;
        b = st[14]; st[14] = rotl64(t, 18); t = b;
        b = st[22]; st[22] = rotl64(t, 39); t = b;
        b = st[9];  st[9]  = rotl64(t, 61); t = b;
        b = st[6];  st[6]  = rotl64(t, 20); t = b;
        b = st[1];  st[1]  = rotl64(t, 44);

        bc0 = st[0]; bc1 = st[1]; bc2 = st[2]; bc3 = st[3]; bc4 = st[4];
        st[0] = bc0 ^ (~bc1 & bc2); st[1] = bc1 ^ (~bc2 & bc3); st[2] = bc2 ^ (~bc3 & bc4);
        st[3] = bc3 ^ (~bc4 & bc0); st[4] = bc4 ^ (~bc0 & bc1);
        bc0 = st[5]; bc1 = st[6]; bc2 = st[7]; bc3 = st[8]; bc4 = st[9];
        st[5] = bc0 ^ (~bc1 & bc2); st[6] = bc1 ^ (~bc2 & bc3); st[7] = bc2 ^ (~bc3 & bc4);
        st[8] = bc3 ^ (~bc4 & bc0); st[9] = bc4 ^ (~bc0 & bc1);
        bc0 = st[10]; bc1 = st[11]; bc2 = st[12]; bc3 = st[13]; bc4 = st[14];
        st[10] = bc0 ^ (~bc1 & bc2); st[11] = bc1 ^ (~bc2 & bc3); st[12] = bc2 ^ (~bc3 & bc4);
        st[13] = bc3 ^ (~bc4 & bc0); st[14] = bc4 ^ (~bc0 & bc1);
        bc0 = st[15]; bc1 = st[16]; bc2 = st[17]; bc3 = st[18]; bc4 = st[19];
        st[15] = bc0 ^ (~bc1 & bc2); st[16] = bc1 ^ (~bc2 & bc3); st[17] = bc2 ^ (~bc3 & bc4);
        st[18] = bc3 ^ (~bc4 & bc0); st[19] = bc4 ^ (~bc0 & bc1);
        bc0 = st[20]; bc1 = st[21]; bc2 = st[22]; bc3 = st[23]; bc4 = st[24];
        st[20] = bc0 ^ (~bc1 & bc2); st[21] = bc1 ^ (~bc2 & bc3); st[22] = bc2 ^ (~bc3 & bc4);
        st[23] = bc3 ^ (~bc4 & bc0); st[24] = bc4 ^ (~bc0 & bc1);

        st[0] ^= KECCAK_RC[round];
    }
}

/* ---- lane match + hit buffer (see kernels/common/match.h) ---- */

#define EVM_HIT_SLOTS 32
#define EVM_HIT_HEADER_U32 2
#define EVM_HIT_SLOT_U32 8

typedef struct { u64 m0, m1, m2; u64 v0, v1, v2; } lane_mask;

inline void lane_mask_load(device const u64 *src, thread lane_mask *lm) {
    lm->m0 = src[0]; lm->m1 = src[1]; lm->m2 = src[2];
    lm->v0 = src[3]; lm->v1 = src[4]; lm->v2 = src[5];
}

inline int lane_match(thread const lane_mask *lm, u64 l1, u64 l2, u64 l3) {
    return ((((l1 ^ lm->v0) & lm->m0) | ((l2 ^ lm->v1) & lm->m1) | ((l3 ^ lm->v2) & lm->m2)) == 0);
}

inline void hit_push(device u32 *hits, u64 counter, u64 l1, u64 l2, u64 l3) {
    u32 idx = atomic_fetch_add_explicit((device atomic_uint *)hits, 1u, memory_order_relaxed);
    if (idx >= EVM_HIT_SLOTS) return;
    device u32 *slot = hits + EVM_HIT_HEADER_U32 + idx * EVM_HIT_SLOT_U32;
    slot[0] = (u32)counter;
    slot[1] = (u32)(counter >> 32);
    slot[2] = (u32)(l1 >> 32);
    slot[3] = (u32)l2;
    slot[4] = (u32)(l2 >> 32);
    slot[5] = (u32)l3;
    slot[6] = (u32)(l3 >> 32);
    slot[7] = 0;
}

/* ---- create2 (see kernels/common/create2.h) ---- */

#define CREATE2_LANES 17

/* OR the big-endian counter into bytes 45..52: lane 5 bytes 5..7, lane 6 bytes 0..4 */
inline void create2_set_counter(thread u64 *st, u64 counter) {
    u64 be = bswap64(counter);
    st[5] |= be << 40;
    st[6] |= be >> 24;
}

/* OR the big-endian counter at an arbitrary byte offset (may straddle lanes) */
inline void keccak_set_counter_at(thread u64 *st, u32 off, u64 counter) {
    u64 be = bswap64(counter);
    u32 lane = off >> 3;
    u32 shift = (off & 7) * 8;
    u64 lo = be << shift;
    u64 hi = (shift == 0) ? (u64)0 : (be >> (64 - shift));
    for (u32 i = 0; i < CREATE2_LANES; i++) {
        u64 add = (i == lane) ? lo : ((i == lane + 1) ? hi : (u64)0);
        st[i] |= add;
    }
}

/* write a 32-byte digest d0..d3 into preimage bytes 21..52 */
inline void create2_set_salt(thread u64 *st, u64 d0, u64 d1, u64 d2, u64 d3) {
    st[2] |= d0 << 40;
    st[3] |= (d0 >> 24) | (d1 << 40);
    st[4] |= (d1 >> 24) | (d2 << 40);
    st[5] |= (d2 >> 24) | (d3 << 40);
    st[6] |= d3 >> 24;
}

inline void create2_load_lanes(device const u64 *src, thread u64 *st) {
    for (int i = 0; i < CREATE2_LANES; i++) st[i] = src[i];
    for (int i = CREATE2_LANES; i < 25; i++) st[i] = 0;
}

kernel void create2_mine(
    device const u64  *lanes          [[buffer(0)]],
    device const u64  *lane_mask_buf  [[buffer(1)]],
    constant u64      &start_counter  [[buffer(2)]],
    device u32        *hits           [[buffer(3)]],
    uint               gid            [[thread_position_in_grid]]) {

    u64 counter = start_counter + (u64)gid;
    lane_mask lm;
    lane_mask_load(lane_mask_buf, &lm);

    u64 st[25];
    create2_load_lanes(lanes, st);
    create2_set_counter(st, counter);
    keccak_f1600(st);
    if (lane_match(&lm, st[1], st[2], st[3])) {
        hit_push(hits, counter, st[1], st[2], st[3]);
    }
}

kernel void create2_guarded_mine(
    device const u64  *guard_lanes        [[buffer(0)]],
    constant u32      &guard_counter_off  [[buffer(1)]],
    device const u64  *lanes              [[buffer(2)]],
    device const u64  *lane_mask_buf      [[buffer(3)]],
    constant u64      &start_counter      [[buffer(4)]],
    device u32        *hits               [[buffer(5)]],
    uint               gid                [[thread_position_in_grid]]) {

    u64 counter = start_counter + (u64)gid;
    lane_mask lm;
    lane_mask_load(lane_mask_buf, &lm);

    u64 st[25];
    create2_load_lanes(guard_lanes, st);
    keccak_set_counter_at(st, guard_counter_off, counter);
    keccak_f1600(st);
    u64 d0 = st[0], d1 = st[1], d2 = st[2], d3 = st[3];

    create2_load_lanes(lanes, st);
    create2_set_salt(st, d0, d1, d2, d3);
    keccak_f1600(st);
    if (lane_match(&lm, st[1], st[2], st[3])) {
        hit_push(hits, counter, st[1], st[2], st[3]);
    }
}
