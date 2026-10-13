/*
 * nick.metal - Apple Silicon (Metal) kernel for Nick's-method vanity mining.
 *
 * Line-by-line port of kernels/common/{secp256k1,keccak,match,nick}.h. The
 * Metal-specific points:
 *   - Apple GPUs have no 64-bit mul-high intrinsic: MULHI is a software
 *     mulhi64 built from four 32-bit products.
 *   - Every pointer parameter carries an explicit address space.
 *   - fe_reduce and the point routines are `noinline`. This is load-bearing:
 *     Apple's Metal compiler miscompiles the fully inlined point routines
 *     under 64-bit register pressure (spills a multiply operand and silently
 *     corrupts Y3). Keeping them out of line bounds the live register set and
 *     is also faster (better occupancy).
 *   - The hit count is an atomic_uint; slots are plain device stores.
 *
 * The host injects `#define NICK_ITERS N` (64 or 256) ahead of this source;
 * the kernel is named nick_mine_<N>. Arguments (all little-endian):
 *   buffer(0) d_table     8*256 entries x 8 ulong (X||Y limbs)
 *   buffer(1) q_base      8 ulong
 *   buffer(2) lane_mask   6 ulong: mask[3], value[3]
 *   buffer(3) start_counter (ulong, setBytes)
 *   buffer(4) hits        uint hit buffer (8-byte header + 32 x 32-byte slots)
 * Thread gid handles counters start_counter + gid*NICK_ITERS ...; the host
 * dispatches exactly `batch` threads.
 */
#include <metal_stdlib>
using namespace metal;

typedef ulong u64;
typedef uint  u32;
typedef uchar u8;

#define NI __attribute__((noinline))

#define EVM_CAT_(a, b) a##b
#define EVM_CAT(a, b) EVM_CAT_(a, b)

#ifndef NICK_ITERS
#define NICK_ITERS 64
#endif
#if NICK_ITERS > 256
#error "NICK_ITERS must be <= 256"
#endif

/* software 64x64 -> high 64 bits (Apple GPUs lack a u64 mul_hi) */
inline u64 mulhi64(u64 a, u64 b) {
    u32 a0 = (u32)a, a1 = (u32)(a >> 32);
    u32 b0 = (u32)b, b1 = (u32)(b >> 32);
    u64 ll = (u64)a0 * b0;
    u64 lh = (u64)a0 * b1;
    u64 hl = (u64)a1 * b0;
    u64 hh = (u64)a1 * b1;
    u64 mid = (ll >> 32) + (lh & 0xffffffff) + (hl & 0xffffffff);
    return hh + (lh >> 32) + (hl >> 32) + (mid >> 32);
}
#define MULHI(a, b) mulhi64((a), (b))

inline u64 bswap64(u64 x) {
    x = ((x & 0x00000000ffffffffUL) << 32) | ((x & 0xffffffff00000000UL) >> 32);
    x = ((x & 0x0000ffff0000ffffUL) << 16) | ((x & 0xffff0000ffff0000UL) >> 16);
    x = ((x & 0x00ff00ff00ff00ffUL) << 8)  | ((x & 0xff00ff00ff00ff00UL) >> 8);
    return x;
}

#define SECP_C  ((u64)0x1000003D1UL)
#define SECP_P0 ((u64)0xFFFFFFFEFFFFFC2FUL)
#define SECP_PF ((u64)0xFFFFFFFFFFFFFFFFUL)

typedef struct { u64 n[4]; } fe;
typedef struct { fe X, Y, Z; } jac; /* Jacobian; Z == 0 => infinity */

inline u64 addc(u64 a, u64 b, thread u64 *carry) {
    u64 s = a + b;
    u64 c1 = (u64)(s < a);
    u64 s2 = s + *carry;
    u64 c2 = (u64)(s2 < s);
    *carry = c1 + c2;
    return s2;
}

inline u64 subb(u64 a, u64 b, thread u64 *borrow) {
    u64 d = a - b;
    u64 b1 = (u64)(a < b);
    u64 d2 = d - *borrow;
    u64 b2 = (u64)(d < *borrow);
    *borrow = b1 + b2;
    return d2;
}

inline int  fe_is_zero(thread const fe *a) { return (a->n[0] | a->n[1] | a->n[2] | a->n[3]) == 0; }
inline void fe_set_zero(thread fe *a) { a->n[0] = a->n[1] = a->n[2] = a->n[3] = 0; }
inline void fe_set_one(thread fe *a)  { a->n[0] = 1; a->n[1] = a->n[2] = a->n[3] = 0; }

inline void fe_load(device const u64 *p, thread fe *out) {
    out->n[0] = p[0]; out->n[1] = p[1]; out->n[2] = p[2]; out->n[3] = p[3];
}

inline int fe_ge_p(thread const fe *a) {
    if (a->n[3] != SECP_PF) return a->n[3] > SECP_PF;
    if (a->n[2] != SECP_PF) return a->n[2] > SECP_PF;
    if (a->n[1] != SECP_PF) return a->n[1] > SECP_PF;
    return a->n[0] >= SECP_P0;
}

inline void fe_cond_sub_p(thread fe *r) {
    while (fe_ge_p(r)) {
        u64 br = 0;
        r->n[0] = subb(r->n[0], SECP_P0, &br);
        r->n[1] = subb(r->n[1], SECP_PF, &br);
        r->n[2] = subb(r->n[2], SECP_PF, &br);
        r->n[3] = subb(r->n[3], SECP_PF, &br);
    }
}

inline void fold_carry(thread fe *r, u64 carry) {
    while (carry != 0) {
        u64 add = carry * SECP_C;
        u64 c = 0;
        r->n[0] = addc(r->n[0], add, &c);
        r->n[1] = addc(r->n[1], 0, &c);
        r->n[2] = addc(r->n[2], 0, &c);
        r->n[3] = addc(r->n[3], 0, &c);
        carry = c;
    }
}

inline void fe_add(thread fe *r, thread const fe *a, thread const fe *b) {
    u64 c = 0;
    r->n[0] = addc(a->n[0], b->n[0], &c);
    r->n[1] = addc(a->n[1], b->n[1], &c);
    r->n[2] = addc(a->n[2], b->n[2], &c);
    r->n[3] = addc(a->n[3], b->n[3], &c);
    fold_carry(r, c);
    fe_cond_sub_p(r);
}

inline void fe_sub(thread fe *r, thread const fe *a, thread const fe *b) {
    u64 br = 0;
    r->n[0] = subb(a->n[0], b->n[0], &br);
    r->n[1] = subb(a->n[1], b->n[1], &br);
    r->n[2] = subb(a->n[2], b->n[2], &br);
    r->n[3] = subb(a->n[3], b->n[3], &br);
    if (br != 0) {
        u64 b2 = 0;
        r->n[0] = subb(r->n[0], SECP_C, &b2);
        r->n[1] = subb(r->n[1], 0, &b2);
        r->n[2] = subb(r->n[2], 0, &b2);
        r->n[3] = subb(r->n[3], 0, &b2);
    }
}

inline void mul_scalar5(thread u64 *out, u64 a0, u64 a1, u64 a2, u64 a3, u64 c) {
    u64 carry, cc, hi, lo;
    lo = a0 * c; hi = MULHI(a0, c); out[0] = lo; carry = hi;
    lo = a1 * c; hi = MULHI(a1, c); cc = 0; out[1] = addc(lo, carry, &cc); carry = hi + cc;
    lo = a2 * c; hi = MULHI(a2, c); cc = 0; out[2] = addc(lo, carry, &cc); carry = hi + cc;
    lo = a3 * c; hi = MULHI(a3, c); cc = 0; out[3] = addc(lo, carry, &cc); carry = hi + cc;
    out[4] = carry;
}

NI void fe_reduce(thread fe *r, thread u64 *t) {
    u64 hiC[5];
    mul_scalar5(hiC, t[4], t[5], t[6], t[7], SECP_C);

    u64 m[5], cc = 0;
    m[0] = addc(t[0], hiC[0], &cc);
    m[1] = addc(t[1], hiC[1], &cc);
    m[2] = addc(t[2], hiC[2], &cc);
    m[3] = addc(t[3], hiC[3], &cc);
    m[4] = hiC[4] + cc;

    u64 hi = MULHI(m[4], SECP_C), lo = m[4] * SECP_C;
    cc = 0;
    r->n[0] = addc(m[0], lo, &cc);
    r->n[1] = addc(m[1], hi, &cc);
    r->n[2] = addc(m[2], 0, &cc);
    r->n[3] = addc(m[3], 0, &cc);
    fold_carry(r, cc);
    fe_cond_sub_p(r);
}

inline void fe_mul(thread fe *r, thread const fe *a, thread const fe *b) {
    u64 t[8];
    u64 c0 = 0, c1 = 0, c2 = 0;
    for (int col = 0; col < 7; col++) {
        int lo = col - 3; if (lo < 0) lo = 0;
        int hi = col; if (hi > 3) hi = 3;
        for (int i = lo; i <= hi; i++) {
            int j = col - i;
            u64 pl = a->n[i] * b->n[j];
            u64 ph = MULHI(a->n[i], b->n[j]);
            u64 carry = 0;
            c0 = addc(c0, pl, &carry);
            c1 = addc(c1, ph, &carry);
            c2 += carry;
        }
        t[col] = c0; c0 = c1; c1 = c2; c2 = 0;
    }
    t[7] = c0;
    fe_reduce(r, t);
}

inline void fe_sqr(thread fe *r, thread const fe *a) {
    u64 t[8];
    u64 c0 = 0, c1 = 0, c2 = 0, hi, lo, cr;
#define SQ_ACC(PH, PL) do { cr = 0; c0 = addc(c0, (PL), &cr); c1 = addc(c1, (PH), &cr); c2 += cr; } while (0)
    lo = a->n[0] * a->n[0]; hi = MULHI(a->n[0], a->n[0]); SQ_ACC(hi, lo);
    t[0] = c0; c0 = c1; c1 = c2; c2 = 0;
    lo = a->n[0] * a->n[1]; hi = MULHI(a->n[0], a->n[1]); SQ_ACC(hi, lo); SQ_ACC(hi, lo);
    t[1] = c0; c0 = c1; c1 = c2; c2 = 0;
    lo = a->n[0] * a->n[2]; hi = MULHI(a->n[0], a->n[2]); SQ_ACC(hi, lo); SQ_ACC(hi, lo);
    lo = a->n[1] * a->n[1]; hi = MULHI(a->n[1], a->n[1]); SQ_ACC(hi, lo);
    t[2] = c0; c0 = c1; c1 = c2; c2 = 0;
    lo = a->n[0] * a->n[3]; hi = MULHI(a->n[0], a->n[3]); SQ_ACC(hi, lo); SQ_ACC(hi, lo);
    lo = a->n[1] * a->n[2]; hi = MULHI(a->n[1], a->n[2]); SQ_ACC(hi, lo); SQ_ACC(hi, lo);
    t[3] = c0; c0 = c1; c1 = c2; c2 = 0;
    lo = a->n[1] * a->n[3]; hi = MULHI(a->n[1], a->n[3]); SQ_ACC(hi, lo); SQ_ACC(hi, lo);
    lo = a->n[2] * a->n[2]; hi = MULHI(a->n[2], a->n[2]); SQ_ACC(hi, lo);
    t[4] = c0; c0 = c1; c1 = c2; c2 = 0;
    lo = a->n[2] * a->n[3]; hi = MULHI(a->n[2], a->n[3]); SQ_ACC(hi, lo); SQ_ACC(hi, lo);
    t[5] = c0; c0 = c1; c1 = c2; c2 = 0;
    lo = a->n[3] * a->n[3]; hi = MULHI(a->n[3], a->n[3]); SQ_ACC(hi, lo);
    t[6] = c0; c0 = c1;
    t[7] = c0;
#undef SQ_ACC
    fe_reduce(r, t);
}

NI void fe_inv(thread fe *r, thread const fe *a) {
    fe acc; fe_set_one(&acc);
    fe base = *a;
    u64 e[4];
    e[0] = (u64)0xFFFFFFFEFFFFFC2DUL;
    e[1] = SECP_PF; e[2] = SECP_PF; e[3] = SECP_PF;
    for (int i = 0; i < 256; i++) {
        if ((e[i >> 6] >> (i & 63)) & 1UL) {
            fe_mul(&acc, &acc, &base);
        }
        fe_sqr(&base, &base);
    }
    *r = acc;
}

inline int jac_is_inf(thread const jac *p) { return fe_is_zero(&p->Z); }

NI void point_double(thread jac *r, thread const jac *p) {
    if (jac_is_inf(p) || fe_is_zero(&p->Y)) {
        fe_set_zero(&r->X); fe_set_zero(&r->Y); fe_set_zero(&r->Z);
        return;
    }
    fe A, B, C, D, E, F, t0, t1, X3, Y3, Z3;
    fe_sqr(&A, &p->X);
    fe_sqr(&B, &p->Y);
    fe_sqr(&C, &B);
    fe_add(&t0, &p->X, &B);
    fe_sqr(&t0, &t0);
    fe_sub(&t0, &t0, &A);
    fe_sub(&t0, &t0, &C);
    fe_add(&D, &t0, &t0);
    fe_add(&E, &A, &A);
    fe_add(&E, &E, &A);
    fe_sqr(&F, &E);
    fe_add(&t0, &D, &D);
    fe_sub(&X3, &F, &t0);
    fe_sub(&t1, &D, &X3);
    fe_mul(&Y3, &E, &t1);
    fe_add(&t0, &C, &C);
    fe_add(&t0, &t0, &t0);
    fe_add(&t0, &t0, &t0);
    fe_sub(&Y3, &Y3, &t0);
    fe_mul(&Z3, &p->Y, &p->Z);
    fe_add(&Z3, &Z3, &Z3);
    r->X = X3; r->Y = Y3; r->Z = Z3;
}

NI void point_add_mixed(thread jac *r, thread const jac *p, thread const fe *x2, thread const fe *y2) {
    if (jac_is_inf(p)) {
        r->X = *x2; r->Y = *y2; fe_set_one(&r->Z);
        return;
    }
    fe Z1Z1, U2, S2, H, HH, I, J, rr, V, t0, t1, X3, Y3, Z3;
    fe_sqr(&Z1Z1, &p->Z);
    fe_mul(&U2, x2, &Z1Z1);
    fe_mul(&t0, y2, &p->Z);
    fe_mul(&S2, &t0, &Z1Z1);
    fe_sub(&H, &U2, &p->X);
    fe_sub(&rr, &S2, &p->Y);
    if (fe_is_zero(&H)) {
        if (fe_is_zero(&rr)) {
            point_double(r, p);
            return;
        }
        fe_set_zero(&r->X); fe_set_zero(&r->Y); fe_set_zero(&r->Z);
        return;
    }
    fe_add(&rr, &rr, &rr);
    fe_sqr(&HH, &H);
    fe_add(&I, &HH, &HH);
    fe_add(&I, &I, &I);
    fe_mul(&J, &H, &I);
    fe_mul(&V, &p->X, &I);
    fe_sqr(&X3, &rr);
    fe_sub(&X3, &X3, &J);
    fe_add(&t0, &V, &V);
    fe_sub(&X3, &X3, &t0);
    fe_sub(&t1, &V, &X3);
    fe_mul(&Y3, &rr, &t1);
    fe_mul(&t0, &p->Y, &J);
    fe_add(&t0, &t0, &t0);
    fe_sub(&Y3, &Y3, &t0);
    fe_add(&t0, &p->Z, &H);
    fe_sqr(&t0, &t0);
    fe_sub(&t0, &t0, &Z1Z1);
    fe_sub(&Z3, &t0, &HH);
    r->X = X3; r->Y = Y3; r->Z = Z3;
}

NI void jac_to_affine(thread const jac *p, thread fe *x, thread fe *y) {
    fe zinv, zinv2, zinv3;
    fe_inv(&zinv, &p->Z);
    fe_sqr(&zinv2, &zinv);
    fe_mul(&zinv3, &zinv2, &zinv);
    fe_mul(x, &p->X, &zinv2);
    fe_mul(y, &p->Y, &zinv3);
}

/* ---- Keccak-f[1600], fully unrolled rho/pi, state in registers ---- */

#define KECCAK_PAD_END ((u64)0x80UL << 56)

inline u64 rotl64(u64 x, u32 n) { return (x << n) | (x >> (64 - n)); }

constant u64 KECCAK_RC[24] = {
    0x0000000000000001UL, 0x0000000000008082UL, 0x800000000000808aUL, 0x8000000080008000UL,
    0x000000000000808bUL, 0x0000000080000001UL, 0x8000000080008081UL, 0x8000000000008009UL,
    0x000000000000008aUL, 0x0000000000000088UL, 0x0000000080008009UL, 0x000000008000000aUL,
    0x000000008000808bUL, 0x800000000000008bUL, 0x8000000000008089UL, 0x8000000000008003UL,
    0x8000000000008002UL, 0x8000000000000080UL, 0x000000000000800aUL, 0x800000008000000aUL,
    0x8000000080008081UL, 0x8000000000008080UL, 0x0000000080000001UL, 0x8000000080008008UL};

NI void keccak_f1600(thread u64 *st) {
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

inline void keccak_clear(thread u64 *st) {
    for (int i = 0; i < 25; i++) st[i] = 0;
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

/* ---- nick (see kernels/common/nick.h) ---- */

NI void nick_acc_for_k(device const u64 *d_table, thread const fe *qbx, thread const fe *qby, u64 k, thread jac *out) {
    jac acc;
    fe_set_zero(&acc.X); fe_set_zero(&acc.Y); fe_set_zero(&acc.Z);

    for (int w = 0; w < 8; w++) {
        u32 b = (u32)((k >> (8 * w)) & 0xff);
        if (b == 0) continue;
        device const u64 *e = d_table + ((w * 256 + (int)b) * 8);
        fe tx, ty;
        fe_load(e, &tx);
        fe_load(e + 4, &ty);
        point_add_mixed(&acc, &acc, &tx, &ty);
    }
    point_add_mixed(&acc, &acc, qbx, qby);
    *out = acc;
}

NI void nick_check(thread const fe *ax, thread const fe *ay, thread const lane_mask *lm, u64 counter, device u32 *hits) {
    u64 st[25];
    keccak_clear(st);
    st[0] = bswap64(ax->n[3]);
    st[1] = bswap64(ax->n[2]);
    st[2] = bswap64(ax->n[1]);
    st[3] = bswap64(ax->n[0]);
    st[4] = bswap64(ay->n[3]);
    st[5] = bswap64(ay->n[2]);
    st[6] = bswap64(ay->n[1]);
    st[7] = bswap64(ay->n[0]);
    st[8] = (u64)0x01;
    st[16] = KECCAK_PAD_END;
    keccak_f1600(st);

    u64 s1 = st[1], s2 = st[2], s3 = st[3];
    keccak_clear(st);
    st[0] = (u64)0xd6 | ((u64)0x94 << 8) | ((s1 >> 32) << 16) | ((s2 & (u64)0xffff) << 48);
    st[1] = (s2 >> 16) | ((s3 & (u64)0xffff) << 48);
    st[2] = (s3 >> 16) | ((u64)0x80 << 48) | ((u64)0x01 << 56);
    st[16] = KECCAK_PAD_END;
    keccak_f1600(st);

    if (lane_match(lm, st[1], st[2], st[3])) {
        hit_push(hits, counter, st[1], st[2], st[3]);
    }
}

kernel void EVM_CAT(nick_mine_, NICK_ITERS)(
    device const u64  *d_table        [[buffer(0)]],
    device const u64  *q_base         [[buffer(1)]],
    device const u64  *lane_mask_buf  [[buffer(2)]],
    constant u64      &start_counter  [[buffer(3)]],
    device u32        *hits           [[buffer(4)]],
    uint               gid            [[thread_position_in_grid]]) {

    u64 base = start_counter + (u64)gid * (u64)NICK_ITERS;

    fe qbx, qby;
    fe_load(q_base, &qbx);
    fe_load(q_base + 4, &qby);
    lane_mask lm;
    lane_mask_load(lane_mask_buf, &lm);

    jac P0j;
    nick_acc_for_k(d_table, &qbx, &qby, base, &P0j);
    fe px, py;
    jac_to_affine(&P0j, &px, &py);

    fe pref[NICK_ITERS - 1];
    fe acc;
    fe_set_one(&acc);
    for (int j = 0; j < NICK_ITERS - 1; j++) {
        fe mx, delta;
        fe_load(d_table + (j + 1) * 8, &mx);
        fe_sub(&delta, &mx, &px);
        pref[j] = acc;
        fe_mul(&acc, &acc, &delta);
    }
    fe inv;
    fe_inv(&inv, &acc);

    nick_check(&px, &py, &lm, base, hits);

    for (int j = NICK_ITERS - 2; j >= 0; j--) {
        fe mx, my, delta, invj;
        device const u64 *e = d_table + (j + 1) * 8;
        fe_load(e, &mx);
        fe_load(e + 4, &my);
        fe_sub(&delta, &mx, &px);
        fe_mul(&invj, &inv, &pref[j]);
        fe_mul(&inv, &inv, &delta);

        fe lam, tt, xi, yi;
        fe_sub(&tt, &my, &py);
        fe_mul(&lam, &tt, &invj);
        fe_sqr(&tt, &lam);
        fe_sub(&xi, &tt, &px);
        fe_sub(&xi, &xi, &mx);
        fe_sub(&tt, &px, &xi);
        fe_mul(&yi, &lam, &tt);
        fe_sub(&yi, &yi, &py);

        nick_check(&xi, &yi, &lm, base + (u64)(j + 1), hits);
    }
}
