/*
 * nick.h - Nick's-method candidate run (CUDA + OpenCL).
 * Requires platform.h, secp256k1.h, keccak.h, match.h.
 *
 * This header has NO include guard on purpose: it is instantiated once per
 * run length. Before including it define
 *   NICK_ITERS     candidates per thread (64 or 256; must be <= 256)
 *   NICK_RUN_NAME  name of the generated run function (default nick_run_<NICK_ITERS>)
 * The CUDA entry file includes it twice (64 and 256); an OpenCL program is
 * built once per NICK_ITERS (-D NICK_ITERS=N).
 *
 * Candidate k has public key P = Q_base + k*D, sender = keccak(X||Y)[12:],
 * address = keccak(0xd6 0x94 || sender || 0x80)[12:]. Each thread handles
 * NICK_ITERS consecutive k in affine coordinates: P0 = Q_base + base*D via
 * the comb table, converted to affine once; P_i = P0 + i*D where i*D is
 * comb-table window 0 entry i, so every further point is one affine
 * addition whose inversion is folded into a single batched inverse
 * (Montgomery's trick).
 */
#ifndef NICK_ITERS
#define NICK_ITERS 64
#endif
#if NICK_ITERS > 256
#error "NICK_ITERS must be <= 256 (window 0 of the comb table holds i*D for i < 256)"
#endif
#ifndef NICK_RUN_NAME
#define NICK_RUN_NAME EVM_CAT(nick_run_, NICK_ITERS)
#endif

#ifndef EVM_MINE_NICK_COMMON
#define EVM_MINE_NICK_COMMON

/* Jacobian Q_base + k*D via the comb table: table[w][b] = (b << 8w) * D,
 * entry (w*256+b) is 8 u64: X limbs then Y limbs, little-endian. */
DEV void nick_acc_for_k(GLOBAL const u64 *d_table, const fe *qbx, const fe *qby, u64 k, jac *out) {
    jac acc;
    fe_set_zero(&acc.X); fe_set_zero(&acc.Y); fe_set_zero(&acc.Z); /* infinity */

    UNROLL_FULL
    for (int w = 0; w < 8; w++) {
        u32 b = (u32)((k >> (8 * w)) & 0xff);
        if (b == 0) continue;
        GLOBAL const u64 *e = d_table + ((w * 256 + (int)b) * 8);
        fe tx, ty;
        fe_load(e, &tx);
        fe_load(e + 4, &ty);
        point_add_mixed(&acc, &acc, &tx, &ty);
    }
    point_add_mixed(&acc, &acc, qbx, qby);
    *out = acc;
}

/* sender = keccak(X_be || Y_be)[12:], address = keccak(rlp([sender, 0]))[12:];
 * tests the address lanes against the mask and records a hit. */
DEV void nick_check(const fe *ax, const fe *ay, const lane_mask *lm, u64 counter, GLOBAL u32 *hits) {
    u64 st[25];
    keccak_clear(st);
    /* 64-byte big-endian pubkey: lane i = bswap(limb) with the limbs taken
     * most-significant first. */
    st[0] = BSWAP64(ax->n[3]);
    st[1] = BSWAP64(ax->n[2]);
    st[2] = BSWAP64(ax->n[1]);
    st[3] = BSWAP64(ax->n[0]);
    st[4] = BSWAP64(ay->n[3]);
    st[5] = BSWAP64(ay->n[2]);
    st[6] = BSWAP64(ay->n[1]);
    st[7] = BSWAP64(ay->n[0]);
    st[8] = (u64)0x01;          /* pad: 0x01 at byte 64 */
    st[16] = KECCAK_PAD_END;    /* 0x80 at byte 135 */
    keccak_f1600(st);

    /* sender byte j is output byte 12+j: s0..s3 = lane1 >> 32, s4..s11 = lane2,
     * s12..s19 = lane3. RLP preimage (23 bytes): d6 94 s0..s19 80, padded. */
    u64 s1 = st[1], s2 = st[2], s3 = st[3];
    keccak_clear(st);
    st[0] = (u64)0xd6 | ((u64)0x94 << 8) | ((s1 >> 32) << 16) | ((s2 & (u64)0xffff) << 48);
    st[1] = (s2 >> 16) | ((s3 & (u64)0xffff) << 48);
    st[2] = (s3 >> 16) | ((u64)0x80 << 48) | ((u64)0x01 << 56); /* 0x80 list item, pad 0x01 at byte 23 */
    st[16] = KECCAK_PAD_END;
    keccak_f1600(st);

    if (lane_match(lm, st[1], st[2], st[3])) {
        hit_push(hits, counter, st[1], st[2], st[3]);
    }
}

#endif /* EVM_MINE_NICK_COMMON */

/* Process NICK_ITERS consecutive candidates [base, base+NICK_ITERS). */
DEV void NICK_RUN_NAME(GLOBAL const u64 *d_table, const fe *qbx, const fe *qby,
                       const lane_mask *lm, u64 base, GLOBAL u32 *hits) {
    /* P0 = Q_base + base*D, affine (the run's only Jacobian inversion). */
    jac P0j;
    nick_acc_for_k(d_table, qbx, qby, base, &P0j);
    fe px, py;
    jac_to_affine(&P0j, &px, &py);

    /* forward: pref[j] = delta_0 * ... * delta_{j-1}, delta_j = (table[0][j+1]).x - px */
    fe pref[NICK_ITERS - 1];
    fe acc;
    fe_set_one(&acc);
    UNROLL_NONE
    for (int j = 0; j < NICK_ITERS - 1; j++) {
        fe mx, delta;
        fe_load(d_table + (j + 1) * 8, &mx);
        fe_sub(&delta, &mx, &px);
        pref[j] = acc;
        fe_mul(&acc, &acc, &delta);
    }
    fe inv;
    fe_inv(&inv, &acc); /* the run's single field inversion */

    /* candidate 0 = P0 */
    nick_check(&px, &py, lm, base, hits);

    /* candidates NICK_ITERS-1 .. 1: peel one inverse each, one affine add */
    UNROLL_NONE
    for (int j = NICK_ITERS - 2; j >= 0; j--) {
        fe mx, my, delta, invj;
        GLOBAL const u64 *e = d_table + (j + 1) * 8;
        fe_load(e, &mx);
        fe_load(e + 4, &my);
        fe_sub(&delta, &mx, &px);
        fe_mul(&invj, &inv, &pref[j]); /* 1/delta_j */
        fe_mul(&inv, &inv, &delta);    /* peel off delta_j */

        fe lam, tt, xi, yi;
        fe_sub(&tt, &my, &py);
        fe_mul(&lam, &tt, &invj); /* lambda = (my-py)/(mx-px) */
        fe_sqr(&tt, &lam);
        fe_sub(&xi, &tt, &px);
        fe_sub(&xi, &xi, &mx);    /* xi = lambda^2 - px - mx */
        fe_sub(&tt, &px, &xi);
        fe_mul(&yi, &lam, &tt);
        fe_sub(&yi, &yi, &py);    /* yi = lambda*(px-xi) - py */

        nick_check(&xi, &yi, lm, base + (u64)(j + 1), hits);
    }
}

#undef NICK_RUN_NAME
