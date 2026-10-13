/*
 * secp256k1.h - 4x64-bit-limb secp256k1 field and point arithmetic for the
 * GPU kernels (CUDA + OpenCL). Requires platform.h.
 *
 * This is the same algorithm as the Go reference (internal/secp): field
 * elements are 4 little-endian u64 limbs, p = 2^256 - C with C = 0x1000003D1.
 * Comb-table entries and Q_base are stored on the device as little-endian
 * u64 limbs, so they are loaded with plain u64 reads (no byte loops).
 */
#ifndef EVM_MINE_SECP256K1_H
#define EVM_MINE_SECP256K1_H

#define SECP_C ((u64)0x1000003D1UL)
#define SECP_P0 ((u64)0xFFFFFFFEFFFFFC2FUL)
#define SECP_PF ((u64)0xFFFFFFFFFFFFFFFFUL)

typedef struct {
    u64 n[4];
} fe;

typedef struct {
    fe X, Y, Z; /* Jacobian; Z == 0 means the point at infinity */
} jac;

/* add with carry: returns a+b+(*carry), updates *carry to the carry-out */
DEV u64 addc(u64 a, u64 b, u64 *carry) {
    u64 s = a + b;
    u64 c1 = (u64)(s < a);
    u64 s2 = s + *carry;
    u64 c2 = (u64)(s2 < s);
    *carry = c1 + c2;
    return s2;
}

/* subtract with borrow: returns a-b-(*borrow), updates *borrow */
DEV u64 subb(u64 a, u64 b, u64 *borrow) {
    u64 d = a - b;
    u64 b1 = (u64)(a < b);
    u64 d2 = d - *borrow;
    u64 b2 = (u64)(d < *borrow);
    *borrow = b1 + b2;
    return d2;
}

DEV int fe_is_zero(const fe *a) { return (a->n[0] | a->n[1] | a->n[2] | a->n[3]) == 0; }
DEV void fe_set_zero(fe *a) { a->n[0] = a->n[1] = a->n[2] = a->n[3] = 0; }
DEV void fe_set_one(fe *a) { a->n[0] = 1; a->n[1] = a->n[2] = a->n[3] = 0; }

/* load a field element from 4 little-endian u64 limbs in global memory */
DEV void fe_load(GLOBAL const u64 *p, fe *out) {
    out->n[0] = LDG(p + 0);
    out->n[1] = LDG(p + 1);
    out->n[2] = LDG(p + 2);
    out->n[3] = LDG(p + 3);
}

DEV int fe_ge_p(const fe *a) {
    if (a->n[3] != SECP_PF) return a->n[3] > SECP_PF;
    if (a->n[2] != SECP_PF) return a->n[2] > SECP_PF;
    if (a->n[1] != SECP_PF) return a->n[1] > SECP_PF;
    return a->n[0] >= SECP_P0;
}

DEV void fe_cond_sub_p(fe *r) {
    while (fe_ge_p(r)) {
        u64 br = 0;
        r->n[0] = subb(r->n[0], SECP_P0, &br);
        r->n[1] = subb(r->n[1], SECP_PF, &br);
        r->n[2] = subb(r->n[2], SECP_PF, &br);
        r->n[3] = subb(r->n[3], SECP_PF, &br);
    }
}

/* fold a carry out of bit 256 back in: 2^256 == C (mod p) */
DEV void fold_carry(fe *r, u64 carry) {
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

DEV void fe_add(fe *r, const fe *a, const fe *b) {
    u64 c = 0;
    r->n[0] = addc(a->n[0], b->n[0], &c);
    r->n[1] = addc(a->n[1], b->n[1], &c);
    r->n[2] = addc(a->n[2], b->n[2], &c);
    r->n[3] = addc(a->n[3], b->n[3], &c);
    fold_carry(r, c);
    fe_cond_sub_p(r);
}

DEV void fe_sub(fe *r, const fe *a, const fe *b) {
    u64 br = 0;
    r->n[0] = subb(a->n[0], b->n[0], &br);
    r->n[1] = subb(a->n[1], b->n[1], &br);
    r->n[2] = subb(a->n[2], b->n[2], &br);
    r->n[3] = subb(a->n[3], b->n[3], &br);
    if (br != 0) {
        /* add p == subtract C (mod 2^256); cannot borrow again */
        u64 b2 = 0;
        r->n[0] = subb(r->n[0], SECP_C, &b2);
        r->n[1] = subb(r->n[1], 0, &b2);
        r->n[2] = subb(r->n[2], 0, &b2);
        r->n[3] = subb(r->n[3], 0, &b2);
    }
}

/* (a0..a3) * c -> 5 limbs out, with c small (< 2^34) */
DEV void mul_scalar5(u64 out[5], u64 a0, u64 a1, u64 a2, u64 a3, u64 c) {
    u64 carry, cc, hi, lo;
    lo = a0 * c; hi = MULHI(a0, c); out[0] = lo; carry = hi;
    lo = a1 * c; hi = MULHI(a1, c); cc = 0; out[1] = addc(lo, carry, &cc); carry = hi + cc;
    lo = a2 * c; hi = MULHI(a2, c); cc = 0; out[2] = addc(lo, carry, &cc); carry = hi + cc;
    lo = a3 * c; hi = MULHI(a3, c); cc = 0; out[3] = addc(lo, carry, &cc); carry = hi + cc;
    out[4] = carry;
}

/* reduce a 512-bit value t[0..7] mod p into r */
DEV void fe_reduce(fe *r, u64 t[8]) {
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

/* Comba (column) multiplication with a 3-word accumulator */
DEV void fe_mul(fe *r, const fe *a, const fe *b) {
    u64 t[8];
    u64 c0 = 0, c1 = 0, c2 = 0;
    UNROLL_FULL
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

/* Dedicated Comba squaring: off-diagonal products are added twice, diagonals
 * once -> 10 multiplies instead of 16. */
DEV void fe_sqr(fe *r, const fe *a) {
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

/* r = a^(p-2) mod p (modular inverse), LSB-first square-and-multiply */
DEV void fe_inv(fe *r, const fe *a) {
    fe acc; fe_set_one(&acc);
    fe base = *a;
    u64 e[4];
    e[0] = (u64)0xFFFFFFFEFFFFFC2DUL;
    e[1] = SECP_PF; e[2] = SECP_PF; e[3] = SECP_PF;
    UNROLL_NONE
    for (int i = 0; i < 256; i++) {
        if ((e[i >> 6] >> (i & 63)) & 1UL) {
            fe_mul(&acc, &acc, &base);
        }
        fe_sqr(&base, &base);
    }
    *r = acc;
}

DEV int jac_is_inf(const jac *p) { return fe_is_zero(&p->Z); }

/* Jacobian doubling, a = 0 (dbl-2009-l) */
DEV void point_double(jac *r, const jac *p) {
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
    fe_add(&D, &t0, &t0);          /* D = 2*((X+B)^2 - A - C) */
    fe_add(&E, &A, &A);
    fe_add(&E, &E, &A);            /* E = 3*A */
    fe_sqr(&F, &E);
    fe_add(&t0, &D, &D);
    fe_sub(&X3, &F, &t0);          /* X3 = F - 2D */
    fe_sub(&t1, &D, &X3);
    fe_mul(&Y3, &E, &t1);
    fe_add(&t0, &C, &C);
    fe_add(&t0, &t0, &t0);
    fe_add(&t0, &t0, &t0);         /* t0 = 8C */
    fe_sub(&Y3, &Y3, &t0);
    fe_mul(&Z3, &p->Y, &p->Z);
    fe_add(&Z3, &Z3, &Z3);         /* Z3 = 2YZ */
    r->X = X3; r->Y = Y3; r->Z = Z3;
}

/* Jacobian P + affine Q (madd-2007-bl) with edge cases */
DEV void point_add_mixed(jac *r, const jac *p, const fe *x2, const fe *y2) {
    if (jac_is_inf(p)) {
        r->X = *x2; r->Y = *y2; fe_set_one(&r->Z);
        return;
    }
    fe Z1Z1, U2, S2, H, HH, I, J, rr, V, t0, t1, X3, Y3, Z3;
    fe_sqr(&Z1Z1, &p->Z);
    fe_mul(&U2, x2, &Z1Z1);
    fe_mul(&t0, y2, &p->Z);
    fe_mul(&S2, &t0, &Z1Z1);       /* S2 = Y2*Z1*Z1Z1 */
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
    fe_add(&rr, &rr, &rr);         /* r = 2*(S2 - Y1) */
    fe_sqr(&HH, &H);
    fe_add(&I, &HH, &HH);
    fe_add(&I, &I, &I);            /* I = 4*HH */
    fe_mul(&J, &H, &I);
    fe_mul(&V, &p->X, &I);
    fe_sqr(&X3, &rr);
    fe_sub(&X3, &X3, &J);
    fe_add(&t0, &V, &V);
    fe_sub(&X3, &X3, &t0);         /* X3 = r^2 - J - 2V */
    fe_sub(&t1, &V, &X3);
    fe_mul(&Y3, &rr, &t1);
    fe_mul(&t0, &p->Y, &J);
    fe_add(&t0, &t0, &t0);
    fe_sub(&Y3, &Y3, &t0);         /* Y3 = r*(V-X3) - 2*Y1*J */
    fe_add(&t0, &p->Z, &H);
    fe_sqr(&t0, &t0);
    fe_sub(&t0, &t0, &Z1Z1);
    fe_sub(&Z3, &t0, &HH);         /* Z3 = (Z1+H)^2 - Z1Z1 - HH */
    r->X = X3; r->Y = Y3; r->Z = Z3;
}

DEV void jac_to_affine(const jac *p, fe *x, fe *y) {
    fe zinv, zinv2, zinv3;
    fe_inv(&zinv, &p->Z);
    fe_sqr(&zinv2, &zinv);
    fe_mul(&zinv3, &zinv2, &zinv);
    fe_mul(x, &p->X, &zinv2);
    fe_mul(y, &p->Y, &zinv3);
}

#endif /* EVM_MINE_SECP256K1_H */
