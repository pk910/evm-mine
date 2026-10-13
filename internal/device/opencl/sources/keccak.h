/*
 * keccak.h - Keccak-f[1600] for the GPU kernels (CUDA + OpenCL).
 * Requires platform.h.
 *
 * The permutation is fully unrolled with literal lane indices so the state
 * stays in registers. Callers absorb directly into the 25-lane state
 * (little-endian u64 lanes) and read the digest from lanes 0..3; the 20-byte
 * address of an Ethereum hash is output bytes 12..31 = the upper four bytes
 * of lane 1 plus lanes 2 and 3.
 */
#ifndef EVM_MINE_KECCAK_H
#define EVM_MINE_KECCAK_H

/* legacy Keccak padding for a single rate block (len <= 135): 0x01 at byte
 * len, 0x80 at byte 135 (lane 16, top byte). */
#define KECCAK_PAD_END ((u64)0x80UL << 56)

DEV u64 rotl64(u64 x, u32 n) { return (x << n) | (x >> (64 - n)); }

DEV void keccak_f1600(u64 st[25]) {
    const u64 RC[24] = {
        (u64)0x0000000000000001UL, (u64)0x0000000000008082UL, (u64)0x800000000000808aUL, (u64)0x8000000080008000UL,
        (u64)0x000000000000808bUL, (u64)0x0000000080000001UL, (u64)0x8000000080008081UL, (u64)0x8000000000008009UL,
        (u64)0x000000000000008aUL, (u64)0x0000000000000088UL, (u64)0x0000000080008009UL, (u64)0x000000008000000aUL,
        (u64)0x000000008000808bUL, (u64)0x800000000000008bUL, (u64)0x8000000000008089UL, (u64)0x8000000000008003UL,
        (u64)0x8000000000008002UL, (u64)0x8000000000000080UL, (u64)0x000000000000800aUL, (u64)0x800000008000000aUL,
        (u64)0x8000000080008081UL, (u64)0x8000000000008080UL, (u64)0x0000000080000001UL, (u64)0x8000000080008008UL};

    UNROLL_FULL
    for (int round = 0; round < 24; round++) {
        u64 bc0, bc1, bc2, bc3, bc4, t, b;

        /* theta */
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

        /* rho + pi (literal indices keep the state in registers) */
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

        /* chi */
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

        /* iota */
        st[0] ^= RC[round];
    }
}

DEV void keccak_clear(u64 st[25]) {
    UNROLL_FULL
    for (int i = 0; i < 25; i++) st[i] = 0;
}

#endif /* EVM_MINE_KECCAK_H */
