/*
 * create2.h - CREATE2 salt mining (CUDA + OpenCL).
 * Requires platform.h, keccak.h, match.h.
 *
 * Plain: lanes[17] hold the padded 85-byte preimage
 *   0xff || factory(20) || salt(32) || keccak(initcode)(32)
 * with the 8-byte big-endian counter (salt bytes 24..31 = preimage bytes
 * 45..52) zeroed; the kernel ORs the counter in and hashes once.
 *
 * Guarded (CreateX): guard_lanes[17] hold the padded guard preimage with the
 * counter zeroed at byte offset guard_counter_off (the salt is the last 32
 * bytes of that preimage, so the counter is at len-8). Its 32-byte digest
 * replaces the salt slot (bytes 21..52) of the CREATE2 preimage, which is
 * then hashed again.
 */
#ifndef EVM_MINE_CREATE2_H
#define EVM_MINE_CREATE2_H

#define CREATE2_LANES 17

/* OR the big-endian counter into bytes 45..52: lane 5 bytes 5..7, lane 6 bytes 0..4 */
DEV void create2_set_counter(u64 st[25], u64 counter) {
    u64 be = BSWAP64(counter); /* byte i of be == counter byte (7-i) == big-endian byte i */
    st[5] |= be << 40;
    st[6] |= be >> 24;
}

/* OR the big-endian counter at an arbitrary byte offset (may straddle lanes).
 * Unrolled with selects so the state stays in registers. */
DEV void keccak_set_counter_at(u64 st[25], u32 off, u64 counter) {
    u64 be = BSWAP64(counter);
    u32 lane = off >> 3;
    u32 shift = (off & 7) * 8;
    u64 lo = be << shift;
    u64 hi = (shift == 0) ? (u64)0 : (be >> (64 - shift));
    UNROLL_FULL
    for (u32 i = 0; i < CREATE2_LANES; i++) {
        u64 add = (i == lane) ? lo : ((i == lane + 1) ? hi : (u64)0);
        st[i] |= add;
    }
}

/* write a 32-byte digest d0..d3 into preimage bytes 21..52:
 * lane 2 bytes 5..7, lanes 3..5, lane 6 bytes 0..4 */
DEV void create2_set_salt(u64 st[25], u64 d0, u64 d1, u64 d2, u64 d3) {
    st[2] |= d0 << 40;
    st[3] |= (d0 >> 24) | (d1 << 40);
    st[4] |= (d1 >> 24) | (d2 << 40);
    st[5] |= (d2 >> 24) | (d3 << 40);
    st[6] |= d3 >> 24;
}

DEV void create2_load_lanes(GLOBAL const u64 *src, u64 st[25]) {
    UNROLL_FULL
    for (int i = 0; i < CREATE2_LANES; i++) st[i] = LDG(src + i);
    UNROLL_FULL
    for (int i = CREATE2_LANES; i < 25; i++) st[i] = 0;
}

DEV void create2_candidate(GLOBAL const u64 *lanes, const lane_mask *lm, u64 counter, GLOBAL u32 *hits) {
    u64 st[25];
    create2_load_lanes(lanes, st);
    create2_set_counter(st, counter);
    keccak_f1600(st);
    if (lane_match(lm, st[1], st[2], st[3])) {
        hit_push(hits, counter, st[1], st[2], st[3]);
    }
}

DEV void create2_guarded_candidate(GLOBAL const u64 *guard_lanes, u32 guard_counter_off,
                                   GLOBAL const u64 *lanes, const lane_mask *lm,
                                   u64 counter, GLOBAL u32 *hits) {
    u64 st[25];
    create2_load_lanes(guard_lanes, st);
    keccak_set_counter_at(st, guard_counter_off, counter);
    keccak_f1600(st);
    u64 d0 = st[0], d1 = st[1], d2 = st[2], d3 = st[3];

    create2_load_lanes(lanes, st);
    create2_set_salt(st, d0, d1, d2, d3);
    keccak_f1600(st);
    if (lane_match(lm, st[1], st[2], st[3])) {
        hit_push(hits, counter, st[1], st[2], st[3]);
    }
}

#endif /* EVM_MINE_CREATE2_H */
