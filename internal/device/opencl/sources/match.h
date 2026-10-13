/*
 * match.h - lane-level target filter and hit buffer (CUDA + OpenCL).
 * Requires platform.h.
 *
 * The host uploads a lane mask of 6 u64: mask[0..2] then value[0..2]. The
 * 20-byte address is bytes 12..31 of the keccak output, i.e. the upper half
 * of lane 1 and all of lanes 2 and 3, so a candidate matches when
 *   ((l1 ^ v0) & m0) | ((l2 ^ v1) & m1) | ((l3 ^ v2) & m2) == 0.
 * Precise matching and scoring happen on the host.
 *
 * Hit buffer (little-endian): u32 count, u32 pad, then EVM_HIT_SLOTS slots
 * of 32 bytes: u64 counter, 20-byte address, 4 bytes pad. The count is
 * incremented for every match; only the first EVM_HIT_SLOTS get a slot.
 */
#ifndef EVM_MINE_MATCH_H
#define EVM_MINE_MATCH_H

#define EVM_HIT_SLOTS 32
#define EVM_HIT_HEADER_U32 2
#define EVM_HIT_SLOT_U32 8

typedef struct {
    u64 m0, m1, m2;
    u64 v0, v1, v2;
} lane_mask;

DEV void lane_mask_load(GLOBAL const u64 *src, lane_mask *lm) {
    lm->m0 = LDG(src + 0);
    lm->m1 = LDG(src + 1);
    lm->m2 = LDG(src + 2);
    lm->v0 = LDG(src + 3);
    lm->v1 = LDG(src + 4);
    lm->v2 = LDG(src + 5);
}

DEV int lane_match(const lane_mask *lm, u64 l1, u64 l2, u64 l3) {
    return ((((l1 ^ lm->v0) & lm->m0) | ((l2 ^ lm->v1) & lm->m1) | ((l3 ^ lm->v2) & lm->m2)) == 0);
}

/* record a match: counter plus the address extracted from lanes 1..3 */
DEV void hit_push(GLOBAL u32 *hits, u64 counter, u64 l1, u64 l2, u64 l3) {
    u32 idx = ATOMIC_ADD_U32(hits, 1u);
    if (idx >= EVM_HIT_SLOTS) return;
    GLOBAL u32 *slot = hits + EVM_HIT_HEADER_U32 + idx * EVM_HIT_SLOT_U32;
    slot[0] = (u32)counter;
    slot[1] = (u32)(counter >> 32);
    slot[2] = (u32)(l1 >> 32); /* address bytes 0..3 */
    slot[3] = (u32)l2;         /* address bytes 4..7 */
    slot[4] = (u32)(l2 >> 32); /* address bytes 8..11 */
    slot[5] = (u32)l3;         /* address bytes 12..15 */
    slot[6] = (u32)(l3 >> 32); /* address bytes 16..19 */
    slot[7] = 0;
}

#endif /* EVM_MINE_MATCH_H */
