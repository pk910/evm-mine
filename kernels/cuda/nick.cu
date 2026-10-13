/*
 * nick.cu - CUDA entry points for Nick's-method mining.
 *
 * Kernels (all buffers little-endian, see internal/search/spec.go):
 *   nick_mine_64 / nick_mine_256(
 *       const u64 *d_table,    // 8*256 entries x 8 u64 (X||Y limbs), 128 KiB
 *       const u64 *q_base,     // 8 u64: X||Y limbs
 *       const u64 *lane_mask,  // 6 u64: mask[3], value[3]
 *       u64 start_counter,
 *       u32 *hits)             // hit buffer, see match.h
 * Thread gid handles counters start_counter + gid*ITERS .. +ITERS-1. The
 * host launches exactly (batch) threads, batch a multiple of NICK_BLOCK.
 */
#include "../common/platform.h"
#include "../common/secp256k1.h"
#include "../common/keccak.h"
#include "../common/match.h"

#ifndef NICK_BLOCK
#define NICK_BLOCK 256
#endif

#define NICK_ITERS 64
#define NICK_RUN_NAME nick_run_64
#include "../common/nick.h"
#undef NICK_ITERS

#define NICK_ITERS 256
#define NICK_RUN_NAME nick_run_256
#include "../common/nick.h"
#undef NICK_ITERS

#define NICK_ENTRY(ITERS)                                                                  \
    extern "C" __global__ void __launch_bounds__(NICK_BLOCK) nick_mine_##ITERS(            \
        const u64 *__restrict__ d_table, const u64 *__restrict__ q_base,                   \
        const u64 *__restrict__ lane_mask_buf, u64 start_counter, u32 *hits) {                 \
        u64 gid = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;                     \
        fe qbx, qby;                                                                       \
        fe_load(q_base, &qbx);                                                             \
        fe_load(q_base + 4, &qby);                                                         \
        lane_mask lm;                                                                      \
        lane_mask_load(lane_mask_buf, &lm);                                                    \
        nick_run_##ITERS(d_table, &qbx, &qby, &lm, start_counter + gid * (u64)ITERS, hits); \
    }

NICK_ENTRY(64)
NICK_ENTRY(256)
