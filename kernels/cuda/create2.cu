/*
 * create2.cu - CUDA entry points for CREATE2 salt mining.
 *
 * Kernels (all buffers little-endian, see internal/search/spec.go):
 *   create2_mine(
 *       const u64 *lanes,       // 17 u64: padded CREATE2 preimage, counter bytes zeroed
 *       const u64 *lane_mask,   // 6 u64: mask[3], value[3]
 *       u64 start_counter,
 *       u32 *hits)
 *   create2_guarded_mine(
 *       const u64 *guard_lanes, // 17 u64: padded guard preimage, counter bytes zeroed
 *       u32 guard_counter_off,  // byte offset of the 8-byte BE counter in the guard preimage
 *       const u64 *lanes,       // 17 u64: padded CREATE2 preimage, salt bytes zeroed
 *       const u64 *lane_mask,
 *       u64 start_counter,
 *       u32 *hits)
 * Thread gid handles counter start_counter + gid. The host launches exactly
 * (batch) threads, batch a multiple of CREATE2_BLOCK.
 */
#include "../common/platform.h"
#include "../common/keccak.h"
#include "../common/match.h"
#include "../common/create2.h"

#ifndef CREATE2_BLOCK
#define CREATE2_BLOCK 256
#endif

extern "C" __global__ void __launch_bounds__(CREATE2_BLOCK) create2_mine(
    const u64 *__restrict__ lanes, const u64 *__restrict__ lane_mask_buf, u64 start_counter, u32 *hits) {
    u64 gid = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    lane_mask lm;
    lane_mask_load(lane_mask_buf, &lm);
    create2_candidate(lanes, &lm, start_counter + gid, hits);
}

extern "C" __global__ void __launch_bounds__(CREATE2_BLOCK) create2_guarded_mine(
    const u64 *__restrict__ guard_lanes, u32 guard_counter_off,
    const u64 *__restrict__ lanes, const u64 *__restrict__ lane_mask_buf, u64 start_counter, u32 *hits) {
    u64 gid = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    lane_mask lm;
    lane_mask_load(lane_mask_buf, &lm);
    create2_guarded_candidate(guard_lanes, guard_counter_off, lanes, &lm, start_counter + gid, hits);
}
