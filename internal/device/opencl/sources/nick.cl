/*
 * nick.cl - OpenCL entry point for Nick's-method mining.
 *
 * Built as one program from these sources, in order:
 *   common/platform.h, common/secp256k1.h, common/keccak.h, common/match.h,
 *   common/nick.h, opencl/nick.cl
 * with build option -D NICK_ITERS=64 or -D NICK_ITERS=256. The kernel is
 * named nick_mine_<NICK_ITERS>. See kernels/cuda/nick.cu for the argument
 * contract; work-item gid handles counters start_counter + gid*ITERS ...
 * The host enqueues exactly (batch) work-items (a multiple of the local size).
 */
__kernel void EVM_CAT(nick_mine_, NICK_ITERS)(
    __global const u64 *d_table,
    __global const u64 *q_base,
    __global const u64 *lane_mask_buf,
    const u64 start_counter,
    __global u32 *hits) {
    u64 gid = (u64)get_global_id(0);
    fe qbx, qby;
    fe_load(q_base, &qbx);
    fe_load(q_base + 4, &qby);
    lane_mask lm;
    lane_mask_load(lane_mask_buf, &lm);
    EVM_CAT(nick_run_, NICK_ITERS)(d_table, &qbx, &qby, &lm, start_counter + gid * (u64)NICK_ITERS, hits);
}
