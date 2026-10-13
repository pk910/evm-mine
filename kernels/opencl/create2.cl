/*
 * create2.cl - OpenCL entry points for CREATE2 salt mining.
 *
 * Built as one program from these sources, in order:
 *   common/platform.h, common/keccak.h, common/match.h, common/create2.h,
 *   opencl/create2.cl
 * See kernels/cuda/create2.cu for the argument contract; work-item gid
 * handles counter start_counter + gid. The host enqueues exactly (batch)
 * work-items (a multiple of the local size).
 */
__kernel void create2_mine(
    __global const u64 *lanes,
    __global const u64 *lane_mask_buf,
    const u64 start_counter,
    __global u32 *hits) {
    u64 gid = (u64)get_global_id(0);
    lane_mask lm;
    lane_mask_load(lane_mask_buf, &lm);
    create2_candidate(lanes, &lm, start_counter + gid, hits);
}

__kernel void create2_guarded_mine(
    __global const u64 *guard_lanes,
    const u32 guard_counter_off,
    __global const u64 *lanes,
    __global const u64 *lane_mask_buf,
    const u64 start_counter,
    __global u32 *hits) {
    u64 gid = (u64)get_global_id(0);
    lane_mask lm;
    lane_mask_load(lane_mask_buf, &lm);
    create2_guarded_candidate(guard_lanes, guard_counter_off, lanes, &lm, start_counter + gid, hits);
}
