/*
 * Layouts shared by the CPU mining kernels and their Go caller
 * (internal/cpukernel). Preprocessor only: included from assembly.
 *
 * struct evmmine_params, all fields uint64_t:
 *   lanes[18]   the padded block as little-endian lanes, with the counter
 *               bytes zero. Lanes 0..16 are absorbed (rate 136); lane 17
 *               must be zero: it is read when the counter starts in
 *               lane 16.
 *   mask[3]     a candidate passes when
 *   value[3]      ((digest lane 1+i ^ value[i]) & mask[i]) == 0, i = 0..2
 *   ctr_lane    lane the first counter byte is in
 *   ctr_shl     bit offset of that byte in its lane, 8 * (offset % 8)
 *   ctr_shr     64 - ctr_shl
 */
#ifndef EVMMINE_PARAMS_H
#define EVMMINE_PARAMS_H

#define EM_ROWS		18

#define EM_P_LANES	0
#define EM_P_MASK	144
#define EM_P_VALUE	168
#define EM_P_CTR_LANE	192
#define EM_P_CTR_SHL	200
#define EM_P_CTR_SHR	208
#define EM_P_SIZE	216

/*
 * Scratch, 64-byte aligned, EM_S_SIZE bytes.
 *
 * AVX-512 kernel: the rounds' two memory rows (10 vectors), one vector per
 * block lane, the counters and the loop count of the rounds.
 */
#define EM_S_VMEM	0
#define EM_S_ROWS	640
#define EM_S_CTR	(EM_S_ROWS + 64*EM_ROWS)
#define EM_S_LOOP	(EM_S_CTR + 64)

/*
 * AVX2 kernel, two batches A and B of 4 candidates: two state buffers per
 * batch (25 lanes of 32 bytes each), the saved column parities of each
 * batch, the initial state of each batch (round 0 reads it in place), the
 * broadcast mask and value, the counters of A and B and the loop count.
 * Plain numbers without spaces: they end up in macro arguments.
 */
#define EM_A_SA0	0
#define EM_A_SA1	800
#define EM_A_SB0	1600
#define EM_A_SB1	2400
#define EM_A_PA		3200
#define EM_A_PB		3360
#define EM_A_TA		3520
#define EM_A_TB		4320
#define EM_A_MASK	5120
#define EM_A_CTR	5312
#define EM_A_LOOP	5376

#define EM_S_SIZE	8192

#endif
