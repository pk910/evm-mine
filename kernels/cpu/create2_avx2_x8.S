/*
 * uint64_t evmmine_create2_avx2_x8(const struct evmmine_params *p,
 *                                  uint64_t base, uint64_t nbatch,
 *                                  uint64_t *hits, void *scratch)
 *
 * The AVX2 twin of evmmine_create2_avx512_x8 (see there for the contract):
 * nbatch batches of 8 consecutive counters, as two 4-candidate batches A
 * (base..base+3) and B (base+4..base+7) whose rounds alternate.
 *
 * The rounds are keccaktree's (third_party/keccaktree/src/
 * keccak256_avx2.inc), driven the way its avx2_x8 kernel drives them: the
 * state lives in memory, each round reads one buffer and writes the other,
 * and every round computes the other batch's theta behind its last chi
 * row. Round 0 is an ordinary round here: it reads the initial state of a
 * batch, which is written once and in which only the two counter lanes
 * change per batch, so its column parities are the only extra work.
 *
 * Needs AVX2. SysV ABI only. No stack is used apart from the return
 * address: all memory is the caller's scratch (params.h), 64-byte aligned.
 */
#if defined(__x86_64__) && !defined(_WIN64)
#include "params.h"
.intel_syntax noprefix

#define RCP		r10			/* round constants (broadcast) */
#include "keccak256_avx2.inc"

/* scratch at r9 (no spaces: these are macro arguments) */
#define SA0		r9+EM_A_SA0
#define SA1		r9+EM_A_SA1
#define SB0		r9+EM_A_SB0
#define SB1		r9+EM_A_SB1
#define PA		r9+EM_A_PA
#define PB		r9+EM_A_PB
#define TA		r9+EM_A_TA
#define TB		r9+EM_A_TB
#define MV(i)		ymmword ptr [r9 + EM_A_MASK + 32*(i)]
#define CTRA		ymmword ptr [r9 + EM_A_CTR]
#define CTRB		ymmword ptr [r9 + EM_A_CTR + 32]

/* column parities of the 25 lanes at base into C0..C4 (lanes 20..24 are
 * zero in an initial state) */
.macro PARITY base
	vmovdqa		C0, LANE(\base, 0)
	vmovdqa		C1, LANE(\base, 1)
	vmovdqa		C2, LANE(\base, 2)
	vmovdqa		C3, LANE(\base, 3)
	vmovdqa		C4, LANE(\base, 4)
.irp y, 5, 10, 15
	vpxor		C0, C0, LANE(\base, \y)
	vpxor		C1, C1, LANE(\base, \y + 1)
	vpxor		C2, C2, LANE(\base, \y + 2)
	vpxor		C3, C3, LANE(\base, \y + 3)
	vpxor		C4, C4, LANE(\base, \y + 4)
.endr
.endm

/* the counters at scratch offset ctr, big-endian as the lanes hold them, into the two
 * counter lanes of the initial state at offset tpl (r11 = scratch +
 * 32 * ctr_lane, r8 =
 * the two base lanes, xmm1 / xmm2 = the shift counts) */
.macro COUNTER ctr, tpl
	vmovdqa		ymm0, ymmword ptr [r9 + \ctr]
	vpshufb		ymm0, ymm0, ymmword ptr [rip + .LBSWAP]
	vpsllq		ymm3, ymm0, xmm1
	vpsrlq		ymm4, ymm0, xmm2
	vpor		ymm3, ymm3, ymm5
	vpor		ymm4, ymm4, ymm6
	vmovdqa		ymmword ptr [r11 + \tpl], ymm3
	vmovdqa		ymmword ptr [r11 + \tpl + 32], ymm4
.endm

/* digest words in C0..C4 (ROUND23): test lanes 1..3 against the mask,
 * reg = one bit per candidate that passes */
.macro MATCH reg
	vpxor		C1, C1, MV(3)
	vpxor		C2, C2, MV(4)
	vpxor		C3, C3, MV(5)
	vpand		C1, C1, MV(0)
	vpand		C2, C2, MV(1)
	vpand		C3, C3, MV(2)
	vpor		C1, C1, C2
	vpor		C1, C1, C3
	vpxor		C2, C2, C2
	vpcmpeqq	C1, C1, C2
	vmovmskpd	\reg, C1
.endm

.text
.p2align 6
.globl evmmine_create2_avx2_x8
.type evmmine_create2_avx2_x8, @function
evmmine_create2_avx2_x8:
	mov		r9, r8			/* scratch */
	xor		eax, eax
	test		rdx, rdx
	jz		.Ldone

	/* the initial state of both batches: one row of 4 equal lanes per
	 * block lane, zero from the end of the block on */
	xor		r11d, r11d
	lea		r10, [r9 + EM_A_TA]
.Lrows:
	vpbroadcastq	ymm0, qword ptr [rdi + 8*r11]
	vmovdqa		ymmword ptr [r10], ymm0
	vmovdqa		ymmword ptr [r10 + EM_A_TB - EM_A_TA], ymm0
	add		r10, 32
	inc		r11d
	cmp		r11d, EM_ROWS
	jb		.Lrows
	vpxor		ymm0, ymm0, ymm0
.Lzero:
	vmovdqa		ymmword ptr [r10], ymm0
	vmovdqa		ymmword ptr [r10 + EM_A_TB - EM_A_TA], ymm0
	add		r10, 32
	inc		r11d
	cmp		r11d, 25
	jb		.Lzero

	/* mask[0..2], value[0..2] */
.irp i, 0, 1, 2, 3, 4, 5
	vpbroadcastq	ymm0, qword ptr [rdi + EM_P_MASK + 8*\i]
	vmovdqa		MV(\i), ymm0
.endr

	/* counters base..base+3 and base+4..base+7, native order */
	vmovq		xmm0, rsi
	vpbroadcastq	ymm0, xmm0
	vpaddq		ymm1, ymm0, ymmword ptr [rip + .LIOTA]
	vpaddq		ymm2, ymm0, ymmword ptr [rip + .LIOTA + 32]
	vmovdqa		CTRA, ymm1
	vmovdqa		CTRB, ymm2

	/* r8 = the two base lanes the counter goes into, r11 = their rows */
	mov		r11, qword ptr [rdi + EM_P_CTR_LANE]
	lea		r8, [rdi + 8*r11]
	shl		r11, 5
	add		r11, r9

.p2align 4
.Lbatch:
	vmovq		xmm1, qword ptr [rdi + EM_P_CTR_SHL]
	vmovq		xmm2, qword ptr [rdi + EM_P_CTR_SHR]
	vpbroadcastq	ymm5, qword ptr [r8]
	vpbroadcastq	ymm6, qword ptr [r8 + 8]
	COUNTER		EM_A_CTR, EM_A_TA
	COUNTER		EM_A_CTR+32, EM_A_TB

	lea		RCP, [rip + .LRC4]
	PARITY		TA
	STORE_C		PA
	PARITY		TB
	STORE_C		PB
	THETA		PA

	/* round 0 of both batches, from their initial states */
	ROUND		TA, SA0, 0, PB
	STORE_C		PA
	ROUND		TB, SB0, 0, PA
	STORE_C		PB

	/* rounds 1..22, two per iteration, batch A then batch B; each round
	 * leaves the other batch's theta in D0..D4 */
	mov		dword ptr [r9 + EM_A_LOOP], 11
1:
	ROUND		SA0, SA1, 32, PB
	STORE_C		PA
	ROUND		SB0, SB1, 32, PA
	STORE_C		PB
	ROUND		SA1, SA0, 64, PB
	STORE_C		PA
	ROUND		SB1, SB0, 64, PA
	STORE_C		PB
	add		RCP, 64
	dec		dword ptr [r9 + EM_A_LOOP]
	jnz		1b

	ROUND23		SA0, 32, D
	MATCH		esi
	THETA		PB
	ROUND23		SB0, 32, D
	MATCH		r10d
	or		esi, r10d
	jz		.Lnext
	mov		r10, qword ptr [r9 + EM_A_CTR]
	mov		qword ptr [rcx + 8*rax], r10
	inc		rax
.Lnext:
	vmovdqa		ymm0, ymmword ptr [rip + .LEIGHT]
	vpaddq		ymm1, ymm0, CTRA
	vpaddq		ymm2, ymm0, CTRB
	vmovdqa		CTRA, ymm1
	vmovdqa		CTRB, ymm2
	dec		rdx
	jnz		.Lbatch
	vzeroupper
.Ldone:
	ret
.size evmmine_create2_avx2_x8, .-evmmine_create2_avx2_x8

	AVX2_RODATA
.p2align 5
.LIOTA:		.quad 0, 1, 2, 3, 4, 5, 6, 7
.LEIGHT:	.quad 8, 8, 8, 8
.LBSWAP:
.rept 2
	.byte 7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8
.endr

#if defined(__ELF__)
.section .note.GNU-stack,"",@progbits
#endif
#endif
