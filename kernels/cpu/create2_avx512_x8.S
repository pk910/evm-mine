/*
 * uint64_t evmmine_create2_avx512_x8(const struct evmmine_params *p,
 *                                    uint64_t base, uint64_t nbatch,
 *                                    uint64_t *hits, void *scratch)
 *
 * Mines nbatch batches of 8 consecutive counters starting at base: every
 * candidate is one Keccak-f[1600] permutation of a caller-padded block of up
 * to 17 lanes (rate 136) in which only the 8-byte big-endian counter
 * differs. A batch in which at least one candidate passes the lane mask
 * gets its first counter appended to hits; the return value is the number
 * of entries written (at most nbatch). The caller re-hashes the 8
 * candidates of a reported batch to find the exact one.
 *
 * The rounds are keccaktree's (third_party/keccaktree/src/
 * keccak256_avx512.inc), assembled in its KT320 form: that is the form with
 * a full round 0 on the whole state, where the keccak256 form assumes a
 * 64-byte node. Everything around the rounds is ours: the state is built
 * from broadcasts, so no input is read per candidate, and the digest never
 * leaves the registers, since OUTPUT is the mask test.
 *
 * Needs AVX-512F and BW (vpshufb on zmm). SysV ABI only. No stack is used
 * apart from the return address: all memory is the caller's scratch (see
 * params.h for both layouts), which must be 64-byte aligned.
 */
#if defined(__x86_64__) && !defined(_WIN64)
#include "params.h"
.intel_syntax noprefix

#define KT320
#define VR		zmm
#define VREG(n)		VREG_(n)
#define VREG_(n)	zmm##n
#define VMEM(i)		zmmword ptr [r9 + 64*(i)]
#define ROW(i)		zmmword ptr [r9 + EM_S_ROWS + 64*(i)]
#define CTR		zmmword ptr [r9 + EM_S_CTR]
#define LOOP_CNT	r9 + EM_S_LOOP
#define RC(r)		qword ptr [rip + .LKECCAK_RC + 8*(r)]{1to8}
#define RCP		r10
#define RCL(k)		qword ptr [RCP + 8*(k)]{1to8}
#define ROT8		zmmword ptr [rip + .LROT8]
#define ROT56		zmmword ptr [rip + .LROT56]

/* the digest words (lanes 0..4) arrive in registers: test lanes 1..3
 * against the mask, k1 = the candidates that pass */
.macro OUTPUT o0, o1, o2, o3, o4
	vpxorq		VR\o1, VR\o1, qword ptr [rdi + EM_P_VALUE]{1to8}
	vpxorq		VR\o2, VR\o2, qword ptr [rdi + EM_P_VALUE + 8]{1to8}
	vpxorq		VR\o3, VR\o3, qword ptr [rdi + EM_P_VALUE + 16]{1to8}
	vpandq		VR\o1, VR\o1, qword ptr [rdi + EM_P_MASK]{1to8}
	vpandq		VR\o2, VR\o2, qword ptr [rdi + EM_P_MASK + 8]{1to8}
	vpandq		VR\o3, VR\o3, qword ptr [rdi + EM_P_MASK + 16]{1to8}
	vpternlogq	VR\o1, VR\o2, VR\o3, 0xFE
	vptestnmq	k1, VR\o1, VR\o1
.endm

#include "keccak256_avx512.inc"

.text
.p2align 6
.globl evmmine_create2_avx512_x8
.type evmmine_create2_avx512_x8, @function
evmmine_create2_avx512_x8:
	mov		r9, r8			/* scratch */
	xor		eax, eax
	test		rdx, rdx
	jz		.Ldone

	/* the block, one row of 8 equal lanes per input lane */
	xor		r11d, r11d
	lea		r10, [r9 + EM_S_ROWS]
.Lrows:
	vpbroadcastq	zmm0, qword ptr [rdi + 8*r11]
	vmovdqa64	zmmword ptr [r10], zmm0
	add		r10, 64
	inc		r11d
	cmp		r11d, EM_ROWS
	jb		.Lrows

	/* counters base..base+7, native order */
	vpbroadcastq	zmm0, rsi
	vpaddq		zmm0, zmm0, zmmword ptr [rip + .LIOTA]
	vmovdqa64	CTR, zmm0

	/* rsi = the two base lanes the counter goes into, r11 = their rows */
	mov		r11, qword ptr [rdi + EM_P_CTR_LANE]
	lea		rsi, [rdi + 8*r11]
	shl		r11, 6
	lea		r11, [r9 + r11 + EM_S_ROWS]

.p2align 4
.Lbatch:
	/* the big-endian counter, as the lane holds it, shifted to its byte
	 * offset: the low part into lane c, what is shifted out into c+1 */
	vmovdqa64	zmm0, CTR
	vpshufb		zmm0, zmm0, zmmword ptr [rip + .LBSWAP]
	vmovq		xmm1, qword ptr [rdi + EM_P_CTR_SHL]
	vmovq		xmm2, qword ptr [rdi + EM_P_CTR_SHR]
	vpsllq		zmm3, zmm0, xmm1
	vpsrlq		zmm4, zmm0, xmm2
	vporq		zmm3, zmm3, qword ptr [rsi]{1to8}
	vporq		zmm4, zmm4, qword ptr [rsi + 8]{1to8}
	vmovdqa64	zmmword ptr [r11], zmm3
	vmovdqa64	zmmword ptr [r11 + 64], zmm4

	/* lanes 0..4 to the memory row, 5..16 to the registers round 0 expects
	 * them in (see KT320_INIT in the include), 17..24 zero */
	vmovdqa64	zmm22, ROW(0)
	vmovdqa64	zmm23, ROW(1)
	vmovdqa64	zmm24, ROW(2)
	vmovdqa64	zmm25, ROW(3)
	vmovdqa64	zmm26, ROW(4)
	vmovdqa64	VMEM(0), zmm22
	vmovdqa64	VMEM(1), zmm23
	vmovdqa64	VMEM(2), zmm24
	vmovdqa64	VMEM(3), zmm25
	vmovdqa64	VMEM(4), zmm26
	vmovdqa64	zmm5, ROW(5)
	vmovdqa64	zmm4, ROW(6)
	vmovdqa64	zmm2, ROW(7)
	vmovdqa64	zmm18, ROW(8)
	vmovdqa64	zmm1, ROW(9)
	vmovdqa64	zmm6, ROW(10)
	vmovdqa64	zmm15, ROW(11)
	vmovdqa64	zmm7, ROW(12)
	vmovdqa64	zmm12, ROW(13)
	vmovdqa64	zmm19, ROW(14)
	vmovdqa64	zmm20, ROW(15)
	vmovdqa64	zmm8, ROW(16)
.irp r, 16, 3, 13, 14, 21, 9, 17, 0
	vpxorq		zmm\r, zmm\r, zmm\r
.endr

	KECCAK_F_LOOP

	kmovw		r10d, k1
	test		r10d, r10d
	jz		.Lnext
	mov		r10, qword ptr [r9 + EM_S_CTR]
	mov		qword ptr [rcx + 8*rax], r10
	inc		rax
.Lnext:
	vmovdqa64	zmm0, CTR
	vpaddq		zmm0, zmm0, qword ptr [rip + .LEIGHT]{1to8}
	vmovdqa64	CTR, zmm0
	dec		rdx
	jnz		.Lbatch
	vzeroupper
.Ldone:
	ret
.size evmmine_create2_avx512_x8, .-evmmine_create2_avx512_x8

.section .rodata
.p2align 6
.LKECCAK_RC:
	.quad 0x0000000000000001, 0x0000000000008082, 0x800000000000808a, 0x8000000080008000
	.quad 0x000000000000808b, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009
	.quad 0x000000000000008a, 0x0000000000000088, 0x0000000080008009, 0x000000008000000a
	.quad 0x000000008000808b, 0x800000000000008b, 0x8000000000008089, 0x8000000000008003
	.quad 0x8000000000008002, 0x8000000000000080, 0x000000000000800a, 0x800000008000000a
	.quad 0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008
.p2align 6
.LIOTA:		.quad 0, 1, 2, 3, 4, 5, 6, 7
.LEIGHT:	.quad 8
.p2align 6
.LBSWAP:
.rept 4
	.byte 7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8
.endr
.LROT8:
.rept 4
	.byte 7, 0, 1, 2, 3, 4, 5, 6, 15, 8, 9, 10, 11, 12, 13, 14
.endr
.LROT56:
.rept 4
	.byte 1, 2, 3, 4, 5, 6, 7, 0, 9, 10, 11, 12, 13, 14, 15, 8
.endr

#if defined(__ELF__)
.section .note.GNU-stack,"",@progbits
#endif
#endif
