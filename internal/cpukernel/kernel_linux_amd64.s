//go:build cgo && linux && amd64

// The kernels follow the SysV ABI and use no stack of their own beyond the
// return address (their memory is the scratch argument), so they run on
// this frame: SP is moved to its top and aligned for the call.

// func callAVX512X8(p *Params, base, nbatch uint64, hits *uint64, scratch unsafe.Pointer) uint64
TEXT ·callAVX512X8(SB), 0, $256-48
	MOVQ p+0(FP), DI
	MOVQ base+8(FP), SI
	MOVQ nbatch+16(FP), DX
	MOVQ hits+24(FP), CX
	MOVQ scratch+32(FP), R8

	MOVQ SP, BX
	ADDQ $256, SP
	ANDQ $~63, SP
	CALL evmmine_create2_avx512_x8(SB)
	MOVQ BX, SP

	MOVQ AX, ret+40(FP)
	RET

// func callAVX2X8(p *Params, base, nbatch uint64, hits *uint64, scratch unsafe.Pointer) uint64
TEXT ·callAVX2X8(SB), 0, $256-48
	MOVQ p+0(FP), DI
	MOVQ base+8(FP), SI
	MOVQ nbatch+16(FP), DX
	MOVQ hits+24(FP), CX
	MOVQ scratch+32(FP), R8

	MOVQ SP, BX
	ADDQ $256, SP
	ANDQ $~63, SP
	CALL evmmine_create2_avx2_x8(SB)
	MOVQ BX, SP

	MOVQ AX, ret+40(FP)
	RET
