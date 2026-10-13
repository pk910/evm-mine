// Package keccak implements the keccak-f[1600] permutation and single-block
// helpers for the legacy (pre-NIST) Keccak-256 used by Ethereum. The mining
// hot paths work directly on the 25-lane state, so this package exposes the
// state rather than a hash.Hash.
package keccak

import (
	"encoding/binary"
	"fmt"
	"math/bits"
)

// Rate is the Keccak-256 block size in bytes.
const Rate = 136

// MaxSingleBlock is the largest message that fits one padded block.
const MaxSingleBlock = Rate - 1

// roundConstants are the 24 iota constants of keccak-f[1600].
var roundConstants = [24]uint64{
	0x0000000000000001, 0x0000000000008082, 0x800000000000808a, 0x8000000080008000,
	0x000000000000808b, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
	0x000000000000008a, 0x0000000000000088, 0x0000000080008009, 0x000000008000000a,
	0x000000008000808b, 0x800000000000008b, 0x8000000000008089, 0x8000000000008003,
	0x8000000000008002, 0x8000000000000080, 0x000000000000800a, 0x800000008000000a,
	0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
}

// F1600 applies the keccak-f[1600] permutation to st in place. Theta, rho,
// pi and chi are fully unrolled with literal lane indices so the state stays
// in registers; no memory is allocated.
func F1600(st *[25]uint64) {
	var (
		bc0, bc1, bc2, bc3, bc4 uint64
		t                       uint64
		a0, a1, a2, a3, a4      uint64
	)

	for r := 0; r < 24; r++ {
		// theta
		bc0 = st[0] ^ st[5] ^ st[10] ^ st[15] ^ st[20]
		bc1 = st[1] ^ st[6] ^ st[11] ^ st[16] ^ st[21]
		bc2 = st[2] ^ st[7] ^ st[12] ^ st[17] ^ st[22]
		bc3 = st[3] ^ st[8] ^ st[13] ^ st[18] ^ st[23]
		bc4 = st[4] ^ st[9] ^ st[14] ^ st[19] ^ st[24]

		t = bc4 ^ bits.RotateLeft64(bc1, 1)
		st[0] ^= t
		st[5] ^= t
		st[10] ^= t
		st[15] ^= t
		st[20] ^= t

		t = bc0 ^ bits.RotateLeft64(bc2, 1)
		st[1] ^= t
		st[6] ^= t
		st[11] ^= t
		st[16] ^= t
		st[21] ^= t

		t = bc1 ^ bits.RotateLeft64(bc3, 1)
		st[2] ^= t
		st[7] ^= t
		st[12] ^= t
		st[17] ^= t
		st[22] ^= t

		t = bc2 ^ bits.RotateLeft64(bc4, 1)
		st[3] ^= t
		st[8] ^= t
		st[13] ^= t
		st[18] ^= t
		st[23] ^= t

		t = bc3 ^ bits.RotateLeft64(bc0, 1)
		st[4] ^= t
		st[9] ^= t
		st[14] ^= t
		st[19] ^= t
		st[24] ^= t

		// rho + pi (literal indices)
		t = st[1]
		st[1] = bits.RotateLeft64(st[6], 44)
		st[6] = bits.RotateLeft64(st[9], 20)
		st[9] = bits.RotateLeft64(st[22], 61)
		st[22] = bits.RotateLeft64(st[14], 39)
		st[14] = bits.RotateLeft64(st[20], 18)
		st[20] = bits.RotateLeft64(st[2], 62)
		st[2] = bits.RotateLeft64(st[12], 43)
		st[12] = bits.RotateLeft64(st[13], 25)
		st[13] = bits.RotateLeft64(st[19], 8)
		st[19] = bits.RotateLeft64(st[23], 56)
		st[23] = bits.RotateLeft64(st[15], 41)
		st[15] = bits.RotateLeft64(st[4], 27)
		st[4] = bits.RotateLeft64(st[24], 14)
		st[24] = bits.RotateLeft64(st[21], 2)
		st[21] = bits.RotateLeft64(st[8], 55)
		st[8] = bits.RotateLeft64(st[16], 45)
		st[16] = bits.RotateLeft64(st[5], 36)
		st[5] = bits.RotateLeft64(st[3], 28)
		st[3] = bits.RotateLeft64(st[18], 21)
		st[18] = bits.RotateLeft64(st[17], 15)
		st[17] = bits.RotateLeft64(st[11], 10)
		st[11] = bits.RotateLeft64(st[7], 6)
		st[7] = bits.RotateLeft64(st[10], 3)
		st[10] = bits.RotateLeft64(t, 1)

		// chi
		a0, a1, a2, a3, a4 = st[0], st[1], st[2], st[3], st[4]
		st[0] = a0 ^ (^a1 & a2)
		st[1] = a1 ^ (^a2 & a3)
		st[2] = a2 ^ (^a3 & a4)
		st[3] = a3 ^ (^a4 & a0)
		st[4] = a4 ^ (^a0 & a1)

		a0, a1, a2, a3, a4 = st[5], st[6], st[7], st[8], st[9]
		st[5] = a0 ^ (^a1 & a2)
		st[6] = a1 ^ (^a2 & a3)
		st[7] = a2 ^ (^a3 & a4)
		st[8] = a3 ^ (^a4 & a0)
		st[9] = a4 ^ (^a0 & a1)

		a0, a1, a2, a3, a4 = st[10], st[11], st[12], st[13], st[14]
		st[10] = a0 ^ (^a1 & a2)
		st[11] = a1 ^ (^a2 & a3)
		st[12] = a2 ^ (^a3 & a4)
		st[13] = a3 ^ (^a4 & a0)
		st[14] = a4 ^ (^a0 & a1)

		a0, a1, a2, a3, a4 = st[15], st[16], st[17], st[18], st[19]
		st[15] = a0 ^ (^a1 & a2)
		st[16] = a1 ^ (^a2 & a3)
		st[17] = a2 ^ (^a3 & a4)
		st[18] = a3 ^ (^a4 & a0)
		st[19] = a4 ^ (^a0 & a1)

		a0, a1, a2, a3, a4 = st[20], st[21], st[22], st[23], st[24]
		st[20] = a0 ^ (^a1 & a2)
		st[21] = a1 ^ (^a2 & a3)
		st[22] = a2 ^ (^a3 & a4)
		st[23] = a3 ^ (^a4 & a0)
		st[24] = a4 ^ (^a0 & a1)

		// iota
		st[0] ^= roundConstants[r]
	}
}

// AbsorbSingleBlock returns the state that holds msg (len <= MaxSingleBlock)
// with the legacy Keccak padding applied (0x01 at len(msg), 0x80 at byte
// Rate-1), ready for F1600. It is the preimage layout the kernels receive.
func AbsorbSingleBlock(msg []byte) ([25]uint64, error) {
	var st [25]uint64

	if len(msg) > MaxSingleBlock {
		return st, fmt.Errorf("message of %d bytes exceeds single block limit %d", len(msg), MaxSingleBlock)
	}

	var block [Rate]byte
	copy(block[:], msg)
	block[len(msg)] ^= 0x01
	block[Rate-1] ^= 0x80

	for i := 0; i < Rate/8; i++ {
		st[i] = binary.LittleEndian.Uint64(block[i*8:])
	}

	return st, nil
}

// Sum256SingleBlock computes Keccak-256 of a message of at most
// MaxSingleBlock bytes. It panics on longer input (callers construct fixed
// size preimages).
func Sum256SingleBlock(msg []byte) [32]byte {
	st, err := AbsorbSingleBlock(msg)
	if err != nil {
		panic(err)
	}

	F1600(&st)

	return Digest32(&st)
}

// Digest32 extracts the 32-byte digest (lanes 0..3) from a permuted state.
func Digest32(st *[25]uint64) [32]byte {
	var out [32]byte
	binary.LittleEndian.PutUint64(out[0:], st[0])
	binary.LittleEndian.PutUint64(out[8:], st[1])
	binary.LittleEndian.PutUint64(out[16:], st[2])
	binary.LittleEndian.PutUint64(out[24:], st[3])

	return out
}

// Digest20 extracts digest bytes 12..31, i.e. the Ethereum address.
func Digest20(st *[25]uint64) [20]byte {
	var out [20]byte
	binary.LittleEndian.PutUint32(out[0:], uint32(st[1]>>32))
	binary.LittleEndian.PutUint64(out[4:], st[2])
	binary.LittleEndian.PutUint64(out[12:], st[3])

	return out
}

// SetBytes overwrites the bytes at byte offset off of the lane-encoded state
// with b, crossing lane boundaries as needed. off+len(b) must not exceed the
// state size (200 bytes).
func SetBytes(lanes *[25]uint64, off int, b []byte) {
	if off < 0 || off+len(b) > 200 {
		panic(fmt.Sprintf("keccak.SetBytes: range [%d,%d) outside state", off, off+len(b)))
	}

	for i, v := range b {
		pos := off + i
		shift := uint(8 * (pos % 8))
		lanes[pos/8] = (lanes[pos/8] &^ (uint64(0xff) << shift)) | uint64(v)<<shift
	}
}

// SetBytesBE overwrites the 8 bytes at byte offset off with v in big-endian
// order (the counter encoding used in CREATE2 salts).
func SetBytesBE(lanes *[25]uint64, off int, v uint64) {
	var b [8]byte
	binary.BigEndian.PutUint64(b[:], v)
	SetBytes(lanes, off, b[:])
}

// GetBytes reads n bytes at byte offset off from the lane-encoded state.
func GetBytes(lanes *[25]uint64, off, n int) []byte {
	if off < 0 || off+n > 200 {
		panic(fmt.Sprintf("keccak.GetBytes: range [%d,%d) outside state", off, off+n))
	}

	out := make([]byte, n)
	for i := range out {
		pos := off + i
		out[i] = byte(lanes[pos/8] >> (8 * (pos % 8)))
	}

	return out
}
