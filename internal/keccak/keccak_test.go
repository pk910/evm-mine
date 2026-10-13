package keccak

import (
	"crypto/rand"
	"encoding/binary"
	"testing"

	"github.com/ethereum/go-ethereum/crypto"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// reference is go-ethereum's legacy Keccak-256 (the ground truth for
// Ethereum hashing, distinct from NIST SHA3-256).
func reference(msg []byte) [32]byte {
	var out [32]byte
	copy(out[:], crypto.Keccak256(msg))

	return out
}

func TestSum256SingleBlockVsReference(t *testing.T) {
	for n := 0; n <= MaxSingleBlock; n++ {
		msg := make([]byte, n)
		_, err := rand.Read(msg)
		require.NoError(t, err)

		assert.Equal(t, reference(msg), Sum256SingleBlock(msg), "len=%d", n)
	}

	// well known vector: keccak256("") = c5d2...
	empty := Sum256SingleBlock(nil)
	assert.Equal(t, byte(0xc5), empty[0])
	assert.Equal(t, byte(0xd2), empty[1])
	assert.Equal(t, byte(0x70), empty[31])
}

func TestAbsorbTooLong(t *testing.T) {
	_, err := AbsorbSingleBlock(make([]byte, Rate))
	require.Error(t, err)
	assert.Panics(t, func() { Sum256SingleBlock(make([]byte, Rate)) })
}

func TestDigest20MatchesDigest32(t *testing.T) {
	msg := []byte("evm-mine")
	st, err := AbsorbSingleBlock(msg)
	require.NoError(t, err)
	F1600(&st)

	d32 := Digest32(&st)
	d20 := Digest20(&st)
	assert.Equal(t, d32[12:], d20[:])
}

func TestSetBytesRoundTrip(t *testing.T) {
	for iter := 0; iter < 200; iter++ {
		var st [25]uint64
		for i := range st {
			var b [8]byte
			_, err := rand.Read(b[:])
			require.NoError(t, err)
			st[i] = binary.LittleEndian.Uint64(b[:])
		}

		var lenb [1]byte
		_, err := rand.Read(lenb[:])
		require.NoError(t, err)
		n := int(lenb[0])%40 + 1

		var offb [1]byte
		_, err = rand.Read(offb[:])
		require.NoError(t, err)
		off := int(offb[0]) % (200 - n + 1)

		payload := make([]byte, n)
		_, err = rand.Read(payload)
		require.NoError(t, err)

		before := GetBytes(&st, 0, 200)
		SetBytes(&st, off, payload)
		after := GetBytes(&st, 0, 200)

		assert.Equal(t, payload, after[off:off+n])
		assert.Equal(t, before[:off], after[:off])
		assert.Equal(t, before[off+n:], after[off+n:])
	}
}

func TestSetBytesBEStraddlesLanes(t *testing.T) {
	var st [25]uint64
	for i := range st {
		st[i] = ^uint64(0)
	}

	// Offset 45 is the CREATE2 counter position: bytes 45..52 cross lanes 5 and 6.
	SetBytesBE(&st, 45, 0x0102030405060708)
	got := GetBytes(&st, 45, 8)
	assert.Equal(t, []byte{1, 2, 3, 4, 5, 6, 7, 8}, got)
	assert.Equal(t, []byte{0xff}, GetBytes(&st, 44, 1))
	assert.Equal(t, []byte{0xff}, GetBytes(&st, 53, 1))

	// Must match the explicit lane arithmetic the predecessor kernel used.
	var ref [25]uint64
	for i := range ref {
		ref[i] = ^uint64(0)
	}

	ref[5] &^= uint64(0xffffff) << 40
	ref[6] &^= uint64(0xffffffffff)
	ref[5] |= uint64(1)<<40 | uint64(2)<<48 | uint64(3)<<56
	ref[6] |= uint64(4) | uint64(5)<<8 | uint64(6)<<16 | uint64(7)<<24 | uint64(8)<<32
	assert.Equal(t, ref, st)

	assert.Panics(t, func() { SetBytes(&st, 199, []byte{1, 2}) })
}

func TestLaneLayoutMatchesSpec(t *testing.T) {
	msg := make([]byte, 85)
	_, err := rand.Read(msg)
	require.NoError(t, err)

	st, err := AbsorbSingleBlock(msg)
	require.NoError(t, err)

	// Padding: 0x01 at byte 85 (lane 10, byte 5), 0x80 at byte 135 (lane 16, byte 7).
	assert.Equal(t, uint64(0x01)<<40, st[10]&(uint64(0xff)<<40))
	assert.Equal(t, uint64(0x80)<<56, st[16]&(uint64(0xff)<<56))
	assert.Equal(t, msg, GetBytes(&st, 0, 85))
}

func BenchmarkF1600(b *testing.B) {
	var st [25]uint64
	st[0] = 1

	b.ReportAllocs()
	b.ResetTimer()

	for i := 0; i < b.N; i++ {
		F1600(&st)
	}
}

func BenchmarkSum256SingleBlock85(b *testing.B) {
	msg := make([]byte, 85)

	b.ReportAllocs()
	b.ResetTimer()

	for i := 0; i < b.N; i++ {
		_ = Sum256SingleBlock(msg)
	}
}
