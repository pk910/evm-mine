package search

import (
	"encoding/binary"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/pk910/evm-mine/internal/pattern"
)

func TestHitsRoundTrip(t *testing.T) {
	hits := make([]Hit, 0, 5)
	for i := 0; i < 5; i++ {
		var h Hit
		h.Counter = uint64(i) * 0x0101010101010101
		h.Address[0] = byte(i)
		h.Address[19] = 0xff
		hits = append(hits, h)
	}

	buf := EncodeHits(hits, 0)
	require.Len(t, buf, HitBufferBytes)

	got, overflow, err := DecodeHits(buf)
	require.NoError(t, err)
	assert.False(t, overflow)
	assert.Equal(t, hits, got)

	buf = EncodeHits(hits, 100)
	got, overflow, err = DecodeHits(buf)
	require.NoError(t, err)
	assert.True(t, overflow)
	assert.Len(t, got, HitSlots)
	assert.Equal(t, hits, got[:5])

	_, _, err = DecodeHits(buf[:10])
	require.Error(t, err)
}

func TestLaneMask(t *testing.T) {
	target, err := pattern.Parse("0x0000", "0x8282", "")
	require.NoError(t, err)

	p := target.Compile()
	l := LaneMaskOf(p)

	// Address bytes 0..1 are keccak output bytes 12..13: lane 1, bits 32..47.
	assert.Equal(t, uint64(0x0000ffff00000000), l.Mask[0])
	assert.Equal(t, uint64(0), l.Mask[1])
	assert.Equal(t, uint64(0xffff000000000000), l.Mask[2])
	assert.Equal(t, uint64(0x8282000000000000), l.Value[2])

	var addr [20]byte
	for i := range addr {
		addr[i] = byte(i*7 + 1)
	}

	lanes := LanesFromAddress(addr)
	assert.Equal(t, addr, AddressFromLanes(lanes[0], lanes[1], lanes[2]))

	match := addr
	match[0], match[1], match[18], match[19] = 0, 0, 0x82, 0x82
	ml := LanesFromAddress(match)
	assert.True(t, l.Matches(ml[0], ml[1], ml[2]))
	assert.Equal(t, p.Matches(match), l.Matches(ml[0], ml[1], ml[2]))

	miss := match
	miss[19] = 0x83
	nl := LanesFromAddress(miss)
	assert.False(t, l.Matches(nl[0], nl[1], nl[2]))

	b := l.Bytes()
	assert.Equal(t, uint64(0x0000ffff00000000), binary.LittleEndian.Uint64(b[0:8]))
	assert.Equal(t, uint64(0x8282000000000000), binary.LittleEndian.Uint64(b[40:48]))
}

func TestClampChunk(t *testing.T) {
	assert.Equal(t, uint64(100), ClampChunk(0, 100))
	assert.Equal(t, uint64(1), ClampChunk(MaxCounter, 100))
	assert.Equal(t, uint64(100), ClampChunk(MaxCounter-99, 100))
	assert.Equal(t, uint64(0), ClampChunk(5, 0))
}

func TestSpecValidate(t *testing.T) {
	target, err := pattern.Parse("0x00", "", "")
	require.NoError(t, err)

	var nilSpec *Spec
	require.Error(t, nilSpec.Validate())

	s := &Spec{Mode: ModeNick, Full: target.Compile()}
	require.Error(t, s.Validate())

	s.Nick = &NickConstants{DTable: make([]byte, NickTableBytes)}
	require.NoError(t, s.Validate())

	s = &Spec{Mode: ModeCreate2, Full: target.Compile(), Create2: &Create2Constants{}}
	require.NoError(t, s.Validate())

	s.Create2.Guard = &GuardStage{CounterOffset: 135}
	require.Error(t, s.Validate())

	s.Create2.Guard.CounterOffset = 24
	require.NoError(t, s.Validate())

	s.Full = pattern.Pattern{}
	require.Error(t, s.Validate())

	assert.Equal(t, "nick", ModeNick.String())
	assert.Equal(t, "create2", ModeCreate2.String())
}
