// Package search defines the host/kernel contract shared by every mining
// backend (the Spec with mode constants and target patterns, the Hit
// returned by devices and the device-side hit buffer layout) and the Engine
// that drives devices over the 64-bit counter space.
package search

import (
	"encoding/binary"
	"errors"
	"fmt"

	"github.com/pk910/evm-mine/internal/pattern"
)

// Mode selects the per-candidate address function.
type Mode uint8

const (
	// ModeNick varies the signature s of a legacy deployment transaction;
	// candidate k uses s = s_base + k and the public key Q_base + k*D.
	ModeNick Mode = 1
	// ModeCreate2 varies an 8-byte big-endian counter inside a CREATE2 salt.
	ModeCreate2 Mode = 2
)

// String returns the mode name used on the CLI and in logs.
func (m Mode) String() string {
	switch m {
	case ModeNick:
		return "nick"
	case ModeCreate2:
		return "create2"
	default:
		return fmt.Sprintf("mode(%d)", uint8(m))
	}
}

// Constant layouts shared with the kernels.
const (
	// NickQBaseBytes is the size of the base public key: X(32) || Y(32), each
	// a little-endian field element (4 x u64, least significant limb first).
	NickQBaseBytes = 64
	// NickCombWindows / NickCombEntries describe the comb table for D: one
	// window per byte of the 64-bit counter, 256 digits per window, each
	// entry X(32) || Y(32) little-endian; digit 0 is all zeros (infinity).
	NickCombWindows    = 8
	NickCombEntries    = 256
	NickCombEntryBytes = 64
	// NickTableBytes is the comb table size: 8 * 256 * 64 = 128 KiB.
	NickTableBytes = NickCombWindows * NickCombEntries * NickCombEntryBytes

	// Create2Lanes is the number of 64-bit keccak lanes a single-block
	// preimage occupies (rate 136 bytes).
	Create2Lanes = 17
	// Create2CounterOffset is the byte offset of the 8-byte big-endian counter
	// inside the plain CREATE2 preimage: 0xff(1) || factory(20) || salt[0:24].
	Create2CounterOffset = 45
	// Create2SaltOffset is the byte offset of the 32-byte salt in the CREATE2
	// preimage (where a guarded salt digest is written).
	Create2SaltOffset = 21

	// HitSlots is the number of result slots in the device hit buffer.
	HitSlots = 32
	// HitSlotBytes is the size of one slot: counter u64 LE || address(20) || pad(4).
	HitSlotBytes = 32
	// HitHeaderBytes holds the u32 LE hit count followed by 4 padding bytes.
	HitHeaderBytes = 8
	// HitBufferBytes is the total hit buffer size uploaded to a device.
	HitBufferBytes = HitHeaderBytes + HitSlots*HitSlotBytes
)

// NickConstants are the per-run constants of Nick mode.
type NickConstants struct {
	QBase  [NickQBaseBytes]byte
	DTable []byte // NickTableBytes
}

// GuardStage describes the optional first keccak stage of a guarded CREATE2
// salt (CreateX): the counter is patched into Lanes at CounterOffset, the
// 32-byte digest replaces the salt in the second stage.
type GuardStage struct {
	Lanes         [Create2Lanes]uint64
	CounterOffset int
}

// Create2Constants are the per-run constants of CREATE2 mode. Lanes hold the
// padded 85-byte CREATE2 preimage (salt slot zeroed when Guard is set).
type Create2Constants struct {
	Lanes [Create2Lanes]uint64
	Guard *GuardStage
}

// Spec is everything a device needs to mine one job.
type Spec struct {
	Mode    Mode
	Nick    *NickConstants
	Create2 *Create2Constants
	// Full is the pattern that terminates the search.
	Full pattern.Pattern
	// Report is the looser pattern for near misses; the engine tightens it as
	// better candidates are found and passes the current value to Worker.Run.
	// It always covers Full. Kernels only ever see Report (as a LaneMask);
	// exact matching against Full and scoring happen on the host.
	Report pattern.Pattern
}

// Validate checks that the constants required by Mode are present.
func (s *Spec) Validate() error {
	if s == nil {
		return errors.New("nil spec")
	}

	switch s.Mode {
	case ModeNick:
		if s.Nick == nil {
			return errors.New("nick mode requires Nick constants")
		}

		if len(s.Nick.DTable) != NickTableBytes {
			return fmt.Errorf("nick comb table must be %d bytes, got %d", NickTableBytes, len(s.Nick.DTable))
		}
	case ModeCreate2:
		if s.Create2 == nil {
			return errors.New("create2 mode requires Create2 constants")
		}

		if g := s.Create2.Guard; g != nil && (g.CounterOffset < 0 || g.CounterOffset+8 > 136) {
			return fmt.Errorf("guard counter offset %d out of range", g.CounterOffset)
		}
	default:
		return fmt.Errorf("unknown mode %d", s.Mode)
	}

	if s.Full.IsZero() {
		return errors.New("full pattern constrains nothing")
	}

	return nil
}

// LaneMask is the kernel-side form of a pattern. The 20-byte address is
// bytes 12..31 of the keccak-256 output, i.e. the upper four bytes of keccak
// lane 1 and all of lanes 2 and 3 (64-bit little-endian lanes). A candidate
// matches when ((lane[1+i] ^ Value[i]) & Mask[i]) == 0 for i in 0..2, so a
// kernel never has to serialize the address: it tests three 64-bit words of
// its keccak state and only writes a hit for the rare matches. Precise
// matching and scoring happen on the host.
type LaneMask struct {
	Mask  [3]uint64
	Value [3]uint64
}

// LaneMaskBytes is the size of the kernel argument buffer produced by Bytes:
// Mask[0..2] then Value[0..2], each little-endian u64.
const LaneMaskBytes = 48

// LaneMaskOf converts a byte pattern into its lane form.
func LaneMaskOf(p pattern.Pattern) LaneMask {
	var l LaneMask
	l.Mask = LanesFromAddress(p.Mask)
	l.Value = LanesFromAddress(p.Value)

	return l
}

// Bytes serializes the lane mask for upload to a device.
func (l LaneMask) Bytes() [LaneMaskBytes]byte {
	var out [LaneMaskBytes]byte
	for i := 0; i < 3; i++ {
		binary.LittleEndian.PutUint64(out[i*8:], l.Mask[i])
		binary.LittleEndian.PutUint64(out[24+i*8:], l.Value[i])
	}

	return out
}

// Matches tests keccak lanes 1..3 (as returned by the final permutation)
// against the mask; this is the exact filter the kernels implement.
func (l LaneMask) Matches(lane1, lane2, lane3 uint64) bool {
	return ((lane1^l.Value[0])&l.Mask[0])|((lane2^l.Value[1])&l.Mask[1])|((lane3^l.Value[2])&l.Mask[2]) == 0
}

// LanesFromAddress places a 20-byte address (or mask) where it sits in the
// keccak output lanes 1..3: address byte j is output byte 12+j, which is
// lane (12+j)/8 at bit position 8*((12+j)%8).
func LanesFromAddress(addr [20]byte) [3]uint64 {
	var out [3]uint64
	for j := 0; j < 20; j++ {
		pos := 12 + j
		out[pos/8-1] |= uint64(addr[j]) << (8 * (pos % 8))
	}

	return out
}

// AddressFromLanes extracts the address from keccak output lanes 1..3.
func AddressFromLanes(lane1, lane2, lane3 uint64) [20]byte {
	lanes := [3]uint64{lane1, lane2, lane3}

	var addr [20]byte
	for j := 0; j < 20; j++ {
		pos := 12 + j
		addr[j] = byte(lanes[pos/8-1] >> (8 * (pos % 8)))
	}

	return addr
}

// Hit is a candidate reported by a device. Counter is the 64-bit candidate
// index; Address is the 20-byte address the device computed for it. The
// engine re-derives the address on the host before trusting it.
type Hit struct {
	Counter uint64
	Address [20]byte
}

// DecodeHits parses a device hit buffer (HitBufferBytes). It returns the
// recorded hits and whether the device saw more matches than it could store.
func DecodeHits(buf []byte) ([]Hit, bool, error) {
	if len(buf) < HitBufferBytes {
		return nil, false, fmt.Errorf("hit buffer too small: %d < %d", len(buf), HitBufferBytes)
	}

	count := binary.LittleEndian.Uint32(buf[0:4])
	overflow := count > HitSlots
	n := min(int(count), HitSlots)

	hits := make([]Hit, 0, n)
	for i := 0; i < n; i++ {
		slot := buf[HitHeaderBytes+i*HitSlotBytes:]

		var h Hit
		h.Counter = binary.LittleEndian.Uint64(slot[0:8])
		copy(h.Address[:], slot[8:28])
		hits = append(hits, h)
	}

	return hits, overflow, nil
}

// EncodeHits is the inverse of DecodeHits (used by the CPU backend and tests).
func EncodeHits(hits []Hit, overflowCount uint32) []byte {
	buf := make([]byte, HitBufferBytes)
	count := uint32(len(hits)) + overflowCount
	binary.LittleEndian.PutUint32(buf[0:4], count)

	for i, h := range hits {
		if i >= HitSlots {
			break
		}

		slot := buf[HitHeaderBytes+i*HitSlotBytes:]
		binary.LittleEndian.PutUint64(slot[0:8], h.Counter)
		copy(slot[8:28], h.Address[:])
	}

	return buf
}

// MaxCounter is the last usable counter; chunks never cross 2^64.
const MaxCounter = ^uint64(0)

// ClampChunk limits count so that start+count does not overflow.
func ClampChunk(start, count uint64) uint64 {
	if count == 0 {
		return 0
	}

	if start > MaxCounter-count+1 {
		return MaxCounter - start + 1
	}

	return count
}
