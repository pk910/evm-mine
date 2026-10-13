package cpu

import (
	"fmt"

	"github.com/pk910/evm-mine/internal/keccak"
	"github.com/pk910/evm-mine/internal/search"
	"github.com/pk910/evm-mine/internal/secp"
)

// nickState holds the decoded per-job constants: the comb table for D
// (table[w][b] = (b << 8w) * D) and the base public key Q_base.
type nickState struct {
	table [search.NickCombWindows][search.NickCombEntries]secp.Affine
	qbase secp.Affine
}

func newNickState(c *search.NickConstants) (*nickState, error) {
	if c == nil || len(c.DTable) != search.NickTableBytes {
		return nil, fmt.Errorf("nick constants: table must be %d bytes", search.NickTableBytes)
	}

	st := &nickState{}
	st.qbase.X = secp.FEFromLE32(c.QBase[0:32])
	st.qbase.Y = secp.FEFromLE32(c.QBase[32:64])

	for w := 0; w < search.NickCombWindows; w++ {
		for b := 0; b < search.NickCombEntries; b++ {
			off := (w*search.NickCombEntries + b) * search.NickCombEntryBytes
			st.table[w][b].X = secp.FEFromLE32(c.DTable[off : off+32])
			st.table[w][b].Y = secp.FEFromLE32(c.DTable[off+32 : off+64])
		}
	}

	return st, nil
}

// pointForCounter computes Q_base + k*D in affine coordinates via the comb
// table, exactly like the kernels (one field inversion).
func (st *nickState) pointForCounter(k uint64) secp.Affine {
	acc := secp.Infinity()

	for w := 0; w < search.NickCombWindows; w++ {
		b := (k >> (8 * uint(w))) & 0xff
		if b == 0 {
			continue
		}

		acc.AddMixed(&acc, &st.table[w][b])
	}

	acc.AddMixed(&acc, &st.qbase)

	return acc.ToAffine()
}

// mineNick processes counters [base, base+n) in runs of runLen candidates.
// Each run computes P0 = Q_base + base*D once and derives the following
// candidates P0 + i*D with one affine addition each, all inversions folded
// into a single BatchInverse.
func mineNick(st *nickState, ts *threadScratch, base, n uint64, lm *search.LaneMask) {
	for n > 0 {
		run := uint64(min(uint64(runLen), n))
		nickRun(st, ts, base, int(run), lm)
		base += run
		n -= run
	}
}

func nickRun(st *nickState, ts *threadScratch, base uint64, n int, lm *search.LaneMask) {
	p0 := st.pointForCounter(base)

	m := n - 1
	for i := 0; i < m; i++ {
		ts.deltas[i].Sub(&st.table[0][i+1].X, &p0.X)
	}

	secp.BatchInverse(ts.deltas[:m], ts.scratch[:m])

	if hashNick(&p0, lm) {
		ts.hits = append(ts.hits, search.Hit{Counter: base, Address: nickAddress(&p0)})
	}

	for i := 0; i < m; i++ {
		pt := secp.AffineAddWithInverse(&p0, &st.table[0][i+1], &ts.deltas[i])
		if hashNick(&pt, lm) {
			ts.hits = append(ts.hits, search.Hit{Counter: base + uint64(i+1), Address: nickAddress(&pt)})
		}
	}
}

// nickLanes runs both keccak hashes for a public key and returns the final
// state (address = lanes 1..3).
func nickLanes(pt *secp.Affine) [25]uint64 {
	var st [25]uint64

	lanes := pt.KeccakLanes()
	copy(st[:8], lanes[:])
	st[8] = 0x01
	st[16] = 0x80 << 56

	keccak.F1600(&st)

	// RLP preimage of [sender, 0]: 0xd6 0x94 || sender(20) || 0x80 (23 bytes),
	// padded with 0x01 at byte 23 and 0x80 at byte 135. The sender is output
	// bytes 12..31: lane 1 bits 32..63, lane 2, lane 3.
	s1, s2, s3 := st[1], st[2], st[3]

	var rlp [25]uint64
	rlp[0] = 0xd6 | 0x94<<8 | ((s1 >> 16) & 0x0000ffffffff0000) | (s2&0xffff)<<48
	rlp[1] = (s2 >> 16) | (s3&0xffff)<<48
	rlp[2] = (s3 >> 16) | 0x80<<48 | 0x01<<56
	rlp[16] = 0x80 << 56

	keccak.F1600(&rlp)

	return rlp
}

func hashNick(pt *secp.Affine, lm *search.LaneMask) bool {
	st := nickLanes(pt)

	return lm.Matches(st[1], st[2], st[3])
}

func nickAddress(pt *secp.Affine) [20]byte {
	st := nickLanes(pt)

	return search.AddressFromLanes(st[1], st[2], st[3])
}
