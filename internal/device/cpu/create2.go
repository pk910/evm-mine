package cpu

import (
	"math/bits"

	"github.com/pk910/evm-mine/internal/cpukernel"
	"github.com/pk910/evm-mine/internal/keccak"
	"github.com/pk910/evm-mine/internal/search"
)

// lanePatch describes where an 8-byte big-endian value lands inside the
// lane-encoded keccak state: lane index and bit shift of its first byte. A
// value whose bytes straddle two lanes spills into lane+1.
type lanePatch struct {
	lane  int
	shift uint
}

func newLanePatch(byteOffset int) lanePatch {
	return lanePatch{lane: byteOffset / 8, shift: uint(8 * (byteOffset % 8))}
}

// orBE ORs the big-endian encoding of v into the state at the patch
// position; the target bytes must be zero in the base state.
func (p lanePatch) orBE(st *[25]uint64, v uint64) {
	le := bits.ReverseBytes64(v)
	st[p.lane] |= le << p.shift

	if p.shift != 0 {
		st[p.lane+1] |= le >> (64 - p.shift)
	}
}

// create2State holds the per-job constants for CREATE2 mining: the padded
// preimage lanes and, for guarded (CreateX) salts, the guard-stage lanes.
type create2State struct {
	lanes   [25]uint64
	counter lanePatch

	guard      bool
	guardLanes [25]uint64
	guardCtr   lanePatch

	// kernel is set when the vectorised kernel (internal/cpukernel) mines
	// this job: it hashes one block per candidate, so guarded salts, which
	// take two dependent hashes, stay on the scalar code.
	kernel bool
}

func newCreate2State(c *search.Create2Constants) *create2State {
	st := &create2State{counter: newLanePatch(search.Create2CounterOffset)}
	copy(st.lanes[:search.Create2Lanes], c.Lanes[:])

	if c.Guard != nil {
		st.guard = true
		copy(st.guardLanes[:search.Create2Lanes], c.Guard.Lanes[:])
		st.guardCtr = newLanePatch(c.Guard.CounterOffset)
	}

	st.kernel = !st.guard && cpukernel.Available()

	return st
}

// newKernelParams returns the kernel argument block of a job; the mask is
// filled in per run.
func newKernelParams(c *create2State) (*cpukernel.Params, error) {
	p := &cpukernel.Params{}
	copy(p.Lanes[:cpukernel.BlockLanes], c.lanes[:])

	if err := p.SetCounterOffset(search.Create2CounterOffset); err != nil {
		return nil, err
	}

	return p, nil
}

// digestShift is the bit position of the salt slot (byte 21) inside lane 2.
const digestShift = 8 * (search.Create2SaltOffset % 8)

// orDigest writes the 32-byte guard digest (four LE lanes) into bytes
// 21..52 of the preimage state; the salt slot must be zero in the base.
func orDigest(st *[25]uint64, d0, d1, d2, d3 uint64) {
	const lane = search.Create2SaltOffset / 8

	st[lane] |= d0 << digestShift
	st[lane+1] |= d0>>(64-digestShift) | d1<<digestShift
	st[lane+2] |= d1>>(64-digestShift) | d2<<digestShift
	st[lane+3] |= d2>>(64-digestShift) | d3<<digestShift
	st[lane+4] |= d3 >> (64 - digestShift)
}

// mineCreate2 processes counters [base, base+n).
func mineCreate2(c *create2State, ts *threadScratch, base, n uint64, lm *search.LaneMask) {
	if c.kernel {
		done := mineCreate2Kernel(c, ts, base, n, lm)
		base += done
		n -= done
	}

	mineCreate2Scalar(c, ts, base, n, lm)
}

// mineCreate2Kernel runs the whole batches of [base, base+n) through the
// vectorised kernel and returns how many counters that covered. The kernel
// only tells which batches hold a candidate that passes the mask; those few
// are hashed again by the scalar code, which records the hits.
func mineCreate2Kernel(c *create2State, ts *threadScratch, base, n uint64, lm *search.LaneMask) uint64 {
	nbatch := min(n/cpukernel.BatchSize, uint64(len(ts.kernelBatches)))
	if nbatch == 0 {
		return 0
	}

	ts.kernelParams.Mask = lm.Mask
	ts.kernelParams.Value = lm.Value

	found := cpukernel.Mine(ts.kernelParams, ts.kernelScratch, base, ts.kernelBatches[:nbatch])
	for _, first := range ts.kernelBatches[:found] {
		mineCreate2Scalar(c, ts, first, cpukernel.BatchSize, lm)
	}

	return nbatch * cpukernel.BatchSize
}

// mineCreate2Scalar processes counters [base, base+n) one at a time.
func mineCreate2Scalar(c *create2State, ts *threadScratch, base, n uint64, lm *search.LaneMask) {
	for i := uint64(0); i < n; i++ {
		counter := base + i

		st := c.lanes

		if c.guard {
			g := c.guardLanes
			c.guardCtr.orBE(&g, counter)
			keccak.F1600(&g)
			orDigest(&st, g[0], g[1], g[2], g[3])
		} else {
			c.counter.orBE(&st, counter)
		}

		keccak.F1600(&st)

		if lm.Matches(st[1], st[2], st[3]) {
			ts.hits = append(ts.hits, search.Hit{
				Counter: counter,
				Address: search.AddressFromLanes(st[1], st[2], st[3]),
			})
		}
	}
}
