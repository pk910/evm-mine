// Package cpukernel exposes the vectorised CPU mining kernels: assembly that
// permutes 8 single-block keccak candidates at a time and tests them against
// a lane mask without leaving the vector registers.
//
// The kernels live in kernels/cpu and are built into a static library
// (lib/<os>_<arch>) that is linked through cgo, so they are only available
// in cgo builds for the platforms a library exists for. Everywhere else
// Available reports false and the caller keeps its scalar path. Calls do not
// go through cgo: a Go assembly wrapper calls the kernel directly.
package cpukernel

import (
	"fmt"
	"unsafe"
)

const (
	// BatchSize is the number of consecutive counters every kernel hashes
	// per batch.
	BatchSize = 8
	// BlockLanes is the number of lanes a kernel absorbs (rate 136).
	BlockLanes = 17

	// scratchSize and scratchAlign mirror EM_S_SIZE in kernels/cpu/params.h.
	scratchSize  = 8192
	scratchAlign = 64
)

// Params is the argument block of a kernel (struct evmmine_params in
// kernels/cpu/params.h; the field order and sizes are the ABI).
type Params struct {
	// Lanes is the padded block as little-endian lanes with the counter
	// bytes zero. The last entry must stay zero.
	Lanes [BlockLanes + 1]uint64
	// Mask and Value select candidates: one passes when
	// ((digest lane 1+i ^ Value[i]) & Mask[i]) == 0 for i in 0..2.
	Mask  [3]uint64
	Value [3]uint64

	ctrLane uint64
	ctrShl  uint64
	ctrShr  uint64
}

// SetCounterOffset sets the byte offset in the block at which the 8-byte
// big-endian counter is written. The counter must lie inside the rate.
func (p *Params) SetCounterOffset(byteOffset int) error {
	if byteOffset < 0 || byteOffset+8 > BlockLanes*8 {
		return fmt.Errorf("counter offset %d outside the %d-byte block", byteOffset, BlockLanes*8)
	}

	p.ctrLane = uint64(byteOffset / 8)
	p.ctrShl = uint64(8 * (byteOffset % 8))
	p.ctrShr = 64 - p.ctrShl

	return nil
}

// Scratch is the working memory of one kernel call. It is not safe for
// concurrent use: every goroutine needs its own.
type Scratch struct {
	buf []byte
	ptr unsafe.Pointer
}

// NewScratch allocates kernel working memory with the alignment the
// kernels require.
func NewScratch() *Scratch {
	buf := make([]byte, scratchSize+scratchAlign)
	off := 0

	// The address is only used to find the first aligned byte of buf.
	if rem := int(uintptr(unsafe.Pointer(&buf[0])) % scratchAlign); rem != 0 { //nolint:gosec // G103: alignment
		off = scratchAlign - rem
	}

	return &Scratch{buf: buf, ptr: unsafe.Pointer(&buf[off])} //nolint:gosec // G103: pointer into buf, which the struct keeps alive
}

// Available reports whether a kernel can run on this CPU in this build.
func Available() bool {
	return active != nil
}

// Name returns the name of the kernel Mine runs, or "" if there is none.
func Name() string {
	if active == nil {
		return ""
	}

	return active.name
}

// Kernels returns the names of the kernels this CPU can run, best first.
func Kernels() []string {
	names := make([]string, 0, len(usable))
	for _, k := range usable {
		names = append(names, k.name)
	}

	return names
}

// Use selects the kernel Mine runs by name; "" restores the default and
// "none" disables the kernels. It must not be called while Mine runs.
func Use(name string) error {
	switch name {
	case "":
		active = nil
		if len(usable) > 0 {
			active = usable[0]
		}

		return nil
	case "none":
		active = nil

		return nil
	}

	for _, k := range usable {
		if k.name == name {
			active = k

			return nil
		}
	}

	return fmt.Errorf("cpu kernel %q is not available (have %v)", name, Kernels())
}

// Mine hashes len(batches) batches of BatchSize consecutive counters
// starting at base and returns how many of them contain at least one
// candidate that passes the mask; the first counter of each such batch is
// written to the front of batches. The caller re-checks the BatchSize
// candidates of a reported batch to find the exact ones.
//
// It panics if no kernel is available.
func Mine(p *Params, s *Scratch, base uint64, batches []uint64) int {
	if len(batches) == 0 {
		return 0
	}

	return int(active.fn(p, base, uint64(len(batches)), &batches[0], s.ptr))
}

// kernelFunc is the signature of the assembly wrappers.
type kernelFunc func(p *Params, base, nbatch uint64, hits *uint64, scratch unsafe.Pointer) uint64

type kernel struct {
	name string
	fn   kernelFunc
}

var (
	// usable lists the kernels this CPU can run, best first.
	usable []*kernel
	// active is the kernel Mine calls.
	active *kernel
)
