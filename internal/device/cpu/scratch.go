package cpu

import (
	"github.com/pk910/evm-mine/internal/cpukernel"
	"github.com/pk910/evm-mine/internal/search"
	"github.com/pk910/evm-mine/internal/secp"
)

// runLen is the number of consecutive candidates one batched inversion
// covers in nick mode (comb window 0 holds i*D for i < 256).
const runLen = 256

// threadScratch is the per-goroutine working memory; it is allocated once at
// Open so the hot loops never allocate.
type threadScratch struct {
	deltas  [runLen]secp.FE
	scratch [runLen]secp.FE
	hits    []search.Hit

	// working memory of the vectorised CREATE2 kernel; nil when the job
	// does not use it
	kernelParams  *cpukernel.Params
	kernelScratch *cpukernel.Scratch
	kernelBatches []uint64
}

func newThreadScratch() *threadScratch {
	return &threadScratch{hits: make([]search.Hit, 0, 64)}
}

// enableKernel gives the thread what it needs to run the vectorised kernel
// on work units of at most unit counters.
func (ts *threadScratch) enableKernel(c *create2State, unit uint64) error {
	p, err := newKernelParams(c)
	if err != nil {
		return err
	}

	ts.kernelParams = p
	ts.kernelScratch = cpukernel.NewScratch()
	ts.kernelBatches = make([]uint64, unit/cpukernel.BatchSize)

	return nil
}
