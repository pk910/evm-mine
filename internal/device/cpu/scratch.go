package cpu

import (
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
}

func newThreadScratch() *threadScratch {
	return &threadScratch{hits: make([]search.Hit, 0, 64)}
}
