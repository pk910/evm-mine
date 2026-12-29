// Package cpu implements the CPU mining backend. It runs the same limb-level
// secp256k1 and keccak algorithms as the GPU kernels (see internal/secp and
// internal/keccak), so besides being the fallback miner it doubles as the
// reference implementation the GPU backends are checked against.
package cpu

import (
	"context"
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/sirupsen/logrus"

	"github.com/pk910/evm-mine/internal/cpukernel"
	"github.com/pk910/evm-mine/internal/device"
	"github.com/pk910/evm-mine/internal/pattern"
	"github.com/pk910/evm-mine/internal/search"
)

const (
	// workUnit is the number of consecutive counters a thread claims at once.
	workUnit = 4096
	// nickSubChunk / create2SubChunk are the per-thread share of one Run.
	nickSubChunk    = 16384
	create2SubChunk = 65536
)

var (
	_ device.Provider = (*provider)(nil)
	_ device.Device   = (*cpuDevice)(nil)
	_ device.Worker   = (*worker)(nil)
)

type provider struct {
	log logrus.FieldLogger
}

// NewProvider returns the CPU device provider. It is always available and
// exposes exactly one device.
func NewProvider(log logrus.FieldLogger) device.Provider {
	return &provider{log: log.WithField("package", "device.cpu")}
}

func (p *provider) Backend() device.Backend {
	return device.BackendCPU
}

func (p *provider) Available() error {
	return nil
}

func (p *provider) Devices(_ context.Context) ([]device.Device, error) {
	return []device.Device{&cpuDevice{log: p.log}}, nil
}

type cpuDevice struct {
	log logrus.FieldLogger
}

func (d *cpuDevice) Info() device.Info {
	n := runtime.NumCPU()
	name := fmt.Sprintf("CPU (%d threads)", n)

	if k := cpukernel.Name(); k != "" {
		name = fmt.Sprintf("CPU (%d threads, %s)", n, k)
	}

	return device.Info{
		Backend:      device.BackendCPU,
		Index:        0,
		Name:         name,
		Vendor:       runtime.GOARCH,
		ComputeUnits: n,
	}
}

func (d *cpuDevice) Open(_ context.Context, log logrus.FieldLogger, spec *search.Spec, opts device.Options) (device.Worker, error) {
	if err := spec.Validate(); err != nil {
		return nil, fmt.Errorf("invalid spec: %w", err)
	}

	threads := opts.Threads
	if threads <= 0 {
		threads = runtime.NumCPU()
	}

	w := &worker{
		log:     log.WithField("device", "cpu:0"),
		mode:    spec.Mode,
		threads: threads,
	}

	switch spec.Mode {
	case search.ModeNick:
		st, err := newNickState(spec.Nick)
		if err != nil {
			return nil, err
		}

		w.nick = st
		w.chunk = uint64(threads) * nickSubChunk
	case search.ModeCreate2:
		w.create2 = newCreate2State(spec.Create2)
		w.chunk = uint64(threads) * create2SubChunk
	default:
		return nil, fmt.Errorf("unsupported mode %s", spec.Mode)
	}

	w.scratch = make([]*threadScratch, threads)
	for i := range w.scratch {
		w.scratch[i] = newThreadScratch()

		if w.create2 != nil && w.create2.kernel {
			if err := w.scratch[i].enableKernel(w.create2, workUnit); err != nil {
				return nil, fmt.Errorf("cpu kernel: %w", err)
			}
		}
	}

	if w.create2 != nil && w.create2.kernel {
		w.log.WithField("kernel", cpukernel.Name()).Debug("create2 runs on the vectorised cpu kernel")
	}

	return w, nil
}

// worker mines one job with a pool of goroutines. Threads claim work units
// of workUnit counters from a shared cursor so that an uneven scheduler does
// not leave cores idle at the end of a Run.
type worker struct {
	log     logrus.FieldLogger
	mode    search.Mode
	threads int
	chunk   uint64

	nick    *nickState
	create2 *create2State
	scratch []*threadScratch
}

func (w *worker) ChunkSize() uint64 {
	return w.chunk
}

func (w *worker) Run(ctx context.Context, start uint64, report pattern.Pattern) ([]search.Hit, error) {
	count := search.ClampChunk(start, w.chunk)
	if count == 0 {
		return nil, nil
	}

	lm := search.LaneMaskOf(report)

	var (
		cursor atomic.Uint64
		mu     sync.Mutex
		wg     sync.WaitGroup
		hits   []search.Hit
	)

	for t := 0; t < w.threads; t++ {
		wg.Add(1)

		go func(ts *threadScratch) {
			defer wg.Done()

			ts.hits = ts.hits[:0]

			for ctx.Err() == nil {
				off := cursor.Add(workUnit) - workUnit
				if off >= count {
					break
				}

				n := min(uint64(workUnit), count-off)
				base := start + off

				switch w.mode {
				case search.ModeNick:
					mineNick(w.nick, ts, base, n, &lm)
				case search.ModeCreate2:
					mineCreate2(w.create2, ts, base, n, &lm)
				}
			}

			if len(ts.hits) > 0 {
				mu.Lock()
				hits = append(hits, ts.hits...)
				mu.Unlock()
			}
		}(w.scratch[t])
	}

	wg.Wait()

	if err := ctx.Err(); err != nil {
		return hits, err
	}

	return hits, nil
}

func (w *worker) Close() error {
	return nil
}
