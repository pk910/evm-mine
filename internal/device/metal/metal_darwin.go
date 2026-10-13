//go:build darwin && cgo

package metal

/*
#cgo CXXFLAGS: -std=c++17 -xobjective-c++ -fobjc-arc -O2
#cgo LDFLAGS: -framework Metal -framework Foundation
#include <stdlib.h>
#include "launcher.h"
*/
import "C"

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"unsafe"

	"github.com/sirupsen/logrus"

	"github.com/pk910/evm-mine/internal/device"
	"github.com/pk910/evm-mine/internal/pattern"
	"github.com/pk910/evm-mine/internal/search"
)

const (
	defaultNickIters    = 256
	defaultNickBatch    = 1 << 20 // threads per launch; each handles iters counters
	defaultCreate2Batch = 1 << 26 // counters per launch
	maxDevices          = 16
)

var (
	_ device.Provider = (*provider)(nil)
	_ device.Device   = (*metalDevice)(nil)
	_ device.Worker   = (*worker)(nil)
)

type provider struct {
	log logrus.FieldLogger
}

// NewProvider returns the Metal device provider.
func NewProvider(log logrus.FieldLogger) device.Provider {
	return &provider{log: log.WithField("package", "device.metal")}
}

func (p *provider) Backend() device.Backend {
	return device.BackendMetal
}

func (p *provider) Available() error {
	if n := int(C.evm_metal_list_devices(nil, 0)); n <= 0 {
		return errors.New("no Metal devices found")
	}

	return nil
}

func (p *provider) Devices(_ context.Context) ([]device.Device, error) {
	var names [maxDevices][128]C.char

	n := int(C.evm_metal_list_devices(&names[0], C.int(maxDevices)))
	if n <= 0 {
		return nil, errors.New("no Metal devices found")
	}

	n = min(n, maxDevices)
	devs := make([]device.Device, 0, n)

	for i := 0; i < n; i++ {
		devs = append(devs, &metalDevice{
			log:   p.log,
			index: i,
			name:  C.GoString(&names[i][0]),
		})
	}

	return devs, nil
}

type metalDevice struct {
	log   logrus.FieldLogger
	index int
	name  string
}

func (d *metalDevice) Info() device.Info {
	return device.Info{
		Backend: device.BackendMetal,
		Index:   d.index,
		Name:    d.name,
		Vendor:  "Apple",
	}
}

// bindings describes where a kernel expects its arguments ([[buffer(n)]]).
type bindings struct {
	laneMask int
	start    int
	guardOff int // -1 when the kernel has no guard stage
	hits     int
}

var (
	nickBindings    = bindings{laneMask: 2, start: 3, guardOff: -1, hits: 4}
	create2Bindings = bindings{laneMask: 1, start: 2, guardOff: -1, hits: 3}
	guardedBindings = bindings{laneMask: 3, start: 4, guardOff: 1, hits: 5}
)

func (d *metalDevice) Open(_ context.Context, log logrus.FieldLogger, spec *search.Spec, opts device.Options) (device.Worker, error) {
	if err := spec.Validate(); err != nil {
		return nil, fmt.Errorf("invalid spec: %w", err)
	}

	w := &worker{
		log:  log.WithField("package", "device.metal"),
		spec: spec,
	}

	var (
		src   string
		entry string
		err   error
	)

	switch spec.Mode {
	case search.ModeNick:
		iters := opts.KernelIters
		if iters == 0 {
			iters = defaultNickIters
		}

		if iters != 64 && iters != 256 {
			return nil, fmt.Errorf("kernel-iters must be 64 or 256, got %d", iters)
		}

		w.iters = uint64(iters)
		w.batch = opts.Batch
		if w.batch == 0 {
			w.batch = defaultNickBatch
		}

		w.bind = nickBindings
		entry = fmt.Sprintf("nick_mine_%d", iters)

		src, err = shaderSource("nick.metal")
		if err != nil {
			return nil, err
		}

		src = fmt.Sprintf("#define NICK_ITERS %d\n%s", iters, src)
	case search.ModeCreate2:
		w.iters = 1
		w.batch = opts.Batch
		if w.batch == 0 {
			w.batch = defaultCreate2Batch
		}

		src, err = shaderSource("create2.metal")
		if err != nil {
			return nil, err
		}

		if spec.Create2.Guard != nil {
			w.bind = guardedBindings
			w.guardOff = uint32(spec.Create2.Guard.CounterOffset)
			entry = "create2_guarded_mine"
		} else {
			w.bind = create2Bindings
			entry = "create2_mine"
		}
	default:
		return nil, fmt.Errorf("unsupported mode %s", spec.Mode)
	}

	if w.batch > 1<<31-1 {
		return nil, fmt.Errorf("batch %d too large", w.batch)
	}

	cSrc := C.CString(src)
	defer C.free(unsafe.Pointer(cSrc))

	cEntry := C.CString(entry)
	defer C.free(unsafe.Pointer(cEntry))

	var errBuf [512]C.char

	w.ptr = C.evm_metal_new(C.int(d.index), cSrc, cEntry, 0, &errBuf[0], C.int(len(errBuf)))
	if w.ptr == nil {
		return nil, fmt.Errorf("metal init: %s", C.GoString(&errBuf[0]))
	}

	if err := w.uploadConstants(); err != nil {
		w.free()

		return nil, err
	}

	w.log.WithFields(logrus.Fields{
		"device": d.name,
		"entry":  entry,
		"batch":  w.batch,
	}).Debug("metal worker ready")

	return w, nil
}

type worker struct {
	mu       sync.Mutex
	log      logrus.FieldLogger
	spec     *search.Spec
	ptr      *C.EvmMetal
	bind     bindings
	iters    uint64
	batch    uint64
	guardOff uint32
}

func (w *worker) upload(index int, data []byte) error {
	if len(data) == 0 {
		return fmt.Errorf("empty upload for buffer %d", index)
	}

	if C.evm_metal_upload(w.ptr, C.int(index), (*C.uint8_t)(unsafe.Pointer(&data[0])), C.int(len(data))) != 0 {
		return fmt.Errorf("metal: upload to buffer %d failed", index)
	}

	return nil
}

func lanesBytes(lanes [search.Create2Lanes]uint64) []byte {
	out := make([]byte, 0, len(lanes)*8)
	for _, l := range lanes {
		for i := 0; i < 8; i++ {
			out = append(out, byte(l>>(8*i)))
		}
	}

	return out
}

func (w *worker) uploadConstants() error {
	switch w.spec.Mode {
	case search.ModeNick:
		if err := w.upload(0, w.spec.Nick.DTable); err != nil {
			return err
		}

		return w.upload(1, w.spec.Nick.QBase[:])
	case search.ModeCreate2:
		if g := w.spec.Create2.Guard; g != nil {
			if err := w.upload(0, lanesBytes(g.Lanes)); err != nil {
				return err
			}

			return w.upload(2, lanesBytes(w.spec.Create2.Lanes))
		}

		return w.upload(0, lanesBytes(w.spec.Create2.Lanes))
	default:
		return fmt.Errorf("unsupported mode %s", w.spec.Mode)
	}
}

func (w *worker) ChunkSize() uint64 {
	return w.batch * w.iters
}

func (w *worker) Run(ctx context.Context, start uint64, report pattern.Pattern) ([]search.Hit, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	w.mu.Lock()
	defer w.mu.Unlock()

	if w.ptr == nil {
		return nil, errors.New("metal worker closed")
	}

	count := search.ClampChunk(start, w.ChunkSize())
	if count == 0 {
		return nil, nil
	}

	// Launch only the threads needed for the (possibly clamped) range; a
	// partial last thread run is filtered below.
	threads := (count + w.iters - 1) / w.iters

	mask := search.LaneMaskOf(report).Bytes()
	hitBuf := make([]byte, search.HitBufferBytes)

	rc := C.evm_metal_run(w.ptr, C.int(threads),
		(*C.uint8_t)(unsafe.Pointer(&mask[0])), C.int(w.bind.laneMask),
		C.uint64_t(start), C.int(w.bind.start),
		C.uint32_t(w.guardOff), C.int(w.bind.guardOff),
		C.int(w.bind.hits), (*C.uint8_t)(unsafe.Pointer(&hitBuf[0])), C.int(len(hitBuf)))
	if rc != 0 {
		return nil, errors.New("metal kernel execution failed")
	}

	hits, overflow, err := search.DecodeHits(hitBuf)
	if err != nil {
		return nil, err
	}

	if overflow {
		w.log.Debug("metal hit buffer overflowed")
	}

	if count == w.ChunkSize() {
		return hits, nil
	}

	filtered := hits[:0]
	for _, h := range hits {
		if h.Counter >= start && h.Counter-start < count {
			filtered = append(filtered, h)
		}
	}

	return filtered, nil
}

func (w *worker) free() {
	if w.ptr != nil {
		C.evm_metal_free(w.ptr)
		w.ptr = nil
	}
}

func (w *worker) Close() error {
	w.mu.Lock()
	defer w.mu.Unlock()

	w.free()

	return nil
}
