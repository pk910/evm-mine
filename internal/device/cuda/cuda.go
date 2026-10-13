// Package cuda implements the NVIDIA mining backend. It talks to the CUDA
// driver API (libcuda / nvcuda.dll, part of every NVIDIA driver) through
// purego and runs pre-built kernels embedded in the binary, so neither a
// CUDA toolkit nor libcudart is needed at build or run time.
package cuda

import (
	"context"
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"github.com/sirupsen/logrus"

	"github.com/pk910/evm-mine/internal/device"
	"github.com/pk910/evm-mine/internal/pattern"
	"github.com/pk910/evm-mine/internal/search"
)

const (
	// blockSize is the thread block size the kernels are built for
	// (NICK_BLOCK / CREATE2_BLOCK in kernels/cuda).
	blockSize = 256
	// defaultNickBatch is the number of GPU threads per nick launch.
	defaultNickBatch = 1 << 20
	// defaultCreate2Batch is the number of counters per create2 launch.
	defaultCreate2Batch = 1 << 28
	// defaultIters is the nick kernel run length variant used by default.
	defaultIters = 256
)

var (
	_ device.Provider = (*provider)(nil)
	_ device.Device   = (*cudaDevice)(nil)
	_ device.Worker   = (*worker)(nil)
)

type provider struct {
	log logrus.FieldLogger

	once     sync.Once
	availErr error
}

// NewProvider returns the CUDA device provider.
func NewProvider(log logrus.FieldLogger) device.Provider {
	return &provider{log: log.WithField("package", "device.cuda")}
}

func (p *provider) Backend() device.Backend {
	return device.BackendCUDA
}

// Available reports whether the NVIDIA driver can be loaded, initialised and
// whether the kernels are embedded. The result is cached.
func (p *provider) Available() error {
	p.once.Do(func() {
		if err := kernelsEmbedded(); err != nil {
			p.availErr = err

			return
		}

		drv, err := loadDriver()
		if err != nil {
			p.availErr = err

			return
		}

		devs, err := drv.enumerate()
		if err != nil {
			p.availErr = err

			return
		}

		if len(devs) == 0 {
			p.availErr = errNoDevices
		}
	})

	return p.availErr
}

func (p *provider) Devices(_ context.Context) ([]device.Device, error) {
	if err := p.Available(); err != nil {
		return nil, err
	}

	drv, err := loadDriver()
	if err != nil {
		return nil, err
	}

	devs, err := drv.enumerate()
	if err != nil {
		return nil, err
	}

	out := make([]device.Device, 0, len(devs))
	for _, d := range devs {
		out = append(out, &cudaDevice{log: p.log, drv: drv, dev: d})
	}

	return out, nil
}

type cudaDevice struct {
	log logrus.FieldLogger
	drv *driver
	dev cuDevice
}

func (d *cudaDevice) Info() device.Info {
	return device.Info{
		Backend:      device.BackendCUDA,
		Index:        int(d.dev.ordinal),
		Name:         fmt.Sprintf("%s (sm_%d%d)", d.dev.name, d.dev.major, d.dev.minor),
		Vendor:       "NVIDIA",
		ComputeUnits: d.dev.sms,
		Memory:       d.dev.memory,
	}
}

// kernelArgs holds the kernel parameter values; the launch parameter array
// points into this struct, which must stay alive across cuLaunchKernel.
type kernelArgs struct {
	dTable     uint64
	qBase      uint64
	lanes      uint64
	guardLanes uint64
	laneMask   uint64
	hits       uint64
	start      uint64
	guardOff   uint32
}

// worker mines one job on one CUDA device.
//
// Performance: every Run is synchronous (memset, launch, copy-back, stream
// sync). Overlapping two streams so the copy-back of batch N hides behind
// the compute of batch N+1 is the next step; at the default batch sizes a
// launch runs for hundreds of milliseconds, so the per-launch overhead is
// already small.
type worker struct {
	log logrus.FieldLogger
	drv *driver
	dev cuDevice

	mu     sync.Mutex
	closed bool

	ctx    uintptr
	module uintptr
	fn     uintptr
	stream uintptr

	mode  search.Mode
	iters uint64 // nick: counters per thread; create2: 1
	batch uint64 // threads per full launch
	chunk uint64

	args   kernelArgs
	params []unsafe.Pointer
	bufs   []uint64 // device allocations to free

	lastMask [search.LaneMaskBytes]byte
	maskSet  bool
	hostHits []byte
}

func (d *cudaDevice) Open(ctx context.Context, log logrus.FieldLogger, spec *search.Spec,
	opts device.Options) (device.Worker, error) {
	if err := spec.Validate(); err != nil {
		return nil, fmt.Errorf("invalid spec: %w", err)
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	w := &worker{
		log:      log.WithField("device", d.Info().ID()),
		drv:      d.drv,
		dev:      d.dev,
		mode:     spec.Mode,
		hostHits: make([]byte, search.HitBufferBytes),
	}

	if r := d.drv.cuDevicePrimaryCtxRetain(&w.ctx, d.dev.handle); r != cudaSuccess {
		return nil, d.drv.wrap("cuDevicePrimaryCtxRetain", r)
	}

	if err := w.makeCurrent(); err != nil {
		w.release()

		return nil, err
	}

	if err := w.setup(spec, opts); err != nil {
		w.teardown()

		return nil, err
	}

	w.log.WithFields(logrus.Fields{
		"mode":  spec.Mode,
		"batch": w.batch,
		"iters": w.iters,
		"chunk": w.chunk,
	}).Debug("opened CUDA worker")

	return w, nil
}

// makeCurrent binds the primary context to the calling OS thread.
func (w *worker) makeCurrent() error {
	if r := w.drv.cuCtxSetCurrent(w.ctx); r != cudaSuccess {
		return w.drv.wrap("cuCtxSetCurrent", r)
	}

	return nil
}

// setup loads the kernel for the mode, allocates buffers and uploads the
// constants. Must run with the context current.
func (w *worker) setup(spec *search.Spec, opts device.Options) error {
	var (
		image  string
		fnName string
	)

	switch spec.Mode {
	case search.ModeNick:
		iters := opts.KernelIters
		if iters == 0 {
			iters = defaultIters
		}

		if iters != 64 && iters != 256 {
			return fmt.Errorf("unsupported --kernel-iters %d (64 or 256)", iters)
		}

		w.iters = uint64(iters)
		w.batch = roundBatch(opts.Batch, defaultNickBatch)
		w.chunk = w.batch * w.iters
		image = "nick"
		fnName = fmt.Sprintf("nick_mine_%d", iters)
	case search.ModeCreate2:
		w.iters = 1
		w.batch = roundBatch(opts.Batch, defaultCreate2Batch)
		w.chunk = w.batch
		image = "create2"
		fnName = "create2_mine"

		if spec.Create2.Guard != nil {
			fnName = "create2_guarded_mine"
		}
	default:
		return fmt.Errorf("unsupported mode %s", spec.Mode)
	}

	img, err := kernelImage(image)
	if err != nil {
		return err
	}

	if r := w.drv.cuModuleLoadData(&w.module, unsafe.Pointer(&img[0])); r != cudaSuccess {
		return w.drv.wrap("cuModuleLoadData", r)
	}

	runtime.KeepAlive(img)

	if r := w.drv.cuModuleGetFunction(&w.fn, w.module, fnName+"\x00"); r != cudaSuccess {
		return w.drv.wrap("cuModuleGetFunction("+fnName+")", r)
	}

	switch spec.Mode {
	case search.ModeNick:
		if w.args.dTable, err = w.upload(spec.Nick.DTable); err != nil {
			return err
		}

		if w.args.qBase, err = w.upload(spec.Nick.QBase[:]); err != nil {
			return err
		}

		w.params = []unsafe.Pointer{
			unsafe.Pointer(&w.args.dTable),
			unsafe.Pointer(&w.args.qBase),
			unsafe.Pointer(&w.args.laneMask),
			unsafe.Pointer(&w.args.start),
			unsafe.Pointer(&w.args.hits),
		}
	case search.ModeCreate2:
		if w.args.lanes, err = w.upload(lanesBytes(spec.Create2.Lanes)); err != nil {
			return err
		}

		if g := spec.Create2.Guard; g != nil {
			if w.args.guardLanes, err = w.upload(lanesBytes(g.Lanes)); err != nil {
				return err
			}

			w.args.guardOff = uint32(g.CounterOffset)
			w.params = []unsafe.Pointer{
				unsafe.Pointer(&w.args.guardLanes),
				unsafe.Pointer(&w.args.guardOff),
				unsafe.Pointer(&w.args.lanes),
				unsafe.Pointer(&w.args.laneMask),
				unsafe.Pointer(&w.args.start),
				unsafe.Pointer(&w.args.hits),
			}
		} else {
			w.params = []unsafe.Pointer{
				unsafe.Pointer(&w.args.lanes),
				unsafe.Pointer(&w.args.laneMask),
				unsafe.Pointer(&w.args.start),
				unsafe.Pointer(&w.args.hits),
			}
		}
	}

	if w.args.laneMask, err = w.alloc(search.LaneMaskBytes); err != nil {
		return err
	}

	if w.args.hits, err = w.alloc(search.HitBufferBytes); err != nil {
		return err
	}

	if r := w.drv.cuStreamCreate(&w.stream, 0); r != cudaSuccess {
		return w.drv.wrap("cuStreamCreate", r)
	}

	return nil
}

// roundBatch applies the default and rounds down to a multiple of blockSize.
func roundBatch(batch, def uint64) uint64 {
	if batch == 0 {
		batch = def
	}

	batch -= batch % blockSize
	if batch < blockSize {
		batch = blockSize
	}

	return batch
}

// lanesBytes serialises keccak lanes as little-endian u64s.
func lanesBytes(lanes [search.Create2Lanes]uint64) []byte {
	out := make([]byte, 8*len(lanes))
	for i, l := range lanes {
		for b := 0; b < 8; b++ {
			out[i*8+b] = byte(l >> (8 * b))
		}
	}

	return out
}

// alloc allocates device memory and records it for Close.
func (w *worker) alloc(n int) (uint64, error) {
	var ptr uint64
	if r := w.drv.cuMemAlloc(&ptr, uintptr(n)); r != cudaSuccess {
		return 0, w.drv.wrap("cuMemAlloc", r)
	}

	w.bufs = append(w.bufs, ptr)

	return ptr, nil
}

// upload allocates device memory and copies data into it.
func (w *worker) upload(data []byte) (uint64, error) {
	ptr, err := w.alloc(len(data))
	if err != nil {
		return 0, err
	}

	if r := w.drv.cuMemcpyHtoD(ptr, unsafe.Pointer(&data[0]), uintptr(len(data))); r != cudaSuccess {
		return 0, w.drv.wrap("cuMemcpyHtoD", r)
	}

	runtime.KeepAlive(data)

	return ptr, nil
}

func (w *worker) ChunkSize() uint64 {
	return w.chunk
}

// launchThreads returns how many threads to launch for count counters at
// start: enough to cover count (rounded up to whole blocks) but never so
// many that a thread's range would wrap past the end of the counter space.
func (w *worker) launchThreads(start, count uint64) uint64 {
	need := (count + w.iters - 1) / w.iters
	need = (need + blockSize - 1) / blockSize * blockSize

	available := search.MaxCounter - start + 1 // counters left; 0 means 2^64
	if available == 0 {
		return need
	}

	limit := available / w.iters / blockSize * blockSize

	return min(need, limit)
}

func (w *worker) Run(ctx context.Context, start uint64, report pattern.Pattern) ([]search.Hit, error) {
	w.mu.Lock()
	defer w.mu.Unlock()

	if w.closed {
		return nil, fmt.Errorf("worker closed")
	}

	count := search.ClampChunk(start, w.chunk)
	if count == 0 {
		return nil, nil
	}

	threads := w.launchThreads(start, count)
	if threads == 0 {
		return nil, nil
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	if err := w.makeCurrent(); err != nil {
		return nil, err
	}

	mask := search.LaneMaskOf(report).Bytes()
	if !w.maskSet || mask != w.lastMask {
		if r := w.drv.cuMemcpyHtoD(w.args.laneMask, unsafe.Pointer(&mask[0]), search.LaneMaskBytes); r != cudaSuccess {
			return nil, w.drv.wrap("cuMemcpyHtoD(lane_mask)", r)
		}

		w.lastMask = mask
		w.maskSet = true
	}

	if r := w.drv.cuMemsetD8Async(w.args.hits, 0, search.HitBufferBytes, w.stream); r != cudaSuccess {
		return nil, w.drv.wrap("cuMemsetD8Async", r)
	}

	w.args.start = start

	grid := uint32(threads / blockSize)
	if r := w.drv.cuLaunchKernel(w.fn, grid, 1, 1, blockSize, 1, 1, 0, w.stream,
		unsafe.Pointer(&w.params[0]), nil); r != cudaSuccess {
		return nil, w.drv.wrap("cuLaunchKernel", r)
	}

	if r := w.drv.cuMemcpyDtoHAsync(unsafe.Pointer(&w.hostHits[0]), w.args.hits, search.HitBufferBytes,
		w.stream); r != cudaSuccess {
		return nil, w.drv.wrap("cuMemcpyDtoHAsync", r)
	}

	if r := w.drv.cuStreamSynchronize(w.stream); r != cudaSuccess {
		return nil, w.drv.wrap("cuStreamSynchronize", r)
	}

	runtime.KeepAlive(w)

	hits, overflow, err := search.DecodeHits(w.hostHits)
	if err != nil {
		return nil, err
	}

	if overflow {
		w.log.WithField("start", start).Debug("hit buffer overflowed")
	}

	// Threads beyond the clamped count (block rounding) report counters the
	// caller did not ask for; drop them.
	kept := hits[:0]
	for _, h := range hits {
		if h.Counter >= start && h.Counter-start < count {
			kept = append(kept, h)
		}
	}

	return kept, nil
}

func (w *worker) Close() error {
	w.mu.Lock()
	defer w.mu.Unlock()

	if w.closed {
		return nil
	}

	w.closed = true

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	if err := w.makeCurrent(); err != nil {
		return err
	}

	w.teardown()

	return nil
}

// teardown frees device resources and releases the context. Must run with
// the context current.
func (w *worker) teardown() {
	if w.stream != 0 {
		w.drv.cuStreamSynchronize(w.stream)
		w.drv.cuStreamDestroy(w.stream)
		w.stream = 0
	}

	for _, b := range w.bufs {
		w.drv.cuMemFree(b)
	}

	w.bufs = nil

	if w.module != 0 {
		w.drv.cuModuleUnload(w.module)
		w.module = 0
	}

	w.release()
}

// release drops the primary context reference.
func (w *worker) release() {
	if w.ctx != 0 {
		w.drv.cuDevicePrimaryCtxRelease(w.dev.handle)
		w.ctx = 0
	}
}
