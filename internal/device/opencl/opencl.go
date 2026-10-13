// Package opencl implements the OpenCL mining backend. The ICD loader
// (libOpenCL.so.1 / OpenCL.dll) is loaded at run time through purego, so the
// binary needs neither OpenCL headers nor a link-time dependency; the kernels
// are compiled from embedded source by the vendor driver and cached as
// program binaries under the user cache directory.
package opencl

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"unsafe"

	"github.com/sirupsen/logrus"

	"github.com/pk910/evm-mine/internal/device"
	"github.com/pk910/evm-mine/internal/pattern"
	"github.com/pk910/evm-mine/internal/search"
)

const (
	// localSize is the work-group size; batch sizes are rounded up to it.
	localSize = 64
	// defaultNickBatch is the default number of work-items per nick launch.
	defaultNickBatch = 1 << 20
	// defaultCreate2Batch is the default number of counters per create2 launch.
	defaultCreate2Batch = 1 << 26
	// defaultIters is the default nick run length per work-item.
	defaultIters = 256

	buildOptions = "-cl-std=CL1.2 -cl-mad-enable"

	// darwinEnv enables the (deprecated) Apple OpenCL path on macOS.
	darwinEnv = "EVM_MINE_OPENCL_DARWIN"
)

var (
	_ device.Provider = (*provider)(nil)
	_ device.Device   = (*clDevice)(nil)
	_ device.Worker   = (*worker)(nil)
)

type provider struct {
	log logrus.FieldLogger
}

// NewProvider returns the OpenCL device provider.
func NewProvider(log logrus.FieldLogger) device.Provider {
	return &provider{log: log.WithField("package", "device.opencl")}
}

func (p *provider) Backend() device.Backend {
	return device.BackendOpenCL
}

func (p *provider) Available() error {
	if runtime.GOOS == "darwin" && os.Getenv(darwinEnv) == "" {
		return fmt.Errorf("OpenCL is deprecated on macOS; the Metal backend is used instead (set %s=1 to force)", darwinEnv)
	}

	_, err := loadLibrary()

	return err
}

func (p *provider) Devices(_ context.Context) ([]device.Device, error) {
	if err := p.Available(); err != nil {
		return nil, err
	}

	lib, err := loadLibrary()
	if err != nil {
		return nil, err
	}

	platforms, err := lib.platformIDs()
	if err != nil {
		return nil, err
	}

	devices := make([]device.Device, 0, 4)
	index := 0

	for _, pl := range platforms {
		ids, err := lib.deviceIDs(pl, clDeviceTypeGPU)
		if err != nil {
			p.log.WithError(err).WithField("platform", lib.platformString(pl, clPlatformName)).
				Debug("device enumeration failed")

			continue
		}

		for _, id := range ids {
			d := &clDevice{
				log:      p.log,
				lib:      lib,
				platform: pl,
				id:       id,
				info: device.Info{
					Backend:      device.BackendOpenCL,
					Index:        index,
					Name:         lib.deviceString(id, clDeviceName),
					Vendor:       lib.deviceString(id, clDeviceVendor),
					ComputeUnits: int(lib.deviceUint32(id, clDeviceMaxComputeUnits)),
					Memory:       lib.deviceUint64(id, clDeviceGlobalMemSize),
				},
				driver:   lib.deviceString(id, clDriverVersion),
				version:  lib.deviceString(id, clDeviceVersion),
				platName: lib.platformString(pl, clPlatformName),
			}

			devices = append(devices, d)
			index++
		}
	}

	return devices, nil
}

type clDevice struct {
	log      logrus.FieldLogger
	lib      *library
	platform uintptr
	id       uintptr
	info     device.Info
	driver   string
	version  string
	platName string
}

func (d *clDevice) Info() device.Info {
	return d.info
}

func (d *clDevice) Open(ctx context.Context, log logrus.FieldLogger, spec *search.Spec, opts device.Options) (device.Worker, error) {
	if err := spec.Validate(); err != nil {
		return nil, fmt.Errorf("invalid spec: %w", err)
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	lib := d.lib

	w := &worker{
		log:  log.WithField("device", d.info.ID()),
		lib:  lib,
		mode: spec.Mode,
	}

	var errCode int32

	dev := d.id
	w.context = lib.createContext(nil, 1, &dev, 0, 0, &errCode)

	if err := check("clCreateContext", errCode); err != nil {
		return nil, err
	}

	w.queue = lib.createCommandQueue(w.context, dev, 0, &errCode)
	if err := check("clCreateCommandQueue", errCode); err != nil {
		w.Close()

		return nil, err
	}

	var (
		sources    []string
		options    string
		kernelName string
		batch      uint64
	)

	switch spec.Mode {
	case search.ModeNick:
		w.iters = opts.KernelIters
		if w.iters == 0 {
			w.iters = defaultIters
		}

		if w.iters != 64 && w.iters != 256 {
			w.Close()

			return nil, fmt.Errorf("unsupported kernel-iters %d (64 or 256)", w.iters)
		}

		sources = nickSources
		options = fmt.Sprintf("%s -D NICK_ITERS=%d", buildOptions, w.iters)
		kernelName = fmt.Sprintf("nick_mine_%d", w.iters)

		batch = opts.Batch
		if batch == 0 {
			batch = defaultNickBatch
		}
	case search.ModeCreate2:
		w.iters = 1
		sources = create2Sources
		options = buildOptions
		kernelName = "create2_mine"

		if spec.Create2.Guard != nil {
			kernelName = "create2_guarded_mine"
			w.guarded = true
		}

		batch = opts.Batch
		if batch == 0 {
			batch = defaultCreate2Batch
		}
	default:
		w.Close()

		return nil, fmt.Errorf("unsupported mode %s", spec.Mode)
	}

	w.batch = roundUp(batch, localSize)
	w.chunk = w.batch * uint64(w.iters)

	if err := w.buildProgram(d, sources, options); err != nil {
		w.Close()

		return nil, err
	}

	name := cString(kernelName)
	w.kernel = lib.createKernel(w.program, &name[0], &errCode)

	if err := check("clCreateKernel "+kernelName, errCode); err != nil {
		w.Close()

		return nil, err
	}

	if err := w.setupBuffers(spec); err != nil {
		w.Close()

		return nil, err
	}

	w.log.WithFields(logrus.Fields{
		"kernel": kernelName,
		"batch":  w.batch,
		"chunk":  w.chunk,
	}).Debug("opened OpenCL device")

	return w, nil
}

// worker is one opened OpenCL job.
type worker struct {
	log  logrus.FieldLogger
	lib  *library
	mode search.Mode

	mu      sync.Mutex
	closed  bool
	context uintptr
	queue   uintptr
	program uintptr
	kernel  uintptr

	bufs     []uintptr // every cl_mem to release
	maskBuf  uintptr
	hitsBuf  uintptr
	lastMask [search.LaneMaskBytes]byte
	maskSet  bool
	hitBuf   []byte

	iters   int
	batch   uint64
	chunk   uint64
	guarded bool
	startIx uint32 // kernel argument index of start_counter
}

func (w *worker) ChunkSize() uint64 {
	return w.chunk
}

// buildProgram compiles (or loads from cache) the program for sources/options.
func (w *worker) buildProgram(d *clDevice, names []string, options string) error {
	lib := w.lib

	sources, err := loadSources(names)
	if err != nil {
		return err
	}

	key := cacheKey(d, sources, options)
	cachePath := ""

	if dir, err := os.UserCacheDir(); err == nil {
		cachePath = filepath.Join(dir, "evm-mine", "opencl", key+".bin")
	}

	opts := cString(options)
	dev := d.id

	if cachePath != "" {
		if bin, err := os.ReadFile(cachePath); err == nil && len(bin) > 0 {
			prog, err := w.programFromBinary(dev, bin, opts)
			if err == nil {
				w.program = prog
				w.log.WithField("cache", cachePath).Debug("loaded OpenCL program binary from cache")

				return nil
			}

			w.log.WithError(err).WithField("cache", cachePath).Debug("cached OpenCL binary rejected; rebuilding")
		}
	}

	strs := make([]*byte, len(sources))
	lens := make([]uintptr, len(sources))

	for i, src := range sources {
		strs[i] = &src[0]
		lens[i] = uintptr(len(src))
	}

	var errCode int32

	prog := lib.createProgramWithSource(w.context, uint32(len(sources)), &strs[0], &lens[0], &errCode)
	if err := check("clCreateProgramWithSource", errCode); err != nil {
		return err
	}

	runtime.KeepAlive(sources)

	if code := lib.buildProgram(prog, 1, &dev, &opts[0], 0, 0); code != clSuccess {
		buildLog := lib.buildLog(prog, dev)
		lib.releaseProgram(prog)

		return fmt.Errorf("clBuildProgram: %w\nbuild log:\n%s", clError(code), buildLog)
	}

	if buildLog := lib.buildLog(prog, dev); buildLog != "" {
		w.log.WithField("log", buildLog).Debug("OpenCL build log")
	}

	w.program = prog

	if cachePath != "" {
		if bin, err := lib.programBinary(prog); err == nil {
			if err := os.MkdirAll(filepath.Dir(cachePath), 0o755); err == nil {
				tmp := cachePath + ".tmp"
				if err := os.WriteFile(tmp, bin, 0o644); err == nil {
					if err := os.Rename(tmp, cachePath); err != nil {
						os.Remove(tmp)
					}
				}
			}
		} else {
			w.log.WithError(err).Debug("could not read program binary for caching")
		}
	}

	return nil
}

func (w *worker) programFromBinary(dev uintptr, bin []byte, opts []byte) (uintptr, error) {
	lib := w.lib

	var (
		errCode int32
		status  int32
	)

	length := uintptr(len(bin))
	ptr := &bin[0]

	prog := lib.createProgramWithBinary(w.context, 1, &dev, &length, &ptr, &status, &errCode)
	if err := check("clCreateProgramWithBinary", errCode); err != nil {
		return 0, err
	}

	runtime.KeepAlive(bin)

	if err := check("clBuildProgram(binary)", lib.buildProgram(prog, 1, &dev, &opts[0], 0, 0)); err != nil {
		lib.releaseProgram(prog)

		return 0, err
	}

	return prog, nil
}

// cacheKey identifies a compiled program by device, driver, sources and options.
func cacheKey(d *clDevice, sources [][]byte, options string) string {
	h := sha256.New()
	h.Write([]byte(d.platName))
	h.Write([]byte{0})
	h.Write([]byte(d.info.Name))
	h.Write([]byte{0})
	h.Write([]byte(d.info.Vendor))
	h.Write([]byte{0})
	h.Write([]byte(d.driver))
	h.Write([]byte{0})
	h.Write([]byte(d.version))
	h.Write([]byte{0})
	h.Write([]byte(options))
	h.Write([]byte{0})

	for _, s := range sources {
		h.Write(s)
		h.Write([]byte{0})
	}

	return hex.EncodeToString(h.Sum(nil))
}

func (w *worker) newBuffer(flags uint64, size int, data []byte) (uintptr, error) {
	var (
		errCode int32
		host    unsafe.Pointer
	)

	if data != nil {
		if len(data) != size {
			return 0, fmt.Errorf("buffer size mismatch: %d != %d", len(data), size)
		}

		flags |= clMemCopyHostPtr
		host = unsafe.Pointer(&data[0])
	}

	buf := w.lib.createBuffer(w.context, flags, uintptr(size), host, &errCode)
	runtime.KeepAlive(data)

	if err := check("clCreateBuffer", errCode); err != nil {
		return 0, err
	}

	w.bufs = append(w.bufs, buf)

	return buf, nil
}

func (w *worker) setArgBuffer(idx uint32, buf uintptr) error {
	return check(fmt.Sprintf("clSetKernelArg(%d)", idx),
		w.lib.setKernelArg(w.kernel, idx, unsafe.Sizeof(buf), unsafe.Pointer(&buf)))
}

func (w *worker) setArgU32(idx uint32, v uint32) error {
	return check(fmt.Sprintf("clSetKernelArg(%d)", idx),
		w.lib.setKernelArg(w.kernel, idx, unsafe.Sizeof(v), unsafe.Pointer(&v)))
}

func (w *worker) setArgU64(idx uint32, v uint64) error {
	return check(fmt.Sprintf("clSetKernelArg(%d)", idx),
		w.lib.setKernelArg(w.kernel, idx, unsafe.Sizeof(v), unsafe.Pointer(&v)))
}

// setupBuffers uploads the constants and binds the static kernel arguments.
func (w *worker) setupBuffers(spec *search.Spec) error {
	var err error

	w.maskBuf, err = w.newBuffer(clMemReadOnly, search.LaneMaskBytes, make([]byte, search.LaneMaskBytes))
	if err != nil {
		return err
	}

	w.hitBuf = make([]byte, search.HitBufferBytes)

	w.hitsBuf, err = w.newBuffer(clMemReadWrite, search.HitBufferBytes, w.hitBuf)
	if err != nil {
		return err
	}

	switch spec.Mode {
	case search.ModeNick:
		table, err := w.newBuffer(clMemReadOnly, search.NickTableBytes, spec.Nick.DTable)
		if err != nil {
			return err
		}

		qbase, err := w.newBuffer(clMemReadOnly, search.NickQBaseBytes, spec.Nick.QBase[:])
		if err != nil {
			return err
		}

		w.startIx = 3

		for _, a := range []struct {
			idx uint32
			buf uintptr
		}{{0, table}, {1, qbase}, {2, w.maskBuf}, {4, w.hitsBuf}} {
			if err := w.setArgBuffer(a.idx, a.buf); err != nil {
				return err
			}
		}
	case search.ModeCreate2:
		lanes, err := w.newBuffer(clMemReadOnly, search.Create2Lanes*8, lanesBytes(spec.Create2.Lanes))
		if err != nil {
			return err
		}

		if w.guarded {
			guard, err := w.newBuffer(clMemReadOnly, search.Create2Lanes*8, lanesBytes(spec.Create2.Guard.Lanes))
			if err != nil {
				return err
			}

			w.startIx = 4

			if err := w.setArgBuffer(0, guard); err != nil {
				return err
			}

			if err := w.setArgU32(1, uint32(spec.Create2.Guard.CounterOffset)); err != nil {
				return err
			}

			for _, a := range []struct {
				idx uint32
				buf uintptr
			}{{2, lanes}, {3, w.maskBuf}, {5, w.hitsBuf}} {
				if err := w.setArgBuffer(a.idx, a.buf); err != nil {
					return err
				}
			}
		} else {
			w.startIx = 2

			for _, a := range []struct {
				idx uint32
				buf uintptr
			}{{0, lanes}, {1, w.maskBuf}, {3, w.hitsBuf}} {
				if err := w.setArgBuffer(a.idx, a.buf); err != nil {
					return err
				}
			}
		}
	}

	return nil
}

func lanesBytes(lanes [search.Create2Lanes]uint64) []byte {
	out := make([]byte, search.Create2Lanes*8)
	for i, l := range lanes {
		binary.LittleEndian.PutUint64(out[i*8:], l)
	}

	return out
}

func roundUp(v, m uint64) uint64 {
	if v%m == 0 {
		return v
	}

	return v + m - v%m
}

func (w *worker) Run(ctx context.Context, start uint64, report pattern.Pattern) ([]search.Hit, error) {
	w.mu.Lock()
	defer w.mu.Unlock()

	if w.closed {
		return nil, errors.New("worker closed")
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	count := search.ClampChunk(start, w.chunk)
	if count == 0 {
		return nil, nil
	}

	lib := w.lib

	// Work-items needed for count counters, rounded up to the local size.
	items := roundUp((count+uint64(w.iters)-1)/uint64(w.iters), localSize)

	mask := search.LaneMaskOf(report).Bytes()
	if !w.maskSet || mask != w.lastMask {
		maskCopy := mask

		if err := check("clEnqueueWriteBuffer(mask)", lib.enqueueWriteBuffer(w.queue, w.maskBuf, clTrue, 0,
			search.LaneMaskBytes, unsafe.Pointer(&maskCopy[0]), 0, nil, nil)); err != nil {
			return nil, err
		}

		w.lastMask = mask
		w.maskSet = true
	}

	zero := byte(0)
	if err := check("clEnqueueFillBuffer(hits)", lib.enqueueFillBuffer(w.queue, w.hitsBuf, unsafe.Pointer(&zero), 1,
		0, search.HitBufferBytes, 0, nil, nil)); err != nil {
		return nil, err
	}

	if err := w.setArgU64(w.startIx, start); err != nil {
		return nil, err
	}

	global := uintptr(items)
	local := uintptr(localSize)

	if err := check("clEnqueueNDRangeKernel", lib.enqueueNDRangeKernel(w.queue, w.kernel, 1, nil, &global, &local,
		0, nil, nil)); err != nil {
		return nil, err
	}

	if err := check("clEnqueueReadBuffer(hits)", lib.enqueueReadBuffer(w.queue, w.hitsBuf, clTrue, 0,
		search.HitBufferBytes, unsafe.Pointer(&w.hitBuf[0]), 0, nil, nil)); err != nil {
		return nil, err
	}

	if err := check("clFinish", lib.finish(w.queue)); err != nil {
		return nil, err
	}

	hits, overflow, err := search.DecodeHits(w.hitBuf)
	if err != nil {
		return nil, err
	}

	if overflow {
		w.log.Debug("hit buffer overflow")
	}

	// Drop hits from the padding work-items (beyond count, or wrapped).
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
	lib := w.lib

	for _, b := range w.bufs {
		lib.releaseMemObject(b)
	}

	w.bufs = nil

	if w.kernel != 0 {
		lib.releaseKernel(w.kernel)
		w.kernel = 0
	}

	if w.program != 0 {
		lib.releaseProgram(w.program)
		w.program = 0
	}

	if w.queue != 0 {
		lib.releaseCommandQueue(w.queue)
		w.queue = 0
	}

	if w.context != 0 {
		lib.releaseContext(w.context)
		w.context = 0
	}

	return nil
}

// String describes the device for logs.
func (d *clDevice) String() string {
	return strings.TrimSpace(fmt.Sprintf("%s %s (%s, %s)", d.info.ID(), d.info.Name, d.platName, d.driver))
}
