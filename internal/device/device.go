// Package device defines the mining device abstraction shared by the CPU,
// CUDA, OpenCL and Metal backends and the registry that enumerates and
// selects devices on the command line.
package device

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/sirupsen/logrus"

	"github.com/pk910/evm-mine/internal/pattern"
	"github.com/pk910/evm-mine/internal/search"
)

// Backend identifies a device provider.
type Backend string

const (
	BackendCPU    Backend = "cpu"
	BackendCUDA   Backend = "cuda"
	BackendOpenCL Backend = "opencl"
	BackendMetal  Backend = "metal"
)

// Info describes a device.
type Info struct {
	Backend      Backend
	Index        int // index within the backend
	Name         string
	Vendor       string
	ComputeUnits int
	Memory       uint64 // bytes, 0 if unknown
}

// ID returns the stable selector "backend:index".
func (i Info) ID() string {
	return fmt.Sprintf("%s:%d", i.Backend, i.Index)
}

// IsGPU reports whether the device is a GPU (anything but the CPU backend).
func (i Info) IsGPU() bool {
	return i.Backend != BackendCPU
}

// Options tune a worker. Zero values select backend defaults.
type Options struct {
	// Batch is the number of GPU threads per launch (nick) or counters per
	// launch (create2). 0 = backend default.
	Batch uint64
	// KernelIters selects the nick kernel run length variant (64 or 256).
	// 0 = backend default.
	KernelIters int
	// Threads is the CPU worker count. 0 = runtime.NumCPU().
	Threads int
}

// Device is a mining device that can be opened for one job.
type Device interface {
	Info() Info
	// Open prepares the device for spec (uploads constants, builds kernels).
	Open(ctx context.Context, log logrus.FieldLogger, spec *search.Spec, opts Options) (Worker, error)
}

// Worker mines one job on one device.
type Worker interface {
	// ChunkSize is the number of consecutive counters one Run consumes.
	ChunkSize() uint64
	// Run mines [start, start+ChunkSize()) and returns every candidate that
	// matched the report pattern (which always covers the full pattern).
	Run(ctx context.Context, start uint64, report pattern.Pattern) ([]search.Hit, error)
	Close() error
}

// Provider enumerates the devices of one backend.
type Provider interface {
	Backend() Backend
	// Available returns nil when the backend can be used on this machine, or
	// an explanatory error (library missing, kernels not embedded, ...).
	Available() error
	Devices(ctx context.Context) ([]Device, error)
}

// Entry pairs a device with its provider for listings.
type Entry struct {
	Device Device
	Info   Info
}

// Registry holds the providers compiled into the binary.
type Registry struct {
	log       logrus.FieldLogger
	providers []Provider
}

// NewRegistry creates a registry over the given providers (order matters for
// "all" selection: earlier providers win when a GPU is reachable through
// several backends).
func NewRegistry(log logrus.FieldLogger, providers ...Provider) *Registry {
	return &Registry{log: log.WithField("package", "device"), providers: providers}
}

// Providers returns the registered providers.
func (r *Registry) Providers() []Provider {
	return r.providers
}

// Provider returns the provider for backend, if registered.
func (r *Registry) Provider(backend Backend) (Provider, bool) {
	for _, p := range r.providers {
		if p.Backend() == backend {
			return p, true
		}
	}

	return nil, false
}

// List enumerates every device of every available provider and reports the
// unavailable providers separately.
func (r *Registry) List(ctx context.Context) ([]Entry, map[Backend]error) {
	entries := make([]Entry, 0, 8)
	unavailable := make(map[Backend]error, len(r.providers))

	for _, p := range r.providers {
		if err := p.Available(); err != nil {
			unavailable[p.Backend()] = err

			continue
		}

		devs, err := p.Devices(ctx)
		if err != nil {
			unavailable[p.Backend()] = err

			continue
		}

		for _, d := range devs {
			entries = append(entries, Entry{Device: d, Info: d.Info()})
		}
	}

	return entries, unavailable
}

// ErrNoDevices is returned when a selection resolves to nothing.
var ErrNoDevices = errors.New("no devices selected")

// Resolve turns CLI selectors into devices. Selectors:
//
//	all            every GPU (NVIDIA GPUs via CUDA when CUDA is available, else OpenCL)
//	<backend>      every device of that backend ("cuda", "opencl", "metal", "cpu")
//	<backend>:<n>  one device of that backend
//	<n>            the n-th GPU of the "all" listing
//
// backends, when non-empty, restricts "all" and numeric selectors to those
// backends. Duplicates are removed; the order follows the "all" listing.
func (r *Registry) Resolve(ctx context.Context, selectors []string, backends []Backend) ([]Device, error) {
	gpus, err := r.gpuList(ctx, backends)
	if err != nil {
		return nil, err
	}

	selected := make(map[string]Device, 8)
	order := make([]string, 0, 8)
	add := func(d Device) {
		id := d.Info().ID()
		if _, ok := selected[id]; ok {
			return
		}

		selected[id] = d
		order = append(order, id)
	}

	for _, sel := range selectors {
		sel = strings.ToLower(strings.TrimSpace(sel))
		if sel == "" {
			continue
		}

		switch {
		case sel == "all":
			for _, e := range gpus {
				add(e.Device)
			}
		case strings.Contains(sel, ":"):
			parts := strings.SplitN(sel, ":", 2)

			idx, err := strconv.Atoi(parts[1])
			if err != nil {
				return nil, fmt.Errorf("invalid device selector %q", sel)
			}

			d, err := r.byBackendIndex(ctx, Backend(parts[0]), idx)
			if err != nil {
				return nil, err
			}

			add(d)
		default:
			if idx, err := strconv.Atoi(sel); err == nil {
				if idx < 0 || idx >= len(gpus) {
					return nil, fmt.Errorf("GPU index %d out of range (%d GPUs)", idx, len(gpus))
				}

				add(gpus[idx].Device)

				continue
			}

			devs, err := r.byBackend(ctx, Backend(sel))
			if err != nil {
				return nil, err
			}

			for _, d := range devs {
				add(d)
			}
		}
	}

	if len(order) == 0 {
		return nil, ErrNoDevices
	}

	out := make([]Device, 0, len(order))
	for _, id := range order {
		out = append(out, selected[id])
	}

	return out, nil
}

// gpuList builds the deduplicated "all" listing: every GPU of every available
// non-CPU provider, skipping NVIDIA devices on OpenCL when CUDA has devices.
func (r *Registry) gpuList(ctx context.Context, backends []Backend) ([]Entry, error) {
	allowed := func(b Backend) bool {
		if len(backends) == 0 {
			return true
		}

		for _, a := range backends {
			if a == b {
				return true
			}
		}

		return false
	}

	entries := make([]Entry, 0, 8)
	cudaSeen := false

	for _, p := range r.providers {
		if p.Backend() == BackendCPU || !allowed(p.Backend()) {
			continue
		}

		if err := p.Available(); err != nil {
			r.log.WithField("backend", p.Backend()).WithError(err).Debug("backend unavailable")

			continue
		}

		devs, err := p.Devices(ctx)
		if err != nil {
			r.log.WithField("backend", p.Backend()).WithError(err).Warn("device enumeration failed")

			continue
		}

		for _, d := range devs {
			info := d.Info()
			if p.Backend() == BackendOpenCL && cudaSeen && strings.Contains(strings.ToLower(info.Vendor), "nvidia") {
				continue
			}

			entries = append(entries, Entry{Device: d, Info: info})
		}

		if p.Backend() == BackendCUDA && len(devs) > 0 {
			cudaSeen = true
		}
	}

	sort.SliceStable(entries, func(i, j int) bool {
		return false // keep provider order
	})

	return entries, nil
}

func (r *Registry) byBackend(ctx context.Context, b Backend) ([]Device, error) {
	p, ok := r.Provider(b)
	if !ok {
		return nil, fmt.Errorf("unknown backend %q", b)
	}

	if err := p.Available(); err != nil {
		return nil, fmt.Errorf("backend %s unavailable: %w", b, err)
	}

	devs, err := p.Devices(ctx)
	if err != nil {
		return nil, fmt.Errorf("backend %s: %w", b, err)
	}

	return devs, nil
}

func (r *Registry) byBackendIndex(ctx context.Context, b Backend, idx int) (Device, error) {
	devs, err := r.byBackend(ctx, b)
	if err != nil {
		return nil, err
	}

	for _, d := range devs {
		if d.Info().Index == idx {
			return d, nil
		}
	}

	return nil, fmt.Errorf("device %s:%d not found (%d devices)", b, idx, len(devs))
}
