package cuda

import (
	"errors"
	"fmt"
	"runtime"
	"sync"
	"unsafe"
)

// CUDA driver API bindings loaded at run time with purego. Only libcuda (which
// ships with every NVIDIA driver) is needed; no CUDA toolkit or libcudart.

// cuResult is the CUresult enum.
type cuResult uint32

const cudaSuccess cuResult = 0

// Device attributes (CUdevice_attribute).
const (
	attrMultiprocessorCount    = 16
	attrComputeCapabilityMajor = 75
	attrComputeCapabilityMinor = 76
)

// driver holds the bound driver entry points.
type driver struct {
	cuInit                    func(flags uint32) cuResult
	cuDriverGetVersion        func(version *int32) cuResult
	cuDeviceGetCount          func(count *int32) cuResult
	cuDeviceGet               func(dev *int32, ordinal int32) cuResult
	cuDeviceGetName           func(name *byte, length int32, dev int32) cuResult
	cuDeviceGetAttribute      func(value *int32, attrib int32, dev int32) cuResult
	cuDeviceTotalMem          func(bytes *uintptr, dev int32) cuResult
	cuDevicePrimaryCtxRetain  func(ctx *uintptr, dev int32) cuResult
	cuDevicePrimaryCtxRelease func(dev int32) cuResult
	cuCtxSetCurrent           func(ctx uintptr) cuResult
	cuCtxSynchronize          func() cuResult
	cuModuleLoadData          func(module *uintptr, image unsafe.Pointer) cuResult
	cuModuleGetFunction       func(fn *uintptr, module uintptr, name string) cuResult
	cuModuleUnload            func(module uintptr) cuResult
	cuMemAlloc                func(dptr *uint64, size uintptr) cuResult
	cuMemFree                 func(dptr uint64) cuResult
	cuMemcpyHtoD              func(dst uint64, src unsafe.Pointer, n uintptr) cuResult
	cuMemcpyDtoH              func(dst unsafe.Pointer, src uint64, n uintptr) cuResult
	cuMemcpyHtoDAsync         func(dst uint64, src unsafe.Pointer, n uintptr, stream uintptr) cuResult
	cuMemcpyDtoHAsync         func(dst unsafe.Pointer, src uint64, n uintptr, stream uintptr) cuResult
	cuMemsetD8Async           func(dst uint64, value uint8, n uintptr, stream uintptr) cuResult
	cuLaunchKernel            func(fn uintptr, gx, gy, gz, bx, by, bz, sharedMem uint32, stream uintptr,
		params unsafe.Pointer, extra unsafe.Pointer) cuResult
	cuStreamCreate      func(stream *uintptr, flags uint32) cuResult
	cuStreamDestroy     func(stream uintptr) cuResult
	cuStreamSynchronize func(stream uintptr) cuResult
	cuGetErrorString    func(result cuResult, str **byte) cuResult
	cuGetErrorName      func(result cuResult, str **byte) cuResult

	version int32
}

var (
	driverOnce sync.Once
	driverInst *driver
	driverErr  error
)

// libraryNames returns the candidate library file names per platform.
func libraryNames() []string {
	switch runtime.GOOS {
	case "linux", "freebsd":
		return []string{"libcuda.so.1", "libcuda.so"}
	case "windows":
		return []string{"nvcuda.dll"}
	default:
		return nil
	}
}

// loadDriver binds the driver once and initialises it.
func loadDriver() (*driver, error) {
	driverOnce.Do(func() {
		driverInst, driverErr = bindDriver()
	})

	return driverInst, driverErr
}

func bindDriver() (*driver, error) {
	names := libraryNames()
	if len(names) == 0 {
		return nil, fmt.Errorf("CUDA is not supported on %s", runtime.GOOS)
	}

	handle, err := loadLibrary(names)
	if err != nil {
		return nil, fmt.Errorf("NVIDIA driver library not found: %w", err)
	}

	d := &driver{}
	bindings := []struct {
		fptr any
		name string
	}{
		{&d.cuInit, "cuInit"},
		{&d.cuDriverGetVersion, "cuDriverGetVersion"},
		{&d.cuDeviceGetCount, "cuDeviceGetCount"},
		{&d.cuDeviceGet, "cuDeviceGet"},
		{&d.cuDeviceGetName, "cuDeviceGetName"},
		{&d.cuDeviceGetAttribute, "cuDeviceGetAttribute"},
		{&d.cuDeviceTotalMem, "cuDeviceTotalMem_v2"},
		{&d.cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain"},
		{&d.cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2"},
		{&d.cuCtxSetCurrent, "cuCtxSetCurrent"},
		{&d.cuCtxSynchronize, "cuCtxSynchronize"},
		{&d.cuModuleLoadData, "cuModuleLoadData"},
		{&d.cuModuleGetFunction, "cuModuleGetFunction"},
		{&d.cuModuleUnload, "cuModuleUnload"},
		{&d.cuMemAlloc, "cuMemAlloc_v2"},
		{&d.cuMemFree, "cuMemFree_v2"},
		{&d.cuMemcpyHtoD, "cuMemcpyHtoD_v2"},
		{&d.cuMemcpyDtoH, "cuMemcpyDtoH_v2"},
		{&d.cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2"},
		{&d.cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2"},
		{&d.cuMemsetD8Async, "cuMemsetD8Async"},
		{&d.cuLaunchKernel, "cuLaunchKernel"},
		{&d.cuStreamCreate, "cuStreamCreate"},
		{&d.cuStreamDestroy, "cuStreamDestroy_v2"},
		{&d.cuStreamSynchronize, "cuStreamSynchronize"},
		{&d.cuGetErrorString, "cuGetErrorString"},
		{&d.cuGetErrorName, "cuGetErrorName"},
	}

	for _, b := range bindings {
		if err := registerFunc(b.fptr, handle, b.name); err != nil {
			return nil, fmt.Errorf("bind CUDA driver: %w", err)
		}
	}

	if r := d.cuInit(0); r != cudaSuccess {
		return nil, d.wrap("cuInit", r)
	}

	if r := d.cuDriverGetVersion(&d.version); r != cudaSuccess {
		return nil, d.wrap("cuDriverGetVersion", r)
	}

	return d, nil
}

// errorString renders a CUresult as "CUDA_ERROR_X: description".
func (d *driver) errorString(r cuResult) string {
	var name, desc *byte

	nameStr := fmt.Sprintf("CUDA error %d", uint32(r))
	if d.cuGetErrorName(r, &name) == cudaSuccess && name != nil {
		nameStr = cString(name)
	}

	if d.cuGetErrorString(r, &desc) == cudaSuccess && desc != nil {
		return nameStr + ": " + cString(desc)
	}

	return nameStr
}

// wrap converts a failed call into an error.
func (d *driver) wrap(call string, r cuResult) error {
	return fmt.Errorf("%s: %s", call, d.errorString(r))
}

// cString copies a NUL-terminated C string.
func cString(p *byte) string {
	if p == nil {
		return ""
	}

	n := 0
	for *(*byte)(unsafe.Add(unsafe.Pointer(p), n)) != 0 {
		n++
	}

	return string(unsafe.Slice(p, n))
}

// cuDevice describes one enumerated CUDA device.
type cuDevice struct {
	ordinal int32
	handle  int32
	name    string
	sms     int
	major   int
	minor   int
	memory  uint64
}

// enumerate lists the CUDA devices.
func (d *driver) enumerate() ([]cuDevice, error) {
	var count int32
	if r := d.cuDeviceGetCount(&count); r != cudaSuccess {
		return nil, d.wrap("cuDeviceGetCount", r)
	}

	devs := make([]cuDevice, 0, count)

	for i := int32(0); i < count; i++ {
		var dev cuDevice
		dev.ordinal = i

		if r := d.cuDeviceGet(&dev.handle, i); r != cudaSuccess {
			return nil, d.wrap("cuDeviceGet", r)
		}

		var name [256]byte
		if r := d.cuDeviceGetName(&name[0], int32(len(name)), dev.handle); r != cudaSuccess {
			return nil, d.wrap("cuDeviceGetName", r)
		}

		dev.name = cString(&name[0])

		var v int32
		if r := d.cuDeviceGetAttribute(&v, attrMultiprocessorCount, dev.handle); r == cudaSuccess {
			dev.sms = int(v)
		}

		if r := d.cuDeviceGetAttribute(&v, attrComputeCapabilityMajor, dev.handle); r == cudaSuccess {
			dev.major = int(v)
		}

		if r := d.cuDeviceGetAttribute(&v, attrComputeCapabilityMinor, dev.handle); r == cudaSuccess {
			dev.minor = int(v)
		}

		var mem uintptr
		if r := d.cuDeviceTotalMem(&mem, dev.handle); r == cudaSuccess {
			dev.memory = uint64(mem)
		}

		devs = append(devs, dev)
	}

	return devs, nil
}

// errNoDevices is returned when the driver reports zero devices.
var errNoDevices = errors.New("no CUDA devices found")
