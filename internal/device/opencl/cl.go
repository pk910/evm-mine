package opencl

import (
	"errors"
	"fmt"
	"reflect"
	"strings"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

// OpenCL constants (from CL/cl.h); the headers are not required at build time.
const (
	clSuccess = 0

	clDeviceTypeGPU uint64 = 1 << 2

	clPlatformName    uint32 = 0x0902
	clPlatformVersion uint32 = 0x0901

	clDeviceMaxComputeUnits    uint32 = 0x1002
	clDeviceMaxWorkGroupSize   uint32 = 0x1004
	clDeviceGlobalMemSize      uint32 = 0x101F
	clDeviceName               uint32 = 0x102B
	clDeviceVendor             uint32 = 0x102C
	clDriverVersion            uint32 = 0x102D
	clDeviceVersion            uint32 = 0x102F
	clMemReadWrite             uint64 = 1 << 0
	clMemReadOnly              uint64 = 1 << 2
	clMemCopyHostPtr           uint64 = 1 << 5
	clProgramBinarySizes       uint32 = 0x1165
	clProgramBinaries          uint32 = 0x1166
	clProgramBuildLog          uint32 = 0x1183
	clTrue                     uint32 = 1
	clDeviceNotFound           int32  = -1
	clBuildProgramFailure      int32  = -11
	clInvalidBinary            int32  = -42
	clInvalidProgramExecutable int32  = -45
)

var errorNames = map[int32]string{
	-1:  "CL_DEVICE_NOT_FOUND",
	-2:  "CL_DEVICE_NOT_AVAILABLE",
	-3:  "CL_COMPILER_NOT_AVAILABLE",
	-4:  "CL_MEM_OBJECT_ALLOCATION_FAILURE",
	-5:  "CL_OUT_OF_RESOURCES",
	-6:  "CL_OUT_OF_HOST_MEMORY",
	-11: "CL_BUILD_PROGRAM_FAILURE",
	-30: "CL_INVALID_VALUE",
	-32: "CL_INVALID_PLATFORM",
	-33: "CL_INVALID_DEVICE",
	-34: "CL_INVALID_CONTEXT",
	-36: "CL_INVALID_COMMAND_QUEUE",
	-38: "CL_INVALID_MEM_OBJECT",
	-42: "CL_INVALID_BINARY",
	-44: "CL_INVALID_PROGRAM",
	-45: "CL_INVALID_PROGRAM_EXECUTABLE",
	-46: "CL_INVALID_KERNEL_NAME",
	-48: "CL_INVALID_KERNEL",
	-49: "CL_INVALID_ARG_INDEX",
	-50: "CL_INVALID_ARG_VALUE",
	-51: "CL_INVALID_ARG_SIZE",
	-52: "CL_INVALID_KERNEL_ARGS",
	-54: "CL_INVALID_WORK_GROUP_SIZE",
	-57: "CL_INVALID_EVENT_WAIT_LIST",
	-58: "CL_INVALID_EVENT",
	-59: "CL_INVALID_OPERATION",
	-61: "CL_INVALID_BUFFER_SIZE",
}

// clError is an OpenCL status code.
type clError int32

func (e clError) Error() string {
	if name, ok := errorNames[int32(e)]; ok {
		return fmt.Sprintf("%s (%d)", name, int32(e))
	}

	return fmt.Sprintf("OpenCL error %d", int32(e))
}

func check(op string, code int32) error {
	if code == clSuccess {
		return nil
	}

	return fmt.Errorf("%s: %w", op, clError(code))
}

// library holds the dynamically loaded OpenCL entry points.
type library struct {
	path string

	getPlatformIDs          func(num uint32, platforms *uintptr, numRet *uint32) int32
	getPlatformInfo         func(platform uintptr, param uint32, size uintptr, value unsafe.Pointer, sizeRet *uintptr) int32
	getDeviceIDs            func(platform uintptr, devType uint64, num uint32, devices *uintptr, numRet *uint32) int32
	getDeviceInfo           func(dev uintptr, param uint32, size uintptr, value unsafe.Pointer, sizeRet *uintptr) int32
	createContext           func(props *uintptr, num uint32, devices *uintptr, notify, user uintptr, errRet *int32) uintptr
	createCommandQueue      func(ctx, dev uintptr, props uint64, errRet *int32) uintptr
	createProgramWithSource func(ctx uintptr, count uint32, strs **byte, lengths *uintptr, errRet *int32) uintptr
	createProgramWithBinary func(ctx uintptr, num uint32, devices *uintptr, lengths *uintptr, binaries **byte, status *int32, errRet *int32) uintptr
	buildProgram            func(prog uintptr, num uint32, devices *uintptr, options *byte, notify, user uintptr) int32
	getProgramBuildInfo     func(prog, dev uintptr, param uint32, size uintptr, value unsafe.Pointer, sizeRet *uintptr) int32
	getProgramInfo          func(prog uintptr, param uint32, size uintptr, value unsafe.Pointer, sizeRet *uintptr) int32
	createKernel            func(prog uintptr, name *byte, errRet *int32) uintptr
	setKernelArg            func(kernel uintptr, idx uint32, size uintptr, value unsafe.Pointer) int32
	createBuffer            func(ctx uintptr, flags uint64, size uintptr, host unsafe.Pointer, errRet *int32) uintptr
	enqueueWriteBuffer      func(queue, buf uintptr, blocking uint32, offset, size uintptr, ptr unsafe.Pointer, numEv uint32, evList, ev *uintptr) int32
	enqueueReadBuffer       func(queue, buf uintptr, blocking uint32, offset, size uintptr, ptr unsafe.Pointer, numEv uint32, evList, ev *uintptr) int32
	enqueueFillBuffer       func(queue, buf uintptr, pat unsafe.Pointer, patSize, offset, size uintptr, numEv uint32, evList, ev *uintptr) int32
	enqueueNDRangeKernel    func(queue, kernel uintptr, dim uint32, globalOff, globalSize, localSize *uintptr, numEv uint32, evList, ev *uintptr) int32
	finish                  func(queue uintptr) int32
	releaseMemObject        func(mem uintptr) int32
	releaseKernel           func(kernel uintptr) int32
	releaseProgram          func(prog uintptr) int32
	releaseCommandQueue     func(queue uintptr) int32
	releaseContext          func(ctx uintptr) int32
}

var (
	libOnce sync.Once
	libInst *library
	libErr  error
)

// loadLibrary loads the OpenCL ICD loader once per process.
func loadLibrary() (*library, error) {
	libOnce.Do(func() {
		libInst, libErr = openOpenCL()
	})

	return libInst, libErr
}

func openOpenCL() (*library, error) {
	var (
		handle uintptr
		errs   []error
		path   string
	)

	for _, name := range libraryNames() {
		h, err := openLibrary(name)
		if err == nil {
			handle, path = h, name

			break
		}

		errs = append(errs, fmt.Errorf("%s: %w", name, err))
	}

	if handle == 0 {
		return nil, fmt.Errorf("OpenCL library not found: %w", errors.Join(errs...))
	}

	l := &library{path: path}

	symbols := []struct {
		name string
		fn   any
	}{
		{"clGetPlatformIDs", &l.getPlatformIDs},
		{"clGetPlatformInfo", &l.getPlatformInfo},
		{"clGetDeviceIDs", &l.getDeviceIDs},
		{"clGetDeviceInfo", &l.getDeviceInfo},
		{"clCreateContext", &l.createContext},
		{"clCreateCommandQueue", &l.createCommandQueue},
		{"clCreateProgramWithSource", &l.createProgramWithSource},
		{"clCreateProgramWithBinary", &l.createProgramWithBinary},
		{"clBuildProgram", &l.buildProgram},
		{"clGetProgramBuildInfo", &l.getProgramBuildInfo},
		{"clGetProgramInfo", &l.getProgramInfo},
		{"clCreateKernel", &l.createKernel},
		{"clSetKernelArg", &l.setKernelArg},
		{"clCreateBuffer", &l.createBuffer},
		{"clEnqueueWriteBuffer", &l.enqueueWriteBuffer},
		{"clEnqueueReadBuffer", &l.enqueueReadBuffer},
		{"clEnqueueFillBuffer", &l.enqueueFillBuffer},
		{"clEnqueueNDRangeKernel", &l.enqueueNDRangeKernel},
		{"clFinish", &l.finish},
		{"clReleaseMemObject", &l.releaseMemObject},
		{"clReleaseKernel", &l.releaseKernel},
		{"clReleaseProgram", &l.releaseProgram},
		{"clReleaseCommandQueue", &l.releaseCommandQueue},
		{"clReleaseContext", &l.releaseContext},
	}

	for _, s := range symbols {
		addr, err := lookupSymbol(handle, s.name)
		if err != nil || addr == 0 {
			return nil, fmt.Errorf("%s: symbol %s not found (OpenCL 1.2 required): %w", path, s.name, err)
		}

		if err := registerFunc(s.fn, addr); err != nil {
			return nil, fmt.Errorf("%s: %w", s.name, err)
		}
	}

	return l, nil
}

// registerFunc binds a C entry point to a Go function pointer, converting
// purego's panics into errors.
func registerFunc(fptr any, addr uintptr) (err error) {
	defer func() {
		if r := recover(); r != nil {
			err = fmt.Errorf("register %s: %v", reflect.TypeOf(fptr).Elem(), r)
		}
	}()

	purego.RegisterFunc(fptr, addr)

	return nil
}

// --- small typed helpers over the raw entry points ---

func (l *library) platformIDs() ([]uintptr, error) {
	var n uint32
	if code := l.getPlatformIDs(0, nil, &n); code != clSuccess {
		if code == clDeviceNotFound || code == -1001 { // CL_PLATFORM_NOT_FOUND_KHR
			return nil, nil
		}

		return nil, check("clGetPlatformIDs", code)
	}

	if n == 0 {
		return nil, nil
	}

	ids := make([]uintptr, n)
	if err := check("clGetPlatformIDs", l.getPlatformIDs(n, &ids[0], nil)); err != nil {
		return nil, err
	}

	return ids, nil
}

func (l *library) platformString(platform uintptr, param uint32) string {
	var size uintptr
	if l.getPlatformInfo(platform, param, 0, nil, &size) != clSuccess || size == 0 {
		return ""
	}

	buf := make([]byte, size)
	if l.getPlatformInfo(platform, param, size, unsafe.Pointer(&buf[0]), nil) != clSuccess {
		return ""
	}

	return strings.TrimRight(string(buf), "\x00")
}

func (l *library) deviceIDs(platform uintptr, devType uint64) ([]uintptr, error) {
	var n uint32

	code := l.getDeviceIDs(platform, devType, 0, nil, &n)
	if code == clDeviceNotFound || n == 0 {
		return nil, nil
	}

	if err := check("clGetDeviceIDs", code); err != nil {
		return nil, err
	}

	ids := make([]uintptr, n)
	if err := check("clGetDeviceIDs", l.getDeviceIDs(platform, devType, n, &ids[0], nil)); err != nil {
		return nil, err
	}

	return ids, nil
}

func (l *library) deviceString(dev uintptr, param uint32) string {
	var size uintptr
	if l.getDeviceInfo(dev, param, 0, nil, &size) != clSuccess || size == 0 {
		return ""
	}

	buf := make([]byte, size)
	if l.getDeviceInfo(dev, param, size, unsafe.Pointer(&buf[0]), nil) != clSuccess {
		return ""
	}

	return strings.TrimSpace(strings.TrimRight(string(buf), "\x00"))
}

func (l *library) deviceUint32(dev uintptr, param uint32) uint32 {
	var v uint32
	if l.getDeviceInfo(dev, param, unsafe.Sizeof(v), unsafe.Pointer(&v), nil) != clSuccess {
		return 0
	}

	return v
}

func (l *library) deviceUint64(dev uintptr, param uint32) uint64 {
	var v uint64
	if l.getDeviceInfo(dev, param, unsafe.Sizeof(v), unsafe.Pointer(&v), nil) != clSuccess {
		return 0
	}

	return v
}

func (l *library) deviceSize(dev uintptr, param uint32) uintptr {
	var v uintptr
	if l.getDeviceInfo(dev, param, unsafe.Sizeof(v), unsafe.Pointer(&v), nil) != clSuccess {
		return 0
	}

	return v
}

func (l *library) buildLog(prog, dev uintptr) string {
	var size uintptr
	if l.getProgramBuildInfo(prog, dev, clProgramBuildLog, 0, nil, &size) != clSuccess || size == 0 {
		return ""
	}

	buf := make([]byte, size)
	if l.getProgramBuildInfo(prog, dev, clProgramBuildLog, size, unsafe.Pointer(&buf[0]), nil) != clSuccess {
		return ""
	}

	return strings.TrimSpace(strings.TrimRight(string(buf), "\x00"))
}

// programBinary returns the first device binary of a built program.
func (l *library) programBinary(prog uintptr) ([]byte, error) {
	var size uintptr
	if err := check("clGetProgramInfo(BINARY_SIZES)",
		l.getProgramInfo(prog, clProgramBinarySizes, unsafe.Sizeof(size), unsafe.Pointer(&size), nil)); err != nil {
		return nil, err
	}

	if size == 0 {
		return nil, errors.New("program binary size is 0")
	}

	bin := make([]byte, size)
	ptrs := []*byte{&bin[0]}

	if err := check("clGetProgramInfo(BINARIES)",
		l.getProgramInfo(prog, clProgramBinaries, unsafe.Sizeof(ptrs[0]), unsafe.Pointer(&ptrs[0]), nil)); err != nil {
		return nil, err
	}

	return bin, nil
}

// cString returns a NUL-terminated copy of s.
func cString(s string) []byte {
	b := make([]byte, len(s)+1)
	copy(b, s)

	return b
}
