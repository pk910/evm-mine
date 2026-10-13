//go:build !windows

package opencl

import (
	"errors"
	"runtime"

	"github.com/ebitengine/purego"
)

// libraryNames lists the OpenCL ICD loader candidates per OS.
func libraryNames() []string {
	switch runtime.GOOS {
	case "darwin":
		return []string{"/System/Library/Frameworks/OpenCL.framework/OpenCL"}
	default:
		return []string{"libOpenCL.so.1", "libOpenCL.so"}
	}
}

func openLibrary(name string) (uintptr, error) {
	h, err := purego.Dlopen(name, purego.RTLD_NOW|purego.RTLD_GLOBAL)
	if err != nil {
		return 0, err
	}

	if h == 0 {
		return 0, errors.New("dlopen returned a null handle")
	}

	return h, nil
}

func lookupSymbol(handle uintptr, name string) (uintptr, error) {
	return purego.Dlsym(handle, name)
}
