//go:build windows

package opencl

import (
	"syscall"
)

func libraryNames() []string {
	return []string{"OpenCL.dll"}
}

func openLibrary(name string) (uintptr, error) {
	h, err := syscall.LoadLibrary(name)
	if err != nil {
		return 0, err
	}

	return uintptr(h), nil
}

func lookupSymbol(handle uintptr, name string) (uintptr, error) {
	p, err := syscall.GetProcAddress(syscall.Handle(handle), name)
	if err != nil {
		return 0, err
	}

	return p, nil
}
