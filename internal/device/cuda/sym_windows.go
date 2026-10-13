//go:build windows

package cuda

import (
	"errors"
	"fmt"
	"syscall"

	"github.com/ebitengine/purego"
)

// loadLibrary opens the first library in names that can be loaded.
func loadLibrary(names []string) (uintptr, error) {
	errs := make([]error, 0, len(names))

	for _, n := range names {
		h, err := syscall.LoadLibrary(n)
		if err == nil {
			return uintptr(h), nil
		}

		errs = append(errs, fmt.Errorf("%s: %w", n, err))
	}

	return 0, errors.Join(errs...)
}

// registerFunc binds fptr to the named symbol of handle.
func registerFunc(fptr any, handle uintptr, name string) error {
	addr, err := syscall.GetProcAddress(syscall.Handle(handle), name)
	if err != nil {
		return fmt.Errorf("symbol %s: %w", name, err)
	}

	purego.RegisterFunc(fptr, addr)

	return nil
}
