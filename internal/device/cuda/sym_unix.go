//go:build !windows

package cuda

import (
	"errors"
	"fmt"

	"github.com/ebitengine/purego"
)

// loadLibrary opens the first library in names that can be loaded.
func loadLibrary(names []string) (uintptr, error) {
	errs := make([]error, 0, len(names))

	for _, n := range names {
		h, err := purego.Dlopen(n, purego.RTLD_NOW|purego.RTLD_GLOBAL)
		if err == nil {
			return h, nil
		}

		errs = append(errs, fmt.Errorf("%s: %w", n, err))
	}

	return 0, errors.Join(errs...)
}

// registerFunc binds fptr to the named symbol of handle.
func registerFunc(fptr any, handle uintptr, name string) error {
	addr, err := purego.Dlsym(handle, name)
	if err != nil {
		return fmt.Errorf("symbol %s: %w", name, err)
	}

	purego.RegisterFunc(fptr, addr)

	return nil
}
