package cuda

import (
	"bytes"
	"compress/gzip"
	"embed"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"sync"
)

// The fatbins are produced by `make kernels-docker` (kernels/cuda/Makefile)
// and committed, so `go install` yields a CUDA-capable binary without any
// toolkit. README.md keeps the embed pattern valid even without blobs.
//
//go:embed fatbin/README.md fatbin/*.fatbin.gz
var fatbinFS embed.FS

// errNoKernels is returned when the blobs are missing from the build.
var errNoKernels = errors.New("CUDA kernels are not embedded in this build (run make kernels-docker)")

var (
	imageMu    sync.Mutex
	imageCache = make(map[string][]byte, 2)
)

// kernelImage returns the decompressed fatbin for name ("nick" or "create2").
func kernelImage(name string) ([]byte, error) {
	imageMu.Lock()
	defer imageMu.Unlock()

	if img, ok := imageCache[name]; ok {
		return img, nil
	}

	data, err := fatbinFS.ReadFile("fatbin/" + name + ".fatbin.gz")
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return nil, errNoKernels
		}

		return nil, fmt.Errorf("read embedded kernel %s: %w", name, err)
	}

	zr, err := gzip.NewReader(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("decompress kernel %s: %w", name, err)
	}

	img, err := io.ReadAll(zr)
	if err != nil {
		return nil, fmt.Errorf("decompress kernel %s: %w", name, err)
	}

	if err := zr.Close(); err != nil {
		return nil, fmt.Errorf("decompress kernel %s: %w", name, err)
	}

	// NUL-terminate: cuModuleLoadData accepts fatbin images by content, but a
	// trailing zero is harmless and protects against text-image parsing.
	img = append(img, 0)
	imageCache[name] = img

	return img, nil
}

// kernelsEmbedded reports whether the nick fatbin is present.
func kernelsEmbedded() error {
	_, err := fatbinFS.ReadFile("fatbin/nick.fatbin.gz")
	if err != nil {
		return errNoKernels
	}

	return nil
}
