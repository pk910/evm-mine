package opencl

import (
	"embed"
	"fmt"
)

// The OpenCL kernels live in kernels/ (shared with CUDA). go:embed cannot
// reach outside the package directory, so the files are mirrored into
// sources/ and TestSourcesInSync fails when they drift.
//
//go:generate sh -c "cp ../../../kernels/common/platform.h ../../../kernels/common/secp256k1.h ../../../kernels/common/keccak.h ../../../kernels/common/match.h ../../../kernels/common/nick.h ../../../kernels/common/create2.h ../../../kernels/opencl/nick.cl ../../../kernels/opencl/create2.cl sources/"
//go:embed sources/*
var sourceFS embed.FS

// sourceFiles maps the embedded copies to their originals under kernels/.
var sourceFiles = map[string]string{
	"platform.h":  "common/platform.h",
	"secp256k1.h": "common/secp256k1.h",
	"keccak.h":    "common/keccak.h",
	"match.h":     "common/match.h",
	"nick.h":      "common/nick.h",
	"create2.h":   "common/create2.h",
	"nick.cl":     "opencl/nick.cl",
	"create2.cl":  "opencl/create2.cl",
}

// Program source order (see kernels/opencl/README.md).
var (
	nickSources    = []string{"platform.h", "secp256k1.h", "keccak.h", "match.h", "nick.h", "nick.cl"}
	create2Sources = []string{"platform.h", "keccak.h", "match.h", "create2.h", "create2.cl"}
)

// loadSources returns the embedded sources in program order.
func loadSources(names []string) ([][]byte, error) {
	out := make([][]byte, 0, len(names))
	for _, n := range names {
		b, err := sourceFS.ReadFile("sources/" + n)
		if err != nil {
			return nil, fmt.Errorf("embedded kernel source %s: %w", n, err)
		}

		out = append(out, b)
	}

	return out, nil
}
