package metal

import "embed"

// The shader sources are copied from kernels/metal (go:embed cannot reach
// outside the package directory). sources_test.go keeps them in sync.
//
//go:generate cp ../../../kernels/metal/nick.metal ../../../kernels/metal/create2.metal sources/
//go:embed sources/*.metal
var sources embed.FS

// shaderSource returns the embedded Metal source with the given file name.
func shaderSource(name string) (string, error) {
	b, err := sources.ReadFile("sources/" + name)
	if err != nil {
		return "", err
	}

	return string(b), nil
}
