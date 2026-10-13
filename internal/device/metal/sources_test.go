package metal

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
)

// TestSourcesInSync fails when the embedded shader copies drift from the
// canonical sources in kernels/metal (run `go generate ./internal/device/metal`).
func TestSourcesInSync(t *testing.T) {
	for _, name := range []string{"nick.metal", "create2.metal"} {
		embedded, err := shaderSource(name)
		require.NoError(t, err)

		canonical, err := os.ReadFile(filepath.Join("..", "..", "..", "kernels", "metal", name))
		require.NoError(t, err, "canonical source %s", name)

		require.Equal(t, string(canonical), embedded,
			"%s is out of sync; run: go generate ./internal/device/metal", name)
	}
}
