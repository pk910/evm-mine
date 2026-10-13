package opencl

import (
	"context"
	"crypto/rand"
	"fmt"
	"math/big"
	"os"
	"path/filepath"
	"testing"

	"github.com/ethereum/go-ethereum/params"
	"github.com/sirupsen/logrus"
	"github.com/stretchr/testify/require"

	"github.com/pk910/evm-mine/internal/create2"
	"github.com/pk910/evm-mine/internal/device"
	"github.com/pk910/evm-mine/internal/device/devicetest"
	"github.com/pk910/evm-mine/internal/nick"
	"github.com/pk910/evm-mine/internal/pattern"
	"github.com/pk910/evm-mine/internal/search"
)

func testLog() logrus.FieldLogger {
	log := logrus.New()
	log.SetLevel(logrus.DebugLevel)

	return log
}

// testDevices returns the OpenCL GPUs or skips the test.
func testDevices(t testing.TB) []device.Device {
	t.Helper()

	p := NewProvider(testLog())
	if err := p.Available(); err != nil {
		t.Skipf("OpenCL unavailable: %v", err)
	}

	devs, err := p.Devices(context.Background())
	require.NoError(t, err)

	if len(devs) == 0 {
		t.Skip("no OpenCL GPU devices")
	}

	return devs
}

func TestSourcesInSync(t *testing.T) {
	for embedded, original := range sourceFiles {
		got, err := sourceFS.ReadFile("sources/" + embedded)
		require.NoError(t, err, embedded)

		want, err := os.ReadFile(filepath.Join("..", "..", "..", "kernels", original))
		require.NoError(t, err, original)

		require.Equal(t, string(want), string(got),
			"embedded %s differs from kernels/%s; run `go generate ./internal/device/opencl/`", embedded, original)
	}
}

func TestProviderInfo(t *testing.T) {
	devs := testDevices(t)

	for _, d := range devs {
		info := d.Info()
		require.Equal(t, device.BackendOpenCL, info.Backend)
		require.NotEmpty(t, info.Name)
		t.Logf("%s: %s (%s) %d CUs %d MB", info.ID(), info.Name, info.Vendor, info.ComputeUnits, info.Memory>>20)
	}
}

// Conformance batches are small so the suite's 3-nibble report pattern
// (one hit per 4096 candidates) stays well below the 32-slot hit buffer:
// nick 128 work-items x 256 iters = 32768 counters, create2 16384 counters.
const (
	conformanceNickBatch    = 128
	conformanceCreate2Batch = 16384
)

func TestConformance(t *testing.T) {
	devs := testDevices(t)

	for _, d := range devs {
		t.Run(d.Info().ID(), func(t *testing.T) {
			for _, iters := range []int{256, 64} {
				opts := device.Options{Batch: conformanceNickBatch, KernelIters: iters}
				t.Run(fmt.Sprintf("nick/iters=%d", iters), func(t *testing.T) {
					devicetest.RunCase(t, testLog(), d, opts, devicetest.NickCase(t))
				})
			}

			for _, c := range devicetest.Create2Cases(t) {
				t.Run(c.Name, func(t *testing.T) {
					devicetest.RunCase(t, testLog(), d, device.Options{Batch: conformanceCreate2Batch}, c)
				})
			}
		})
	}
}

// TestDefaultBatch opens with the default batch sizes and checks that a
// full-size chunk runs and reports verified hits.
func TestDefaultBatch(t *testing.T) {
	devs := testDevices(t)

	for _, c := range []devicetest.Case{devicetest.NickCase(t), devicetest.Create2Cases(t)[0]} {
		t.Run(c.Name, func(t *testing.T) {
			w, err := devs[0].Open(context.Background(), testLog(), c.Spec, device.Options{})
			require.NoError(t, err)

			defer w.Close()

			start := uint64(1) << 50
			known := start + 12345
			ref := c.Reference(known)

			target, err := pattern.Parse(fmt.Sprintf("0x%x", ref[:5]), "", "")
			require.NoError(t, err)

			hits, err := w.Run(context.Background(), start, target.Compile())
			require.NoError(t, err)

			found := false
			for _, h := range hits {
				require.Equal(t, c.Reference(h.Counter), h.Address)
				found = found || h.Counter == known
			}

			require.True(t, found, "known counter not reported (%d hits)", len(hits))
			t.Logf("%s: chunk %d, %d hits", c.Name, w.ChunkSize(), len(hits))
		})
	}
}

func TestBadKernelIters(t *testing.T) {
	devs := testDevices(t)

	c := devicetest.NickCase(t)

	_, err := devs[0].Open(context.Background(), testLog(), c.Spec, device.Options{KernelIters: 128})
	require.Error(t, err)
}

func nickSpec(tb testing.TB) *search.Spec {
	tb.Helper()

	var sb [6]byte
	_, err := rand.Read(sb[:])
	require.NoError(tb, err)

	p := nick.Params{
		Initcode: []byte{0x60, 0x42, 0x50, 0x00},
		GasLimit: 250000,
		GasPrice: new(big.Int).Mul(big.NewInt(1000), big.NewInt(params.GWei)),
		R:        big.NewInt(0x0539),
		SBase:    new(big.Int).SetBytes(sb[:]),
		V:        27,
	}

	target, err := pattern.Parse("0x0123456789abcdef0123456789abcdef01234567", "", "")
	require.NoError(tb, err)

	spec, err := p.Spec(target)
	require.NoError(tb, err)

	return spec
}

func create2Spec(tb testing.TB, factory string) *search.Spec {
	tb.Helper()

	p, err := create2.NewParams(factory, "0x60425000", "", "", "", false, nil)
	require.NoError(tb, err)

	target, err := pattern.Parse("0x0123456789abcdef0123456789abcdef01234567", "", "")
	require.NoError(tb, err)

	spec, err := p.Spec(target)
	require.NoError(tb, err)

	return spec
}

func benchSpec(b *testing.B, spec *search.Spec, opts device.Options) {
	b.Helper()

	devs := testDevices(b)

	w, err := devs[0].Open(context.Background(), testLog(), spec, opts)
	require.NoError(b, err)

	defer w.Close()

	report := spec.Report
	start := uint64(1) << 40

	// warm-up
	_, err = w.Run(context.Background(), start, report)
	require.NoError(b, err)

	b.ResetTimer()

	for i := 0; i < b.N; i++ {
		start += w.ChunkSize()

		_, err := w.Run(context.Background(), start, report)
		require.NoError(b, err)
	}

	b.StopTimer()

	total := float64(w.ChunkSize()) * float64(b.N)
	b.ReportMetric(total/b.Elapsed().Seconds()/1e6, "MH/s")
}

func BenchmarkNick(b *testing.B) {
	for _, iters := range []int{64, 256} {
		b.Run("iters="+big.NewInt(int64(iters)).String(), func(b *testing.B) {
			benchSpec(b, nickSpec(b), device.Options{KernelIters: iters})
		})
	}
}

func BenchmarkCreate2(b *testing.B) {
	b.Run("canonical", func(b *testing.B) { benchSpec(b, create2Spec(b, "canonical"), device.Options{}) })
	b.Run("createx-hashed", func(b *testing.B) { benchSpec(b, create2Spec(b, "createx"), device.Options{}) })
}
