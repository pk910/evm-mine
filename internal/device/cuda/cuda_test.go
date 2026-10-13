package cuda

import (
	"context"
	"crypto/rand"
	"fmt"
	"math/big"
	"testing"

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
	log.SetLevel(logrus.WarnLevel)

	return log
}

func cudaDevices(tb testing.TB) []device.Device {
	tb.Helper()

	p := NewProvider(testLog())
	if err := p.Available(); err != nil {
		tb.Skipf("CUDA unavailable: %v", err)
	}

	devs, err := p.Devices(context.Background())
	require.NoError(tb, err)
	require.NotEmpty(tb, devs)

	return devs
}

// TestConformance runs the shared suite. The suite reports about one match
// per 4096 candidates and expects every match back, while the device hit
// buffer holds search.HitSlots entries per Run, so the batches are kept
// small enough that a Run yields only a handful of matches.
func TestConformance(t *testing.T) {
	for _, dev := range cudaDevices(t) {
		t.Run(dev.Info().ID(), func(t *testing.T) {
			nickCase := devicetest.NickCase(t)

			t.Run("nick-256", func(t *testing.T) {
				// 256 threads x 256 iters = 65536 counters per Run
				devicetest.RunCase(t, testLog(), dev, device.Options{Batch: 256, KernelIters: 256}, nickCase)
			})
			t.Run("nick-64", func(t *testing.T) {
				// 256 threads x 64 iters = 16384 counters per Run
				devicetest.RunCase(t, testLog(), dev, device.Options{Batch: 256, KernelIters: 64}, nickCase)
			})

			for _, c := range devicetest.Create2Cases(t) {
				t.Run(c.Name, func(t *testing.T) {
					devicetest.RunCase(t, testLog(), dev, device.Options{Batch: 1 << 14}, c)
				})
			}
		})
	}
}

// TestDefaultBatch exercises the default (large) launch configuration with
// a pattern tight enough for the hit buffer and checks every hit.
func TestDefaultBatch(t *testing.T) {
	devs := cudaDevices(t)

	cases := append([]devicetest.Case{devicetest.NickCase(t)}, devicetest.Create2Cases(t)[0])
	for _, c := range cases {
		t.Run(c.Name, func(t *testing.T) {
			w, err := devs[0].Open(context.Background(), testLog(), c.Spec, device.Options{})
			require.NoError(t, err)

			defer w.Close()

			// 6 nibbles: about 16 matches per 2^28 counters.
			start := uint64(0x5555_0000_0000_0000)
			ref := c.Reference(start + 12345)

			target, err := pattern.Parse(fmt.Sprintf("0x%x", ref[:3]), "", "")
			require.NoError(t, err)

			hits, err := w.Run(context.Background(), start, target.Compile())
			require.NoError(t, err)
			require.NotEmpty(t, hits)
			require.Less(t, len(hits), search.HitSlots)

			found := false
			for _, h := range hits {
				require.GreaterOrEqual(t, h.Counter, start)
				require.Less(t, h.Counter-start, w.ChunkSize())
				require.Equal(t, c.Reference(h.Counter), h.Address, "counter %d", h.Counter)

				if h.Counter == start+12345 {
					found = true
				}
			}

			require.True(t, found, "known counter not reported")
			t.Logf("%s: %d hits in a chunk of %d", c.Name, len(hits), w.ChunkSize())
		})
	}
}

func TestEndOfSpace(t *testing.T) {
	devs := cudaDevices(t)
	c := devicetest.Create2Cases(t)[0]

	w, err := devs[0].Open(context.Background(), testLog(), c.Spec, device.Options{Batch: 1 << 16})
	require.NoError(t, err)

	defer w.Close()

	target, err := pattern.Parse("0x0", "", "")
	require.NoError(t, err)

	start := search.MaxCounter - 100
	hits, err := w.Run(context.Background(), start, target.Compile())
	require.NoError(t, err)

	for _, h := range hits {
		require.GreaterOrEqual(t, h.Counter, start)
		require.Equal(t, c.Reference(h.Counter), h.Address)
	}
}

func neverMatching(tb testing.TB) pattern.Target {
	tb.Helper()

	var b [20]byte
	_, err := rand.Read(b[:])
	require.NoError(tb, err)

	target, err := pattern.Parse("", "", fmt.Sprintf("0x%x", b[:]))
	require.NoError(tb, err)

	return target
}

func benchSpec(b *testing.B, mode search.Mode) *search.Spec {
	b.Helper()

	target := neverMatching(b)

	switch mode {
	case search.ModeNick:
		p := nick.Params{
			Initcode: []byte{0x60, 0x42, 0x50, 0x00},
			GasLimit: 250000,
			GasPrice: big.NewInt(1e12),
			R:        big.NewInt(0x0539),
			SBase:    big.NewInt(0x1337),
			V:        27,
		}

		spec, err := p.Spec(target)
		require.NoError(b, err)

		return spec
	default:
		p, err := create2.NewParams("canonical", "0x60425000", "", "", "", false, nil)
		require.NoError(b, err)

		spec, err := p.Spec(target)
		require.NoError(b, err)

		return spec
	}
}

func benchmark(b *testing.B, mode search.Mode, opts device.Options) {
	b.Helper()

	devs := cudaDevices(b)
	spec := benchSpec(b, mode)

	w, err := devs[0].Open(context.Background(), testLog(), spec, opts)
	require.NoError(b, err)

	defer w.Close()

	report := spec.Report
	counter := uint64(1) << 40

	// warm-up
	_, err = w.Run(context.Background(), counter, report)
	require.NoError(b, err)

	b.ResetTimer()

	total := uint64(0)
	for i := 0; i < b.N; i++ {
		_, err := w.Run(context.Background(), counter, report)
		require.NoError(b, err)

		counter += w.ChunkSize()
		total += w.ChunkSize()
	}

	b.StopTimer()
	b.ReportMetric(float64(total)/b.Elapsed().Seconds()/1e6, "MH/s")
}

func BenchmarkNick256(b *testing.B) { benchmark(b, search.ModeNick, device.Options{KernelIters: 256}) }
func BenchmarkNick64(b *testing.B)  { benchmark(b, search.ModeNick, device.Options{KernelIters: 64}) }
func BenchmarkCreate2(b *testing.B) { benchmark(b, search.ModeCreate2, device.Options{}) }
