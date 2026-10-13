//go:build darwin && cgo

package metal

import (
	"context"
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

func testDevice(t *testing.T) (device.Device, logrus.FieldLogger) {
	t.Helper()

	log := logrus.New()
	log.SetLevel(logrus.WarnLevel)

	p := NewProvider(log)
	if err := p.Available(); err != nil {
		t.Skipf("metal unavailable: %v", err)
	}

	devs, err := p.Devices(context.Background())
	require.NoError(t, err)
	require.NotEmpty(t, devs)

	return devs[0], log
}

func TestConformance(t *testing.T) {
	dev, log := testDevice(t)

	t.Run("default", func(t *testing.T) {
		devicetest.Run(t, log, dev, device.Options{})
	})

	t.Run("iters64", func(t *testing.T) {
		devicetest.Run(t, log, dev, device.Options{KernelIters: 64})
	})
}

// benchSpecs builds never-matching nick and create2 specs for benchmarks.
func benchSpecs(b *testing.B) (nickSpec, create2Spec *search.Spec) {
	b.Helper()

	target, err := pattern.Parse("", "", "0x0123456789abcdef0123456789abcdef01234567")
	require.NoError(b, err)

	p := nick.Params{
		Initcode: []byte{0x60, 0x42, 0x50, 0x00},
		GasLimit: 250000,
		GasPrice: big.NewInt(1e12),
		R:        big.NewInt(0x0539),
		SBase:    big.NewInt(0x1337),
		V:        27,
	}

	nickSpec, err = p.Spec(target)
	require.NoError(b, err)

	c2, err := create2.NewParams("canonical", "0x60425000", "", "", "", false, nil)
	require.NoError(b, err)

	create2Spec, err = c2.Spec(target)
	require.NoError(b, err)

	return nickSpec, create2Spec
}

func benchSpec(b *testing.B, spec *search.Spec, opts device.Options) {
	b.Helper()

	log := logrus.New()
	log.SetLevel(logrus.WarnLevel)

	p := NewProvider(log)
	if err := p.Available(); err != nil {
		b.Skipf("metal unavailable: %v", err)
	}

	devs, err := p.Devices(context.Background())
	require.NoError(b, err)

	w, err := devs[0].Open(context.Background(), log, spec, opts)
	require.NoError(b, err)

	defer w.Close()

	start := uint64(1) << 40
	report := spec.Report

	_, err = w.Run(context.Background(), start, report)
	require.NoError(b, err)

	b.ResetTimer()

	for i := 0; i < b.N; i++ {
		_, err := w.Run(context.Background(), start, report)
		require.NoError(b, err)

		start += w.ChunkSize()
	}

	b.StopTimer()
	b.ReportMetric(float64(w.ChunkSize())*float64(b.N)/b.Elapsed().Seconds()/1e6, "MH/s")
}

func BenchmarkNick256(b *testing.B) {
	spec, _ := benchSpecs(b)
	benchSpec(b, spec, device.Options{KernelIters: 256})
}

func BenchmarkNick64(b *testing.B) {
	spec, _ := benchSpecs(b)
	benchSpec(b, spec, device.Options{KernelIters: 64})
}

func BenchmarkCreate2(b *testing.B) {
	_, spec := benchSpecs(b)
	benchSpec(b, spec, device.Options{})
}
