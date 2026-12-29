package cpu

import (
	"context"
	"encoding/binary"
	"math/big"
	"math/bits"
	"runtime"
	"testing"
	"time"

	"github.com/ethereum/go-ethereum/params"
	"github.com/sirupsen/logrus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/pk910/evm-mine/internal/cpukernel"
	"github.com/pk910/evm-mine/internal/create2"
	"github.com/pk910/evm-mine/internal/device"
	"github.com/pk910/evm-mine/internal/device/devicetest"
	"github.com/pk910/evm-mine/internal/keccak"
	"github.com/pk910/evm-mine/internal/nick"
	"github.com/pk910/evm-mine/internal/pattern"
	"github.com/pk910/evm-mine/internal/search"
	"github.com/pk910/evm-mine/internal/secp"
)

func testLog() logrus.FieldLogger {
	l := logrus.New()
	l.SetLevel(logrus.WarnLevel)

	return l
}

func nickParams() nick.Params {
	return nick.Params{
		Initcode: []byte{0x60, 0x42, 0x50, 0x00},
		GasLimit: 250000,
		GasPrice: new(big.Int).Mul(big.NewInt(1000), big.NewInt(params.GWei)),
		R:        big.NewInt(0x0539),
		SBase:    big.NewInt(0x1337),
		V:        27,
	}
}

func allTarget(t *testing.T) pattern.Target {
	t.Helper()

	target, err := pattern.Parse("0x0", "", "")
	require.NoError(t, err)

	return target
}

func openCPU(t *testing.T, spec *search.Spec, threads int) device.Worker {
	t.Helper()

	devs, err := NewProvider(testLog()).Devices(context.Background())
	require.NoError(t, err)
	require.Len(t, devs, 1)

	w, err := devs[0].Open(context.Background(), testLog(), spec, device.Options{Threads: threads})
	require.NoError(t, err)

	return w
}

// everything is a report pattern that matches every address (one nibble of
// each value is impossible, so use a zero mask via an unconstrained pattern).
var everything = pattern.Pattern{}

func TestProvider(t *testing.T) {
	p := NewProvider(testLog())
	assert.Equal(t, device.BackendCPU, p.Backend())
	require.NoError(t, p.Available())

	devs, err := p.Devices(context.Background())
	require.NoError(t, err)
	require.Len(t, devs, 1)
	assert.Equal(t, "cpu:0", devs[0].Info().ID())
	assert.Equal(t, runtime.NumCPU(), devs[0].Info().ComputeUnits)
}

func TestNickRLPLanes(t *testing.T) {
	// Random public key -> the shift-built RLP lanes must equal the byte form.
	var pt secp.Affine
	pt.X = secp.FEFromBig(new(big.Int).SetBytes([]byte("some x coordinate value for test")))
	pt.Y = secp.FEFromBig(new(big.Int).SetBytes([]byte("and a y coordinate for the test!")))

	var pub [64]byte
	pt.X.PutBE32(pub[:32])
	pt.Y.PutBE32(pub[32:])

	h := keccak.Sum256SingleBlock(pub[:])

	rlp := make([]byte, 0, 23)
	rlp = append(rlp, 0xd6, 0x94)
	rlp = append(rlp, h[12:]...)
	rlp = append(rlp, 0x80)

	want := keccak.Sum256SingleBlock(rlp)

	got := nickLanes(&pt)
	gotDigest := keccak.Digest32(&got)
	assert.Equal(t, want, gotDigest)

	var wantAddr [20]byte
	copy(wantAddr[:], want[12:])
	assert.Equal(t, wantAddr, nickAddress(&pt))
}

func TestLanePatchMatchesKeccakHelpers(t *testing.T) {
	for _, off := range []int{0, 3, 24, 45, 56, 88, 127} {
		var want, got [25]uint64

		v := uint64(0x0102030405060708) * uint64(off+1)
		keccak.SetBytesBE(&want, off, v)
		newLanePatch(off).orBE(&got, v)
		assert.Equal(t, want, got, "offset %d", off)
	}

	var want, got [25]uint64

	digest := make([]byte, 32)
	for i := range digest {
		digest[i] = byte(i*13 + 7)
	}

	keccak.SetBytes(&want, search.Create2SaltOffset, digest)
	orDigest(&got,
		binary.LittleEndian.Uint64(digest[0:]),
		binary.LittleEndian.Uint64(digest[8:]),
		binary.LittleEndian.Uint64(digest[16:]),
		binary.LittleEndian.Uint64(digest[24:]))
	assert.Equal(t, want, got)

	_ = bits.ReverseBytes64
}

func TestNickMatchesReference(t *testing.T) {
	p := nickParams()
	spec, err := p.Spec(allTarget(t))
	require.NoError(t, err)

	pre, err := p.Precompute()
	require.NoError(t, err)

	w := openCPU(t, spec, 2)

	// Straddle a work unit boundary and end with a short run.
	start := uint64(workUnit - 300)
	cw := w.(*worker)
	cw.chunk = 700

	hits, err := w.Run(context.Background(), start, everything)
	require.NoError(t, err)
	require.Len(t, hits, 700)

	byCounter := make(map[uint64][20]byte, len(hits))
	for _, h := range hits {
		byCounter[h.Counter] = h.Address
	}

	for k := start; k < start+700; k++ {
		got, ok := byCounter[k]
		require.True(t, ok, "counter %d missing", k)
		require.Equal(t, pre.AddressForCounter(k), got, "counter %d", k)
	}
}

func TestCreate2MatchesReference(t *testing.T) {
	for _, c := range devicetest.Create2Cases(t) {
		t.Run(c.Name, func(t *testing.T) {
			w := openCPU(t, c.Spec, 2)
			cw := w.(*worker)
			cw.chunk = 500

			start := uint64(1<<40) + 12345

			hits, err := w.Run(context.Background(), start, everything)
			require.NoError(t, err)
			require.Len(t, hits, 500)

			for _, h := range hits {
				require.Equal(t, c.Reference(h.Counter), h.Address, "counter %d", h.Counter)
			}
		})
	}
}

// TestCreate2KernelMatchesScalar runs the same counters through the
// vectorised kernel and the scalar code with a pattern that passes about one
// candidate in 16, so batches with none, one and several hits all occur.
func TestCreate2KernelMatchesScalar(t *testing.T) {
	if !cpukernel.Available() {
		t.Skip("no cpu kernel in this build or on this CPU")
	}

	p, err := create2.NewParams("canonical", "0x60425000", "", "", "", false, nil)
	require.NoError(t, err)

	spec, err := p.Spec(allTarget(t))
	require.NoError(t, err)

	target, err := pattern.Parse("0xa", "", "")
	require.NoError(t, err)

	report := target.Compile()

	// not a whole number of work units or batches, so the scalar tail runs
	const chunk = 3*workUnit + 13

	start := uint64(1<<50) + 7

	run := func(kernel string) map[uint64][20]byte {
		require.NoError(t, cpukernel.Use(kernel))

		w := openCPU(t, spec, 3)
		cw := w.(*worker)
		cw.chunk = chunk
		require.Equal(t, kernel != "none", cw.create2.kernel)

		hits, err := w.Run(context.Background(), start, report)
		require.NoError(t, err)

		got := make(map[uint64][20]byte, len(hits))
		for _, h := range hits {
			_, dup := got[h.Counter]
			require.False(t, dup, "counter %d reported twice", h.Counter)

			got[h.Counter] = h.Address
		}

		return got
	}

	t.Cleanup(func() { require.NoError(t, cpukernel.Use("")) })

	want := run("none")
	require.NotEmpty(t, want)

	for _, name := range cpukernel.Kernels() {
		require.Equal(t, want, run(name), name)
	}
}

func TestNoFalseNegatives(t *testing.T) {
	p, err := create2.NewParams("canonical", "0x60425000", "", "", "", false, nil)
	require.NoError(t, err)

	spec, err := p.Spec(allTarget(t))
	require.NoError(t, err)

	target, err := pattern.Parse("0xab", "", "")
	require.NoError(t, err)

	report := target.Compile()

	w := openCPU(t, spec, 4)
	cw := w.(*worker)
	cw.chunk = 1 << 16

	start := uint64(99999)

	hits, err := w.Run(context.Background(), start, report)
	require.NoError(t, err)

	got := make(map[uint64][20]byte, len(hits))
	for _, h := range hits {
		got[h.Counter] = h.Address
	}

	want := 0
	for k := start; k < start+1<<16; k++ {
		a := p.AddressForCounter(k)
		if report.Matches(a) {
			want++
			require.Equal(t, a, got[k], "counter %d", k)
		}
	}

	require.Equal(t, want, len(got))
	require.Greater(t, want, 0)
}

func TestConformance(t *testing.T) {
	devs, err := NewProvider(testLog()).Devices(context.Background())
	require.NoError(t, err)

	// Four threads keep the suite fast under -race while still exercising the
	// work-stealing cursor.
	devicetest.Run(t, testLog(), devs[0], device.Options{Threads: 4})
}

func TestCancellation(t *testing.T) {
	p := nickParams()
	spec, err := p.Spec(allTarget(t))
	require.NoError(t, err)

	w := openCPU(t, spec, 2)
	cw := w.(*worker)
	cw.chunk = 1 << 30

	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		time.Sleep(50 * time.Millisecond)
		cancel()
	}()

	done := make(chan struct{})
	go func() {
		defer close(done)

		_, err := w.Run(ctx, 0, everything)
		assert.ErrorIs(t, err, context.Canceled)
	}()

	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("Run did not return after cancellation")
	}
}

func TestEndOfSpace(t *testing.T) {
	p, err := create2.NewParams("canonical", "0x60425000", "", "", "", false, nil)
	require.NoError(t, err)

	spec, err := p.Spec(allTarget(t))
	require.NoError(t, err)

	w := openCPU(t, spec, 3)
	cw := w.(*worker)
	cw.chunk = 5000

	start := search.MaxCounter - 1000

	hits, err := w.Run(context.Background(), start, everything)
	require.NoError(t, err)
	require.Len(t, hits, 1001)

	for _, h := range hits {
		require.GreaterOrEqual(t, h.Counter, start)
		require.Equal(t, p.AddressForCounter(h.Counter), h.Address)
	}

	hits, err = w.Run(context.Background(), search.MaxCounter, everything)
	require.NoError(t, err)
	require.Len(t, hits, 1)
}

func benchMode(b *testing.B, spec *search.Spec, threads int) {
	b.Helper()

	devs, err := NewProvider(testLog()).Devices(context.Background())
	require.NoError(b, err)

	w, err := devs[0].Open(context.Background(), testLog(), spec, device.Options{Threads: threads})
	require.NoError(b, err)

	target, err := pattern.Parse("0xdeadbeefdeadbeef", "", "")
	require.NoError(b, err)

	report := target.Compile()
	chunk := w.ChunkSize()

	b.ResetTimer()

	start := time.Now()

	for i := 0; i < b.N; i++ {
		_, err := w.Run(context.Background(), uint64(i)*chunk, report)
		require.NoError(b, err)
	}

	elapsed := time.Since(start).Seconds()
	b.ReportMetric(float64(b.N)*float64(chunk)/elapsed/1e6, "MH/s")
}

func BenchmarkNick(b *testing.B) {
	p := nickParams()

	target, _ := pattern.Parse("0x0", "", "")

	spec, err := p.Spec(target)
	require.NoError(b, err)

	for _, threads := range []int{1, runtime.NumCPU()} {
		b.Run("threads="+itoa(threads), func(b *testing.B) { benchMode(b, spec, threads) })
	}
}

func BenchmarkCreate2(b *testing.B) {
	target, _ := pattern.Parse("0x0", "", "")

	for _, guarded := range []bool{false, true} {
		factory := "canonical"
		if guarded {
			factory = "createx"
		}

		p, err := create2.NewParams(factory, "0x60425000", "", "", "", false, nil)
		require.NoError(b, err)

		spec, err := p.Spec(target)
		require.NoError(b, err)

		for _, threads := range []int{1, runtime.NumCPU()} {
			name := "guard=" + p.Guard.String() + "/threads=" + itoa(threads)
			b.Run(name, func(b *testing.B) { benchMode(b, spec, threads) })
		}
	}
}

func itoa(n int) string {
	return big.NewInt(int64(n)).String()
}
