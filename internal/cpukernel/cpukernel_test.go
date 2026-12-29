package cpukernel

import (
	"math/bits"
	"math/rand/v2"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/pk910/evm-mine/internal/keccak"
)

// refPasses is the scalar definition of what a kernel computes for one
// counter: the block with the big-endian counter at byteOffset, one
// keccak-f[1600], the mask test on lanes 1..3.
func refPasses(p *Params, byteOffset int, counter uint64) bool {
	var st [25]uint64

	copy(st[:], p.Lanes[:BlockLanes])

	le := bits.ReverseBytes64(counter)
	lane, shift := byteOffset/8, uint(8*(byteOffset%8))
	st[lane] |= le << shift

	if shift != 0 {
		st[lane+1] |= le >> (64 - shift)
	}

	keccak.F1600(&st)

	return ((st[1]^p.Value[0])&p.Mask[0])|((st[2]^p.Value[1])&p.Mask[1])|((st[3]^p.Value[2])&p.Mask[2]) == 0
}

// randomParams returns a random block with the counter bytes cleared and a
// mask that about one candidate in 2^maskBits passes, spread over the three
// lanes so that every one of them takes part.
func randomParams(t *testing.T, rng *rand.Rand, byteOffset, maskBits int) *Params {
	t.Helper()

	p := &Params{}
	for i := 0; i < BlockLanes; i++ {
		p.Lanes[i] = rng.Uint64()
	}

	for i := byteOffset; i < byteOffset+8; i++ {
		p.Lanes[i/8] &^= 0xff << (8 * (i % 8))
	}

	for i := 0; i < maskBits; i++ {
		p.Mask[i%3] |= 1 << rng.UintN(64)
	}

	for i := range p.Value {
		p.Value[i] = rng.Uint64()
	}

	require.NoError(t, p.SetCounterOffset(byteOffset))

	return p
}

func forEachKernel(t *testing.T, fn func(t *testing.T)) {
	t.Helper()

	names := Kernels()
	if len(names) == 0 {
		t.Skip("no cpu kernel in this build or on this CPU")
	}

	prev := Name()

	t.Cleanup(func() {
		if prev == "" {
			prev = "none"
		}

		require.NoError(t, Use(prev))
	})

	for _, name := range names {
		require.NoError(t, Use(name))
		t.Run(name, fn)
	}
}

// TestMineMatchesReference checks every kernel against the scalar code for
// every counter position in the block, including the ones that straddle two
// lanes and the last one of the rate, and for bases that wrap around.
func TestMineMatchesReference(t *testing.T) {
	const nbatch = 96

	forEachKernel(t, func(t *testing.T) {
		rng := rand.New(rand.NewPCG(1, 2))
		s := NewScratch()
		batches := make([]uint64, nbatch)

		for offset := 0; offset+8 <= BlockLanes*8; offset++ {
			// about one candidate in 8 passes: most batches report, some do not
			p := randomParams(t, rng, offset, 3)

			base := rng.Uint64()
			if offset%16 == 5 {
				base = ^uint64(0) - 300 // wraps inside the run
			}

			n := Mine(p, s, base, batches)
			got := make(map[uint64]bool, n)

			for _, b := range batches[:n] {
				require.Zero(t, (b-base)%BatchSize, "offset %d: reported counter is not a batch start", offset)
				require.False(t, got[b], "offset %d: batch reported twice", offset)

				got[b] = true
			}

			for i := uint64(0); i < nbatch; i++ {
				first := base + i*BatchSize
				want := false

				for j := uint64(0); j < BatchSize; j++ {
					want = want || refPasses(p, offset, first+j)
				}

				require.Equal(t, want, got[first], "offset %d batch %d (counter %#x)", offset, i, first)
			}
		}
	})
}

// TestMineEveryLane checks that a hit in each of the 8 positions of a batch
// is found, with a mask so tight that nothing else passes.
func TestMineEveryLane(t *testing.T) {
	forEachKernel(t, func(t *testing.T) {
		rng := rand.New(rand.NewPCG(3, 4))
		s := NewScratch()
		batches := make([]uint64, 4)

		const offset = 45

		for lane := uint64(0); lane < BatchSize; lane++ {
			p := randomParams(t, rng, offset, 0)
			base := rng.Uint64()
			target := base + 2*BatchSize + lane

			// the mask is the whole digest of the target candidate
			var st [25]uint64

			copy(st[:], p.Lanes[:BlockLanes])

			le := bits.ReverseBytes64(target)
			st[5] |= le << 40
			st[6] |= le >> 24

			keccak.F1600(&st)

			p.Mask = [3]uint64{^uint64(0), ^uint64(0), ^uint64(0)}
			p.Value = [3]uint64{st[1], st[2], st[3]}

			n := Mine(p, s, base, batches)
			require.Equal(t, 1, n, "lane %d", lane)
			require.Equal(t, base+2*BatchSize, batches[0], "lane %d", lane)
		}
	})
}

func TestSetCounterOffset(t *testing.T) {
	var p Params

	require.NoError(t, p.SetCounterOffset(0))
	require.NoError(t, p.SetCounterOffset(BlockLanes*8-8))
	require.Error(t, p.SetCounterOffset(-1))
	require.Error(t, p.SetCounterOffset(BlockLanes*8-7))
}

func BenchmarkMine(b *testing.B) {
	for _, name := range Kernels() {
		b.Run(name, func(b *testing.B) {
			if err := Use(name); err != nil {
				b.Fatal(err)
			}

			defer func() { _ = Use("") }()

			p := &Params{Mask: [3]uint64{^uint64(0), ^uint64(0), ^uint64(0)}}
			if err := p.SetCounterOffset(45); err != nil {
				b.Fatal(err)
			}

			s := NewScratch()
			batches := make([]uint64, 512)

			b.ResetTimer()

			for i := 0; i < b.N; i++ {
				Mine(p, s, uint64(i)*4096, batches)
			}

			b.ReportMetric(float64(b.N)*4096/b.Elapsed().Seconds()/1e6, "MH/s")
		})
	}
}
