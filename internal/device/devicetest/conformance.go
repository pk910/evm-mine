// Package devicetest is the conformance suite every mining backend runs in
// its tests: it opens a device for both modes, mines a few chunks and checks
// the returned hits against the pure-Go reference implementations in
// internal/nick and internal/create2, including a no-false-negative window.
package devicetest

import (
	"context"
	"crypto/rand"
	"encoding/binary"
	"encoding/hex"
	"math/big"
	"testing"
	"time"

	"github.com/ethereum/go-ethereum/common"
	"github.com/ethereum/go-ethereum/params"
	"github.com/sirupsen/logrus"
	"github.com/stretchr/testify/require"

	"github.com/pk910/evm-mine/internal/create2"
	"github.com/pk910/evm-mine/internal/device"
	"github.com/pk910/evm-mine/internal/nick"
	"github.com/pk910/evm-mine/internal/pattern"
	"github.com/pk910/evm-mine/internal/search"
)

// Case is one conformance job: a spec plus the reference address function.
type Case struct {
	Name      string
	Spec      *search.Spec
	Reference func(counter uint64) [20]byte
}

// reportNibbles is the size of the report pattern used by the suite; it
// matches about one candidate in 16^3.
const reportNibbles = 3

// windowSize bounds the brute-force no-false-negative window.
const windowSize = 1 << 14

// validRs are signature r values known to be valid secp256k1 x-coordinates.
var validRs = []int64{0x0539, 1, 0x1337}

func randomUint64() uint64 {
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		panic(err)
	}

	return binary.LittleEndian.Uint64(b[:])
}

// NickCase builds a random Nick's-method job (the target is irrelevant for
// the device; only Report is used).
func NickCase(t *testing.T) Case {
	t.Helper()

	r := validRs[int(randomUint64()%uint64(len(validRs)))]
	p := nick.Params{
		Initcode: []byte{0x60, 0x42, 0x50, 0x00},
		GasLimit: 250000,
		GasPrice: new(big.Int).Mul(big.NewInt(1000), big.NewInt(params.GWei)),
		R:        big.NewInt(r),
		SBase:    new(big.Int).SetUint64(randomUint64()>>1 + 1),
		V:        27 + uint8(randomUint64()%2),
	}

	target, err := pattern.Parse("0x00", "", "")
	require.NoError(t, err)

	spec, err := p.Spec(target)
	require.NoError(t, err)

	pre, err := p.Precompute()
	require.NoError(t, err)

	return Case{Name: "nick", Spec: spec, Reference: pre.AddressForCounter}
}

// Create2Cases builds one job per CREATE2 salt guard mode.
func Create2Cases(t *testing.T) []Case {
	t.Helper()

	const initcode = "0x60425000"

	deployer := common.BytesToAddress([]byte{0xde, 0xad, 0xbe, 0xef, 0x01}).Hex()
	chainID := big.NewInt(0x89)

	type def struct {
		name       string
		factory    string
		deployer   string
		crossChain bool
		chainID    *big.Int
	}

	defs := []def{
		{name: "create2-canonical", factory: "canonical"},
		{name: "create2-safe", factory: "safe"},
		{name: "create2-createx-hashed", factory: "createx"},
		{name: "create2-createx-sender", factory: "createx", deployer: deployer},
		{name: "create2-createx-sender-chain", factory: "createx", deployer: deployer, crossChain: true, chainID: chainID},
		{name: "create2-createx-chain", factory: "createx", crossChain: true, chainID: chainID},
	}

	target, err := pattern.Parse("0x00", "", "")
	require.NoError(t, err)

	cases := make([]Case, 0, len(defs))
	for _, d := range defs {
		p, err := create2.NewParams(d.factory, initcode, "", "", d.deployer, d.crossChain, d.chainID)
		require.NoError(t, err, d.name)

		spec, err := p.Spec(target)
		require.NoError(t, err, d.name)

		cases = append(cases, Case{Name: d.name, Spec: spec, Reference: p.AddressForCounter})
	}

	return cases
}

// Run executes the conformance suite against dev.
func Run(t *testing.T, log logrus.FieldLogger, dev device.Device, opts device.Options) {
	t.Helper()

	cases := append([]Case{NickCase(t)}, Create2Cases(t)...)
	for _, c := range cases {
		t.Run(c.Name, func(t *testing.T) {
			RunCase(t, log, dev, opts, c)
		})
	}
}

// RunCase runs one conformance case.
func RunCase(t *testing.T, log logrus.FieldLogger, dev device.Device, opts device.Options, c Case) {
	t.Helper()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()

	w, err := dev.Open(ctx, log, c.Spec, opts)
	require.NoError(t, err, "open device")

	defer func() { require.NoError(t, w.Close()) }()

	chunk := w.ChunkSize()
	require.Greater(t, chunk, uint64(0))

	// Random start, kept away from the end of the space.
	start := randomUint64() >> 2
	t.Logf("device %s chunk=%d start=%d", dev.Info().ID(), chunk, start)

	// Report pattern: the first reportNibbles nibbles of the reference address
	// of a known counter inside the first chunk, so at least one hit exists.
	known := start + uint64(randomUint64()%min(chunk, windowSize))
	ref := c.Reference(known)
	prefix := hex.EncodeToString(ref[:])[:reportNibbles]

	target, err := pattern.Parse("0x"+prefix, "", "")
	require.NoError(t, err)

	report := target.Compile()

	runs := uint64(2)
	if chunk > 1<<22 {
		runs = 1
	}

	totalHits := 0
	seen := make(map[uint64]struct{}, 1024)

	for i := uint64(0); i < runs; i++ {
		s := start + i*chunk

		hits, err := w.Run(ctx, s, report)
		require.NoError(t, err, "run %d", i)

		for _, h := range hits {
			require.GreaterOrEqual(t, h.Counter, s, "hit counter below run start")
			require.Less(t, h.Counter-s, chunk, "hit counter beyond run end")
			require.True(t, report.Matches(h.Address), "hit %d does not match the report pattern: %x", h.Counter, h.Address)
			require.Equal(t, c.Reference(h.Counter), h.Address, "device address differs from reference at counter %d", h.Counter)

			_, dup := seen[h.Counter]
			require.False(t, dup, "duplicate hit for counter %d", h.Counter)
			seen[h.Counter] = struct{}{}
		}

		totalHits += len(hits)
	}

	_, knownHit := seen[known]
	require.True(t, knownHit, "known matching counter %d was not reported", known)

	// No false negatives inside a window at the start of the first chunk.
	window := min(chunk, windowSize)
	missing := 0

	for k := start; k < start+window; k++ {
		if report.Matches(c.Reference(k)) {
			if _, ok := seen[k]; !ok {
				missing++
				t.Errorf("reference match at counter %d not reported by device", k)
			}
		}
	}

	require.Zero(t, missing, "false negatives in window")
	t.Logf("%d hits over %d counters, window %d verified", totalHits, runs*chunk, window)

	// End of the counter space: the run must clamp and not overflow. A short
	// tail is enough to exercise the clamp and keeps -race runs fast.
	endStart := search.MaxCounter - min(chunk/2, 1<<15)

	hits, err := w.Run(ctx, endStart, report)
	require.NoError(t, err, "end-of-space run")

	for _, h := range hits {
		require.GreaterOrEqual(t, h.Counter, endStart)
		require.Equal(t, c.Reference(h.Counter), h.Address)
	}
}
