package nick

import (
	"math/big"
	"testing"

	"github.com/ethereum/go-ethereum/crypto"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/pk910/evm-mine/internal/search"
)

// ecrecoverSender is the ground-truth reference: crypto.Ecrecover with the
// given recovery id.
func ecrecoverSender(t *testing.T, sighash []byte, r, s *big.Int, recid int) [20]byte {
	t.Helper()

	sig := make([]byte, 65)
	r.FillBytes(sig[0:32])
	s.FillBytes(sig[32:64])
	sig[64] = byte(recid)

	pub, err := crypto.Ecrecover(sighash, sig)
	require.NoError(t, err, "Ecrecover failed for s=%v recid=%d", s, recid)

	h := crypto.Keccak256(pub[1:])

	var a [20]byte
	copy(a[:], h[12:])

	return a
}

// firstValidR returns the smallest r >= start that is a valid secp256k1
// x-coordinate.
func firstValidR(start uint64) *big.Int {
	r := new(big.Int).SetUint64(start)
	one := big.NewInt(1)

	for {
		if _, _, err := recoverRPoint(r, 0); err == nil {
			return new(big.Int).Set(r)
		}

		r.Add(r, one)
	}
}

// TestPrecomputeMatchesEcrecover locks the device math target (Q_base + k*D)
// to go-ethereum's Ecrecover across many k for both recovery ids.
func TestPrecomputeMatchesEcrecover(t *testing.T) {
	cases := []struct {
		name  string
		r     *big.Int
		sBase *big.Int
		z     []byte
	}{
		{"defaults", big.NewInt(0x0539), big.NewInt(0x1337), crypto.Keccak256([]byte("nick deployment one"))},
		{"r=1", big.NewInt(1), big.NewInt(7), crypto.Keccak256([]byte("another sighash"))},
		{"larger-r", firstValidR(0x1000000), big.NewInt(0x42), crypto.Keccak256([]byte{0x01, 0x02, 0x03})},
	}

	for _, tc := range cases {
		for recid := 0; recid <= 1; recid++ {
			t.Run(tc.name, func(t *testing.T) {
				p, err := NewPrecompute(tc.z, tc.r, tc.sBase, recid)
				require.NoError(t, err)

				for k := uint64(0); k < 1000; k++ {
					x, y := p.PubForK(k)
					sender := SenderFromPub(x, y)
					gotContract := crypto.CreateAddress(sender, 0)

					s := new(big.Int).Add(tc.sBase, new(big.Int).SetUint64(k))
					wantSender := ecrecoverSender(t, tc.z, tc.r, s, recid)
					wantContract := crypto.CreateAddress(wantSender, 0)

					require.Equal(t, wantSender, [20]byte(sender), "k=%d recid=%d sender", k, recid)
					require.Equal(t, wantContract, gotContract, "k=%d recid=%d contract", k, recid)
					require.Equal(t, [20]byte(wantContract), p.AddressForCounter(k), "k=%d recid=%d AddressForCounter", k, recid)
				}
			})
		}
	}
}

func TestRecidsDiffer(t *testing.T) {
	z := crypto.Keccak256([]byte("recid"))

	p0, err := NewPrecompute(z, big.NewInt(0x0539), big.NewInt(0x1337), 0)
	require.NoError(t, err)

	p1, err := NewPrecompute(z, big.NewInt(0x0539), big.NewInt(0x1337), 1)
	require.NoError(t, err)

	assert.NotEqual(t, p0.AddressForCounter(5), p1.AddressForCounter(5))
	assert.NotEqual(t, p0.QBase, p1.QBase)
}

// TestInvalidRRejected confirms an r that is not a valid x-coordinate errors out.
func TestInvalidRRejected(t *testing.T) {
	z := crypto.Keccak256([]byte("x"))

	// 0xdeadbeef is not a valid secp256k1 x-coordinate.
	_, err := NewPrecompute(z, big.NewInt(0xdeadbeef), big.NewInt(1), 0)
	require.Error(t, err)

	_, err = NewPrecompute(z, big.NewInt(0), big.NewInt(1), 0)
	require.Error(t, err)

	_, err = NewPrecompute(z, big.NewInt(1), big.NewInt(0), 0)
	require.Error(t, err)

	_, err = NewPrecompute(z[:16], big.NewInt(1), big.NewInt(1), 0)
	require.Error(t, err)

	_, err = NewPrecompute(z, big.NewInt(1), big.NewInt(1), 4)
	require.Error(t, err)
}

// TestCombTableMatchesScalarMul verifies the uploaded comb table reproduces k*D.
func TestCombTableMatchesScalarMul(t *testing.T) {
	p, err := NewPrecompute(crypto.Keccak256([]byte("table check")), big.NewInt(0x0539), big.NewInt(0x1337), 0)
	require.NoError(t, err)
	require.Len(t, p.DTable, search.NickTableBytes)

	// digit 0 of every window is the point at infinity (all zeros)
	for w := 0; w < combWindows; w++ {
		off := w * combEntries * combEntryBytes
		for _, b := range p.DTable[off : off+combEntryBytes] {
			require.Zero(t, b)
		}
	}

	for _, k := range []uint64{0, 1, 2, 255, 256, 257, 0xabcd, 0x1234567, 0xfffffffff, ^uint64(0)} {
		ax, ay := p.PubForK(k)
		bx, by := p.pubForKViaTable(k)
		require.Equal(t, 0, ax.Cmp(bx), "k=%d x", k)
		require.Equal(t, 0, ay.Cmp(by), "k=%d y", k)
	}
}

// TestFERoundTrip checks the little-endian field-element wire format.
func TestFERoundTrip(t *testing.T) {
	for _, v := range []*big.Int{big.NewInt(0), big.NewInt(1), big.NewInt(0x0102030405060708), new(big.Int).Sub(secpP, big.NewInt(1))} {
		var buf [32]byte
		putFE(buf[:], v)
		assert.Equal(t, 0, feFromBytes(buf[:]).Cmp(v))
	}

	var buf [32]byte
	putFE(buf[:], big.NewInt(0x0102))
	assert.Equal(t, byte(0x02), buf[0])
	assert.Equal(t, byte(0x01), buf[1])
}
