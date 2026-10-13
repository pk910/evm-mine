package nick

import (
	"encoding/json"
	"math/big"
	"testing"

	"github.com/ethereum/go-ethereum/common"
	"github.com/ethereum/go-ethereum/core/types"
	"github.com/ethereum/go-ethereum/crypto"
	"github.com/ethereum/go-ethereum/params"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/pk910/evm-mine/internal/pattern"
	"github.com/pk910/evm-mine/internal/search"
)

func testParams() Params {
	return Params{
		Initcode: common.FromHex("0x60425000"),
		GasLimit: 250000,
		GasPrice: new(big.Int).Mul(big.NewInt(1000), big.NewInt(params.GWei)),
		R:        big.NewInt(0x0539),
		SBase:    big.NewInt(0x1337),
		V:        27,
	}
}

func TestValidate(t *testing.T) {
	require.NoError(t, testParams().Validate())

	halfN := new(big.Int).Rsh(secpN, 1)

	tests := []struct {
		name   string
		mutate func(p *Params)
	}{
		{"empty initcode", func(p *Params) { p.Initcode = nil }},
		{"zero gas", func(p *Params) { p.GasLimit = 0 }},
		{"nil gas price", func(p *Params) { p.GasPrice = nil }},
		{"negative value", func(p *Params) { p.Value = big.NewInt(-1) }},
		{"v=29", func(p *Params) { p.V = 29 }},
		{"v=0", func(p *Params) { p.V = 0 }},
		{"bad r", func(p *Params) { p.R = big.NewInt(0xdeadbeef) }},
		{"zero r", func(p *Params) { p.R = big.NewInt(0) }},
		{"nil r", func(p *Params) { p.R = nil }},
		{"zero s", func(p *Params) { p.SBase = big.NewInt(0) }},
		{"nil s", func(p *Params) { p.SBase = nil }},
		{"s at n/2", func(p *Params) { p.SBase = new(big.Int).Set(halfN) }},
		{"s near n/2", func(p *Params) { p.SBase = new(big.Int).Sub(halfN, big.NewInt(1)) }},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			p := testParams()
			tc.mutate(&p)
			require.Error(t, p.Validate())
		})
	}

	// Largest acceptable s base: halfN - 2^64.
	p := testParams()
	p.SBase = new(big.Int).Sub(halfN, maxCounterSpan)
	require.NoError(t, p.Validate())

	p = testParams()
	p.V = 28
	require.NoError(t, p.Validate())
}

func TestFunding(t *testing.T) {
	p := testParams()
	want := new(big.Int).Mul(big.NewInt(250000), new(big.Int).Mul(big.NewInt(1000), big.NewInt(params.GWei)))
	assert.Equal(t, 0, want.Cmp(p.Funding()))

	p.Value = big.NewInt(5)
	want.Add(want, big.NewInt(5))
	assert.Equal(t, 0, want.Cmp(p.Funding()))
}

func TestSighashMatchesSigner(t *testing.T) {
	p := testParams()
	tx := p.Tx(p.SBase)

	// The Homestead signer hashes exactly the unprotected legacy fields.
	assert.Equal(t, types.HomesteadSigner{}.Hash(tx), Sighash(tx))

	// s, r and v do not change the sighash.
	assert.Equal(t, Sighash(tx), Sighash(p.Tx(big.NewInt(0xabcdef))))
}

func TestResultForMatchesEcrecover(t *testing.T) {
	for _, v := range []uint8{27, 28} {
		p := testParams()
		p.V = v
		z := Sighash(p.Tx(p.SBase))

		for _, k := range []uint64{0, 1, 2, 1000, 1 << 40, ^uint64(0)} {
			res, err := p.ResultFor(k)
			require.NoError(t, err)

			s := new(big.Int).Add(p.SBase, new(big.Int).SetUint64(k))
			assert.Equal(t, 0, s.Cmp(res.S))
			assert.Equal(t, k, res.Counter)

			want := ecrecoverSender(t, z[:], p.R, s, int(v)-27)
			assert.Equal(t, want, [20]byte(res.Sender), "v=%d k=%d", v, k)
			assert.Equal(t, crypto.CreateAddress(res.Sender, 0), res.Contract)

			// go-ethereum's own signer agrees on the sender of the built tx.
			sender, err := types.HomesteadSigner{}.Sender(res.Tx)
			require.NoError(t, err)
			assert.Equal(t, res.Sender, sender)
		}
	}

	p := testParams()
	p.V = 29
	_, err := p.ResultFor(0)
	require.Error(t, err)
}

func TestPrecomputeAgreesWithResultFor(t *testing.T) {
	for _, v := range []uint8{27, 28} {
		p := testParams()
		p.V = v

		pre, err := p.Precompute()
		require.NoError(t, err)

		for _, k := range []uint64{0, 3, 77, 65536, 1 << 33} {
			res, err := p.ResultFor(k)
			require.NoError(t, err)
			assert.Equal(t, [20]byte(res.Contract), pre.AddressForCounter(k), "v=%d k=%d", v, k)
		}
	}
}

func TestSpec(t *testing.T) {
	target, err := pattern.Parse("0x0000", "0x8282", "")
	require.NoError(t, err)

	p := testParams()

	spec, err := p.Spec(target)
	require.NoError(t, err)
	require.NoError(t, spec.Validate())
	assert.Equal(t, search.ModeNick, spec.Mode)
	require.NotNil(t, spec.Nick)
	assert.Len(t, spec.Nick.DTable, search.NickTableBytes)
	assert.Equal(t, target.Compile(), spec.Full)
	assert.Equal(t, target.Compile(), spec.Report)

	pre, err := p.Precompute()
	require.NoError(t, err)
	assert.Equal(t, pre.QBase, spec.Nick.QBase)

	p.V = 29
	_, err = p.Spec(target)
	require.Error(t, err)
}

func TestVerifier(t *testing.T) {
	p := testParams()

	v, err := NewVerifier(p)
	require.NoError(t, err)

	res, err := p.ResultFor(12345)
	require.NoError(t, err)

	addr, ok, err := v.Verify(search.Hit{Counter: 12345, Address: res.Contract})
	require.NoError(t, err)
	assert.True(t, ok)
	assert.Equal(t, [20]byte(res.Contract), addr)

	wrong := res.Contract
	wrong[0] ^= 0xff

	addr, ok, err = v.Verify(search.Hit{Counter: 12345, Address: wrong})
	require.NoError(t, err)
	assert.False(t, ok)
	assert.Equal(t, [20]byte(res.Contract), addr)

	addr, ok, err = v.Verify(search.Hit{Counter: 12346, Address: res.Contract})
	require.NoError(t, err)
	assert.False(t, ok)
	assert.NotEqual(t, [20]byte(res.Contract), addr)

	p.R = big.NewInt(0xdeadbeef)
	_, err = NewVerifier(p)
	require.Error(t, err)
}

func TestInspectRoundTrip(t *testing.T) {
	p := testParams()

	res, err := p.ResultFor(42)
	require.NoError(t, err)

	txJSON, err := res.Tx.MarshalJSON()
	require.NoError(t, err)

	got, err := Inspect(txJSON)
	require.NoError(t, err)
	assert.Equal(t, res.Sender, got.Sender)
	assert.Equal(t, res.Contract, got.Contract)
	assert.Equal(t, 0, res.S.Cmp(got.S))
	assert.Equal(t, res.Tx.Hash(), got.Tx.Hash())

	_, err = Inspect([]byte("{not json"))
	require.Error(t, err)
}

func TestResultJSON(t *testing.T) {
	p := testParams()

	res, err := p.ResultFor(7)
	require.NoError(t, err)

	b, err := res.JSON()
	require.NoError(t, err)

	var out struct {
		Tx       json.RawMessage `json:"tx"`
		RawTx    string          `json:"rawTx"`
		Sighash  common.Hash     `json:"sighash"`
		TxHash   common.Hash     `json:"txHash"`
		Sender   common.Address  `json:"sender"`
		Contract common.Address  `json:"contract"`
		Counter  uint64          `json:"counter"`
		S        string          `json:"s"`
	}
	require.NoError(t, json.Unmarshal(b, &out))

	assert.Equal(t, res.Sender, out.Sender)
	assert.Equal(t, res.Contract, out.Contract)
	assert.Equal(t, uint64(7), out.Counter)
	assert.Equal(t, "0x133e", out.S)
	assert.Equal(t, Sighash(res.Tx), out.Sighash)
	assert.Equal(t, res.Tx.Hash(), out.TxHash)

	var raw types.Transaction
	require.NoError(t, raw.UnmarshalBinary(common.FromHex(out.RawTx)))
	assert.Equal(t, res.Tx.Hash(), raw.Hash())

	sender, err := types.HomesteadSigner{}.Sender(&raw)
	require.NoError(t, err)
	assert.Equal(t, res.Sender, sender)

	var embedded types.Transaction
	require.NoError(t, embedded.UnmarshalJSON(out.Tx))
	assert.Equal(t, res.Tx.Hash(), embedded.Hash())

	_, err = Result{}.JSON()
	require.Error(t, err)
}

func TestRecoverRejectsBadInput(t *testing.T) {
	z := Sighash(testParams().Tx(big.NewInt(1)))

	_, err := Recover(z, big.NewInt(1), big.NewInt(1), 29)
	require.Error(t, err)

	_, err = Recover(z, big.NewInt(0), big.NewInt(1), 27)
	require.Error(t, err)

	_, err = Recover(z, nil, big.NewInt(1), 27)
	require.Error(t, err)

	_, err = Recover(z, big.NewInt(0xdeadbeef), big.NewInt(1), 27)
	require.Error(t, err)
}
