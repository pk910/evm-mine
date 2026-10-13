// Package nick implements Nick's-method vanity deployments: a pre-EIP-155
// legacy transaction with a fixed signature r and recovery id whose signature
// s is varied until the recovered deployer's CREATE(deployer, 0) address
// matches a target. The package builds the transaction, derives the device
// constants (see Precompute) and re-verifies device hits with go-ethereum.
package nick

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math/big"
	"sync"

	"github.com/ethereum/go-ethereum/common"
	"github.com/ethereum/go-ethereum/common/hexutil"
	"github.com/ethereum/go-ethereum/core/types"
	"github.com/ethereum/go-ethereum/crypto"
	"github.com/ethereum/go-ethereum/rlp"

	"github.com/pk910/evm-mine/internal/pattern"
	"github.com/pk910/evm-mine/internal/search"
)

// Params are the fixed parts of a Nick's-method deployment transaction.
type Params struct {
	Initcode []byte
	GasLimit uint64
	GasPrice *big.Int // wei
	Value    *big.Int // wei, nil = 0
	R        *big.Int // signature r
	SBase    *big.Int // signature s for candidate 0; candidate k uses SBase + k
	V        uint8    // 27 or 28 (recovery id 0 or 1)
}

// maxCounterSpan is 2^64, the size of the counter space added to SBase.
var maxCounterSpan = new(big.Int).Lsh(big.NewInt(1), 64)

// recid maps V to the ECDSA recovery id.
func (p Params) recid() int {
	return int(p.V) - 27
}

// value returns the transaction value (nil treated as zero).
func (p Params) value() *big.Int {
	if p.Value == nil {
		return new(big.Int)
	}

	return new(big.Int).Set(p.Value)
}

// Validate checks that every candidate s = SBase + k (k < 2^64) yields a valid
// EIP-2 (low-s) signature and that r is a usable curve x-coordinate.
func (p Params) Validate() error {
	if len(p.Initcode) == 0 {
		return errors.New("initcode must not be empty")
	}

	if p.GasLimit == 0 {
		return errors.New("gas limit must be > 0")
	}

	if p.GasPrice == nil || p.GasPrice.Sign() < 0 {
		return errors.New("gas price must be set and non-negative")
	}

	if p.Value != nil && p.Value.Sign() < 0 {
		return errors.New("value must be non-negative")
	}

	if p.V != 27 && p.V != 28 {
		return fmt.Errorf("v must be 27 or 28, got %d", p.V)
	}

	if p.R == nil || p.R.Sign() <= 0 || p.R.Cmp(secpN) >= 0 {
		return errors.New("r must be in [1, n)")
	}

	if _, _, err := recoverRPoint(p.R, p.recid()); err != nil {
		return fmt.Errorf("invalid r: %w", err)
	}

	if p.SBase == nil || p.SBase.Sign() <= 0 {
		return errors.New("s base must be > 0")
	}

	// EIP-2: s <= n/2. The highest candidate is SBase + 2^64 - 1.
	halfN := new(big.Int).Rsh(secpN, 1)
	maxS := new(big.Int).Add(p.SBase, maxCounterSpan)

	if maxS.Cmp(halfN) > 0 {
		return fmt.Errorf("s base too large: s base + 2^64 must not exceed n/2 (%s)", halfN.Text(16))
	}

	return nil
}

// Tx builds the (unprotected, pre-EIP-155) legacy deployment transaction for
// signature s. The sighash depends only on the fixed fields, not on s, r or v.
func (p Params) Tx(s *big.Int) *types.Transaction {
	inner := &types.LegacyTx{
		Nonce:    0,
		GasPrice: new(big.Int).Set(p.GasPrice),
		Gas:      p.GasLimit,
		To:       nil,
		Value:    p.value(),
		Data:     p.Initcode,
		V:        new(big.Int).SetUint64(uint64(p.V)),
		R:        new(big.Int).Set(p.R),
		S:        new(big.Int).Set(s),
	}

	return types.NewTx(inner)
}

// Funding returns the balance the deployer needs: gas limit * gas price + value.
func (p Params) Funding() *big.Int {
	f := new(big.Int).SetUint64(p.GasLimit)
	f.Mul(f, p.GasPrice)
	f.Add(f, p.value())

	return f
}

// Sighash computes the hash a pre-EIP-155 legacy transaction is signed over:
// keccak256(rlp([nonce, gasprice, gas, to, value, data])).
func Sighash(tx *types.Transaction) common.Hash {
	return rlpHash([]any{
		tx.Nonce(),
		tx.GasPrice(),
		tx.Gas(),
		tx.To(),
		tx.Value(),
		tx.Data(),
	})
}

// Recover returns the signer address for signature (r, s, v) over z.
func Recover(z common.Hash, r, s *big.Int, v uint8) (common.Address, error) {
	if v != 27 && v != 28 {
		return common.Address{}, fmt.Errorf("v must be 27 or 28, got %d", v)
	}

	if r == nil || s == nil || r.Sign() <= 0 || s.Sign() <= 0 || r.BitLen() > 256 || s.BitLen() > 256 {
		return common.Address{}, errors.New("r and s must be positive 256-bit integers")
	}

	// encode the signature in uncompressed format
	sig := make([]byte, crypto.SignatureLength)
	r.FillBytes(sig[0:32])
	s.FillBytes(sig[32:64])
	sig[64] = v - 27

	// recover the public key from the signature
	pub, err := crypto.Ecrecover(z[:], sig)
	if err != nil {
		return common.Address{}, fmt.Errorf("ecrecover: %w", err)
	}

	var addr common.Address
	copy(addr[:], crypto.Keccak256(pub[1:])[12:])

	return addr, nil
}

// Result is a fully derived deployment for one candidate.
type Result struct {
	Counter  uint64
	S        *big.Int
	Sender   common.Address
	Contract common.Address
	Tx       *types.Transaction
}

// ResultFor derives the deployment for candidate counter (s = SBase + counter)
// using go-ethereum's ecrecover as ground truth.
func (p Params) ResultFor(counter uint64) (Result, error) {
	if err := p.Validate(); err != nil {
		return Result{}, err
	}

	s := new(big.Int).Add(p.SBase, new(big.Int).SetUint64(counter))
	tx := p.Tx(s)

	sender, err := Recover(Sighash(tx), p.R, s, p.V)
	if err != nil {
		return Result{}, fmt.Errorf("recover sender for counter %d: %w", counter, err)
	}

	return Result{
		Counter:  counter,
		S:        s,
		Sender:   sender,
		Contract: crypto.CreateAddress(sender, 0),
		Tx:       tx,
	}, nil
}

// Precompute derives the device constants for these parameters.
func (p Params) Precompute() (*Precompute, error) {
	if err := p.Validate(); err != nil {
		return nil, err
	}

	z := Sighash(p.Tx(p.SBase))

	pre, err := NewPrecompute(z[:], p.R, p.SBase, p.recid())
	if err != nil {
		return nil, fmt.Errorf("precompute: %w", err)
	}

	return pre, nil
}

// Spec builds the search specification for target.
func (p Params) Spec(target pattern.Target) (*search.Spec, error) {
	pre, err := p.Precompute()
	if err != nil {
		return nil, err
	}

	spec := &search.Spec{
		Mode: search.ModeNick,
		Nick: &search.NickConstants{
			QBase:  pre.QBase,
			DTable: pre.DTable,
		},
		Full:   target.Compile(),
		Report: target.ReportPattern(target.MaxScore()),
	}

	if err := spec.Validate(); err != nil {
		return nil, err
	}

	return spec, nil
}

// Verifier re-derives device hits with go-ethereum's ecrecover (independent of
// the comb-table math) so a kernel error can never produce a wrong result.
type Verifier struct {
	params Params
	z      common.Hash
}

// NewVerifier prepares a Verifier for p.
func NewVerifier(p Params) (*Verifier, error) {
	if err := p.Validate(); err != nil {
		return nil, err
	}

	return &Verifier{params: p, z: Sighash(p.Tx(p.SBase))}, nil
}

// Verify recomputes the contract address for h.Counter and reports whether it
// equals the address the device claimed.
func (v *Verifier) Verify(h search.Hit) ([20]byte, bool, error) {
	s := new(big.Int).Add(v.params.SBase, new(big.Int).SetUint64(h.Counter))

	sender, err := Recover(v.z, v.params.R, s, v.params.V)
	if err != nil {
		return [20]byte{}, false, fmt.Errorf("verify counter %d: %w", h.Counter, err)
	}

	addr := crypto.CreateAddress(sender, 0)

	return addr, addr == common.Address(h.Address), nil
}

// Inspect recomputes the deployer and deployment address from a transaction
// JSON object (go-ethereum format), e.g. one printed by a previous run.
func Inspect(txJSON []byte) (Result, error) {
	var tx types.Transaction
	if err := tx.UnmarshalJSON(txJSON); err != nil {
		return Result{}, fmt.Errorf("parse tx: %w", err)
	}

	// An unprotected legacy tx recovers independently of the chain id.
	signer := types.LatestSignerForChainID(big.NewInt(1))

	sender, err := signer.Sender(&tx)
	if err != nil {
		return Result{}, fmt.Errorf("recover tx sender: %w", err)
	}

	_, _, s := tx.RawSignatureValues()

	return Result{
		S:        new(big.Int).Set(s),
		Sender:   sender,
		Contract: crypto.CreateAddress(sender, tx.Nonce()),
		Tx:       &tx,
	}, nil
}

// resultJSON is the machine-readable form of a Result.
type resultJSON struct {
	Tx       json.RawMessage `json:"tx"`
	RawTx    string          `json:"rawTx"`
	Sighash  common.Hash     `json:"sighash"`
	TxHash   common.Hash     `json:"txHash"`
	Sender   common.Address  `json:"sender"`
	Contract common.Address  `json:"contract"`
	Counter  uint64          `json:"counter"`
	S        string          `json:"s"`
}

// JSON renders the result with the transaction in go-ethereum JSON form plus
// the raw (broadcastable) encoding.
func (r Result) JSON() ([]byte, error) {
	if r.Tx == nil {
		return nil, errors.New("result has no transaction")
	}

	txJSON, err := r.Tx.MarshalJSON()
	if err != nil {
		return nil, fmt.Errorf("marshal tx json: %w", err)
	}

	raw, err := r.Tx.MarshalBinary()
	if err != nil {
		return nil, fmt.Errorf("marshal raw tx: %w", err)
	}

	s := r.S
	if s == nil {
		s = new(big.Int)
	}

	out := resultJSON{
		Tx:       txJSON,
		RawTx:    hexutil.Encode(raw),
		Sighash:  Sighash(r.Tx),
		TxHash:   r.Tx.Hash(),
		Sender:   r.Sender,
		Contract: r.Contract,
		Counter:  r.Counter,
		S:        hexutil.EncodeBig(s),
	}

	b, err := json.MarshalIndent(out, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("marshal result: %w", err)
	}

	return b, nil
}

// hasherPool holds LegacyKeccak256 hashers for rlpHash.
var hasherPool = sync.Pool{
	New: func() any { return crypto.NewKeccakState() },
}

// rlpHash encodes x and hashes the encoded bytes.
func rlpHash(x any) (h common.Hash) {
	sha, ok := hasherPool.Get().(crypto.KeccakState)
	if !ok {
		sha = crypto.NewKeccakState()
	}

	defer hasherPool.Put(sha)

	sha.Reset()

	var buf bytes.Buffer
	if err := rlp.Encode(&buf, x); err != nil {
		panic(fmt.Sprintf("rlp encode: %v", err))
	}

	sha.Write(buf.Bytes())
	sha.Read(h[:])

	return h
}
