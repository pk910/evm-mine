// Package create2 implements CREATE2 salt mining parameters: factory and
// init-code handling, the salt layout the counter is patched into, CreateX
// salt guarding, the kernel constants (keccak lanes) and host-side
// verification of device hits with go-ethereum.
package create2

import (
	"bytes"
	"crypto/rand"
	"encoding/binary"
	"errors"
	"fmt"
	"math/big"
	"strings"

	"github.com/ethereum/go-ethereum/common"
	"github.com/ethereum/go-ethereum/common/hexutil"
	"github.com/ethereum/go-ethereum/crypto"

	"github.com/pk910/evm-mine/internal/keccak"
	"github.com/pk910/evm-mine/internal/pattern"
	"github.com/pk910/evm-mine/internal/search"
)

// Guard selects how the raw salt is transformed before CREATE2 (CreateX).
type Guard uint8

const (
	// GuardNone uses the raw salt (canonical / Safe factories).
	GuardNone Guard = iota
	// GuardHashed is CreateX's default for salts whose first 20 bytes are
	// neither zero nor the sender: keccak256(salt).
	GuardHashed
	// GuardSender is CreateX's permissioned salt: salt[0:20] == msg.sender,
	// salt[20] == 0x00, guardedSalt = keccak256(bytes32(sender) || salt).
	GuardSender
	// GuardSenderChain adds cross-chain redeploy protection: salt[20] == 0x01,
	// guardedSalt = keccak256(abi.encode(sender, chainid, salt)).
	GuardSenderChain
	// GuardChain is the permissionless cross-chain variant: salt[0:20] == 0,
	// salt[20] == 0x01, guardedSalt = keccak256(bytes32(chainid) || salt).
	GuardChain
)

// String returns the CLI/log name of the guard mode.
func (g Guard) String() string {
	switch g {
	case GuardNone:
		return "none"
	case GuardHashed:
		return "createx-hashed"
	case GuardSender:
		return "createx-sender"
	case GuardSenderChain:
		return "createx-sender-chain"
	case GuardChain:
		return "createx-chain"
	default:
		return fmt.Sprintf("guard(%d)", uint8(g))
	}
}

// Well-known CREATE2 factories.
var (
	// CanonicalFactory is the deterministic deployment proxy (Arachnid / EIP-7997).
	CanonicalFactory = common.HexToAddress("0x4e59b44847b379578588920cA78FbF26c0B4956C")
	// SafeFactory is the Safe singleton factory (same raw-salt semantics).
	SafeFactory = common.HexToAddress("0x914d7Fec6aaC8cd542e72Bca78B30650d45643d7")
	// CreateXFactory is CreateX, which guards salts before CREATE2.
	CreateXFactory = common.HexToAddress("0xba5Ed099633D3B313e4D5F7bdc1305d3c28ba5Ed")
)

// Salt layout constants.
const (
	// SaltBytes is the CREATE2 salt size.
	SaltBytes = 32
	// CounterOffset is where the 8-byte big-endian counter sits in the salt.
	CounterOffset = 24
	// PrefixBytes is the user-controlled prefix length for raw/hashed salts.
	PrefixBytes = 24
	// GuardedPrefixBytes is the user-controlled prefix length for
	// sender/zero-address guarded salts (bytes 21..23).
	GuardedPrefixBytes = 3
)

// deployCreate2Selector is keccak256("deployCreate2(bytes32,bytes)")[:4].
var deployCreate2Selector = crypto.Keccak256([]byte("deployCreate2(bytes32,bytes)"))[:4]

var factoryAliases = map[string]common.Address{
	"canonical": CanonicalFactory,
	"safe":      SafeFactory,
	"createx":   CreateXFactory,
}

// ParseFactory resolves an alias (canonical|safe|createx) or a hex address.
func ParseFactory(s string) (common.Address, error) {
	key := strings.ToLower(strings.TrimSpace(s))
	if key == "" {
		return CanonicalFactory, nil
	}

	if addr, ok := factoryAliases[key]; ok {
		return addr, nil
	}

	if !common.IsHexAddress(key) {
		return common.Address{}, fmt.Errorf("invalid factory %q: expected an address or one of canonical, safe, createx", s)
	}

	return common.HexToAddress(key), nil
}

// FactoryAlias returns the alias of a well-known factory, or "".
func FactoryAlias(addr common.Address) string {
	for name, a := range factoryAliases {
		if a == addr {
			return name
		}
	}

	return ""
}

// Params fully describes one CREATE2 mining job.
type Params struct {
	Factory      common.Address
	InitcodeHash common.Hash
	Initcode     []byte // optional; needed for Calldata only
	Guard        Guard
	Deployer     common.Address  // GuardSender*, salt[0:20]
	ChainID      *big.Int        // GuardSenderChain, GuardChain
	SaltBase     [SaltBytes]byte // fixed salt bytes; the counter overwrites [24:32]
}

// NewParams validates and assembles the job parameters.
//
// factory is an address or alias; initcode (hex) or initcodeHash (hex, 32
// bytes) must be given (both must agree if both are); saltPrefix is the hex
// of the user-controlled salt bytes (24, or 3 in CreateX sender/zero modes;
// random when empty); deployer and crossChain/chainID select the CreateX
// guard mode and are rejected for other factories.
func NewParams(factory, initcode, initcodeHash, saltPrefix, deployer string, crossChain bool, chainID *big.Int) (Params, error) {
	var p Params

	addr, err := ParseFactory(factory)
	if err != nil {
		return Params{}, err
	}

	p.Factory = addr

	if err := p.setInitcode(initcode, initcodeHash); err != nil {
		return Params{}, err
	}

	isCreateX := p.Factory == CreateXFactory

	if strings.TrimSpace(deployer) != "" {
		if !isCreateX {
			return Params{}, errors.New("--deployer is only meaningful with the CreateX factory")
		}

		if !common.IsHexAddress(deployer) {
			return Params{}, fmt.Errorf("invalid deployer address %q", deployer)
		}

		p.Deployer = common.HexToAddress(deployer)
		if p.Deployer == (common.Address{}) {
			return Params{}, errors.New("deployer must not be the zero address (use --cross-chain without --deployer for the permissionless CreateX mode)")
		}
	}

	if crossChain {
		if !isCreateX {
			return Params{}, errors.New("--cross-chain is only meaningful with the CreateX factory")
		}

		if chainID == nil || chainID.Sign() <= 0 {
			return Params{}, errors.New("--cross-chain requires a positive --chain-id")
		}

		p.ChainID = new(big.Int).Set(chainID)
	}

	switch {
	case !isCreateX:
		p.Guard = GuardNone
	case p.Deployer != (common.Address{}) && crossChain:
		p.Guard = GuardSenderChain
	case p.Deployer != (common.Address{}):
		p.Guard = GuardSender
	case crossChain:
		p.Guard = GuardChain
	default:
		p.Guard = GuardHashed
	}

	if err := p.setSaltBase(saltPrefix); err != nil {
		return Params{}, err
	}

	return p, nil
}

func (p *Params) setInitcode(initcode, initcodeHash string) error {
	initcode = strings.TrimSpace(initcode)
	initcodeHash = strings.TrimSpace(initcodeHash)

	if initcode != "" {
		code, err := decodeHex(initcode)
		if err != nil {
			return fmt.Errorf("invalid initcode: %w", err)
		}

		if len(code) == 0 {
			return errors.New("initcode must not be empty")
		}

		p.Initcode = code
		p.InitcodeHash = crypto.Keccak256Hash(code)
	}

	if initcodeHash != "" {
		h, err := decodeHex(initcodeHash)
		if err != nil {
			return fmt.Errorf("invalid initcode hash: %w", err)
		}

		if len(h) != common.HashLength {
			return fmt.Errorf("initcode hash must be 32 bytes, got %d", len(h))
		}

		want := common.BytesToHash(h)
		if p.Initcode != nil && want != p.InitcodeHash {
			return fmt.Errorf("initcode hash %s does not match keccak256(initcode) %s", want.Hex(), p.InitcodeHash.Hex())
		}

		p.InitcodeHash = want
	}

	if p.InitcodeHash == (common.Hash{}) {
		return errors.New("initcode or initcode hash is required")
	}

	return nil
}

// PrefixLen returns how many salt bytes the user controls in this guard mode.
func (p Params) PrefixLen() int {
	if p.Guard == GuardSender || p.Guard == GuardSenderChain || p.Guard == GuardChain {
		return GuardedPrefixBytes
	}

	return PrefixBytes
}

func (p *Params) setSaltBase(saltPrefix string) error {
	n := p.PrefixLen()
	start := CounterOffset - n

	var prefix []byte

	if strings.TrimSpace(saltPrefix) != "" {
		b, err := decodeHex(saltPrefix)
		if err != nil {
			return fmt.Errorf("invalid salt prefix: %w", err)
		}

		if len(b) != n {
			return fmt.Errorf("salt prefix must be %d bytes in %s mode, got %d", n, p.Guard, len(b))
		}

		prefix = b
	} else {
		prefix = make([]byte, n)
		if _, err := rand.Read(prefix); err != nil {
			return fmt.Errorf("random salt prefix: %w", err)
		}
	}

	switch p.Guard {
	case GuardSender:
		copy(p.SaltBase[0:20], p.Deployer[:])
		p.SaltBase[20] = 0x00
	case GuardSenderChain:
		copy(p.SaltBase[0:20], p.Deployer[:])
		p.SaltBase[20] = 0x01
	case GuardChain:
		p.SaltBase[20] = 0x01
	case GuardNone, GuardHashed:
	}

	copy(p.SaltBase[start:CounterOffset], prefix)

	if p.Guard == GuardHashed {
		if bytes.Equal(p.SaltBase[0:20], make([]byte, 20)) {
			return errors.New("salt prefix must not start with 20 zero bytes in CreateX hashed mode (CreateX would treat it as the zero-address form)")
		}
	}

	return nil
}

// Salt returns the raw 32-byte salt for a counter: SaltBase with the counter
// written big-endian into bytes 24..32.
func (p Params) Salt(counter uint64) [SaltBytes]byte {
	salt := p.SaltBase
	binary.BigEndian.PutUint64(salt[CounterOffset:], counter)

	return salt
}

// guardPreimage returns the bytes CreateX hashes to obtain the guarded salt,
// or nil for GuardNone.
func (p Params) guardPreimage(salt [SaltBytes]byte) []byte {
	switch p.Guard {
	case GuardSenderChain:
		// abi.encode(address, uint256, bytes32)
		pre := make([]byte, 0, 96)
		pre = append(pre, make([]byte, 12)...)
		pre = append(pre, p.Deployer[:]...)
		pre = append(pre, common.LeftPadBytes(p.ChainID.Bytes(), 32)...)
		pre = append(pre, salt[:]...)

		return pre
	case GuardSender:
		pre := make([]byte, 0, 64)
		pre = append(pre, make([]byte, 12)...)
		pre = append(pre, p.Deployer[:]...)
		pre = append(pre, salt[:]...)

		return pre
	case GuardChain:
		pre := make([]byte, 0, 64)
		pre = append(pre, common.LeftPadBytes(p.ChainID.Bytes(), 32)...)
		pre = append(pre, salt[:]...)

		return pre
	case GuardHashed:
		return salt[:]
	default:
		return nil
	}
}

// GuardedSalt returns the salt CREATE2 actually sees for a counter.
func (p Params) GuardedSalt(counter uint64) [SaltBytes]byte {
	salt := p.Salt(counter)
	if p.Guard == GuardNone {
		return salt
	}

	return keccak.Sum256SingleBlock(p.guardPreimage(salt))
}

// Address returns the deployment address for a counter (go-ethereum).
func (p Params) Address(counter uint64) common.Address {
	guarded := p.GuardedSalt(counter)

	return crypto.CreateAddress2(p.Factory, guarded, p.InitcodeHash[:])
}

// AddressForCounter is the pure-Go reference used by device conformance tests.
func (p Params) AddressForCounter(k uint64) [20]byte {
	return p.Address(k)
}

// Spec builds the device job for target.
func (p Params) Spec(target pattern.Target) (*search.Spec, error) {
	consts := &search.Create2Constants{}

	// Stage 2: the CREATE2 preimage. The salt slot is zero for guarded modes
	// (the digest is written there per candidate) and holds SaltBase with the
	// counter bytes zeroed otherwise.
	pre := make([]byte, 0, 85)
	pre = append(pre, 0xff)
	pre = append(pre, p.Factory[:]...)

	var salt [SaltBytes]byte
	if p.Guard == GuardNone {
		salt = p.SaltBase
		clear(salt[CounterOffset:])
	}

	pre = append(pre, salt[:]...)
	pre = append(pre, p.InitcodeHash[:]...)

	lanes, err := keccak.AbsorbSingleBlock(pre)
	if err != nil {
		return nil, fmt.Errorf("create2 preimage: %w", err)
	}

	copy(consts.Lanes[:], lanes[:search.Create2Lanes])

	if p.Guard != GuardNone {
		base := p.SaltBase
		clear(base[CounterOffset:])

		gpre := p.guardPreimage(base)

		glanes, err := keccak.AbsorbSingleBlock(gpre)
		if err != nil {
			return nil, fmt.Errorf("guard preimage: %w", err)
		}

		stage := &search.GuardStage{CounterOffset: len(gpre) - 8}
		copy(stage.Lanes[:], glanes[:search.Create2Lanes])
		consts.Guard = stage
	}

	spec := &search.Spec{
		Mode:    search.ModeCreate2,
		Create2: consts,
		Full:    target.Compile(),
		Report:  target.ReportPattern(target.MaxScore()),
	}

	if err := spec.Validate(); err != nil {
		return nil, err
	}

	return spec, nil
}

// Verify recomputes the address for a device hit and reports whether the
// device's address matches (implements search.Verifier).
func (p Params) Verify(h search.Hit) ([20]byte, bool, error) {
	addr := p.Address(h.Counter)

	return addr, addr == h.Address, nil
}

// Calldata returns the transaction data that deploys the contract through
// the factory for a counter: salt || initcode for raw-salt factories, or the
// ABI-encoded deployCreate2(bytes32,bytes) call for CreateX.
func (p Params) Calldata(counter uint64) ([]byte, error) {
	if len(p.Initcode) == 0 {
		return nil, errors.New("initcode is unknown (only its hash was given), cannot build calldata")
	}

	salt := p.Salt(counter)

	if p.Guard == GuardNone {
		out := make([]byte, 0, SaltBytes+len(p.Initcode))
		out = append(out, salt[:]...)
		out = append(out, p.Initcode...)

		return out, nil
	}

	padded := (len(p.Initcode) + 31) / 32 * 32
	out := make([]byte, 0, 4+32+32+32+padded)
	out = append(out, deployCreate2Selector...)
	out = append(out, salt[:]...)
	out = append(out, common.LeftPadBytes(big.NewInt(64).Bytes(), 32)...)
	out = append(out, common.LeftPadBytes(big.NewInt(int64(len(p.Initcode))).Bytes(), 32)...)
	out = append(out, p.Initcode...)
	out = append(out, make([]byte, padded-len(p.Initcode))...)

	return out, nil
}

// Describe summarizes the parameters for logs.
func (p Params) Describe() string {
	var b strings.Builder

	fmt.Fprintf(&b, "factory=%s", p.Factory.Hex())
	if alias := FactoryAlias(p.Factory); alias != "" {
		fmt.Fprintf(&b, " (%s)", alias)
	}

	fmt.Fprintf(&b, " guard=%s", p.Guard)

	if p.Deployer != (common.Address{}) {
		fmt.Fprintf(&b, " deployer=%s", p.Deployer.Hex())
	}

	if p.ChainID != nil {
		fmt.Fprintf(&b, " chain-id=%s", p.ChainID)
	}

	fmt.Fprintf(&b, " initcode-hash=%s", p.InitcodeHash.Hex())

	n := p.PrefixLen()
	fmt.Fprintf(&b, " salt-prefix=%s", hexutil.Encode(p.SaltBase[CounterOffset-n:CounterOffset]))

	return b.String()
}

func decodeHex(s string) ([]byte, error) {
	s = strings.TrimSpace(s)
	if !strings.HasPrefix(s, "0x") && !strings.HasPrefix(s, "0X") {
		s = "0x" + s
	}

	return hexutil.Decode(s)
}
