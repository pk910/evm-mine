package create2

import (
	"encoding/hex"
	"math/big"
	"testing"

	"github.com/ethereum/go-ethereum/accounts/abi"
	"github.com/ethereum/go-ethereum/common"
	"github.com/ethereum/go-ethereum/crypto"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/pk910/evm-mine/internal/keccak"
	"github.com/pk910/evm-mine/internal/pattern"
	"github.com/pk910/evm-mine/internal/search"
)

const (
	testInitcode = "0x60425000"
	testDeployer = "0x1111111111111111111111111111111111111111"
	testPrefix24 = "0x0102030405060708090a0b0c0d0e0f101112131415161718"
	testPrefix3  = "0xaabbcc"
)

// kernelAddress mimics what the device kernels do with the Spec constants:
// patch the counter, permute, (guard: write the digest into the salt slot,
// permute again) and read lanes 1..3.
func kernelAddress(t *testing.T, spec *search.Spec, counter uint64) [20]byte {
	t.Helper()

	var st [25]uint64
	copy(st[:], spec.Create2.Lanes[:])

	if g := spec.Create2.Guard; g != nil {
		var gst [25]uint64
		copy(gst[:], g.Lanes[:])
		keccak.SetBytesBE(&gst, g.CounterOffset, counter)
		keccak.F1600(&gst)

		digest := keccak.Digest32(&gst)
		keccak.SetBytes(&st, search.Create2SaltOffset, digest[:])
	} else {
		keccak.SetBytesBE(&st, search.Create2CounterOffset, counter)
	}

	keccak.F1600(&st)

	return search.AddressFromLanes(st[1], st[2], st[3])
}

// createXGuard is an independent transcription of CreateX._guard for tests.
func createXGuard(salt [32]byte, sender common.Address, chainID *big.Int) [32]byte {
	first20 := common.BytesToAddress(salt[0:20])
	flag := salt[20]

	switch {
	case first20 == sender && flag == 0x01:
		pre := append(common.LeftPadBytes(sender.Bytes(), 32), common.LeftPadBytes(chainID.Bytes(), 32)...)
		pre = append(pre, salt[:]...)

		return common.BytesToHash(crypto.Keccak256(pre))
	case first20 == sender && flag == 0x00:
		pre := append(common.LeftPadBytes(sender.Bytes(), 32), salt[:]...)

		return common.BytesToHash(crypto.Keccak256(pre))
	case first20 == (common.Address{}) && flag == 0x01:
		pre := append(common.LeftPadBytes(chainID.Bytes(), 32), salt[:]...)

		return common.BytesToHash(crypto.Keccak256(pre))
	default:
		return common.BytesToHash(crypto.Keccak256(salt[:]))
	}
}

func mustParams(t *testing.T, factory, prefix, deployer string, crossChain bool, chainID *big.Int) Params {
	t.Helper()

	p, err := NewParams(factory, testInitcode, "", prefix, deployer, crossChain, chainID)
	require.NoError(t, err)

	return p
}

func TestParseFactory(t *testing.T) {
	tests := []struct {
		in      string
		want    common.Address
		wantErr bool
	}{
		{"", CanonicalFactory, false},
		{"canonical", CanonicalFactory, false},
		{"Safe", SafeFactory, false},
		{"createx", CreateXFactory, false},
		{"0x4e59b44847b379578588920cA78FbF26c0B4956C", CanonicalFactory, false},
		{"0x1234", common.Address{}, true},
		{"bogus", common.Address{}, true},
	}

	for _, tc := range tests {
		got, err := ParseFactory(tc.in)
		if tc.wantErr {
			require.Error(t, err, tc.in)

			continue
		}

		require.NoError(t, err, tc.in)
		assert.Equal(t, tc.want, got, tc.in)
	}

	assert.Equal(t, "createx", FactoryAlias(CreateXFactory))
	assert.Equal(t, "", FactoryAlias(common.HexToAddress("0x01")))
}

func TestNewParamsValidation(t *testing.T) {
	chain := big.NewInt(1)

	tests := []struct {
		name       string
		factory    string
		initcode   string
		hash       string
		prefix     string
		deployer   string
		crossChain bool
		chainID    *big.Int
		wantGuard  Guard
		wantErr    bool
	}{
		{name: "canonical raw", factory: "canonical", initcode: testInitcode, prefix: testPrefix24, wantGuard: GuardNone},
		{name: "safe raw", factory: "safe", initcode: testInitcode, wantGuard: GuardNone},
		{name: "createx hashed", factory: "createx", initcode: testInitcode, prefix: testPrefix24, wantGuard: GuardHashed},
		{name: "createx sender", factory: "createx", initcode: testInitcode, prefix: testPrefix3, deployer: testDeployer, wantGuard: GuardSender},
		{name: "createx sender chain", factory: "createx", initcode: testInitcode, deployer: testDeployer, crossChain: true, chainID: chain, wantGuard: GuardSenderChain},
		{name: "createx chain", factory: "createx", initcode: testInitcode, crossChain: true, chainID: chain, wantGuard: GuardChain},
		{name: "hash only", factory: "canonical", hash: crypto.Keccak256Hash(common.FromHex(testInitcode)).Hex(), wantGuard: GuardNone},
		{name: "hash and initcode agree", factory: "canonical", initcode: testInitcode, hash: crypto.Keccak256Hash(common.FromHex(testInitcode)).Hex(), wantGuard: GuardNone},
		{name: "hash mismatch", factory: "canonical", initcode: testInitcode, hash: "0x" + "11111111111111111111111111111111111111111111111111111111111111111", wantErr: true},
		{name: "no initcode", factory: "canonical", wantErr: true},
		{name: "empty initcode", factory: "canonical", initcode: "0x", wantErr: true},
		{name: "bad hash length", factory: "canonical", hash: "0x1234", wantErr: true},
		{name: "deployer on canonical", factory: "canonical", initcode: testInitcode, deployer: testDeployer, wantErr: true},
		{name: "cross-chain on safe", factory: "safe", initcode: testInitcode, crossChain: true, chainID: chain, wantErr: true},
		{name: "cross-chain without chain id", factory: "createx", initcode: testInitcode, crossChain: true, wantErr: true},
		{name: "cross-chain zero chain id", factory: "createx", initcode: testInitcode, crossChain: true, chainID: big.NewInt(0), wantErr: true},
		{name: "zero deployer", factory: "createx", initcode: testInitcode, deployer: "0x0000000000000000000000000000000000000000", wantErr: true},
		{name: "bad deployer", factory: "createx", initcode: testInitcode, deployer: "0x12", wantErr: true},
		{name: "wrong prefix length raw", factory: "canonical", initcode: testInitcode, prefix: testPrefix3, wantErr: true},
		{name: "wrong prefix length guarded", factory: "createx", initcode: testInitcode, prefix: testPrefix24, deployer: testDeployer, wantErr: true},
		{name: "hashed zero prefix rejected", factory: "createx", initcode: testInitcode, prefix: "0x" + "000000000000000000000000000000000000000001020304", wantErr: true},
		{name: "bad prefix hex", factory: "canonical", initcode: testInitcode, prefix: "0xzz", wantErr: true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			p, err := NewParams(tc.factory, tc.initcode, tc.hash, tc.prefix, tc.deployer, tc.crossChain, tc.chainID)
			if tc.wantErr {
				require.Error(t, err)

				return
			}

			require.NoError(t, err)
			assert.Equal(t, tc.wantGuard, p.Guard)
			assert.Equal(t, crypto.Keccak256Hash(common.FromHex(testInitcode)), p.InitcodeHash)
			assert.NotEmpty(t, p.Describe())
		})
	}
}

func TestSaltLayout(t *testing.T) {
	chain := big.NewInt(10)

	p := mustParams(t, "canonical", testPrefix24, "", false, nil)
	salt := p.Salt(0x0102030405060708)
	assert.Equal(t, common.FromHex(testPrefix24), salt[:24])
	assert.Equal(t, []byte{1, 2, 3, 4, 5, 6, 7, 8}, salt[24:])
	assert.Equal(t, 24, p.PrefixLen())

	p = mustParams(t, "createx", testPrefix3, testDeployer, false, nil)
	salt = p.Salt(1)
	assert.Equal(t, common.HexToAddress(testDeployer).Bytes(), salt[0:20])
	assert.Equal(t, byte(0x00), salt[20])
	assert.Equal(t, []byte{0xaa, 0xbb, 0xcc}, salt[21:24])
	assert.Equal(t, uint64(1), new(big.Int).SetBytes(salt[24:]).Uint64())
	assert.Equal(t, 3, p.PrefixLen())

	p = mustParams(t, "createx", testPrefix3, testDeployer, true, chain)
	salt = p.Salt(1)
	assert.Equal(t, byte(0x01), salt[20])

	p = mustParams(t, "createx", testPrefix3, "", true, chain)
	salt = p.Salt(1)
	assert.Equal(t, make([]byte, 20), salt[0:20])
	assert.Equal(t, byte(0x01), salt[20])

	// Random prefixes are generated when none is given.
	p1 := mustParams(t, "canonical", "", "", false, nil)
	p2 := mustParams(t, "canonical", "", "", false, nil)
	assert.NotEqual(t, p1.SaltBase, p2.SaltBase)
}

func TestGuardedSaltMatchesCreateX(t *testing.T) {
	chain := big.NewInt(8453)
	sender := common.HexToAddress(testDeployer)

	cases := []Params{
		mustParams(t, "createx", testPrefix24, "", false, nil),
		mustParams(t, "createx", testPrefix3, testDeployer, false, nil),
		mustParams(t, "createx", testPrefix3, testDeployer, true, chain),
		mustParams(t, "createx", testPrefix3, "", true, chain),
	}

	for _, p := range cases {
		for _, k := range []uint64{0, 1, 0xdeadbeef, ^uint64(0)} {
			want := createXGuard(p.Salt(k), sender, chain)
			assert.Equal(t, want, p.GuardedSalt(k), "%s k=%d", p.Guard, k)
		}
	}

	// Raw salt factories do not transform.
	p := mustParams(t, "canonical", testPrefix24, "", false, nil)
	assert.Equal(t, p.Salt(7), p.GuardedSalt(7))
}

func TestAddressMatchesKernelLanes(t *testing.T) {
	chain := big.NewInt(1)
	target, err := pattern.Parse("0x00", "", "")
	require.NoError(t, err)

	cases := []Params{
		mustParams(t, "canonical", testPrefix24, "", false, nil),
		mustParams(t, "safe", "", "", false, nil),
		mustParams(t, "createx", testPrefix24, "", false, nil),
		mustParams(t, "createx", testPrefix3, testDeployer, false, nil),
		mustParams(t, "createx", testPrefix3, testDeployer, true, chain),
		mustParams(t, "createx", "", "", true, chain),
	}

	for _, p := range cases {
		spec, err := p.Spec(target)
		require.NoError(t, err)
		assert.Equal(t, search.ModeCreate2, spec.Mode)
		assert.Equal(t, p.Guard != GuardNone, spec.Create2.Guard != nil)

		if g := spec.Create2.Guard; g != nil {
			switch p.Guard {
			case GuardSenderChain:
				assert.Equal(t, 88, g.CounterOffset)
			case GuardSender, GuardChain:
				assert.Equal(t, 56, g.CounterOffset)
			case GuardHashed:
				assert.Equal(t, 24, g.CounterOffset)
			}
		}

		for _, k := range []uint64{0, 1, 255, 256, 0x0102030405060708, ^uint64(0)} {
			want := p.Address(k)
			assert.Equal(t, [20]byte(want), kernelAddress(t, spec, k), "%s k=%d", p.Guard, k)
			assert.Equal(t, [20]byte(want), p.AddressForCounter(k))

			// Independent go-ethereum reference for the full formula.
			ref := crypto.CreateAddress2(p.Factory, p.GuardedSalt(k), p.InitcodeHash[:])
			assert.Equal(t, ref, want)
		}
	}
}

// TestCanonicalVector checks the raw formula against the predecessor's
// verify.go: keccak256(0xff ++ factory ++ salt ++ keccak256(initcode))[12:].
func TestCanonicalVector(t *testing.T) {
	p := mustParams(t, "canonical", testPrefix24, "", false, nil)
	salt := p.Salt(42)
	ich := crypto.Keccak256(common.FromHex(testInitcode))

	pre := append([]byte{0xff}, CanonicalFactory.Bytes()...)
	pre = append(pre, salt[:]...)
	pre = append(pre, ich...)
	require.Len(t, pre, 85)

	full := crypto.Keccak256(pre)
	assert.Equal(t, full[12:], p.Address(42).Bytes())
}

func TestVerify(t *testing.T) {
	p := mustParams(t, "createx", testPrefix3, testDeployer, false, nil)
	addr := p.Address(99)

	got, ok, err := p.Verify(search.Hit{Counter: 99, Address: addr})
	require.NoError(t, err)
	assert.True(t, ok)
	assert.Equal(t, [20]byte(addr), got)

	bad := addr
	bad[0] ^= 1
	_, ok, err = p.Verify(search.Hit{Counter: 99, Address: bad})
	require.NoError(t, err)
	assert.False(t, ok)
}

func TestCalldata(t *testing.T) {
	initcode := common.FromHex(testInitcode)

	p := mustParams(t, "canonical", testPrefix24, "", false, nil)
	data, err := p.Calldata(5)
	require.NoError(t, err)
	salt := p.Salt(5)
	assert.Equal(t, append(salt[:], initcode...), data)

	p = mustParams(t, "createx", testPrefix3, testDeployer, false, nil)
	data, err = p.Calldata(5)
	require.NoError(t, err)

	selector := crypto.Keccak256([]byte("deployCreate2(bytes32,bytes)"))[:4]
	assert.Equal(t, selector, data[:4])

	bytes32T, err := abi.NewType("bytes32", "", nil)
	require.NoError(t, err)
	bytesT, err := abi.NewType("bytes", "", nil)
	require.NoError(t, err)

	args := abi.Arguments{{Type: bytes32T}, {Type: bytesT}}
	decoded, err := args.Unpack(data[4:])
	require.NoError(t, err)
	require.Len(t, decoded, 2)
	assert.Equal(t, p.Salt(5), decoded[0].([32]byte))
	assert.Equal(t, initcode, decoded[1].([]byte))

	packed, err := args.Pack(p.Salt(5), initcode)
	require.NoError(t, err)
	assert.Equal(t, packed, data[4:])

	// Hash-only parameters cannot produce calldata.
	hashOnly, err := NewParams("canonical", "", p.InitcodeHash.Hex(), "", "", false, nil)
	require.NoError(t, err)
	_, err = hashOnly.Calldata(1)
	require.Error(t, err)
}

func TestDescribe(t *testing.T) {
	p := mustParams(t, "createx", testPrefix3, testDeployer, true, big.NewInt(1))
	d := p.Describe()
	assert.Contains(t, d, "createx")
	assert.Contains(t, d, "createx-sender-chain")
	assert.Contains(t, d, "chain-id=1")
	assert.Contains(t, d, "salt-prefix=0xaabbcc")
	assert.Contains(t, d, hex.EncodeToString(p.InitcodeHash[:]))
}
