package cli

import (
	"crypto/rand"
	"encoding/binary"
	"fmt"
	"math/big"

	"github.com/ethereum/go-ethereum/common"

	"github.com/pk910/evm-mine/internal/create2"
	"github.com/pk910/evm-mine/internal/nick"
	"github.com/pk910/evm-mine/internal/pattern"
	"github.com/pk910/evm-mine/internal/search"
)

// testJob is a randomly parameterised job with a pure-Go reference, used by
// bench and selftest.
type testJob struct {
	name      string
	spec      *search.Spec
	reference func(counter uint64) [20]byte
}

func randomBytes(n int) ([]byte, error) {
	b := make([]byte, n)
	if _, err := rand.Read(b); err != nil {
		return nil, fmt.Errorf("random bytes: %w", err)
	}

	return b, nil
}

// neverMatching is a full 40-nibble pattern that cannot realistically match.
func neverMatching() (pattern.Target, error) {
	b, err := randomBytes(20)
	if err != nil {
		return pattern.Target{}, err
	}

	return pattern.Parse("", "", fmt.Sprintf("0x%x", b))
}

// newNickTestJob builds a nick job with random sighash/s-base and a valid r.
func newNickTestJob(target pattern.Target) (*testJob, error) {
	initcode, err := randomBytes(64)
	if err != nil {
		return nil, err
	}

	sb, err := randomBytes(6)
	if err != nil {
		return nil, err
	}

	p := nick.Params{
		Initcode: initcode,
		GasLimit: 250000,
		GasPrice: big.NewInt(1e12),
		Value:    big.NewInt(0),
		R:        big.NewInt(0x0539),
		SBase:    new(big.Int).SetBytes(sb),
		V:        27,
	}

	if err := p.Validate(); err != nil {
		return nil, err
	}

	spec, err := p.Spec(target)
	if err != nil {
		return nil, err
	}

	pre, err := p.Precompute()
	if err != nil {
		return nil, err
	}

	return &testJob{name: "nick", spec: spec, reference: pre.AddressForCounter}, nil
}

// newCreate2TestJob builds a create2 job for the given guard configuration.
func newCreate2TestJob(target pattern.Target, factory, deployer string, crossChain bool) (*testJob, error) {
	initcode, err := randomBytes(48)
	if err != nil {
		return nil, err
	}

	var chainID *big.Int
	if crossChain {
		chainID = big.NewInt(1)
	}

	p, err := create2.NewParams(factory, fmt.Sprintf("0x%x", initcode), "", "", deployer, crossChain, chainID)
	if err != nil {
		return nil, err
	}

	spec, err := p.Spec(target)
	if err != nil {
		return nil, err
	}

	return &testJob{name: "create2/" + p.Guard.String(), spec: spec, reference: p.AddressForCounter}, nil
}

// create2TestJobs returns one job per guard mode worth exercising on a device.
func create2TestJobs(target pattern.Target) ([]*testJob, error) {
	var deployerBytes [20]byte
	binary.BigEndian.PutUint64(deployerBytes[12:], 0xdeadbeef)
	deployer := common.Address(deployerBytes).Hex()

	configs := []struct {
		factory    string
		deployer   string
		crossChain bool
	}{
		{"canonical", "", false},
		{"createx", "", false},
		{"createx", deployer, true},
		{"createx", "", true},
	}

	jobs := make([]*testJob, 0, len(configs))
	for _, c := range configs {
		j, err := newCreate2TestJob(target, c.factory, c.deployer, c.crossChain)
		if err != nil {
			return nil, err
		}

		jobs = append(jobs, j)
	}

	return jobs, nil
}
