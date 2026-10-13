package cli

import (
	"fmt"
	"io"
	"math/big"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"

	"github.com/pk910/evm-mine/internal/create2"
	"github.com/pk910/evm-mine/internal/search"
)

// create2Flags are the CREATE2 factory parameters.
type create2Flags struct {
	factory      string
	initcode     string
	initcodeFile string
	initcodeHash string
	saltPrefix   string
	deployer     string
	crossChain   bool
	chainID      string
}

func (f *create2Flags) register(cmd *cobra.Command) {
	cmd.Flags().StringVar(&f.factory, "factory", "canonical",
		"CREATE2 factory: canonical (0x4e59…956C), safe, createx, or an address")
	cmd.Flags().StringVar(&f.initcode, "initcode", "", "deployment init code (hex)")
	cmd.Flags().StringVar(&f.initcodeFile, "initcode-file", "", "file containing the init code as hex")
	cmd.Flags().StringVar(&f.initcodeHash, "initcode-hash", "", "keccak256 of the init code (if the code itself is not needed)")
	cmd.Flags().StringVar(&f.saltPrefix, "salt-prefix", "",
		"fixed salt bytes before the counter (24 bytes; 3 bytes in CreateX sender/chain modes; default random)")
	cmd.Flags().StringVar(&f.deployer, "deployer", "", "CreateX: permissioned deployer address (salt[0:20])")
	cmd.Flags().BoolVar(&f.crossChain, "cross-chain", false, "CreateX: enable cross-chain redeploy protection (salt[20]=0x01)")
	cmd.Flags().StringVar(&f.chainID, "chain-id", "", "CreateX: chain id for --cross-chain")
}

func (f *create2Flags) params() (create2.Params, error) {
	initcode, err := loadBytesFlag(f.initcode, f.initcodeFile, "initcode")
	if err != nil {
		return create2.Params{}, err
	}

	var chainID *big.Int
	if f.chainID != "" {
		chainID, err = parseBigInt(f.chainID, "--chain-id")
		if err != nil {
			return create2.Params{}, err
		}
	}

	initcodeHex := ""
	if len(initcode) > 0 {
		initcodeHex = fmt.Sprintf("0x%x", initcode)
	}

	return create2.NewParams(f.factory, initcodeHex, f.initcodeHash, f.saltPrefix, f.deployer, f.crossChain, chainID)
}

func newCreate2Cmd(log *logrus.Logger) *cobra.Command {
	var (
		cf create2Flags
		pf patternFlags
		df deviceFlags
		rf runFlags
	)

	cmd := &cobra.Command{
		Use:   "create2",
		Short: "Mine a vanity CREATE2 salt for a deterministic deployment factory",
		Long: `Mine a vanity CREATE2 salt for a deterministic deployment factory.

address = keccak256(0xff ++ factory ++ salt ++ keccak256(initcode))[12:]

The last 8 bytes of the salt are the search counter; the bytes before it are
fixed (--salt-prefix, random by default). With --factory createx the salt is
guarded exactly like CreateX does (--deployer, --cross-chain/--chain-id).`,
		Example: `  evm-mine create2 --initcode-file ctor.hex --prefix 0x0000 --suffix 0x008282 --gpu all
  evm-mine create2 --factory createx --deployer 0x... --initcode-hash 0x... --prefix 0x00000000 --cpu`,
		RunE: func(cmd *cobra.Command, _ []string) error {
			p, err := cf.params()
			if err != nil {
				return err
			}

			target, err := pf.target()
			if err != nil {
				return err
			}

			spec, err := p.Spec(target)
			if err != nil {
				return err
			}

			reg := newRegistry(log)

			devices, err := df.resolve(cmd, reg)
			if err != nil {
				return err
			}

			engOpts, err := rf.engineOptions(cmd)
			if err != nil {
				return err
			}

			run := &searchRun{
				log:       log.WithField("mode", "create2"),
				spec:      spec,
				target:    target,
				devices:   devices,
				devOpts:   df.options(),
				engOpts:   engOpts,
				verifier:  p,
				formatter: create2Formatter{p: p},
				jsonOut:   rf.jsonOut,
				outFile:   rf.out,
				describe:  []string{"create2: " + p.Describe()},
			}

			found, err := run.run(cmd)

			return finish(found, err)
		},
	}

	cf.register(cmd)
	pf.register(cmd)
	df.register(cmd)
	rf.register(cmd)

	cmd.AddCommand(newCreate2VerifyCmd())

	return cmd
}

// create2Formatter prints create2 results.
type create2Formatter struct {
	p create2.Params
}

func (f create2Formatter) Text(w io.Writer, r search.Result) error {
	return writeCreate2Result(w, f.p, r.Counter)
}

func (f create2Formatter) JSON(r search.Result) (any, error) {
	return create2JSON(f.p, r.Counter), nil
}

func create2JSON(p create2.Params, counter uint64) map[string]any {
	salt := p.Salt(counter)
	obj := map[string]any{
		"factory":      p.Factory.Hex(),
		"salt":         fmt.Sprintf("0x%x", salt[:]),
		"address":      p.Address(counter).Hex(),
		"initcodeHash": p.InitcodeHash.Hex(),
		"counter":      counter,
		"guard":        p.Guard.String(),
	}

	if p.Guard != create2.GuardNone {
		guarded := p.GuardedSalt(counter)
		obj["guardedSalt"] = fmt.Sprintf("0x%x", guarded[:])
	}

	if calldata, err := p.Calldata(counter); err == nil {
		obj["calldata"] = fmt.Sprintf("0x%x", calldata)
	}

	return obj
}

func writeCreate2Result(w io.Writer, p create2.Params, counter uint64) error {
	salt := p.Salt(counter)

	fmt.Fprintf(w, "Address:       %s\n", p.Address(counter).Hex())
	fmt.Fprintf(w, "Factory:       %s", p.Factory.Hex())

	if alias := create2.FactoryAlias(p.Factory); alias != "" {
		fmt.Fprintf(w, " (%s)", alias)
	}

	fmt.Fprintln(w)
	fmt.Fprintf(w, "Salt:          0x%x\n", salt[:])

	if p.Guard != create2.GuardNone {
		guarded := p.GuardedSalt(counter)
		fmt.Fprintf(w, "Guarded salt:  0x%x (%s)\n", guarded[:], p.Guard)
	}

	fmt.Fprintf(w, "Initcode hash: %s\n", p.InitcodeHash.Hex())

	if calldata, err := p.Calldata(counter); err == nil {
		fmt.Fprintf(w, "Calldata:      0x%x\n", calldata)
	} else {
		fmt.Fprintf(w, "Calldata:      (pass --initcode to print the factory calldata)\n")
	}

	return nil
}

func newCreate2VerifyCmd() *cobra.Command {
	var (
		cf   create2Flags
		salt string
	)

	cmd := &cobra.Command{
		Use:   "verify",
		Short: "Recompute the CREATE2 address for a salt",
		RunE: func(cmd *cobra.Command, _ []string) error {
			saltBytes, err := parseHexBytes(salt)
			if err != nil {
				return fmt.Errorf("--salt: %w", err)
			}

			if len(saltBytes) != create2.SaltBytes {
				return fmt.Errorf("--salt must be %d bytes, got %d", create2.SaltBytes, len(saltBytes))
			}

			// The salt prefix is everything before the counter; the counter is
			// the last 8 bytes. Rebuild Params with that prefix and derive the
			// counter so Address/GuardedSalt/Calldata apply the same guard.
			prefixLen := create2.PrefixBytes
			if cf.deployer != "" || cf.crossChain {
				prefixLen = create2.GuardedPrefixBytes
			}

			cf.saltPrefix = fmt.Sprintf("0x%x", saltBytes[create2.CounterOffset-prefixLen:create2.CounterOffset])

			p, err := cf.params()
			if err != nil {
				return err
			}

			var counter uint64
			for _, b := range saltBytes[create2.CounterOffset:] {
				counter = counter<<8 | uint64(b)
			}

			if got := p.Salt(counter); got != [32]byte(saltBytes) {
				return fmt.Errorf("salt 0x%x does not match the %s layout (expected 0x%x)", saltBytes, p.Guard, got[:])
			}

			return writeCreate2Result(cmd.OutOrStdout(), p, counter)
		},
	}

	cf.register(cmd)
	cmd.Flags().StringVar(&salt, "salt", "", "32-byte salt (hex)")
	_ = cmd.MarkFlagRequired("salt")

	return cmd
}
