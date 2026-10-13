package cli

import (
	"fmt"
	"io"
	"math/big"
	"os"

	"github.com/ethereum/go-ethereum/params"
	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"

	"github.com/pk910/evm-mine/internal/nick"
	"github.com/pk910/evm-mine/internal/search"
)

// nickFlags are the transaction parameters of Nick's method.
type nickFlags struct {
	initcode     string
	initcodeFile string
	gasLimit     uint64
	gasPriceGwei uint64
	value        string
	sigR         string
	sigSBase     string
	sigV         uint8
}

func (f *nickFlags) register(cmd *cobra.Command, withS bool) {
	cmd.Flags().StringVar(&f.initcode, "initcode", "", "deployment init code (hex)")
	cmd.Flags().StringVar(&f.initcodeFile, "initcode-file", "", "file containing the init code as hex (e.g. sys-asm ctor.hex)")
	cmd.Flags().Uint64Var(&f.gasLimit, "gas-limit", 250000, "gas limit of the deployment transaction")
	cmd.Flags().Uint64Var(&f.gasPriceGwei, "gas-price", 1000, "gas price of the deployment transaction in gwei")
	cmd.Flags().StringVar(&f.value, "value", "0", "value sent with the deployment transaction in wei")
	cmd.Flags().StringVar(&f.sigR, "sig-r", "0x0539", "signature r (must be a valid secp256k1 x coordinate)")
	cmd.Flags().Uint8Var(&f.sigV, "sig-v", 27, "signature v (27 or 28)")

	if withS {
		cmd.Flags().StringVar(&f.sigSBase, "sig-s", "0x1337", "signature s")
	} else {
		cmd.Flags().StringVar(&f.sigSBase, "sig-s-base", "0x1337", "base signature s; candidate k uses s = base + k")
	}
}

func (f *nickFlags) params() (nick.Params, error) {
	initcode, err := loadBytesFlag(f.initcode, f.initcodeFile, "initcode")
	if err != nil {
		return nick.Params{}, err
	}

	if len(initcode) == 0 {
		return nick.Params{}, fmt.Errorf("--initcode or --initcode-file is required")
	}

	r, err := parseBigInt(f.sigR, "--sig-r")
	if err != nil {
		return nick.Params{}, err
	}

	s, err := parseBigInt(f.sigSBase, "--sig-s")
	if err != nil {
		return nick.Params{}, err
	}

	value, err := parseBigInt(f.value, "--value")
	if err != nil {
		return nick.Params{}, err
	}

	p := nick.Params{
		Initcode: initcode,
		GasLimit: f.gasLimit,
		GasPrice: new(big.Int).Mul(new(big.Int).SetUint64(f.gasPriceGwei), big.NewInt(params.GWei)),
		Value:    value,
		R:        r,
		SBase:    s,
		V:        f.sigV,
	}

	if err := p.Validate(); err != nil {
		return nick.Params{}, err
	}

	return p, nil
}

func newNickCmd(log *logrus.Logger) *cobra.Command {
	var (
		nf nickFlags
		pf patternFlags
		df deviceFlags
		rf runFlags
	)

	cmd := &cobra.Command{
		Use:   "nick",
		Short: "Mine a vanity contract address for a Nick's-method deployment",
		Long: `Mine a vanity contract address for a Nick's-method deployment.

Nick's method signs nothing: a legacy, chain-independent deployment transaction
is given a fixed signature (r, v) and a varying s. ecrecover yields a different
one-time deployer for every s; the contract lands at CREATE(deployer, 0). The
deployer must be funded with gas-limit x gas-price (+ value) before the raw
transaction is broadcast. The search varies s = sig-s-base + counter.`,
		Example: `  evm-mine nick --initcode-file ctor.hex --prefix 0x0000 --suffix 0x8282 --sig-r 0x8282 --gpu all
  evm-mine nick --initcode 0x60425000 --suffix 0xaaaa --cpu`,
		RunE: func(cmd *cobra.Command, _ []string) error {
			p, err := nf.params()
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

			verifier, err := nick.NewVerifier(p)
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
				log:       log.WithField("mode", "nick"),
				spec:      spec,
				target:    target,
				devices:   devices,
				devOpts:   df.options(),
				engOpts:   engOpts,
				verifier:  verifier,
				formatter: nickFormatter{p: p},
				jsonOut:   rf.jsonOut,
				outFile:   rf.out,
				describe: []string{
					fmt.Sprintf("nick: initcode %d bytes, gas %d x %d gwei, r=%#x, s-base=%#x, v=%d, funding %s ETH",
						len(p.Initcode), p.GasLimit, nf.gasPriceGwei, p.R, p.SBase, p.V, formatEther(p.Funding())),
				},
			}

			found, err := run.run(cmd)

			return finish(found, err)
		},
	}

	nf.register(cmd, false)
	pf.register(cmd)
	df.register(cmd)
	rf.register(cmd)

	cmd.AddCommand(newNickBuildCmd(), newNickInspectCmd())

	return cmd
}

// nickFormatter prints nick results.
type nickFormatter struct {
	p nick.Params
}

func (f nickFormatter) result(r search.Result) (nick.Result, error) {
	res, err := f.p.ResultFor(r.Counter)
	if err != nil {
		return nick.Result{}, fmt.Errorf("rebuild transaction for counter %d: %w", r.Counter, err)
	}

	return res, nil
}

func (f nickFormatter) Text(w io.Writer, r search.Result) error {
	res, err := f.result(r)
	if err != nil {
		return err
	}

	return writeNickResult(w, f.p, res)
}

func (f nickFormatter) JSON(r search.Result) (any, error) {
	res, err := f.result(r)
	if err != nil {
		return nil, err
	}

	raw, err := res.JSON()
	if err != nil {
		return nil, err
	}

	return jsonRaw(raw), nil
}

// writeNickResult prints the deployment details of a Nick's-method result.
func writeNickResult(w io.Writer, p nick.Params, res nick.Result) error {
	rawTx, err := res.Tx.MarshalBinary()
	if err != nil {
		return fmt.Errorf("encode raw tx: %w", err)
	}

	txJSON, err := res.Tx.MarshalJSON()
	if err != nil {
		return fmt.Errorf("encode tx json: %w", err)
	}

	fmt.Fprintf(w, "Contract:   %s\n", res.Contract.Hex())
	fmt.Fprintf(w, "Deployer:   %s\n", res.Sender.Hex())
	fmt.Fprintf(w, "Funding:    %s ETH (gas %d x %s gwei + value)\n", formatEther(p.Funding()), p.GasLimit,
		new(big.Int).Div(p.GasPrice, big.NewInt(params.GWei)))
	v, r, sig := res.Tx.RawSignatureValues()
	fmt.Fprintf(w, "Signature:  r=%#x s=%#x v=%d\n", r, sig, v)
	fmt.Fprintf(w, "Sighash:    %s\n", nick.Sighash(res.Tx).Hex())
	fmt.Fprintf(w, "Tx hash:    %s\n", res.Tx.Hash().Hex())
	fmt.Fprintf(w, "Raw tx:     0x%x\n", rawTx)
	fmt.Fprintf(w, "Tx JSON:    %s\n", txJSON)

	return nil
}

func newNickBuildCmd() *cobra.Command {
	var nf nickFlags

	cmd := &cobra.Command{
		Use:   "build",
		Short: "Build and print the deployment transaction for a given signature s",
		RunE: func(cmd *cobra.Command, _ []string) error {
			p, err := nf.params()
			if err != nil {
				return err
			}

			res, err := p.ResultFor(0)
			if err != nil {
				return err
			}

			return writeNickResult(cmd.OutOrStdout(), p, res)
		},
	}

	nf.register(cmd, true)

	return cmd
}

func newNickInspectCmd() *cobra.Command {
	return &cobra.Command{
		Use:   "inspect <tx.json>",
		Short: "Recover deployer and contract address from a transaction JSON file",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			data, err := os.ReadFile(args[0])
			if err != nil {
				return fmt.Errorf("read transaction: %w", err)
			}

			res, err := nick.Inspect(data)
			if err != nil {
				return err
			}

			fmt.Fprintf(cmd.OutOrStdout(), "Deployer: %s\nContract: %s\nTx hash:  %s\n",
				res.Sender.Hex(), res.Contract.Hex(), res.Tx.Hash().Hex())

			return nil
		},
	}
}

// formatEther renders wei as a decimal ETH string.
func formatEther(wei *big.Int) string {
	if wei == nil {
		return "0"
	}

	f := new(big.Float).SetInt(wei)
	f.Quo(f, big.NewFloat(params.Ether))

	return f.Text('f', 6)
}

// jsonRaw lets pre-encoded JSON pass through json.Marshal untouched.
type jsonRaw []byte

func (j jsonRaw) MarshalJSON() ([]byte, error) { return j, nil }
