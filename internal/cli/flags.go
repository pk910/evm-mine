package cli

import (
	"crypto/rand"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math/big"
	"os"
	"strings"

	"github.com/spf13/cobra"

	"github.com/pk910/evm-mine/internal/device"
	"github.com/pk910/evm-mine/internal/pattern"
	"github.com/pk910/evm-mine/internal/search"
)

// patternFlags are the target pattern flags shared by nick and create2.
type patternFlags struct {
	prefix  string
	suffix  string
	pattern string
}

func (f *patternFlags) register(cmd *cobra.Command) {
	cmd.Flags().StringVar(&f.prefix, "prefix", "", "desired address prefix (hex, any nibble count)")
	cmd.Flags().StringVar(&f.suffix, "suffix", "", "desired address suffix (hex, any nibble count)")
	cmd.Flags().StringVar(&f.pattern, "pattern", "",
		"full 40-nibble address pattern with ? wildcards (alternative to --prefix/--suffix)")
}

func (f *patternFlags) target() (pattern.Target, error) {
	t, err := pattern.Parse(f.prefix, f.suffix, f.pattern)
	if err != nil {
		return pattern.Target{}, fmt.Errorf("invalid target: %w", err)
	}

	return t, nil
}

// deviceFlags select mining devices and tune them.
type deviceFlags struct {
	cpu         bool
	gpu         []string
	backends    []string
	threads     int
	batch       uint64
	kernelIters int
}

func (f *deviceFlags) register(cmd *cobra.Command) {
	cmd.Flags().BoolVar(&f.cpu, "cpu", false, "mine on the CPU (in addition to any selected GPUs)")
	cmd.Flags().StringSliceVar(&f.gpu, "gpu", nil,
		"GPUs to mine on: 'all', GPU indices from 'devices', or backend:index (e.g. cuda:0)")
	cmd.Flags().StringSliceVar(&f.backends, "backend", nil,
		"restrict 'all' / numeric GPU selectors to these backends (cuda, opencl, metal)")
	cmd.Flags().IntVar(&f.threads, "threads", 0, "CPU threads (default: all cores)")
	cmd.Flags().Uint64Var(&f.batch, "batch", 0, "GPU batch size (threads per launch; default per backend)")
	cmd.Flags().IntVar(&f.kernelIters, "kernel-iters", 0, "nick kernel run length variant: 64 or 256 (default per backend)")
}

func (f *deviceFlags) options() device.Options {
	return device.Options{Batch: f.batch, KernelIters: f.kernelIters, Threads: f.threads}
}

func (f *deviceFlags) backendList() ([]device.Backend, error) {
	out := make([]device.Backend, 0, len(f.backends))
	for _, b := range f.backends {
		switch strings.ToLower(b) {
		case "cuda":
			out = append(out, device.BackendCUDA)
		case "opencl":
			out = append(out, device.BackendOpenCL)
		case "metal":
			out = append(out, device.BackendMetal)
		case "cpu":
			out = append(out, device.BackendCPU)
		default:
			return nil, fmt.Errorf("unknown backend %q", b)
		}
	}

	return out, nil
}

// resolve returns the selected devices. Without --cpu/--gpu it uses every GPU
// and falls back to the CPU when no GPU is available.
func (f *deviceFlags) resolve(cmd *cobra.Command, reg *device.Registry) ([]device.Device, error) {
	ctx := cmd.Context()

	backends, err := f.backendList()
	if err != nil {
		return nil, err
	}

	selectors := make([]string, 0, len(f.gpu)+1)
	selectors = append(selectors, f.gpu...)

	if f.cpu {
		selectors = append(selectors, "cpu")
	}

	if len(selectors) == 0 {
		devs, err := reg.Resolve(ctx, []string{"all"}, backends)
		if err == nil {
			return devs, nil
		}

		if err != device.ErrNoDevices {
			return nil, err
		}

		return reg.Resolve(ctx, []string{"cpu"}, nil)
	}

	return reg.Resolve(ctx, selectors, backends)
}

// runFlags control the search itself.
type runFlags struct {
	start      uint64
	minScore   int
	cont       bool
	maxResults int
	out        string
	jsonOut    bool
}

func (f *runFlags) register(cmd *cobra.Command) {
	cmd.Flags().Uint64Var(&f.start, "start", 0, "start counter (default: random; pin for reproducible runs)")
	cmd.Flags().IntVar(&f.minScore, "min-score", 0,
		"initial near-miss report threshold in nibbles (default: full score - 3; tightens automatically)")
	cmd.Flags().BoolVar(&f.cont, "continue", false, "keep mining after a full match")
	cmd.Flags().IntVar(&f.maxResults, "max-results", 0, "with --continue: stop after this many full matches (0 = unlimited)")
	cmd.Flags().StringVar(&f.out, "out", "", "append every full match as a JSON line to this file")
	cmd.Flags().BoolVar(&f.jsonOut, "json", false, "print results as JSON instead of text")
}

func (f *runFlags) engineOptions(cmd *cobra.Command) (search.Options, error) {
	start := f.start
	if !cmd.Flags().Changed("start") {
		var seed [8]byte
		if _, err := rand.Read(seed[:]); err != nil {
			return search.Options{}, fmt.Errorf("random start: %w", err)
		}

		start = binary.BigEndian.Uint64(seed[:]) >> 1
	}

	return search.Options{
		Start:      start,
		MinScore:   f.minScore,
		Continue:   f.cont,
		MaxResults: f.maxResults,
	}, nil
}

// parseHexBytes decodes hex with an optional 0x prefix and surrounding whitespace.
func parseHexBytes(s string) ([]byte, error) {
	s = strings.TrimSpace(s)
	s = strings.TrimPrefix(strings.TrimPrefix(s, "0x"), "0X")

	if len(s)%2 == 1 {
		s = "0" + s
	}

	b, err := hex.DecodeString(s)
	if err != nil {
		return nil, fmt.Errorf("invalid hex: %w", err)
	}

	return b, nil
}

// loadBytesFlag returns the bytes from an inline hex flag or a file flag.
func loadBytesFlag(inline, file, name string) ([]byte, error) {
	if inline != "" && file != "" {
		return nil, fmt.Errorf("use either --%s or --%s-file", name, name)
	}

	if file != "" {
		data, err := os.ReadFile(file)
		if err != nil {
			return nil, fmt.Errorf("read %s file: %w", name, err)
		}

		b, err := parseHexBytes(string(data))
		if err != nil {
			return nil, fmt.Errorf("%s file %s: %w", name, file, err)
		}

		return b, nil
	}

	if inline == "" {
		return nil, nil
	}

	b, err := parseHexBytes(inline)
	if err != nil {
		return nil, fmt.Errorf("--%s: %w", name, err)
	}

	return b, nil
}

// parseBigInt accepts decimal or 0x-prefixed hex.
func parseBigInt(s, name string) (*big.Int, error) {
	v, ok := new(big.Int).SetString(strings.TrimSpace(s), 0)
	if !ok {
		return nil, fmt.Errorf("invalid %s %q (decimal or 0x hex expected)", name, s)
	}

	return v, nil
}
