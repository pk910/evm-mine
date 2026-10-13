// Package cli implements the evm-mine command line.
package cli

import (
	"context"
	"fmt"
	"os"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"
)

// Exit codes.
const (
	ExitOK          = 0
	ExitError       = 1
	ExitInterrupted = 2
)

// Run executes the CLI with args and returns the process exit code.
func Run(ctx context.Context, args []string) int {
	log := logrus.New()
	log.SetOutput(os.Stderr)
	log.SetFormatter(&logrus.TextFormatter{FullTimestamp: true, TimestampFormat: "15:04:05"})

	root := newRootCmd(log)
	root.SetArgs(args)

	if err := root.ExecuteContext(ctx); err != nil {
		if ctx.Err() != nil {
			return ExitInterrupted
		}

		fmt.Fprintln(os.Stderr, "error:", err)

		return ExitError
	}

	if ctx.Err() != nil {
		return ExitInterrupted
	}

	return ExitOK
}

func newRootCmd(log *logrus.Logger) *cobra.Command {
	var logLevel string

	root := &cobra.Command{
		Use:           "evm-mine",
		Short:         "Vanity contract address miner (Nick's method and CREATE2) for CPUs and GPUs",
		SilenceUsage:  true,
		SilenceErrors: true,
		PersistentPreRunE: func(_ *cobra.Command, _ []string) error {
			lvl, err := logrus.ParseLevel(logLevel)
			if err != nil {
				return fmt.Errorf("invalid log level %q: %w", logLevel, err)
			}

			log.SetLevel(lvl)

			return nil
		},
	}

	root.PersistentFlags().StringVar(&logLevel, "log-level", "info", "log level (debug, info, warn, error)")
	root.AddCommand(
		newNickCmd(log),
		newCreate2Cmd(log),
		newDevicesCmd(log),
		newBenchCmd(log),
		newSelftestCmd(log),
		newVersionCmd(),
	)

	return root
}
