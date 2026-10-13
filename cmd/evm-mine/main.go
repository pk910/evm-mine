// Command evm-mine mines vanity contract addresses for Nick's-method and
// CREATE2 deployments on CPUs and GPUs.
package main

import (
	"context"
	"os"
	"os/signal"
	"syscall"

	"github.com/pk910/evm-mine/internal/cli"
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	os.Exit(cli.Run(ctx, os.Args[1:]))
}
