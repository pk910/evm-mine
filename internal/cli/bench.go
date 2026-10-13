package cli

import (
	"context"
	"fmt"
	"time"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"

	"github.com/pk910/evm-mine/internal/device"
	"github.com/pk910/evm-mine/internal/search"
)

func newBenchCmd(log *logrus.Logger) *cobra.Command {
	var (
		df       deviceFlags
		mode     string
		duration time.Duration
	)

	cmd := &cobra.Command{
		Use:   "bench",
		Short: "Measure the hash rate of the selected devices",
		RunE: func(cmd *cobra.Command, _ []string) error {
			target, err := neverMatching()
			if err != nil {
				return err
			}

			jobs := make([]*testJob, 0, 2)

			if mode == "nick" || mode == "all" {
				j, err := newNickTestJob(target)
				if err != nil {
					return err
				}

				jobs = append(jobs, j)
			}

			if mode == "create2" || mode == "all" {
				j, err := newCreate2TestJob(target, "canonical", "", false)
				if err != nil {
					return err
				}

				jobs = append(jobs, j)
			}

			if len(jobs) == 0 {
				return fmt.Errorf("unknown --mode %q (nick, create2, all)", mode)
			}

			reg := newRegistry(log)

			devices, err := df.resolve(cmd, reg)
			if err != nil {
				return err
			}

			out := cmd.OutOrStdout()

			for _, dev := range devices {
				info := dev.Info()

				for _, job := range jobs {
					variants := []int{df.kernelIters}
					if job.spec.Mode == search.ModeNick && info.IsGPU() && df.kernelIters == 0 {
						variants = []int{64, 256}
					}

					for _, iters := range variants {
						opts := df.options()
						opts.KernelIters = iters

						rate, err := benchDevice(cmd.Context(), log, dev, job.spec, opts, duration)
						if err != nil {
							fmt.Fprintf(out, "%-12s %-24s iters=%-4d error: %v\n", info.ID(), job.name, iters, err)

							continue
						}

						label := ""
						if iters > 0 {
							label = fmt.Sprintf("iters=%d", iters)
						}

						fmt.Fprintf(out, "%-12s %-24s %-10s %s\n", info.ID(), job.name, label, formatRate(rate))
					}
				}
			}

			return nil
		},
	}

	df.register(cmd)
	cmd.Flags().StringVar(&mode, "mode", "all", "job type to benchmark: nick, create2 or all")
	cmd.Flags().DurationVar(&duration, "duration", 10*time.Second, "measurement time per device and job")

	return cmd
}

// benchDevice runs a never-matching job on dev for about duration and returns
// candidates per second (excluding the first warm-up batch).
func benchDevice(ctx context.Context, log logrus.FieldLogger, dev device.Device, spec *search.Spec,
	opts device.Options, duration time.Duration) (float64, error) {
	w, err := dev.Open(ctx, log, spec, opts)
	if err != nil {
		return 0, err
	}

	defer w.Close()

	report := spec.Report
	counter := uint64(1) << 40

	// warm-up (kernel upload, caches)
	if _, err := w.Run(ctx, counter, report); err != nil {
		return 0, err
	}

	counter += w.ChunkSize()

	start := time.Now()
	total := uint64(0)

	for time.Since(start) < duration {
		if ctx.Err() != nil {
			return 0, ctx.Err()
		}

		if _, err := w.Run(ctx, counter, report); err != nil {
			return 0, err
		}

		counter += w.ChunkSize()
		total += w.ChunkSize()
	}

	return float64(total) / time.Since(start).Seconds(), nil
}
