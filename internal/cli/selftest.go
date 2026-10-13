package cli

import (
	"context"
	"errors"
	"fmt"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"

	"github.com/pk910/evm-mine/internal/device"
	"github.com/pk910/evm-mine/internal/pattern"
	"github.com/pk910/evm-mine/internal/search"
)

func newSelftestCmd(log *logrus.Logger) *cobra.Command {
	var df deviceFlags

	cmd := &cobra.Command{
		Use:   "selftest",
		Short: "Verify that every selected device computes the same addresses as the Go reference",
		Long: `Run both mining modes on each selected device with random parameters and a
loose pattern, then check every reported hit against the pure-Go reference and
make sure no matching candidate in a sample window was missed.`,
		RunE: func(cmd *cobra.Command, _ []string) error {
			reg := newRegistry(log)

			devices, err := df.resolve(cmd, reg)
			if err != nil {
				return err
			}

			out := cmd.OutOrStdout()
			failed := 0

			for _, dev := range devices {
				info := dev.Info()

				jobs, err := selftestJobs()
				if err != nil {
					return err
				}

				for _, job := range jobs {
					res := selftestDevice(cmd.Context(), log, dev, job, df.options())
					if res != nil {
						failed++

						fmt.Fprintf(out, "FAIL  %-12s %-24s %v\n", info.ID(), job.name, res)

						continue
					}

					fmt.Fprintf(out, "ok    %-12s %-24s\n", info.ID(), job.name)
				}
			}

			if failed > 0 {
				return fmt.Errorf("%d self-test(s) failed", failed)
			}

			return nil
		},
	}

	df.register(cmd)

	return cmd
}

// selftestJobs builds the jobs with a 3-nibble report pattern (about one hit
// per 4096 candidates).
func selftestJobs() ([]*testJob, error) {
	b, err := randomBytes(2)
	if err != nil {
		return nil, err
	}

	target, err := pattern.Parse(fmt.Sprintf("%03x", uint16(b[0])<<4|uint16(b[1]>>4)), "", "")
	if err != nil {
		return nil, err
	}

	nickJob, err := newNickTestJob(target)
	if err != nil {
		return nil, err
	}

	c2, err := create2TestJobs(target)
	if err != nil {
		return nil, err
	}

	jobs := make([]*testJob, 0, 1+len(c2))
	jobs = append(jobs, nickJob)
	jobs = append(jobs, c2...)

	for _, j := range jobs {
		j.spec.Report = target.Compile()
	}

	return jobs, nil
}

// selftestDevice runs one chunk and validates hits and completeness.
func selftestDevice(ctx context.Context, log logrus.FieldLogger, dev device.Device, job *testJob,
	opts device.Options) error {
	w, err := dev.Open(ctx, log, job.spec, opts)
	if err != nil {
		return fmt.Errorf("open: %w", err)
	}

	defer w.Close()

	start := uint64(0x1234_5678_9abc_0000)
	report := job.spec.Report
	chunk := w.ChunkSize()

	hits, err := w.Run(ctx, start, report)
	if err != nil {
		return fmt.Errorf("run: %w", err)
	}

	seen := make(map[uint64][20]byte, len(hits))

	for _, h := range hits {
		if h.Counter < start || h.Counter-start >= chunk {
			return fmt.Errorf("hit counter %d outside the chunk [%d, %d)", h.Counter, start, start+chunk)
		}

		want := job.reference(h.Counter)
		if want != h.Address {
			return fmt.Errorf("counter %d: device address 0x%x, reference 0x%x", h.Counter, h.Address[:], want[:])
		}

		if !report.Matches(h.Address) {
			return fmt.Errorf("counter %d: address 0x%x does not match the pattern", h.Counter, h.Address[:])
		}

		seen[h.Counter] = h.Address
	}

	if len(hits) >= search.HitSlots {
		// buffer saturated; completeness cannot be judged
		return nil
	}

	window := min(chunk, 1<<13)
	expected := 0

	for k := start; k < start+window; k++ {
		if report.Matches(job.reference(k)) {
			expected++

			if _, ok := seen[k]; !ok {
				return fmt.Errorf("counter %d matches the pattern but was not reported", k)
			}
		}
	}

	if len(hits) == 0 && expected == 0 && chunk <= window {
		return errors.New("no hits in the chunk and none expected: pattern too strict for this chunk size")
	}

	return nil
}
