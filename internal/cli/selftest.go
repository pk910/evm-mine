package cli

import (
	"context"
	"fmt"
	"sort"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"

	"github.com/pk910/evm-mine/internal/device"
	"github.com/pk910/evm-mine/internal/device/cpu"
	"github.com/pk910/evm-mine/internal/pattern"
	"github.com/pk910/evm-mine/internal/search"
)

func newSelftestCmd(log *logrus.Logger) *cobra.Command {
	var df deviceFlags

	cmd := &cobra.Command{
		Use:   "selftest",
		Short: "Verify that every selected device computes the same addresses as the Go reference",
		Long: `Run both mining modes on each selected device with random parameters and a
loose pattern. Every reported hit is checked against the pure-Go reference, and
for GPUs the complete hit set of the range is compared with the CPU backend.`,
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

						fmt.Fprintf(out, "FAIL  %-12s %-28s %v\n", info.ID(), job.name, res)

						continue
					}

					fmt.Fprintf(out, "ok    %-12s %-28s\n", info.ID(), job.name)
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

// selftestStart is the fixed start counter of every self-test run.
const selftestStart = uint64(0x1234_5678_9abc_0000)

// selftestJobs builds the jobs; the report pattern is derived per job from a
// known counter so at least one hit is guaranteed.
func selftestJobs() ([]*testJob, error) {
	placeholder, err := pattern.Parse("0", "", "")
	if err != nil {
		return nil, err
	}

	nickJob, err := newNickTestJob(placeholder)
	if err != nil {
		return nil, err
	}

	c2, err := create2TestJobs(placeholder)
	if err != nil {
		return nil, err
	}

	jobs := make([]*testJob, 0, 1+len(c2))
	jobs = append(jobs, nickJob)
	jobs = append(jobs, c2...)

	for _, j := range jobs {
		// four nibbles (1 in 65536) taken from a counter inside the first chunk
		known := j.reference(selftestStart + 5)

		target, err := pattern.Parse(fmt.Sprintf("%02x%02x", known[0], known[1]), "", "")
		if err != nil {
			return nil, err
		}

		j.spec.Full = target.Compile()
		j.spec.Report = target.Compile()
	}

	return jobs, nil
}

// selftestOptions keeps GPU chunks small enough (a few hundred thousand
// candidates) that the 32-slot hit buffer cannot saturate with a 4-nibble
// pattern and the CPU comparison stays quick.
func selftestOptions(spec *search.Spec, opts device.Options) device.Options {
	if opts.Batch == 0 {
		if spec.Mode == search.ModeNick {
			opts.Batch = 1024 // x 64..256 iterations
		} else {
			opts.Batch = 1 << 19
		}
	}

	return opts
}

// selftestDevice runs one chunk and validates the hits.
func selftestDevice(ctx context.Context, log logrus.FieldLogger, dev device.Device, job *testJob,
	opts device.Options) error {
	opts = selftestOptions(job.spec, opts)

	w, err := dev.Open(ctx, log, job.spec, opts)
	if err != nil {
		return fmt.Errorf("open: %w", err)
	}

	defer w.Close()

	report := job.spec.Report
	chunk := w.ChunkSize()

	hits, err := w.Run(ctx, selftestStart, report)
	if err != nil {
		return fmt.Errorf("run: %w", err)
	}

	if len(hits) >= search.HitSlots {
		return fmt.Errorf("hit buffer saturated (%d hits in a chunk of %d); lower --batch", len(hits), chunk)
	}

	if err := checkHits(hits, job, report, selftestStart, chunk); err != nil {
		return err
	}

	if dev.Info().Backend == device.BackendCPU {
		// The CPU backend is validated against the big.Int reference in its
		// unit tests; here only its hits are checked, plus a small window.
		return checkWindow(hits, job, report, selftestStart, min(chunk, 1<<12))
	}

	// GPU: the complete hit set must equal what the CPU backend finds.
	want, err := cpuHits(ctx, log, job, selftestStart, chunk, opts.Threads)
	if err != nil {
		return err
	}

	return compareHitSets(hits, want)
}

// checkHits validates range, pattern and address of every hit.
func checkHits(hits []search.Hit, job *testJob, report pattern.Pattern, start, count uint64) error {
	for _, h := range hits {
		if h.Counter < start || h.Counter-start >= count {
			return fmt.Errorf("hit counter %d outside the chunk [%d, %d)", h.Counter, start, start+count)
		}

		want := job.reference(h.Counter)
		if want != h.Address {
			return fmt.Errorf("counter %d: device address 0x%x, reference 0x%x", h.Counter, h.Address[:], want[:])
		}

		if !report.Matches(h.Address) {
			return fmt.Errorf("counter %d: address 0x%x does not match the pattern", h.Counter, h.Address[:])
		}
	}

	return nil
}

// checkWindow brute-forces the first window counters with the reference and
// makes sure every match was reported.
func checkWindow(hits []search.Hit, job *testJob, report pattern.Pattern, start, window uint64) error {
	seen := make(map[uint64]struct{}, len(hits))
	for _, h := range hits {
		seen[h.Counter] = struct{}{}
	}

	for k := start; k < start+window; k++ {
		if report.Matches(job.reference(k)) {
			if _, ok := seen[k]; !ok {
				return fmt.Errorf("counter %d matches the pattern but was not reported", k)
			}
		}
	}

	return nil
}

// cpuHits mines [start, start+count) on the CPU backend and returns the hits.
func cpuHits(ctx context.Context, log logrus.FieldLogger, job *testJob, start, count uint64, threads int) ([]search.Hit, error) {
	devs, err := cpu.NewProvider(log).Devices(ctx)
	if err != nil {
		return nil, err
	}

	w, err := devs[0].Open(ctx, log, job.spec, device.Options{Threads: threads})
	if err != nil {
		return nil, fmt.Errorf("open cpu reference: %w", err)
	}

	defer w.Close()

	hits := make([]search.Hit, 0, 16)

	for pos := start; pos < start+count; pos += w.ChunkSize() {
		got, err := w.Run(ctx, pos, job.spec.Report)
		if err != nil {
			return nil, fmt.Errorf("cpu reference run: %w", err)
		}

		for _, h := range got {
			if h.Counter >= start && h.Counter-start < count {
				hits = append(hits, h)
			}
		}
	}

	return hits, nil
}

func compareHitSets(got, want []search.Hit) error {
	key := func(h search.Hit) string { return fmt.Sprintf("%d:%x", h.Counter, h.Address) }

	gs := make([]string, 0, len(got))
	for _, h := range got {
		gs = append(gs, key(h))
	}

	ws := make([]string, 0, len(want))
	for _, h := range want {
		ws = append(ws, key(h))
	}

	sort.Strings(gs)
	sort.Strings(ws)

	if len(gs) != len(ws) {
		return fmt.Errorf("device reported %d hits, CPU reference %d", len(gs), len(ws))
	}

	for i := range gs {
		if gs[i] != ws[i] {
			return fmt.Errorf("hit set differs from the CPU reference (%s vs %s)", gs[i], ws[i])
		}
	}

	if len(gs) == 0 {
		return fmt.Errorf("no hits at all (expected at least the known counter)")
	}

	return nil
}
