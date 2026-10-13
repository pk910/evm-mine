package cli

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
	"time"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"

	"github.com/pk910/evm-mine/internal/device"
	"github.com/pk910/evm-mine/internal/pattern"
	"github.com/pk910/evm-mine/internal/search"
)

// deviceOpener adapts a device.Device to search.Opener.
type deviceOpener struct {
	dev  device.Device
	opts device.Options
}

func (o deviceOpener) ID() string { return o.dev.Info().ID() }

func (o deviceOpener) Open(ctx context.Context, log logrus.FieldLogger, spec *search.Spec) (search.Worker, error) {
	w, err := o.dev.Open(ctx, log, spec, o.opts)
	if err != nil {
		return nil, err
	}

	return w, nil
}

// resultFormatter renders a verified result for one mode.
type resultFormatter interface {
	// Text writes the human-readable block for a full match.
	Text(w io.Writer, r search.Result) error
	// JSON returns the machine-readable object for a result.
	JSON(r search.Result) (any, error)
}

// searchRun bundles everything needed to drive one mining job from the CLI.
type searchRun struct {
	log       logrus.FieldLogger
	spec      *search.Spec
	target    pattern.Target
	devices   []device.Device
	devOpts   device.Options
	engOpts   search.Options
	verifier  search.Verifier
	formatter resultFormatter
	jsonOut   bool
	outFile   string
	describe  []string
}

// run executes the search and returns the number of full matches found.
func (s *searchRun) run(cmd *cobra.Command) (int, error) {
	ctx := cmd.Context()
	stdout := cmd.OutOrStdout()
	stderr := cmd.ErrOrStderr()

	openers := make([]search.Opener, 0, len(s.devices))
	names := make([]string, 0, len(s.devices))

	for _, d := range s.devices {
		openers = append(openers, deviceOpener{dev: d, opts: s.devOpts})
		names = append(names, fmt.Sprintf("%s (%s)", d.Info().ID(), d.Info().Name))
	}

	for _, line := range s.describe {
		s.log.Info(line)
	}

	s.log.WithField("target", s.target.String()).Infof("target pattern (%d nibbles)", s.target.MaxScore())
	s.log.WithField("start", s.engOpts.Start).Infof("mining on %s", strings.Join(names, ", "))

	eng, err := search.NewEngine(s.log, s.spec, s.target, openers, s.engOpts, s.verifier)
	if err != nil {
		return 0, err
	}

	if err := eng.Start(ctx); err != nil {
		return 0, fmt.Errorf("start engine: %w", err)
	}

	defer func() {
		if err := eng.Stop(); err != nil {
			s.log.WithError(err).Warn("engine stop")
		}
	}()

	var outFile *os.File
	if s.outFile != "" {
		outFile, err = os.OpenFile(s.outFile, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
		if err != nil {
			return 0, fmt.Errorf("open --out file: %w", err)
		}

		defer outFile.Close()
	}

	progress := newProgressPrinter(stderr)
	ticker := time.NewTicker(time.Second)
	defer ticker.Stop()

	found := 0
	results := eng.Results()

	for {
		select {
		case <-ticker.C:
			progress.print(eng.Stats())
		case r, ok := <-results:
			if !ok {
				progress.clear()

				if err := eng.Err(); err != nil {
					return found, err
				}

				if ctx.Err() != nil {
					return found, ctx.Err()
				}

				return found, nil
			}

			progress.clear()

			if !r.Full {
				s.printNearMiss(stdout, r)

				continue
			}

			found++

			if err := s.printResult(stdout, r); err != nil {
				return found, err
			}

			if outFile != nil {
				obj, err := s.formatter.JSON(r)
				if err != nil {
					return found, err
				}

				line, err := json.Marshal(obj)
				if err != nil {
					return found, err
				}

				if _, err := outFile.Write(append(line, '\n')); err != nil {
					return found, fmt.Errorf("write --out file: %w", err)
				}
			}
		}
	}
}

func (s *searchRun) printNearMiss(w io.Writer, r search.Result) {
	if s.jsonOut {
		obj := map[string]any{
			"type":    "near-miss",
			"score":   r.Score,
			"max":     s.target.MaxScore(),
			"address": fmt.Sprintf("0x%x", r.VerifiedAddr[:]),
			"counter": r.Counter,
			"device":  r.DeviceID,
		}
		line, _ := json.Marshal(obj)
		fmt.Fprintln(w, string(line))

		return
	}

	fmt.Fprintf(w, "near miss  score %d/%d  address 0x%x  counter %d  device %s\n",
		r.Score, s.target.MaxScore(), r.VerifiedAddr[:], r.Counter, r.DeviceID)
}

func (s *searchRun) printResult(w io.Writer, r search.Result) error {
	if s.jsonOut {
		obj, err := s.formatter.JSON(r)
		if err != nil {
			return err
		}

		line, err := json.Marshal(obj)
		if err != nil {
			return err
		}

		fmt.Fprintln(w, string(line))

		return nil
	}

	fmt.Fprintf(w, "\nFound!  score %d/%d  counter %d  device %s\n",
		r.Score, s.target.MaxScore(), r.Counter, r.DeviceID)

	return s.formatter.Text(w, r)
}

// progressPrinter renders a single updating status line on terminals and
// periodic lines otherwise.
type progressPrinter struct {
	w        io.Writer
	terminal bool
	last     time.Time
	dirty    bool
}

func newProgressPrinter(w io.Writer) *progressPrinter {
	p := &progressPrinter{w: w}

	if f, ok := w.(*os.File); ok {
		if st, err := f.Stat(); err == nil && st.Mode()&os.ModeCharDevice != 0 {
			p.terminal = true
		}
	}

	return p
}

func (p *progressPrinter) print(st search.Snapshot) {
	if !p.terminal && time.Since(p.last) < 10*time.Second {
		return
	}

	p.last = time.Now()

	parts := make([]string, 0, len(st.Devices))
	for _, d := range st.Devices {
		parts = append(parts, fmt.Sprintf("%s %s", d.ID, formatRate(d.Rate)))
	}

	line := fmt.Sprintf("[%s] %s | %s | searched %s | best %d",
		formatDuration(st.Elapsed), formatRate(st.Rate), strings.Join(parts, ", "),
		formatCount(st.Total), st.Best)

	if p.terminal {
		fmt.Fprintf(p.w, "\r\033[K%s", line)
		p.dirty = true

		return
	}

	fmt.Fprintln(p.w, line)
}

func (p *progressPrinter) clear() {
	if p.terminal && p.dirty {
		fmt.Fprint(p.w, "\r\033[K")
		p.dirty = false
	}
}

func formatRate(r float64) string {
	switch {
	case r >= 1e9:
		return fmt.Sprintf("%.2f GH/s", r/1e9)
	case r >= 1e6:
		return fmt.Sprintf("%.2f MH/s", r/1e6)
	case r >= 1e3:
		return fmt.Sprintf("%.1f kH/s", r/1e3)
	default:
		return fmt.Sprintf("%.0f H/s", r)
	}
}

func formatCount(n uint64) string {
	f := float64(n)

	switch {
	case f >= 1e12:
		return fmt.Sprintf("%.2fT", f/1e12)
	case f >= 1e9:
		return fmt.Sprintf("%.2fG", f/1e9)
	case f >= 1e6:
		return fmt.Sprintf("%.1fM", f/1e6)
	default:
		return fmt.Sprintf("%d", n)
	}
}

func formatDuration(d time.Duration) string {
	d = d.Round(time.Second)
	h := d / time.Hour
	m := (d % time.Hour) / time.Minute
	s := (d % time.Minute) / time.Second

	if h > 0 {
		return fmt.Sprintf("%dh%02dm%02ds", h, m, s)
	}

	return fmt.Sprintf("%dm%02ds", m, s)
}

// finish maps the run outcome to an error for cobra / the exit code.
func finish(found int, err error) error {
	if err != nil && !errors.Is(err, context.Canceled) {
		return err
	}

	if found == 0 {
		if err != nil {
			return err // context canceled: exit code 2 via Run
		}

		return errors.New("search ended without a result")
	}

	return nil
}
