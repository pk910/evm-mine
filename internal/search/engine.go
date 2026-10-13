package search

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sync"
	"time"

	"github.com/sirupsen/logrus"

	"github.com/pk910/evm-mine/internal/pattern"
)

// Worker mines one job on one device. It is structurally identical to
// device.Worker so backends satisfy it directly.
type Worker interface {
	// ChunkSize is the number of consecutive counters one Run consumes.
	ChunkSize() uint64
	// Run mines [start, start+ChunkSize()) and returns every candidate that
	// matched report.
	Run(ctx context.Context, start uint64, report pattern.Pattern) ([]Hit, error)
	Close() error
}

// Opener prepares a device for a job. The CLI adapts device.Device to it.
type Opener interface {
	ID() string
	Open(ctx context.Context, log logrus.FieldLogger, spec *Spec) (Worker, error)
}

// Verifier re-derives the address of a hit on the host. ok == false means the
// device reported an address that does not match the host computation (a
// kernel bug); such hits are never emitted.
type Verifier interface {
	Verify(h Hit) (addr [20]byte, ok bool, err error)
}

// Options control a search run.
type Options struct {
	// Start is the first counter to mine.
	Start uint64
	// MinScore is the initial near-miss report threshold (0 = automatic:
	// three nibbles below the full score, never below the suffix length).
	MinScore int
	// Continue keeps mining after a full match.
	Continue bool
	// MaxResults stops the run after this many full matches when Continue is
	// set (0 = unlimited).
	MaxResults int
	// ProgressInterval, when > 0, logs a stats snapshot at debug level at
	// this interval.
	ProgressInterval time.Duration
}

// Result is a verified candidate: either a full match or a new best near
// miss.
type Result struct {
	Hit
	Score        int
	Full         bool
	DeviceID     string
	VerifiedAddr [20]byte
	FoundAt      time.Time
}

// DeviceStat is the per-device part of a Snapshot.
type DeviceStat struct {
	ID        string
	Rate      float64 // candidates per second (exponential moving average)
	Total     uint64
	Batches   uint64
	LastError error
	LastBatch time.Duration
}

// Snapshot is a point-in-time view of the run.
type Snapshot struct {
	Total       uint64
	Rate        float64
	Devices     []DeviceStat
	Best        int
	BestAddr    [20]byte
	Elapsed     time.Duration
	NextCounter uint64
	Overflows   uint64
	Mismatches  uint64
}

// Engine drives a set of devices over the counter space for one Spec.
type Engine interface {
	// Start opens the devices and begins mining. It fails only if no device
	// could be opened.
	Start(ctx context.Context) error
	// Stop cancels the run and waits for every worker to finish.
	Stop() error
	// Results delivers full matches and new best near misses. It is closed
	// when the run has finished.
	Results() <-chan Result
	// Done is closed when the run has finished.
	Done() <-chan struct{}
	// Err returns the terminal error, nil on success, full match or
	// cancellation.
	Err() error
	// Stats returns the current statistics.
	Stats() Snapshot
}

const (
	resultsBuffer   = 64
	rateTimeConst   = 5 * time.Second
	bestScoreMargin = 3
)

type engine struct {
	log      logrus.FieldLogger
	spec     *Spec
	target   pattern.Target
	openers  []Opener
	opts     Options
	verifier Verifier

	results chan Result
	done    chan struct{}

	started  bool
	cancel   context.CancelFunc
	stopOnce sync.Once
	wg       sync.WaitGroup

	// counterMu guards the chunk dispenser.
	counterMu sync.Mutex
	next      uint64
	exhausted bool

	// mu guards everything below.
	mu         sync.Mutex
	startTime  time.Time
	report     pattern.Pattern
	best       int
	bestAddr   [20]byte
	fullCount  int
	stopping   bool
	overflows  uint64
	threshold  int
	mismatches uint64
	warnedOvf  bool
	stats      map[string]*DeviceStat
	statOrder  []string
	err        error
	normalEnd  int
	workerErrs []error
}

var _ Engine = (*engine)(nil)

// NewEngine creates an engine for spec over devices.
func NewEngine(
	log logrus.FieldLogger,
	spec *Spec,
	target pattern.Target,
	devices []Opener,
	opts Options,
	v Verifier,
) (Engine, error) {
	if err := spec.Validate(); err != nil {
		return nil, fmt.Errorf("invalid spec: %w", err)
	}

	if len(devices) == 0 {
		return nil, errors.New("at least one device is required")
	}

	if v == nil {
		return nil, errors.New("verifier is required")
	}

	if target.Compile() != spec.Full {
		return nil, errors.New("spec.Full must equal the compiled target")
	}

	threshold := max(opts.MinScore, target.MaxScore()-bestScoreMargin, target.SuffixLen())
	threshold = min(max(threshold, 1), target.MaxScore())

	e := &engine{
		log:       log.WithField("package", "search"),
		spec:      spec,
		target:    target,
		openers:   devices,
		opts:      opts,
		verifier:  v,
		results:   make(chan Result, resultsBuffer),
		done:      make(chan struct{}),
		next:      opts.Start,
		threshold: threshold,
		report:    target.ReportPattern(threshold),
		stats:     make(map[string]*DeviceStat, len(devices)),
	}

	return e, nil
}

func (e *engine) Results() <-chan Result { return e.results }
func (e *engine) Done() <-chan struct{}  { return e.done }

func (e *engine) Err() error {
	e.mu.Lock()
	defer e.mu.Unlock()

	return e.err
}

type openedWorker struct {
	id string
	w  Worker
}

func (e *engine) Start(ctx context.Context) error {
	e.mu.Lock()
	if e.started {
		e.mu.Unlock()

		return errors.New("engine already started")
	}

	e.started = true
	e.startTime = time.Now()
	e.mu.Unlock()

	ctx, cancel := context.WithCancel(ctx)
	e.cancel = cancel

	workers, err := e.openAll(ctx)
	if err != nil {
		cancel()
		e.finish(err)

		return err
	}

	e.applyChunkFloor(workers)

	for _, ow := range workers {
		e.wg.Add(1)

		go func(ow openedWorker) {
			defer e.wg.Done()
			e.runWorker(ctx, ow)
		}(ow)
	}

	if e.opts.ProgressInterval > 0 {
		e.wg.Add(1)

		go func() {
			defer e.wg.Done()
			e.progressLoop(ctx)
		}()
	}

	go func() {
		e.wg.Wait()
		cancel()

		e.mu.Lock()
		var terminal error
		if e.normalEnd == 0 && len(e.workerErrs) > 0 {
			terminal = errors.Join(e.workerErrs...)
		}
		e.mu.Unlock()

		e.finish(terminal)
	}()

	return nil
}

// openAll opens every device concurrently and returns the ones that worked.
func (e *engine) openAll(ctx context.Context) ([]openedWorker, error) {
	var (
		mu      sync.Mutex
		wg      sync.WaitGroup
		workers = make([]openedWorker, 0, len(e.openers))
		errs    = make([]error, 0, len(e.openers))
	)

	for _, o := range e.openers {
		wg.Add(1)

		go func(o Opener) {
			defer wg.Done()

			w, err := o.Open(ctx, e.log.WithField("device", o.ID()), e.spec)

			mu.Lock()
			defer mu.Unlock()

			if err != nil {
				e.log.WithField("device", o.ID()).WithError(err).Error("failed to open device")
				errs = append(errs, fmt.Errorf("%s: %w", o.ID(), err))

				return
			}

			workers = append(workers, openedWorker{id: o.ID(), w: w})
		}(o)
	}

	wg.Wait()

	if len(workers) == 0 {
		return nil, fmt.Errorf("no device could be opened: %w", errors.Join(errs...))
	}

	// Keep the caller's device order for stable stats output.
	ordered := make([]openedWorker, 0, len(workers))
	for _, o := range e.openers {
		for _, w := range workers {
			if w.id == o.ID() {
				ordered = append(ordered, w)
			}
		}
	}

	e.mu.Lock()
	for _, w := range ordered {
		e.stats[w.id] = &DeviceStat{ID: w.id}
		e.statOrder = append(e.statOrder, w.id)
	}
	e.mu.Unlock()

	return ordered, nil
}

// finish records the terminal error and closes the public channels once.
func (e *engine) finish(err error) {
	e.mu.Lock()
	e.err = err
	e.mu.Unlock()

	close(e.results)
	close(e.done)
}

func (e *engine) Stop() error {
	e.mu.Lock()
	started := e.started
	e.mu.Unlock()

	if !started {
		return nil
	}

	e.stopOnce.Do(func() {
		if e.cancel != nil {
			e.cancel()
		}
	})

	<-e.done

	return nil
}

// takeChunk hands out the next [start, start+count) range. ok is false once
// the counter space is exhausted.
func (e *engine) takeChunk(size uint64) (start, count uint64, ok bool) {
	e.counterMu.Lock()
	defer e.counterMu.Unlock()

	if e.exhausted || size == 0 {
		return 0, 0, false
	}

	start = e.next
	count = ClampChunk(start, size)

	if count < size || start+count < start {
		e.exhausted = true
	}

	e.next = start + count

	return start, count, true
}

func (e *engine) currentReport() pattern.Pattern {
	e.mu.Lock()
	defer e.mu.Unlock()

	return e.report
}

func (e *engine) shouldStop() bool {
	e.mu.Lock()
	defer e.mu.Unlock()

	return e.stopping
}

func (e *engine) runWorker(ctx context.Context, ow openedWorker) {
	log := e.log.WithField("device", ow.id)

	defer func() {
		if err := ow.w.Close(); err != nil {
			log.WithError(err).Warn("failed to close worker")
		}
	}()

	for {
		if ctx.Err() != nil {
			e.markEnd(nil)

			return
		}

		start, count, ok := e.takeChunk(ow.w.ChunkSize())
		if !ok {
			log.Debug("counter space exhausted")
			e.markEnd(nil)

			return
		}

		report := e.currentReport()
		t0 := time.Now()
		hits, err := ow.w.Run(ctx, start, report)
		dur := time.Since(t0)

		if err != nil {
			if ctx.Err() != nil {
				e.markEnd(nil)

				return
			}

			log.WithError(err).Error("worker failed, dropping device")
			e.recordError(ow.id, err)
			e.markEnd(err)

			return
		}

		e.recordBatch(ow.id, count, dur)

		if len(hits) >= HitSlots {
			e.recordOverflow(log)
		}

		for _, h := range hits {
			e.handleHit(ctx, log, ow.id, h)
		}

		if e.shouldStop() {
			e.cancel()
			e.markEnd(nil)

			return
		}
	}
}

func (e *engine) markEnd(err error) {
	e.mu.Lock()
	defer e.mu.Unlock()

	if err != nil {
		e.workerErrs = append(e.workerErrs, err)
	} else {
		e.normalEnd++
	}
}

func (e *engine) recordError(id string, err error) {
	e.mu.Lock()
	defer e.mu.Unlock()

	if s, ok := e.stats[id]; ok {
		s.LastError = err
	}
}

func (e *engine) recordBatch(id string, count uint64, dur time.Duration) {
	e.mu.Lock()
	defer e.mu.Unlock()

	s, ok := e.stats[id]
	if !ok {
		return
	}

	s.Total += count
	s.Batches++
	s.LastBatch = dur

	secs := dur.Seconds()
	if secs <= 0 {
		secs = 1e-9
	}

	inst := float64(count) / secs
	if s.Batches == 1 {
		s.Rate = inst

		return
	}

	alpha := 1 - math.Exp(-secs/rateTimeConst.Seconds())
	s.Rate = s.Rate*(1-alpha) + inst*alpha
}

// maxExpectedHits bounds the expected number of report-pattern matches per
// Run so that the HitSlots device buffer practically never overflows (an
// overflow could drop a full match on a GPU).
const maxExpectedHits = 4

// thresholdFloor returns the smallest nibble count n such that a chunk of
// chunkSize candidates is expected to produce at most maxExpectedHits
// matches of an n-nibble pattern (16^-n per candidate).
func thresholdFloor(chunkSize uint64) int {
	n := 0
	for expected := float64(chunkSize); expected > maxExpectedHits; expected /= 16 {
		n++
	}

	return n
}

// applyChunkFloor raises the report threshold to what the largest chunk size
// can safely report through the device hit buffer.
func (e *engine) applyChunkFloor(workers []openedWorker) {
	var maxChunk uint64
	for _, ow := range workers {
		maxChunk = max(maxChunk, ow.w.ChunkSize())
	}

	floor := min(thresholdFloor(maxChunk), e.target.MaxScore())

	e.mu.Lock()
	defer e.mu.Unlock()

	if floor <= e.threshold {
		return
	}

	e.log.WithFields(logrus.Fields{
		"threshold": floor,
		"chunk":     maxChunk,
	}).Info("raising near-miss report threshold to fit the device hit buffer")

	e.setThresholdLocked(floor)
}

// setThresholdLocked updates the report pattern; e.mu must be held.
func (e *engine) setThresholdLocked(threshold int) {
	e.threshold = min(max(threshold, 1), e.target.MaxScore())
	e.report = e.target.ReportPattern(e.threshold)
}

func (e *engine) recordOverflow(log logrus.FieldLogger) {
	e.mu.Lock()
	e.overflows++
	warn := !e.warnedOvf
	e.warnedOvf = true
	e.setThresholdLocked(e.threshold + 1)
	threshold := e.threshold
	e.mu.Unlock()

	if warn {
		log.WithField("threshold", threshold).
			Warn("device hit buffer filled up; some near misses were dropped, tightening the report threshold")
	}
}

func (e *engine) handleHit(ctx context.Context, log logrus.FieldLogger, id string, h Hit) {
	addr, ok, err := e.verifier.Verify(h)
	if err != nil {
		log.WithError(err).WithField("counter", h.Counter).Error("failed to verify hit")

		return
	}

	if !ok {
		log.WithFields(logrus.Fields{
			"counter":      h.Counter,
			"device_addr":  fmt.Sprintf("0x%x", h.Address),
			"host_addr":    fmt.Sprintf("0x%x", addr),
			"kernel_error": true,
		}).Error("device address does not match host recomputation; ignoring hit")

		e.mu.Lock()
		e.mismatches++
		e.mu.Unlock()

		return
	}

	score := e.target.Score(addr)
	full := e.spec.Full.Matches(addr)

	e.mu.Lock()
	emit := false

	if full {
		// Without --continue exactly one full match is reported, even if the
		// final batch contained several.
		if e.stopping && !e.opts.Continue {
			e.mu.Unlock()

			return
		}

		e.fullCount++
		emit = true

		if !e.opts.Continue || (e.opts.MaxResults > 0 && e.fullCount >= e.opts.MaxResults) {
			e.stopping = true
		}
	}

	if score > e.best {
		e.best = score
		e.bestAddr = addr
		e.setThresholdLocked(max(e.threshold, e.best+1))
		emit = true
	}
	e.mu.Unlock()

	if !emit {
		return
	}

	res := Result{
		Hit:          h,
		Score:        score,
		Full:         full,
		DeviceID:     id,
		VerifiedAddr: addr,
		FoundAt:      time.Now(),
	}

	if full {
		select {
		case e.results <- res:
		case <-ctx.Done():
			select {
			case e.results <- res:
			default:
				log.WithField("counter", h.Counter).Warn("dropped full match: results channel full during shutdown")
			}
		}

		return
	}

	select {
	case e.results <- res:
	default:
		log.WithField("score", score).Debug("dropped near miss: results channel full")
	}
}

func (e *engine) progressLoop(ctx context.Context) {
	ticker := time.NewTicker(e.opts.ProgressInterval)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			s := e.Stats()
			e.log.WithFields(logrus.Fields{
				"total":   s.Total,
				"rate":    s.Rate,
				"best":    s.Best,
				"elapsed": s.Elapsed.Round(time.Second),
			}).Debug("progress")
		}
	}
}

func (e *engine) Stats() Snapshot {
	e.mu.Lock()
	defer e.mu.Unlock()

	e.counterMu.Lock()
	next := e.next
	e.counterMu.Unlock()

	snap := Snapshot{
		Devices:     make([]DeviceStat, 0, len(e.statOrder)),
		Best:        e.best,
		BestAddr:    e.bestAddr,
		NextCounter: next,
		Overflows:   e.overflows,
		Mismatches:  e.mismatches,
	}

	if !e.startTime.IsZero() {
		snap.Elapsed = time.Since(e.startTime)
	}

	for _, id := range e.statOrder {
		s := *e.stats[id]
		snap.Devices = append(snap.Devices, s)
		snap.Total += s.Total
		snap.Rate += s.Rate
	}

	return snap
}
