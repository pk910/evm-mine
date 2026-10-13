package search

import (
	"context"
	"errors"
	"sort"
	"sync"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/pk910/evm-mine/internal/pattern"
)

// --- fakes ---

type runRecord struct {
	start  uint64
	report pattern.Pattern
}

type fakeWorker struct {
	chunk uint64
	hits  func(start uint64) []Hit
	err   func(start uint64) error
	delay time.Duration

	mu     sync.Mutex
	runs   []runRecord
	closed bool
}

func (w *fakeWorker) ChunkSize() uint64 { return w.chunk }

func (w *fakeWorker) Run(ctx context.Context, start uint64, report pattern.Pattern) ([]Hit, error) {
	if ctx.Err() != nil {
		return nil, ctx.Err()
	}

	w.mu.Lock()
	w.runs = append(w.runs, runRecord{start: start, report: report})
	w.mu.Unlock()

	if w.delay > 0 {
		select {
		case <-time.After(w.delay):
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}

	if w.err != nil {
		if err := w.err(start); err != nil {
			return nil, err
		}
	}

	if w.hits != nil {
		return w.hits(start), nil
	}

	return nil, nil
}

func (w *fakeWorker) Close() error {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.closed = true

	return nil
}

func (w *fakeWorker) recorded() []runRecord {
	w.mu.Lock()
	defer w.mu.Unlock()

	out := make([]runRecord, len(w.runs))
	copy(out, w.runs)

	return out
}

type fakeOpener struct {
	id      string
	worker  *fakeWorker
	openErr error
}

func (o *fakeOpener) ID() string { return o.id }

func (o *fakeOpener) Open(_ context.Context, _ logrus.FieldLogger, _ *Spec) (Worker, error) {
	if o.openErr != nil {
		return nil, o.openErr
	}

	return o.worker, nil
}

// fakeVerifier trusts the device address unless the counter is listed in bad.
type fakeVerifier struct {
	bad map[uint64]bool
	err map[uint64]error
}

func (v fakeVerifier) Verify(h Hit) ([20]byte, bool, error) {
	if err, ok := v.err[h.Counter]; ok {
		return [20]byte{}, false, err
	}

	if v.bad[h.Counter] {
		var other [20]byte
		other[0] = 0xff

		return other, false, nil
	}

	return h.Address, true, nil
}

// --- helpers ---

func testTarget(t *testing.T) pattern.Target {
	t.Helper()

	target, err := pattern.Parse("0x0000", "0x8282", "")
	require.NoError(t, err)

	return target
}

func testSpec(t *testing.T) (*Spec, pattern.Target) {
	t.Helper()

	target := testTarget(t)

	return &Spec{
		Mode:    ModeCreate2,
		Create2: &Create2Constants{},
		Full:    target.Compile(),
		Report:  target.ReportPattern(5),
	}, target
}

// addrWithScore builds an address scoring exactly `prefixNibbles` matched
// prefix nibbles (0..4) plus the full suffix when suffix is true.
func addrWithScore(prefixNibbles int, suffix bool) [20]byte {
	var a [20]byte
	for i := range a {
		a[i] = 0xab
	}

	nib := []byte{0, 0, 0, 0}
	for i := 0; i < 4; i++ {
		if i >= prefixNibbles {
			nib[i] = 0xc
		}
	}

	a[0] = nib[0]<<4 | nib[1]
	a[1] = nib[2]<<4 | nib[3]

	if suffix {
		a[18], a[19] = 0x82, 0x82
	}

	return a
}

func hit(counter uint64, addr [20]byte) Hit {
	return Hit{Counter: counter, Address: addr}
}

func testLog() logrus.FieldLogger {
	log := logrus.New()
	log.SetLevel(logrus.PanicLevel)

	return log
}

func newEngine(t *testing.T, spec *Spec, target pattern.Target, opts Options, v Verifier, openers ...Opener) Engine {
	t.Helper()

	e, err := NewEngine(testLog(), spec, target, openers, opts, v)
	require.NoError(t, err)

	return e
}

func waitDone(t *testing.T, e Engine) {
	t.Helper()

	select {
	case <-e.Done():
	case <-time.After(5 * time.Second):
		t.Fatal("engine did not finish in time")
	}
}

func collect(t *testing.T, e Engine) []Result {
	t.Helper()

	results := make([]Result, 0, 8)
	timeout := time.After(5 * time.Second)

	for {
		select {
		case r, ok := <-e.Results():
			if !ok {
				return results
			}

			results = append(results, r)
		case <-timeout:
			t.Fatal("results channel not closed in time")
		}
	}
}

// --- tests ---

func TestNewEngineValidation(t *testing.T) {
	spec, target := testSpec(t)
	w := &fakeOpener{id: "d0", worker: &fakeWorker{chunk: 10}}

	_, err := NewEngine(testLog(), spec, target, nil, Options{}, fakeVerifier{})
	require.Error(t, err)

	_, err = NewEngine(testLog(), spec, target, []Opener{w}, Options{}, nil)
	require.Error(t, err)

	_, err = NewEngine(testLog(), &Spec{Mode: ModeNick}, target, []Opener{w}, Options{}, fakeVerifier{})
	require.Error(t, err)

	other, err := pattern.Parse("0xdead", "", "")
	require.NoError(t, err)
	_, err = NewEngine(testLog(), spec, other, []Opener{w}, Options{}, fakeVerifier{})
	require.Error(t, err)

	e, err := NewEngine(testLog(), spec, target, []Opener{w}, Options{}, fakeVerifier{})
	require.NoError(t, err)
	require.NoError(t, e.Stop()) // Stop before Start is a no-op
}

func TestFullMatchStops(t *testing.T) {
	spec, target := testSpec(t)

	w := &fakeWorker{chunk: 1000, hits: func(start uint64) []Hit {
		if start == 2000 {
			return []Hit{hit(2042, addrWithScore(4, true))}
		}

		return nil
	}}

	e := newEngine(t, spec, target, Options{}, fakeVerifier{}, &fakeOpener{id: "d0", worker: w})
	require.NoError(t, e.Start(context.Background()))

	results := collect(t, e)
	waitDone(t, e)

	require.Len(t, results, 1)
	assert.True(t, results[0].Full)
	assert.Equal(t, 8, results[0].Score)
	assert.Equal(t, uint64(2042), results[0].Counter)
	assert.Equal(t, "d0", results[0].DeviceID)
	assert.Equal(t, addrWithScore(4, true), results[0].VerifiedAddr)
	assert.NoError(t, e.Err())

	runs := w.recorded()
	require.GreaterOrEqual(t, len(runs), 3)
	assert.Equal(t, uint64(0), runs[0].start)
	assert.Equal(t, uint64(1000), runs[1].start)
	assert.Equal(t, uint64(2000), runs[2].start)
	assert.True(t, w.closed)

	snap := e.Stats()
	assert.Equal(t, 8, snap.Best)
	assert.Equal(t, uint64(3000), snap.Total)
	require.Len(t, snap.Devices, 1)
	assert.Equal(t, uint64(3), snap.Devices[0].Batches)
	assert.Positive(t, snap.Devices[0].Rate)

	require.NoError(t, e.Stop())
	require.Error(t, e.Start(context.Background()))
}

func TestNearMissTightening(t *testing.T) {
	spec, target := testSpec(t)

	w := &fakeWorker{chunk: 1000, hits: func(start uint64) []Hit {
		switch start {
		case 0:
			return []Hit{hit(1, addrWithScore(1, true))} // score 5
		case 1000:
			return []Hit{
				hit(1001, addrWithScore(1, true)), // score 5 again: not emitted
				hit(1002, addrWithScore(2, true)), // score 6
			}
		case 2000:
			return []Hit{hit(2001, addrWithScore(1, true))} // worse: not emitted
		case 3000:
			return []Hit{hit(3001, addrWithScore(4, true))} // full
		}

		return nil
	}}

	e := newEngine(t, spec, target, Options{}, fakeVerifier{}, &fakeOpener{id: "d0", worker: w})
	require.NoError(t, e.Start(context.Background()))

	results := collect(t, e)
	waitDone(t, e)

	require.Len(t, results, 3)
	assert.Equal(t, []int{5, 6, 8}, []int{results[0].Score, results[1].Score, results[2].Score})
	assert.False(t, results[0].Full)
	assert.False(t, results[1].Full)
	assert.True(t, results[2].Full)

	for i := 1; i < len(results); i++ {
		assert.Greater(t, results[i].Score, results[i-1].Score)
	}

	runs := w.recorded()
	require.GreaterOrEqual(t, len(runs), 4)
	// initial threshold: max(0, 8-3, 4) = 5
	assert.Equal(t, target.ReportPattern(5), runs[0].report)
	// after score 5 -> report(6); after score 6 -> report(7)
	assert.Equal(t, target.ReportPattern(6), runs[1].report)
	assert.Equal(t, target.ReportPattern(7), runs[2].report)
	assert.Equal(t, target.ReportPattern(7), runs[3].report)
}

func TestMinScoreOption(t *testing.T) {
	spec, target := testSpec(t)
	w := &fakeWorker{chunk: 10, hits: func(start uint64) []Hit {
		return []Hit{hit(start, addrWithScore(4, true))}
	}}

	e := newEngine(t, spec, target, Options{MinScore: 7}, fakeVerifier{}, &fakeOpener{id: "d0", worker: w})
	require.NoError(t, e.Start(context.Background()))
	collect(t, e)
	waitDone(t, e)

	assert.Equal(t, target.ReportPattern(7), w.recorded()[0].report)

	// MinScore above MaxScore is clamped to the full pattern.
	w2 := &fakeWorker{chunk: 10, hits: w.hits}
	e2 := newEngine(t, spec, target, Options{MinScore: 99}, fakeVerifier{}, &fakeOpener{id: "d0", worker: w2})
	require.NoError(t, e2.Start(context.Background()))
	collect(t, e2)
	waitDone(t, e2)
	assert.Equal(t, target.Compile(), w2.recorded()[0].report)
}

func TestTwoDevicesDisjointChunksAndExhaustion(t *testing.T) {
	spec, target := testSpec(t)

	const space = uint64(1000)
	start := MaxCounter - space + 1

	wa := &fakeWorker{chunk: 100}
	wb := &fakeWorker{chunk: 250}

	e := newEngine(t, spec, target, Options{Start: start}, fakeVerifier{},
		&fakeOpener{id: "a", worker: wa}, &fakeOpener{id: "b", worker: wb})
	require.NoError(t, e.Start(context.Background()))

	results := collect(t, e)
	waitDone(t, e)

	assert.Empty(t, results)
	assert.NoError(t, e.Err())

	type rng struct{ start, size uint64 }
	ranges := make([]rng, 0, 16)
	for _, r := range wa.recorded() {
		ranges = append(ranges, rng{r.start, wa.chunk})
	}
	for _, r := range wb.recorded() {
		ranges = append(ranges, rng{r.start, wb.chunk})
	}

	require.NotEmpty(t, ranges)
	sort.Slice(ranges, func(i, j int) bool { return ranges[i].start < ranges[j].start })

	assert.Equal(t, start, ranges[0].start)
	for i := 1; i < len(ranges); i++ {
		assert.Equal(t, ranges[i-1].start+ranges[i-1].size, ranges[i].start, "chunk %d not contiguous", i)
	}

	last := ranges[len(ranges)-1]
	assert.LessOrEqual(t, last.start, MaxCounter)
	assert.GreaterOrEqual(t, last.start+ClampChunk(last.start, last.size)-1, MaxCounter)

	snap := e.Stats()
	assert.Equal(t, space, snap.Total)
	assert.Equal(t, uint64(0), snap.NextCounter) // wrapped past the end
	assert.True(t, wa.closed)
	assert.True(t, wb.closed)
}

func TestWorkerErrorContinuesWithOthers(t *testing.T) {
	spec, target := testSpec(t)

	boom := errors.New("boom")
	wa := &fakeWorker{chunk: 100, err: func(uint64) error { return boom }}
	wb := &fakeWorker{chunk: 100, delay: time.Millisecond, hits: func(start uint64) []Hit {
		if start >= 500 {
			return []Hit{hit(start, addrWithScore(4, true))}
		}

		return nil
	}}

	e := newEngine(t, spec, target, Options{}, fakeVerifier{},
		&fakeOpener{id: "a", worker: wa}, &fakeOpener{id: "b", worker: wb})
	require.NoError(t, e.Start(context.Background()))

	results := collect(t, e)
	waitDone(t, e)

	require.Len(t, results, 1)
	assert.True(t, results[0].Full)
	assert.Equal(t, "b", results[0].DeviceID)
	assert.NoError(t, e.Err())

	snap := e.Stats()
	require.Len(t, snap.Devices, 2)
	assert.ErrorIs(t, snap.Devices[0].LastError, boom)
	assert.Nil(t, snap.Devices[1].LastError)
	assert.True(t, wa.closed)
	assert.True(t, wb.closed)
}

func TestAllWorkersFail(t *testing.T) {
	spec, target := testSpec(t)

	boom := errors.New("boom")
	wa := &fakeWorker{chunk: 100, err: func(uint64) error { return boom }}
	wb := &fakeWorker{chunk: 100, err: func(uint64) error { return errors.New("other") }}

	e := newEngine(t, spec, target, Options{}, fakeVerifier{},
		&fakeOpener{id: "a", worker: wa}, &fakeOpener{id: "b", worker: wb})
	require.NoError(t, e.Start(context.Background()))

	results := collect(t, e)
	waitDone(t, e)

	assert.Empty(t, results)
	require.Error(t, e.Err())
	assert.ErrorIs(t, e.Err(), boom)
}

func TestOpenFailures(t *testing.T) {
	spec, target := testSpec(t)

	w := &fakeWorker{chunk: 100, hits: func(start uint64) []Hit {
		return []Hit{hit(start, addrWithScore(4, true))}
	}}

	e := newEngine(t, spec, target, Options{}, fakeVerifier{},
		&fakeOpener{id: "broken", openErr: errors.New("no library")},
		&fakeOpener{id: "ok", worker: w})
	require.NoError(t, e.Start(context.Background()))

	results := collect(t, e)
	waitDone(t, e)
	require.Len(t, results, 1)
	assert.Equal(t, "ok", results[0].DeviceID)
	require.Len(t, e.Stats().Devices, 1)

	e2 := newEngine(t, spec, target, Options{}, fakeVerifier{},
		&fakeOpener{id: "broken", openErr: errors.New("no library")})
	err := e2.Start(context.Background())
	require.Error(t, err)
	waitDone(t, e2)
	assert.Error(t, e2.Err())
	_, ok := <-e2.Results()
	assert.False(t, ok)
}

func TestCancellationStopsPromptly(t *testing.T) {
	spec, target := testSpec(t)

	w := &fakeWorker{chunk: 100, delay: 2 * time.Millisecond}
	e := newEngine(t, spec, target, Options{ProgressInterval: time.Millisecond}, fakeVerifier{},
		&fakeOpener{id: "d0", worker: w})

	ctx, cancel := context.WithCancel(context.Background())
	require.NoError(t, e.Start(ctx))

	time.Sleep(20 * time.Millisecond)
	cancel()

	start := time.Now()
	waitDone(t, e)
	assert.Less(t, time.Since(start), 2*time.Second)
	assert.NoError(t, e.Err())
	assert.True(t, w.closed)

	_, ok := <-e.Results()
	assert.False(t, ok)
	require.NoError(t, e.Stop())
}

func TestStopWaitsForWorkers(t *testing.T) {
	spec, target := testSpec(t)

	w := &fakeWorker{chunk: 100, delay: 5 * time.Millisecond}
	e := newEngine(t, spec, target, Options{}, fakeVerifier{}, &fakeOpener{id: "d0", worker: w})
	require.NoError(t, e.Start(context.Background()))

	time.Sleep(15 * time.Millisecond)
	require.NoError(t, e.Stop())

	select {
	case <-e.Done():
	default:
		t.Fatal("Done not closed after Stop")
	}

	assert.True(t, w.closed)
	assert.Positive(t, e.Stats().Total)
}

func TestVerifierMismatchAndErrorNotEmitted(t *testing.T) {
	spec, target := testSpec(t)

	w := &fakeWorker{chunk: 100, hits: func(start uint64) []Hit {
		switch start {
		case 0:
			return []Hit{hit(1, addrWithScore(4, true)), hit(2, addrWithScore(4, true))}
		case 300:
			return []Hit{hit(301, addrWithScore(4, true))}
		}

		return nil
	}}

	v := fakeVerifier{bad: map[uint64]bool{1: true}, err: map[uint64]error{2: errors.New("rpc")}}
	e := newEngine(t, spec, target, Options{}, v, &fakeOpener{id: "d0", worker: w})
	require.NoError(t, e.Start(context.Background()))

	results := collect(t, e)
	waitDone(t, e)

	require.Len(t, results, 1)
	assert.Equal(t, uint64(301), results[0].Counter)
	assert.Equal(t, uint64(1), e.Stats().Mismatches)
}

func TestOverflowCounting(t *testing.T) {
	spec, target := testSpec(t)

	w := &fakeWorker{chunk: 100, hits: func(start uint64) []Hit {
		if start == 0 {
			hits := make([]Hit, 0, HitSlots)
			for i := 0; i < HitSlots; i++ {
				hits = append(hits, hit(uint64(i), addrWithScore(0, false)))
			}

			return hits
		}

		if start == 200 {
			return []Hit{hit(200, addrWithScore(4, true))}
		}

		return nil
	}}

	e := newEngine(t, spec, target, Options{}, fakeVerifier{}, &fakeOpener{id: "d0", worker: w})
	require.NoError(t, e.Start(context.Background()))

	results := collect(t, e)
	waitDone(t, e)

	require.Len(t, results, 1)
	assert.True(t, results[0].Full)
	assert.Equal(t, uint64(1), e.Stats().Overflows)
}

func TestContinueWithMaxResults(t *testing.T) {
	spec, target := testSpec(t)

	w := &fakeWorker{chunk: 100, hits: func(start uint64) []Hit {
		return []Hit{hit(start, addrWithScore(4, true))}
	}}

	e := newEngine(t, spec, target, Options{Continue: true, MaxResults: 2}, fakeVerifier{},
		&fakeOpener{id: "d0", worker: w})
	require.NoError(t, e.Start(context.Background()))

	results := collect(t, e)
	waitDone(t, e)

	require.Len(t, results, 2)
	assert.True(t, results[0].Full)
	assert.True(t, results[1].Full)
	assert.Equal(t, uint64(0), results[0].Counter)
	assert.Equal(t, uint64(100), results[1].Counter)
	assert.NoError(t, e.Err())
	assert.Len(t, w.recorded(), 2)
}

func TestContinueUnlimitedUntilCancel(t *testing.T) {
	spec, target := testSpec(t)

	w := &fakeWorker{chunk: 100, delay: time.Millisecond, hits: func(start uint64) []Hit {
		return []Hit{hit(start, addrWithScore(4, true))}
	}}

	e := newEngine(t, spec, target, Options{Continue: true}, fakeVerifier{}, &fakeOpener{id: "d0", worker: w})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	require.NoError(t, e.Start(ctx))

	got := 0
	for r := range e.Results() {
		assert.True(t, r.Full)
		got++

		if got == 5 {
			cancel()
		}
	}

	waitDone(t, e)
	assert.GreaterOrEqual(t, got, 5)
	assert.NoError(t, e.Err())
}

func TestStatsConcurrent(t *testing.T) {
	spec, target := testSpec(t)

	w := &fakeWorker{chunk: 100, delay: time.Millisecond}
	e := newEngine(t, spec, target, Options{}, fakeVerifier{}, &fakeOpener{id: "d0", worker: w})

	ctx, cancel := context.WithCancel(context.Background())
	require.NoError(t, e.Start(ctx))

	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)

		go func() {
			defer wg.Done()

			for j := 0; j < 50; j++ {
				_ = e.Stats()
			}
		}()
	}

	wg.Wait()
	cancel()
	waitDone(t, e)
}

func TestThresholdFloor(t *testing.T) {
	tests := []struct {
		chunk uint64
		want  int
	}{
		{1, 0},
		{4, 0},
		{5, 1},
		{64, 1},
		{65, 2},
		{1 << 20, 5},
		{16 << 20, 6},
		{1 << 28, 7},
		{1 << 32, 8},
	}

	for _, tc := range tests {
		if got := thresholdFloor(tc.chunk); got != tc.want {
			t.Errorf("thresholdFloor(%d) = %d, want %d", tc.chunk, got, tc.want)
		}
	}
}
