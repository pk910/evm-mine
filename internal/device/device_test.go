package device

import (
	"context"
	"errors"
	"testing"

	"github.com/sirupsen/logrus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/pk910/evm-mine/internal/pattern"
	"github.com/pk910/evm-mine/internal/search"
)

type fakeDevice struct{ info Info }

func (d fakeDevice) Info() Info { return d.info }
func (d fakeDevice) Open(context.Context, logrus.FieldLogger, *search.Spec, Options) (Worker, error) {
	return nil, errors.New("not implemented")
}

type fakeProvider struct {
	backend Backend
	err     error
	devices []Device
}

func (p fakeProvider) Backend() Backend                          { return p.backend }
func (p fakeProvider) Available() error                          { return p.err }
func (p fakeProvider) Devices(context.Context) ([]Device, error) { return p.devices, nil }

func dev(b Backend, idx int, vendor string) Device {
	return fakeDevice{info: Info{Backend: b, Index: idx, Name: string(b), Vendor: vendor}}
}

func newTestRegistry() *Registry {
	log := logrus.New()
	log.SetLevel(logrus.PanicLevel)

	return NewRegistry(log,
		fakeProvider{backend: BackendCPU, devices: []Device{dev(BackendCPU, 0, "")}},
		fakeProvider{backend: BackendCUDA, devices: []Device{dev(BackendCUDA, 0, "NVIDIA"), dev(BackendCUDA, 1, "NVIDIA")}},
		fakeProvider{backend: BackendMetal, err: errors.New("not macOS")},
		fakeProvider{backend: BackendOpenCL, devices: []Device{
			dev(BackendOpenCL, 0, "NVIDIA Corporation"),
			dev(BackendOpenCL, 1, "Advanced Micro Devices"),
		}},
	)
}

func ids(devs []Device) []string {
	out := make([]string, 0, len(devs))
	for _, d := range devs {
		out = append(out, d.Info().ID())
	}

	return out
}

func TestResolve(t *testing.T) {
	r := newTestRegistry()
	ctx := context.Background()

	devs, err := r.Resolve(ctx, []string{"all"}, nil)
	require.NoError(t, err)
	assert.Equal(t, []string{"cuda:0", "cuda:1", "opencl:1"}, ids(devs))

	devs, err = r.Resolve(ctx, []string{"1", "cuda:0", "opencl:0"}, nil)
	require.NoError(t, err)
	assert.Equal(t, []string{"cuda:1", "cuda:0", "opencl:0"}, ids(devs))

	devs, err = r.Resolve(ctx, []string{"all"}, []Backend{BackendOpenCL})
	require.NoError(t, err)
	assert.Equal(t, []string{"opencl:0", "opencl:1"}, ids(devs))

	devs, err = r.Resolve(ctx, []string{"cpu"}, nil)
	require.NoError(t, err)
	assert.Equal(t, []string{"cpu:0"}, ids(devs))

	_, err = r.Resolve(ctx, []string{"metal:0"}, nil)
	require.Error(t, err)

	_, err = r.Resolve(ctx, []string{"7"}, nil)
	require.Error(t, err)

	_, err = r.Resolve(ctx, []string{"cuda:9"}, nil)
	require.Error(t, err)

	_, err = r.Resolve(ctx, []string{"bogus"}, nil)
	require.Error(t, err)

	_, err = r.Resolve(ctx, nil, nil)
	require.ErrorIs(t, err, ErrNoDevices)
}

func TestList(t *testing.T) {
	r := newTestRegistry()

	entries, unavailable := r.List(context.Background())
	assert.Len(t, entries, 5)
	assert.Contains(t, unavailable, BackendMetal)
	assert.Equal(t, "cuda:1", entries[2].Info.ID())
	assert.True(t, entries[2].Info.IsGPU())
	assert.False(t, entries[0].Info.IsGPU())
}

func TestWorkerContract(t *testing.T) {
	var _ pattern.Pattern
	assert.Equal(t, "cuda:3", Info{Backend: BackendCUDA, Index: 3}.ID())
}
