//go:build !darwin || !cgo

package metal

import (
	"context"
	"errors"

	"github.com/sirupsen/logrus"

	"github.com/pk910/evm-mine/internal/device"
)

var _ device.Provider = (*provider)(nil)

type provider struct{}

// NewProvider returns a provider that reports Metal as unavailable: the
// backend only exists in macOS builds with cgo.
func NewProvider(_ logrus.FieldLogger) device.Provider {
	return &provider{}
}

func (p *provider) Backend() device.Backend {
	return device.BackendMetal
}

func (p *provider) Available() error {
	return errors.New("metal backend is only available in macOS builds with cgo")
}

func (p *provider) Devices(_ context.Context) ([]device.Device, error) {
	return nil, nil
}
