package cli

import (
	"github.com/sirupsen/logrus"

	"github.com/pk910/evm-mine/internal/device"
	"github.com/pk910/evm-mine/internal/device/cpu"
)

func newRegistry(log logrus.FieldLogger) *device.Registry {
	return device.NewRegistry(log, cpu.NewProvider(log))
}
