package cli

import (
	"github.com/sirupsen/logrus"

	"github.com/pk910/evm-mine/internal/device"
	"github.com/pk910/evm-mine/internal/device/cpu"
	"github.com/pk910/evm-mine/internal/device/cuda"
	"github.com/pk910/evm-mine/internal/device/metal"
	"github.com/pk910/evm-mine/internal/device/opencl"
)

// newRegistry wires every backend compiled into this binary. Order matters:
// "all" prefers CUDA over OpenCL for NVIDIA GPUs.
func newRegistry(log logrus.FieldLogger) *device.Registry {
	return device.NewRegistry(log,
		cpu.NewProvider(log),
		cuda.NewProvider(log),
		metal.NewProvider(log),
		opencl.NewProvider(log),
	)
}
