//go:build cgo && linux && amd64

package cpukernel

import (
	"os"
	"unsafe"

	"golang.org/x/sys/cpu"

	// links the static kernel library
	_ "github.com/pk910/evm-mine/internal/cpukernel/cgo"
)

// EnvKernel names the environment variable that overrides the kernel
// selection: a kernel name, or "none" for the scalar code.
const EnvKernel = "EVM_MINE_CPU_KERNEL"

// callAVX512X8 calls evmmine_create2_avx512_x8 (kernel_linux_amd64.s).
//
//go:noescape
func callAVX512X8(p *Params, base, nbatch uint64, hits *uint64, scratch unsafe.Pointer) uint64

// callAVX2X8 calls evmmine_create2_avx2_x8 (kernel_linux_amd64.s).
//
//go:noescape
func callAVX2X8(p *Params, base, nbatch uint64, hits *uint64, scratch unsafe.Pointer) uint64

func init() {
	// The feature bits of x/sys/cpu include the operating system's support
	// for the register state. The AVX-512 kernel also needs BW (vpshufb).
	if cpu.X86.HasAVX512F && cpu.X86.HasAVX512BW {
		usable = append(usable, &kernel{name: "avx512_x8", fn: callAVX512X8})
	}

	if cpu.X86.HasAVX2 {
		usable = append(usable, &kernel{name: "avx2_x8", fn: callAVX2X8})
	}

	// An unknown name keeps the default: the scalar code would be a silent
	// tenfold slowdown.
	if err := Use(os.Getenv(EnvKernel)); err != nil {
		_ = Use("")
	}
}
