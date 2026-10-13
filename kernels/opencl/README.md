# OpenCL kernels

The OpenCL kernels reuse the C-dialect headers in `kernels/common/`. The host
does not use `#include`; it passes the files as consecutive program source
strings to `clCreateProgramWithSource` in this order:

| program  | sources (in order) | build options | kernels |
|----------|--------------------|---------------|---------|
| nick     | `common/platform.h`, `common/secp256k1.h`, `common/keccak.h`, `common/match.h`, `common/nick.h`, `opencl/nick.cl` | `-D NICK_ITERS=64` or `-D NICK_ITERS=256` (one program per run length) | `nick_mine_64` / `nick_mine_256` |
| create2  | `common/platform.h`, `common/keccak.h`, `common/match.h`, `common/create2.h`, `opencl/create2.cl` | none | `create2_mine`, `create2_guarded_mine` |

Recommended extra build options: `-cl-std=CL1.2 -cl-mad-enable`. The kernels
only use OpenCL C 1.2 features (`mul_hi`, `atomic_add` on `__global uint`,
`as_uchar8` swizzles).

Argument lists are identical to the CUDA entry points (see
`kernels/cuda/nick.cu` and `kernels/cuda/create2.cu`): all buffers are
little-endian u64 arrays, `start_counter` is a `ulong` by value,
`guard_counter_off` a `uint` by value, and `hits` the u32 hit buffer from
`common/match.h` (8-byte header + 32 slots of 32 bytes, zeroed by the host
before each launch).

Work-group geometry: the host enqueues a 1-D range of exactly `batch`
work-items with a local size of 64 (tunable); `batch` must be a multiple of
the local size. For nick each work-item mines `NICK_ITERS` consecutive
counters, for create2 exactly one.
