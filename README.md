# evm-mine

`evm-mine` mines vanity contract addresses for system contracts on CPUs and GPUs.
It supports the two deployment methods that produce chain-independent addresses:

- **Nick's method** (`evm-mine nick`): a pre-EIP-155 legacy deployment transaction
  with a fixed signature `(r, v)` and a varying `s`. `ecrecover` yields a one-time
  deployer for every `s`; the contract lands at `CREATE(deployer, 0)`.
- **CREATE2** (`evm-mine create2`): a salt for a deterministic deployment factory
  such as the canonical deployer `0x4e59b44847b379578588920cA78FbF26c0B4956C`,
  the Safe singleton factory, or [CreateX](https://github.com/pcaversaccio/createx)
  (including its guarded salts).

Backends: **CPU**, **CUDA** (NVIDIA; pre-built kernels are embedded in the
binary and loaded through the driver API, so only the normal NVIDIA driver is
required), **OpenCL** (AMD, Intel, NVIDIA) and **Metal** (Apple Silicon). Any
mix of devices can mine the same job concurrently.

## Install

Download a release from the [releases page](https://github.com/pk910/evm-mine/releases)
(`linux/amd64`, `linux/arm64`, `windows/amd64`, `darwin/arm64`), or build from source:

```
go install github.com/pk910/evm-mine/cmd/evm-mine@latest
```

The CUDA fatbins are committed to the repository, so `go install` produces a
binary with CUDA support without a CUDA toolkit. On macOS build with
`CGO_ENABLED=1` (the default) to get the Metal backend. On linux/amd64 a cgo
build (the default when a C compiler is installed) links the vectorised CPU
kernels; without cgo the CPU miner falls back to its scalar code.

## Quick start

```
# list devices of every backend
evm-mine devices

# Nick's method: 0x0000…8282 address, r spelled as the EIP number
evm-mine nick --initcode-file sys-asm/bytecode/builder_deposits/ctor.hex \
  --prefix 0x0000 --suffix 0x8282 --sig-r 0x8282 --gpu all

# CREATE2 through the canonical factory, GPUs plus CPU
evm-mine create2 --initcode-file ctor.hex --prefix 0x0000 --suffix 0x008282 --gpu all --cpu

# CreateX with a permissioned deployer and cross-chain protection
evm-mine create2 --factory createx --deployer 0xYourDeployer --cross-chain --chain-id 1 \
  --initcode-hash 0x… --prefix 0x00000000
```

Every hit is re-derived on the host with go-ethereum before it is printed. On a
full match `nick` prints the deployer, the funding it needs
(`gas-limit × gas-price + value`), the raw transaction and its JSON; `create2`
prints the salt (and the guarded salt for CreateX), the address and the factory
calldata.

## Patterns and scoring

- `--prefix 0x0000` and `--suffix 0x8282` accept any number of nibbles, odd counts included.
- `--pattern 0x00??11??????????????????????????????8282` fixes arbitrary nibbles (`?` = wildcard).
- A near miss is reported when the suffix matches completely and the prefix
  matches from the left; its score is the number of matching nibbles. The
  reporting threshold starts three nibbles below a full match and tightens to
  `best + 1` after every improvement, so fast GPUs do not flood the output.
  `--min-score` sets the initial threshold.
- `--continue` keeps mining after a full match; `--max-results` caps it.
- `--start` pins the start counter (printed on every run) for reproducible searches.
- `--out results.jsonl` appends every full match as JSON; `--json` switches stdout to JSON.

## Devices

```
evm-mine devices                      # what the binary can see
evm-mine nick ... --gpu all           # every GPU (NVIDIA via CUDA, others via OpenCL)
evm-mine nick ... --gpu cuda:0,opencl:1 --cpu --threads 16
evm-mine nick ... --gpu all --backend opencl
evm-mine bench --gpu all --cpu        # hash rate per device (and per nick kernel variant)
evm-mine selftest --gpu all --cpu     # device results vs the Go reference
```

Tuning: `--batch` (GPU threads per launch), `--kernel-iters 64|256` (nick run
length per GPU thread; `bench` measures both), `--threads` (CPU).

CREATE2 on the CPU runs on a vectorised kernel where one is available
(linux/amd64 cgo builds: `avx512_x8` with AVX-512F and BW, else `avx2_x8`
with AVX2; `evm-mine devices` shows which). `EVM_MINE_CPU_KERNEL` overrides
the choice with a kernel name, or `none` for the scalar code. Salts guarded
for CreateX take two dependent hashes and always use the scalar code. When
mining with `--cpu` next to CUDA devices, leave a core per GPU free with
`--threads`: the threads that feed the GPUs wait in a spin loop.

## Nick's method details

| Flag | Default | Meaning |
|---|---|---|
| `--initcode` / `--initcode-file` | required | init code (`ctor ++ runtime`) |
| `--gas-limit` | 250000 | gas limit of the deployment tx |
| `--gas-price` | 1000 gwei | gas price; pick one that stays includable |
| `--value` | 0 | value in wei |
| `--sig-r` | 0x0539 | fixed `r` (must be a valid curve x coordinate) |
| `--sig-s-base` | 0x1337 | `s = base + counter` |
| `--sig-v` | 27 | 27 or 28 (recovery id); each gives an independent search space |

The contract address depends only on the recovered deployer, not on the init
code, but the init code is part of the signed transaction, so mine with the
exact bytes you will deploy. `evm-mine nick build --sig-s 0x…` rebuilds the
transaction for a known `s`; `evm-mine nick inspect tx.json` recovers the
deployer and contract from a transaction JSON.

## CREATE2 details

`address = keccak256(0xff ‖ factory ‖ salt ‖ keccak256(initcode))[12:]`

The last 8 bytes of the salt are the search counter; `--salt-prefix` fixes the
bytes before it (random by default, printed on start). `--initcode-hash` is
enough when the code itself is not needed for the calldata.

CreateX (`--factory createx`) guards the salt before use:

| Mode | Salt layout | Guarded salt |
|---|---|---|
| hashed (default) | random prefix | `keccak256(salt)` |
| `--deployer` | `deployer ‖ 0x00 ‖ 3 bytes ‖ counter` | `keccak256(bytes32(deployer) ‖ salt)` |
| `--deployer --cross-chain --chain-id` | `deployer ‖ 0x01 ‖ 3 bytes ‖ counter` | `keccak256(abi.encode(deployer, chainid, salt))` |
| `--cross-chain --chain-id` | `0×20 ‖ 0x01 ‖ 3 bytes ‖ counter` | `keccak256(bytes32(chainid) ‖ salt)` |

`evm-mine create2 verify --salt 0x… --factory … --initcode-hash …` recomputes an address.

## Building

```
make build            # bin/evm-mine
make test             # go test -race ./...
make kernels-docker   # rebuild the committed CUDA fatbins reproducibly (CUDA 12.8.1 container)
make kernels          # same with the local nvcc (CUDA 13 cannot target sm_50..sm_70)
make kernels-cpu-docker   # rebuild the committed CPU kernel library reproducibly (gcc 14.2.0 container)
make kernels-cpu          # same with the local toolchain
```

The CUDA kernels are compiled for every architecture from Maxwell (sm_50) to
Blackwell (sm_120) plus PTX for future GPUs, in two nick variants (64 and 256
candidates per thread). CI rebuilds them and fails if the committed blobs differ.
OpenCL and Metal kernels are compiled from embedded source at run time.

The CPU kernels (`kernels/cpu`) are assembly: our own entry points around the
Keccak-f[1600] round macros of [keccaktree](https://github.com/pk910/keccaktree),
which is a git submodule in `third_party/keccaktree` (`git submodule update
--init`; only needed to rebuild the kernels). They are built into a static
library, `internal/cpukernel/lib/linux_amd64/libevmmine_cpu.a`, that is
committed and linked through cgo, so `go install` needs neither the
submodule nor an assembler run. CI rebuilds it and fails if it differs.

## Performance

Sustained rates on an RTX 3090 (warm, ~1.9 GHz) and a 32-thread desktop CPU
(`evm-mine bench`); a cold GPU at boost clock runs 10-15% faster for a while:

| Device | Nick (256 iters) | CREATE2 | CREATE2 + CreateX guard |
|---|---|---|---|
| RTX 3090, CUDA | ~585 MH/s | ~2.0 GH/s | ~1.0 GH/s |
| RTX 3090, OpenCL | ~500 MH/s | ~2.0 GH/s | ~1.0 GH/s |
| CPU, 32 threads, `avx2_x8` | 18.5 MH/s | ~160 MH/s | 26.6 MH/s |
| CPU, 32 threads, scalar | 18.5 MH/s | 53.6 MH/s | 26.6 MH/s |

An 8-nibble Nick target (`0x0000…8282`) takes a few seconds on one such GPU;
every additional nibble multiplies the expected time by 16.

## How the search works

Both modes map a 64-bit counter to an address. For Nick's method the host
precomputes `Q_base` and a comb table for `D = r⁻¹·R`, so candidate `k` is the
public key `Q_base + k·D`: one affine point addition per candidate with the
field inversions batched over a run (Montgomery's trick), followed by two
keccak-256 hashes. CREATE2 is a single keccak-256 per candidate (two with a
CreateX guard). Kernels only test three 64-bit words of the keccak state
against a loose mask and hand the rare candidates to the host, which does the
exact matching, scoring and verification.

## License

MIT. The Nick's-method core descends from `nick` by holiman and lightclient.
