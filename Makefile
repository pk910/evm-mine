# evm-mine
BUILDTIME := $(shell date -u '+%Y-%m-%dT%H:%M:%SZ')
VERSION := $(shell git rev-parse --short HEAD 2>/dev/null || echo unknown)

GOLDFLAGS += -X 'github.com/pk910/evm-mine/internal/cli.BuildVersion=$(VERSION)'
GOLDFLAGS += -X 'github.com/pk910/evm-mine/internal/cli.Buildtime=$(BUILDTIME)'
GOLDFLAGS += -X 'github.com/pk910/evm-mine/internal/cli.BuildRelease=$(RELEASE)'

# CUDA and OpenCL are loaded at run time via purego, so Linux/Windows builds
# work as pure Go. cgo is on where it adds something: macOS needs it for the
# Metal backend, linux/amd64 links the vectorised CPU kernels with it
# (internal/cpukernel; without cgo the CPU miner runs its scalar code).
ifneq ($(filter $(shell go env GOOS)/$(shell go env GOARCH),linux/amd64 darwin/amd64 darwin/arm64),)
CGO_ENABLED ?= 1
else
CGO_ENABLED ?= 0
endif

.PHONY: all build test lint check kernels kernels-docker kernels-check \
	kernels-cpu kernels-cpu-docker kernels-cpu-check clean help

all: build

## build: build bin/evm-mine (CUDA kernels are embedded if make kernels ran before)
build:
	@echo version: $(VERSION) release: $(RELEASE)
	env CGO_ENABLED=$(CGO_ENABLED) go build -v -o bin/ -ldflags="-s -w $(GOLDFLAGS)" ./cmd/...

## test: run unit tests with the race detector
test:
	go test -race ./...

## lint: run golangci-lint
lint:
	golangci-lint run ./...

## check: vet, gofmt and tests (what CI runs)
check:
	go vet ./...
	@if [ "$$(gofmt -s -l . | wc -l)" -gt 0 ]; then gofmt -s -l .; exit 1; fi
	go test -race -vet=off ./...

# The committed fatbins are built with this exact toolkit so they are
# byte-for-byte reproducible (CUDA 12.8 is the last line that targets
# sm_50..sm_120; CUDA 13 dropped everything below sm_75).
CUDA_IMAGE ?= nvidia/cuda:12.8.1-devel-ubuntu22.04

## kernels: build the CUDA fatbins with the local nvcc. CUDA_ARCHS overrides the target list.
kernels:
	$(MAKE) -C kernels/cuda

## kernels-docker: build the committed fatbins reproducibly inside the pinned CUDA container
kernels-docker:
	docker run --rm -v "$(CURDIR):/src" -w /src -u "$$(id -u):$$(id -g)" $(CUDA_IMAGE) make -B -C kernels/cuda

## kernels-check: rebuild the fatbins and verify they match the committed ones
kernels-check:
	$(MAKE) -C kernels/cuda kernels-check

# The committed CPU kernel library is built with this exact toolchain: the
# assembler's encoding choices differ between binutils releases, so another
# one gives a different (equally valid) library.
CPU_KERNEL_IMAGE ?= gcc:14.2.0@sha256:b99b86a28812b1e6453a231a947dc43d76fe192788a12f344a9b568bf9f5d24c

## kernels-cpu: build the CPU kernel library with the local toolchain (needs the keccaktree submodule)
kernels-cpu:
	$(MAKE) -C kernels/cpu

## kernels-cpu-docker: build the committed CPU kernel library reproducibly inside the pinned gcc container
kernels-cpu-docker:
	docker run --rm -v "$(CURDIR):/src" -w /src -u "$$(id -u):$$(id -g)" -e HOME=/tmp $(CPU_KERNEL_IMAGE) \
		sh -c 'git config --global --add safe.directory "*" && make -B -C kernels/cpu'

## kernels-cpu-check: rebuild the CPU kernel library and verify it matches the committed one
kernels-cpu-check:
	$(MAKE) -C kernels/cpu kernels-check

## clean: remove build output
clean:
	$(MAKE) -C kernels/cpu clean
	rm -rf bin
	$(MAKE) -C kernels/cuda clean

help:
	@grep -E '^## ' Makefile | sed 's/## /  /'
