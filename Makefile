# evm-mine
BUILDTIME := $(shell date -u '+%Y-%m-%dT%H:%M:%SZ')
VERSION := $(shell git rev-parse --short HEAD 2>/dev/null || echo unknown)

GOLDFLAGS += -X 'github.com/pk910/evm-mine/internal/cli.BuildVersion=$(VERSION)'
GOLDFLAGS += -X 'github.com/pk910/evm-mine/internal/cli.Buildtime=$(BUILDTIME)'
GOLDFLAGS += -X 'github.com/pk910/evm-mine/internal/cli.BuildRelease=$(RELEASE)'

# CUDA and OpenCL are loaded at run time via purego, so Linux/Windows builds
# are pure Go. macOS needs cgo for the Metal backend.
ifeq ($(shell go env GOOS),darwin)
CGO_ENABLED ?= 1
else
CGO_ENABLED ?= 0
endif

.PHONY: all build test lint check kernels kernels-docker kernels-check clean help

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
	docker run --rm -v "$(CURDIR):/src" -w /src -u "$$(id -u):$$(id -g)" $(CUDA_IMAGE) make -C kernels/cuda

## kernels-check: rebuild the fatbins and verify they match the committed ones
kernels-check:
	$(MAKE) -C kernels/cuda check-reproducible

## clean: remove build output
clean:
	rm -rf bin
	$(MAKE) -C kernels/cuda clean

help:
	@grep -E '^## ' Makefile | sed 's/## /  /'
