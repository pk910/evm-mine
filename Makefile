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

.PHONY: all build test lint check kernels clean help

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

## kernels: build the CUDA fatbins (needs nvcc). CUDA_ARCHS overrides the target list.
kernels:
	$(MAKE) -C kernels/cuda

## clean: remove build output
clean:
	rm -rf bin
	$(MAKE) -C kernels/cuda clean

help:
	@grep -E '^## ' Makefile | sed 's/## /  /'
