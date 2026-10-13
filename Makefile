.PHONY: build test lint kernels clean release-snapshot

BINARY ?= evm-mine
GOFLAGS ?=

## build: build the CLI (CPU + OpenCL + CUDA host code; CUDA kernels only if fatbins are present)
build:
	go build $(GOFLAGS) -o $(BINARY) ./cmd/evm-mine

## test: run unit tests with the race detector
test:
	go test -race ./...

## lint: run golangci-lint
lint:
	golangci-lint run ./...

## kernels: build the CUDA fatbins (needs nvcc). CUDA_ARCHS overrides the target list.
kernels:
	$(MAKE) -C kernels/cuda

## clean: remove build output
clean:
	rm -f $(BINARY) $(BINARY).exe
	rm -rf dist
	$(MAKE) -C kernels/cuda clean

## release-snapshot: local goreleaser dry run
release-snapshot:
	goreleaser release --snapshot --clean

help:
	@grep -E '^## ' Makefile | sed 's/## /  /'
