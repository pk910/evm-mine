# Builds the CUDA fatbins embedded by internal/device/cuda.
#
# The outputs (internal/device/cuda/fatbin/*.fatbin.gz) are COMMITTED so that
# `go install` yields a CUDA-capable binary. The build is deterministic: no
# debug/line info, sources passed by relative path, gzip without name or
# timestamp, stable architecture order. The canonical toolkit for committed
# blobs is the nvidia/cuda:12.8.1-devel-ubuntu22.04 container (top-level
# `make kernels-docker`), which supports sm_50 .. sm_120.
#
#   make                      # all supported archs from CUDA_ARCHS + PTX for the newest
#   make CUDA_ARCHS=86        # one arch (plus its PTX)
#   make CUDA_ARCHS=native    # the local GPU only (never commit this)
#   make check                # register/spill report for the first arch
#   make kernels-check        # rebuild into a temp dir and diff against the committed files
#
# Archs the installed nvcc does not support are skipped automatically (CUDA 13
# dropped sm_50..sm_70), so a local nvcc 13 build differs from the committed
# CUDA 12.8 build in its arch list.
NVCC       ?= $(shell command -v nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
CUDA_ARCHS ?= 50 52 60 61 70 75 80 86 89 90 100 120
NICK_BLOCK    ?= 256
CREATE2_BLOCK ?= 256
OUT_DIR    ?= ../../internal/device/cuda/fatbin
NVCC_FLAGS ?= -O3

ifeq ($(CUDA_ARCHS),native)
GENCODE := -arch=native
CHECK_ARCH := native
else
SUPPORTED := $(shell $(NVCC) --list-gpu-arch 2>/dev/null | sed 's/compute_//')
ARCHS := $(foreach a,$(CUDA_ARCHS),$(if $(filter $(a),$(SUPPORTED)),$(a),))
SKIPPED := $(filter-out $(ARCHS),$(CUDA_ARCHS))
ifeq ($(strip $(ARCHS)),)
$(error none of CUDA_ARCHS="$(CUDA_ARCHS)" is supported by $(NVCC) (supports: $(SUPPORTED)))
endif
MAXARCH := $(lastword $(ARCHS))
GENCODE := $(foreach a,$(ARCHS),-gencode arch=compute_$(a),code=sm_$(a)) \
           -gencode arch=compute_$(MAXARCH),code=compute_$(MAXARCH)
CHECK_ARCH := sm_$(firstword $(ARCHS))
endif

FATBINS := $(OUT_DIR)/nick.fatbin.gz $(OUT_DIR)/create2.fatbin.gz
COMMON  := $(wildcard ../common/*.h)

.PHONY: all check clean info kernels-check

all: info $(FATBINS)

info:
	@echo "nvcc:    $(NVCC)"
	@echo "archs:   $(if $(ARCHS),$(ARCHS),native)$(if $(SKIPPED), (skipped, unsupported by this nvcc: $(SKIPPED)))"

# Intermediate .fatbin files are deleted after compression; only the .gz is kept.
$(OUT_DIR)/nick.fatbin.gz: nick.cu $(COMMON)
	@mkdir -p $(OUT_DIR)
	$(NVCC) -fatbin $(NVCC_FLAGS) -DNICK_BLOCK=$(NICK_BLOCK) $(GENCODE) -o $(OUT_DIR)/nick.fatbin nick.cu
	gzip -9 -n -f $(OUT_DIR)/nick.fatbin
	@ls -l $@

$(OUT_DIR)/create2.fatbin.gz: create2.cu $(COMMON)
	@mkdir -p $(OUT_DIR)
	$(NVCC) -fatbin $(NVCC_FLAGS) -DCREATE2_BLOCK=$(CREATE2_BLOCK) $(GENCODE) -o $(OUT_DIR)/create2.fatbin create2.cu
	gzip -9 -n -f $(OUT_DIR)/create2.fatbin
	@ls -l $@

check:
	$(NVCC) -cubin -O3 -DNICK_BLOCK=$(NICK_BLOCK) -arch=$(CHECK_ARCH) -Xptxas -v -o /dev/null nick.cu
	$(NVCC) -cubin -O3 -DCREATE2_BLOCK=$(CREATE2_BLOCK) -arch=$(CHECK_ARCH) -Xptxas -v -o /dev/null create2.cu

# Rebuild into a temporary directory and compare with the committed blobs.
# Must be run with the same toolkit (and therefore arch list) as the commit.
kernels-check:
	@tmp=$$(mktemp -d); \
	$(MAKE) --no-print-directory OUT_DIR=$$tmp all >/dev/null && \
	for f in nick.fatbin.gz create2.fatbin.gz; do \
		if cmp -s $$tmp/$$f $(OUT_DIR)/$$f; then echo "OK      $$f"; \
		else echo "DIFFERS $$f ($$(sha256sum < $$tmp/$$f | cut -c1-16) vs committed $$(sha256sum < $(OUT_DIR)/$$f | cut -c1-16))"; rc=1; fi; \
	done; rm -rf $$tmp; exit $${rc:-0}

clean:
	rm -f $(OUT_DIR)/*.fatbin $(OUT_DIR)/*.fatbin.gz
