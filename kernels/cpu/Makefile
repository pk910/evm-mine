# Builds the static library of CPU mining kernels that internal/cpukernel
# links through cgo. The kernels are assembly only: our own entry points
# around the Keccak-f[1600] round macros of third_party/keccaktree (a git
# submodule, `git submodule update --init`).
#
# The library is committed so `go install` works without the submodule; it
# must be reproducible with the toolchain of the commit (see the buildinfo
# next to it and `make kernels-cpu-docker` in the top-level Makefile).
#
#   make                 # build the library for linux/amd64
#   make kernels-check   # rebuild and compare with the committed library

CC      ?= gcc
AR      ?= ar
KT_SRC  ?= ../../third_party/keccaktree/src
OUT_DIR ?= ../../internal/cpukernel/lib/linux_amd64
OBJ_DIR ?= build

LIB     := libevmmine_cpu.a
KERNELS := create2_avx512_x8 create2_avx2_x8
OBJS    := $(KERNELS:%=$(OBJ_DIR)/%.o)
ASFLAGS := -c -g0 -Wall -Werror -march=x86-64 -I$(KT_SRC)

.PHONY: all clean kernels-check submodule

all: $(OUT_DIR)/$(LIB)

submodule:
	@test -f $(KT_SRC)/keccak256_avx512.inc || \
		{ echo "third_party/keccaktree is missing: run 'git submodule update --init'"; exit 1; }

$(OBJ_DIR)/%.o: %.S params.h | submodule
	@mkdir -p $(OBJ_DIR)
	$(CC) $(ASFLAGS) -o $@ $<

# D: deterministic archive (no timestamps, uids or modes). The archive is
# written from scratch so that no member of an older build survives.
$(OUT_DIR)/$(LIB): $(OBJS)
	@mkdir -p $(OUT_DIR)
	$(AR) rcsD $@.new $(OBJS)
	mv -f $@.new $@
	@{ $(CC) --version | head -1; $(AR) --version | head -1; \
	   echo "ASFLAGS: $(ASFLAGS)"; \
	   echo "keccaktree: $$(git -C $(KT_SRC) rev-parse HEAD 2>/dev/null || echo unknown)"; } > $@.buildinfo
	@ls -l $@

# Rebuild into a temporary directory and compare with the committed library.
kernels-check:
	@tmp=$$(mktemp -d) || exit 1; \
	$(MAKE) --no-print-directory OUT_DIR=$$tmp/out OBJ_DIR=$$tmp/obj all >/dev/null && \
	if cmp -s $$tmp/out/$(LIB) $(OUT_DIR)/$(LIB); then echo "OK      $(LIB)"; \
	else echo "DIFFERS $(LIB) ($$(sha256sum < $$tmp/out/$(LIB) | cut -c1-16) vs committed $$(sha256sum < $(OUT_DIR)/$(LIB) | cut -c1-16))"; rc=1; fi; \
	rm -rf "$$tmp"; exit $${rc:-0}

clean:
	rm -rf $(OBJ_DIR)
