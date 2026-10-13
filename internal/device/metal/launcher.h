/*
 * launcher.h - C ABI over the Metal compute backend, consumed by
 * metal_darwin.go through cgo. The shader source is compiled at run time with
 * the Metal framework that ships with macOS, so no Xcode or .metallib is
 * needed. Buffers are addressed by the [[buffer(n)]] indices declared in the
 * .metal sources; the Go side knows the per-kernel layout.
 */
#ifndef EVM_METAL_LAUNCHER_H
#define EVM_METAL_LAUNCHER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct EvmMetal EvmMetal;

/* Maximum number of buffer slots a kernel may bind. */
#define EVM_METAL_MAX_BUFFERS 8

/* Lists Metal devices: writes up to cap names (truncated to 127 bytes) and
 * returns the total device count. names may be NULL to only count. */
int evm_metal_list_devices(char names[][128], int cap);

/* Compiles msl_src on device_index and builds the pipeline for entry_point.
 * threadgroup_size 0 selects the default (64). Returns NULL on failure and
 * writes a message into err (errlen bytes). */
EvmMetal *evm_metal_new(int device_index, const char *msl_src, const char *entry_point,
                        int threadgroup_size, char *err, int errlen);

/* Copies the device name into out (NUL-terminated, up to outlen bytes). */
void evm_metal_device_name(EvmMetal *m, char *out, int outlen);

/* Creates (or replaces) the shared buffer bound at buffer index `index` and
 * fills it with len bytes of data. Returns 0 on success, -1 on failure. */
int evm_metal_upload(EvmMetal *m, int index, const uint8_t *data, int len);

/* Runs one batch of `threads` work items.
 *   lane_mask48 / lane_mask_index : 48-byte report mask, uploaded to a buffer
 *   start_counter / start_index   : passed with setBytes as a u64
 *   guard_counter_off / guard_index : passed with setBytes as a u32 when
 *                                     guard_index >= 0
 *   hits_index                    : the hit buffer slot; it is zeroed before
 *                                   the dispatch and copied into hits_out
 *                                   (hits_len bytes) afterwards.
 * Returns 0 on success, -1 on error. */
int evm_metal_run(EvmMetal *m, int threads,
                  const uint8_t *lane_mask48, int lane_mask_index,
                  uint64_t start_counter, int start_index,
                  uint32_t guard_counter_off, int guard_index,
                  int hits_index, uint8_t *hits_out, int hits_len);

void evm_metal_free(EvmMetal *m);

#ifdef __cplusplus
}
#endif

#endif /* EVM_METAL_LAUNCHER_H */
