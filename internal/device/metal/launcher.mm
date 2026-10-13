/*
 * launcher.mm - Objective-C++ implementation of the Metal compute backend.
 *
 * The shader (nick.metal / create2.metal, embedded in the Go binary) is
 * compiled at run time via newLibraryWithSource:. Constant inputs (comb
 * table, Q_base, keccak lanes) are uploaded once into shared unified-memory
 * buffers; every batch rebinds the report mask, the start counter and the hit
 * buffer.
 */
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <string.h>
#include "launcher.h"

struct EvmMetal {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pso;
    id<MTLBuffer> buffers[EVM_METAL_MAX_BUFFERS];
    int tgSize;
};

static NSArray<id<MTLDevice>> *allDevices() {
#if TARGET_OS_OSX
    NSArray<id<MTLDevice>> *devs = MTLCopyAllDevices();
    if (devs.count > 0) return devs;
#endif
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    return d ? @[d] : @[];
}

int evm_metal_list_devices(char names[][128], int cap) {
    @autoreleasepool {
        NSArray<id<MTLDevice>> *devs = allDevices();
        int n = (int)devs.count;
        if (names) {
            for (int i = 0; i < n && i < cap; i++) {
                const char *nm = [[devs[i] name] UTF8String];
                strncpy(names[i], nm, 127);
                names[i][127] = '\0';
            }
        }
        return n;
    }
}

EvmMetal *evm_metal_new(int device_index, const char *msl_src, const char *entry_point,
                        int threadgroup_size, char *err, int errlen) {
    @autoreleasepool {
        NSArray<id<MTLDevice>> *devs = allDevices();
        if (device_index < 0 || device_index >= (int)devs.count) {
            snprintf(err, errlen, "metal device index %d out of range (%d devices)",
                     device_index, (int)devs.count);
            return nullptr;
        }
        id<MTLDevice> dev = devs[device_index];

        NSError *nserr = nil;
        NSString *src = [NSString stringWithUTF8String:msl_src];
        MTLCompileOptions *opt = [MTLCompileOptions new];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opt error:&nserr];
        if (!lib) {
            snprintf(err, errlen, "shader compile failed: %s",
                     [[nserr localizedDescription] UTF8String]);
            return nullptr;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:entry_point]];
        if (!fn) {
            snprintf(err, errlen, "kernel function %s not found", entry_point);
            return nullptr;
        }
        id<MTLComputePipelineState> pso =
            [dev newComputePipelineStateWithFunction:fn error:&nserr];
        if (!pso) {
            snprintf(err, errlen, "pipeline creation failed: %s",
                     [[nserr localizedDescription] UTF8String]);
            return nullptr;
        }

        EvmMetal *m = new EvmMetal();
        m->device = dev;
        m->queue = [dev newCommandQueue];
        m->pso = pso;

        int maxTg = (int)pso.maxTotalThreadsPerThreadgroup;
        int tg = threadgroup_size > 0 ? threadgroup_size : 64;
        if (tg > maxTg) tg = maxTg;
        int width = (int)pso.threadExecutionWidth;
        if (width > 0 && tg % width != 0) tg = (tg / width) * width;
        if (tg < width) tg = width;
        if (tg < 1) tg = 1;
        m->tgSize = tg;
        return m;
    }
}

void evm_metal_device_name(EvmMetal *m, char *out, int outlen) {
    @autoreleasepool {
        const char *nm = [[m->device name] UTF8String];
        strncpy(out, nm, outlen - 1);
        out[outlen - 1] = '\0';
    }
}

int evm_metal_upload(EvmMetal *m, int index, const uint8_t *data, int len) {
    @autoreleasepool {
        if (index < 0 || index >= EVM_METAL_MAX_BUFFERS || len <= 0) return -1;
        id<MTLBuffer> buf = m->buffers[index];
        if (!buf || (int)buf.length < len) {
            buf = [m->device newBufferWithLength:(NSUInteger)len options:MTLResourceStorageModeShared];
            if (!buf) return -1;
            m->buffers[index] = buf;
        }
        memcpy([buf contents], data, (size_t)len);
        return 0;
    }
}

int evm_metal_run(EvmMetal *m, int threads,
                  const uint8_t *lane_mask48, int lane_mask_index,
                  uint64_t start_counter, int start_index,
                  uint32_t guard_counter_off, int guard_index,
                  int hits_index, uint8_t *hits_out, int hits_len) {
    @autoreleasepool {
        if (threads <= 0) return 0;
        if (evm_metal_upload(m, lane_mask_index, lane_mask48, 48) != 0) return -1;

        if (hits_index < 0 || hits_index >= EVM_METAL_MAX_BUFFERS) return -1;
        id<MTLBuffer> hits = m->buffers[hits_index];
        if (!hits || (int)hits.length < hits_len) {
            hits = [m->device newBufferWithLength:(NSUInteger)hits_len options:MTLResourceStorageModeShared];
            if (!hits) return -1;
            m->buffers[hits_index] = hits;
        }
        memset([hits contents], 0, (size_t)hits_len);

        id<MTLCommandBuffer> cb = [m->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:m->pso];
        for (int i = 0; i < EVM_METAL_MAX_BUFFERS; i++) {
            if (m->buffers[i]) [enc setBuffer:m->buffers[i] offset:0 atIndex:(NSUInteger)i];
        }
        [enc setBytes:&start_counter length:sizeof(uint64_t) atIndex:(NSUInteger)start_index];
        if (guard_index >= 0) {
            [enc setBytes:&guard_counter_off length:sizeof(uint32_t) atIndex:(NSUInteger)guard_index];
        }

        MTLSize grid = MTLSizeMake((NSUInteger)threads, 1, 1);
        MTLSize tg = MTLSizeMake((NSUInteger)m->tgSize, 1, 1);
        [enc dispatchThreads:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if (cb.status == MTLCommandBufferStatusError) {
            return -1;
        }
        memcpy(hits_out, [hits contents], (size_t)hits_len);
        return 0;
    }
}

void evm_metal_free(EvmMetal *m) {
    if (!m) return;
    @autoreleasepool {
        for (int i = 0; i < EVM_METAL_MAX_BUFFERS; i++) m->buffers[i] = nil;
        m->device = nil; m->queue = nil; m->pso = nil;
    }
    delete m;
}
