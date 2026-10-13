/*
 * platform.h - type and intrinsic shim shared by the CUDA and OpenCL kernels.
 *
 * The common headers are written in the subset of C that both nvcc and
 * OpenCL C 1.2 accept. They never #include each other: the CUDA entry files
 * include them in order, and the OpenCL host concatenates them (as separate
 * program source strings) in the same order:
 *
 *   platform.h, secp256k1.h, keccak.h, match.h, nick.h | create2.h, <entry>.cl
 */
#ifndef EVM_MINE_PLATFORM_H
#define EVM_MINE_PLATFORM_H

#define EVM_CAT_(a, b) a##b
#define EVM_CAT(a, b) EVM_CAT_(a, b)

#if defined(__OPENCL_VERSION__) || defined(__OPENCL_C_VERSION__)

typedef ulong u64;
typedef uint u32;
typedef uchar u8;

#define DEV inline
#define GLOBAL __global
#define CONSTANT __constant
#define LDG(p) (*(p))
#define MULHI(a, b) mul_hi((a), (b))
#define ATOMIC_ADD_U32(p, v) atomic_add((volatile __global u32 *)(p), (v))
#define BSWAP64(x) as_ulong(as_uchar8(x).s76543210)
#define UNROLL_FULL _Pragma("unroll")
#define UNROLL_NONE _Pragma("unroll 1")

#else /* CUDA */

typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned char u8;

#define DEV __device__ __forceinline__
#define GLOBAL
#define CONSTANT __constant__
#define LDG(p) __ldg(p)
#define MULHI(a, b) __umul64hi((a), (b))
#define ATOMIC_ADD_U32(p, v) atomicAdd((unsigned int *)(p), (v))
#define UNROLL_FULL _Pragma("unroll")
#define UNROLL_NONE _Pragma("unroll 1")

DEV u64 evm_bswap64(u64 x) {
    u32 lo = (u32)x;
    u32 hi = (u32)(x >> 32);
    return ((u64)__byte_perm(lo, 0, 0x0123) << 32) | (u64)__byte_perm(hi, 0, 0x0123);
}
#define BSWAP64(x) evm_bswap64(x)

#endif

#endif /* EVM_MINE_PLATFORM_H */
