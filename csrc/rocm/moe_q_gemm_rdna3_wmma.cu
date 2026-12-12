// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Fused MoE W4A16 GPTQ/compressed-tensors WMMA kernel for AMD RDNA3 (gfx1100).
//
// Lives in its own translation unit (separate from moe_q_gemm_rdna3.cu) to
// avoid hipcc TU-wide register/scheduling interactions with the M=1 scalar
// decode kernel (see q_gemm_rdna3_wmma.cu).
//
// Consumes the exact same per-expert weight layout as moe_q_gemm_rdna3.cu:
//   - b_q_weight: [E, K/8, N]       int32 (exllama-shuffled 4-bit nibbles)
//   - b_scales:   [E, groups, N]    half or __hip_bfloat16 (matches a)
//   - b_qzeros:   [E, groups, N/8]  int32 (GPTQv1 +1 offset), OR empty tensor
//                                   for symmetric uint4b8 (zero = 8)
//
// Key RDNA3 (gfx1100) design choices:
//   * Wave32 v_wmma_f32_16x16x16_{f16,bf16}_w32 with FP32 accumulators.
//   * K_SPLIT = 1 (full-K traversal per workgroup): with E=256 routed experts,
//     token_blocks * n_tiles already oversubscribes W7900D's 96 CUs / 3072
//     wave slots even at M=32, completely eliminating split-K scratch and
//     split-K atomicCAS on GEMM 1.
//   * 1D grid (token_block * num_n_tiles + n_block) keeps all N-tiles of the
//     same token_block adjacent for L2/Infinity-Cache reuse of activations A,
//     and avoids the 65535 gridDim.y limit.
//   * Three BLOCK_M specializations (all K_STEP = 32, matching group_size = 32):
//       - 16x64_2w (64 threads):  Zero-LDS, zero-__syncthreads() wave-local
//         dequant via __shfl_xor(16) across lane_hi. Targets M=32..384.
//       - 32x64_4w (128 threads): 2x2 wave grid + double-buffered LDS
//         b_lds[2][64][40] (10 KB, 80B stride -> 16B-aligned ds_store_b128 +
//         ds_load_b128 with 0 bank conflicts). Targets M=384..1280.
//       - 64x64_4w (128 threads): 4x1 wave grid + same conflict-free 10 KB
//         double-buffered LDS + __ballot empty-wave early exit on trailing
//         padded blocks. Targets M >= 1280 (prefill).
//   * Three epilogue output modes for GEMM 1 and GEMM 2 A/B flexibility:
//       - output_topk == 0:            Direct coalesced non-atomic store to T.
//       - output_topk > 0, c is fp32:  Native hardware global_atomic_add_f32.
//       - output_topk > 0, c is T:     Pair-shuffled 32-bit packed CAS atomic.

#include <cstdint>
#include <type_traits>

#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

#if defined(__HIPCC__) && defined(__gfx1100__)
  #define __HIP__RDNA3__
#endif

namespace vllm {
namespace moe_gptq_rdna3_wmma {

using bf16_t = __hip_bfloat16;
using bf162_t = __hip_bfloat162;

enum class OutMode : int {
  kDirect = 0,     // output_topk == 0, direct non-atomic write to T*
  kAtomicF32 = 1,  // output_topk > 0, native hardware atomicAdd to float*
  kAtomicPk = 2,   // output_topk > 0, pair-shuffled packed CAS to T*
};

#if defined(__HIP__RDNA3__) || !defined(__HIP_DEVICE_COMPILE__)

using v16fp16 = _Float16 __attribute__((ext_vector_type(16)));
using v16bf16 = __bf16 __attribute__((ext_vector_type(16)));
using v8fp32 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ v8fp32 wmma_mma(v16fp16 a, v16fp16 b, v8fp32 c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
__device__ __forceinline__ v8fp32 wmma_mma(v16bf16 a, v16bf16 b, v8fp32 c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

template <typename T>
struct WmmaNative;
template <>
struct WmmaNative<half> {
  using elem = _Float16;
  using v16 = v16fp16;
};
template <>
struct WmmaNative<bf16_t> {
  using elem = __bf16;
  using v16 = v16bf16;
};

template <typename V16>
__device__ __forceinline__ V16 zero_v16() {
  V16 z;
  __builtin_memset(&z, 0, sizeof(V16));
  return z;
}

// ---------------------------------------------------------------------------
// Fast 4-bit dequantization -> uint4 (8 elements = 16 bytes, ready for 1x
// ds_store_b128 or direct register fragment packing).
// ---------------------------------------------------------------------------

// FP16 precise dequant (exact integer sub in [1024, 2047] then scale mul).
__forceinline__ __device__ void prep_zero_scale_fp16_precise(uint32_t zero,
                                                             half scale,
                                                             half2& z_prep,
                                                             half2& y_prep) {
  union {
    uint16_t u;
    half h;
  } zu;
  zu.u = (uint16_t)(0x6400u | zero);
  z_prep = __half2half2(zu.h);
  y_prep = __half2half2(scale);
}

__forceinline__ __device__ uint4 dequant_4bit_8_fp16_u4(uint32_t qa,
                                                        half2 z_prep,
                                                        half2 y_prep) {
  constexpr uint32_t c0 = 0x64006400u;
  union {
    uint32_t u;
    half2 h2;
  } q0, q1, q2, q3;
  q0.u = ((qa >> 0) & 0x000F000Fu) | c0;
  q1.u = ((qa >> 4) & 0x000F000Fu) | c0;
  q2.u = ((qa >> 8) & 0x000F000Fu) | c0;
  q3.u = ((qa >> 12) & 0x000F000Fu) | c0;
  half2 dq[4];
  dq[0] = __hmul2(__hsub2(q0.h2, z_prep), y_prep);
  dq[1] = __hmul2(__hsub2(q1.h2, z_prep), y_prep);
  dq[2] = __hmul2(__hsub2(q2.h2, z_prep), y_prep);
  dq[3] = __hmul2(__hsub2(q3.h2, z_prep), y_prep);
  uint4 out;
  __builtin_memcpy(&out, dq, sizeof(out));
  return out;
}

// BF16 fp32-internal dequant: avoids NaN canonicalization and packs pairs
// directly into uint32 (RNE rounding) -> uint4 for 1x ds_store_b128.
__forceinline__ __device__ void prep_zero_scale_bf16_f32(uint32_t zero,
                                                         bf16_t scale,
                                                         float& z_prep,
                                                         float& y_prep) {
  const float scale_f = __bfloat162float(scale);
  z_prep = -(128.0f + (float)zero) * scale_f;
  y_prep = scale_f;
}

__forceinline__ __device__ uint32_t f32x2_to_bf162_u32_no_canon(float f0,
                                                                float f1) {
  const uint32_t u0 = __float_as_uint(f0);
  const uint32_t u1 = __float_as_uint(f1);
  const uint32_t b0 = (u0 + 0x7FFFu + ((u0 >> 16) & 1u)) >> 16;
  const uint32_t b1 = (u1 + 0x7FFFu + ((u1 >> 16) & 1u)) & 0xFFFF0000u;
  return b0 | b1;
}

// Direct nibble-to-fp32(128+q) unpack using exllama shuffle bit positions:
//   q[0] = [3:0],  q[1] = [19:16], q[2] = [7:4],  q[3] = [23:20],
//   q[4] = [11:8], q[5] = [27:24], q[6] = [15:12], q[7] = [31:28].
// On gfx1100, (x & 0x000F0000u) | 0x43000000u lowers to a single v_and_or_b32.
__forceinline__ __device__ uint4 dequant_4bit_8_bf16_u4(uint32_t qa,
                                                        float z_prep,
                                                        float y_prep) {
  constexpr uint32_t kMask = 0x000F0000u;
  constexpr uint32_t kMagic = 0x43000000u;  // fp32(128.0f)
  const float q0 = __uint_as_float(((qa << 16) & kMask) | kMagic);
  const float q1 = __uint_as_float((qa & kMask) | kMagic);
  const float q2 = __uint_as_float(((qa << 12) & kMask) | kMagic);
  const float q3 = __uint_as_float(((qa >> 4) & kMask) | kMagic);
  const float q4 = __uint_as_float(((qa << 8) & kMask) | kMagic);
  const float q5 = __uint_as_float(((qa >> 8) & kMask) | kMagic);
  const float q6 = __uint_as_float(((qa << 4) & kMask) | kMagic);
  const float q7 = __uint_as_float(((qa >> 12) & kMask) | kMagic);
  return make_uint4(
      f32x2_to_bf162_u32_no_canon(__fmaf_rn(q0, y_prep, z_prep),
                                  __fmaf_rn(q1, y_prep, z_prep)),
      f32x2_to_bf162_u32_no_canon(__fmaf_rn(q2, y_prep, z_prep),
                                  __fmaf_rn(q3, y_prep, z_prep)),
      f32x2_to_bf162_u32_no_canon(__fmaf_rn(q4, y_prep, z_prep),
                                  __fmaf_rn(q5, y_prep, z_prep)),
      f32x2_to_bf162_u32_no_canon(__fmaf_rn(q6, y_prep, z_prep),
                                  __fmaf_rn(q7, y_prep, z_prep)));
}

// ---------------------------------------------------------------------------
// Packed 32-bit atomic add helpers for OutMode::kAtomicPk (pair-shuffled).
// ---------------------------------------------------------------------------

__forceinline__ __device__ void atomic_add_pk_f16(half2* addr, half2 val) {
  uint32_t* addr_u = reinterpret_cast<uint32_t*>(addr);
  uint32_t old = *addr_u;
  while (true) {
    half2 cur;
    __builtin_memcpy(&cur, &old, sizeof(cur));
    half2 sum = __hadd2(cur, val);
    uint32_t sum_u;
    __builtin_memcpy(&sum_u, &sum, sizeof(sum_u));
    uint32_t prev = atomicCAS(addr_u, old, sum_u);
    if (prev == old) break;
    old = prev;
  }
}

__forceinline__ __device__ void atomic_add_pk_bf16(bf162_t* addr, bf162_t val) {
  uint32_t* addr_u = reinterpret_cast<uint32_t*>(addr);
  uint32_t old = *addr_u;
  while (true) {
    bf162_t cur;
    __builtin_memcpy(&cur, &old, sizeof(cur));
    bf162_t sum = __hadd2(cur, val);
    uint32_t sum_u;
    __builtin_memcpy(&sum_u, &sum, sizeof(sum_u));
    uint32_t prev = atomicCAS(addr_u, old, sum_u);
    if (prev == old) break;
    old = prev;
  }
}

// ---------------------------------------------------------------------------
// Shared epilogue helper for one 16M x 16N WMMA accumulator slice.
// ---------------------------------------------------------------------------

template <typename T, OutMode MODE>
__device__ __forceinline__ void store_wmma_slice(
    const v8fp32& acc, void* __restrict__ c_raw, int n_base, int size_n,
    int lane_lo, const int32_t (&out_rows)[8], const float (&row_tw)[8]) {
  if constexpr (MODE == OutMode::kDirect) {
    T* c = reinterpret_cast<T*>(c_raw);
    const int out_n = n_base + lane_lo;
    if (out_n >= size_n) return;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (out_rows[i] >= 0) {
        const float v = acc[i] * row_tw[i];
        T* dst = c + (int64_t)out_rows[i] * size_n + out_n;
        if constexpr (std::is_same<T, half>::value) {
          *dst = __float2half_rn(v);
        } else {
          *dst = __float2bfloat16(v);
        }
      }
    }
  } else if constexpr (MODE == OutMode::kAtomicF32) {
    float* c_f32 = reinterpret_cast<float*>(c_raw);
    const int out_n = n_base + lane_lo;
    if (out_n >= size_n) return;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (out_rows[i] >= 0) {
        const float v = acc[i] * row_tw[i];
        atomicAdd(c_f32 + (int64_t)out_rows[i] * size_n + out_n, v);
      }
    }
  } else {
    // OutMode::kAtomicPk: pair-shuffle adjacent columns so only even lane_lo
    // issues a 32-bit packed CAS (halves atomic traffic, zero intra-wave
    // contention). size_n is guaranteed a multiple of 16.
    T* c = reinterpret_cast<T*>(c_raw);
    const bool is_even = (lane_lo & 1) == 0;
    const int out_n_pair = n_base + lane_lo;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float v = (out_rows[i] >= 0) ? (acc[i] * row_tw[i]) : 0.0f;
      const float other_v = __shfl_xor(v, 1);
      if (!is_even || out_rows[i] < 0 || out_n_pair >= size_n) continue;
      T* dst = c + (int64_t)out_rows[i] * size_n + out_n_pair;
      if constexpr (std::is_same<T, half>::value) {
        half2 packed =
            __halves2half2(__float2half_rn(v), __float2half_rn(other_v));
        atomic_add_pk_f16(reinterpret_cast<half2*>(dst), packed);
      } else {
        bf162_t packed;
        packed.x = __float2bfloat16(v);
        packed.y = __float2bfloat16(other_v);
        atomic_add_pk_bf16(reinterpret_cast<bf162_t*>(dst), packed);
      }
    }
  }
}

// Preload output row indices and topk weights for a wave's 8 rows (2*i+lane_hi).
__device__ __forceinline__ void preload_epilogue_rows(
    const int32_t* __restrict__ sorted_token_ids,
    const float* __restrict__ topk_weights, int m_wave_base, int lane_hi,
    int size_m, int top_k, bool mul_topk_weight, int output_topk,
    int32_t (&out_rows)[8], float (&row_tw)[8]) {
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int32_t tid_val = sorted_token_ids[m_wave_base + 2 * i + lane_hi];
    if (tid_val / top_k < size_m) {
      out_rows[i] = (output_topk > 0) ? (tid_val / output_topk) : tid_val;
      row_tw[i] = (mul_topk_weight && topk_weights != nullptr)
                      ? topk_weights[tid_val]
                      : 1.0f;
    } else {
      out_rows[i] = -1;
      row_tw[i] = 0.0f;
    }
  }
}

// ===========================================================================
// Kernel 1: 16M x 64N, 2 waves (64 threads), K_STEP = 32, ZERO-LDS / ZERO-SYNC
//
// Wave w (0..1) owns M[0..15] x N[32*w .. 32*w + 31] (2 WMMA N-slices).
// Within each wave:
//   - lane_lo (0..15) selects row of A and column of B (within 16-col slice).
//   - lane_hi (0..1) splits K[0..31] in half for B dequant:
//       lane_hi == 0 dequants K[0..15] (2 octets)
//       lane_hi == 1 dequants K[16..31] (2 octets)
//   - 8x __shfl_xor(..., 16) mirrors the halves so all 32 lanes hold identical
//     b_lo (K[0..15]) and b_hi (K[16..31]) fragments for WMMA.
// No LDS allocation and no __syncthreads() in the entire kernel.
// ===========================================================================

template <typename T, bool SYMMETRIC_ZP, OutMode MODE>
__global__ void __launch_bounds__(64) moe_gemm_q4_wmma_16x64_2w(
    const T* __restrict__ a, void* __restrict__ c_raw,
    const uint32_t* __restrict__ b_q_weight, const T* __restrict__ b_scales,
    const uint32_t* __restrict__ b_qzeros,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded, const int num_n_tiles,
    const int size_m, const int size_n, const int size_k, const int groups,
    const int top_k, const int64_t expert_weight_stride,
    const int64_t expert_scales_stride, const int64_t expert_zeros_stride,
    const bool mul_topk_weight, const int output_topk) {
  using V16 = typename WmmaNative<T>::v16;

  const int n_block = blockIdx.x % num_n_tiles;
  const int token_block = blockIdx.x / num_n_tiles;
  const int offset_m_base = token_block * 16;

  if (offset_m_base >= num_tokens_post_padded[0]) return;
  const int expert_id = expert_ids[token_block];
  if (expert_id < 0) return;

  const int n_tile = n_block * 64;
  if (n_tile >= size_n) return;

  const int tid = threadIdx.x;   // 0..63
  const int wave_id = tid >> 5;  // 0..1
  const int lane = tid & 31;
  const int lane_lo = lane & 15;
  const int lane_hi = lane >> 4;

  // Each lane holds its own A-row pointer for the entire K-loop.
  const int32_t tok_id_a = sorted_token_ids[offset_m_base + lane_lo];
  const int tok_row_a = tok_id_a / top_k;
  const T* a_row_ptr =
      (tok_row_a < size_m) ? (a + (int64_t)tok_row_a * size_k) : nullptr;
  if (__ballot(a_row_ptr != nullptr) == 0) return;

  const uint32_t* exp_w =
      b_q_weight + (int64_t)expert_id * expert_weight_stride;
  const T* exp_s = b_scales + (int64_t)expert_id * expert_scales_stride;
  const uint32_t* exp_z =
      SYMMETRIC_ZP ? nullptr
                   : (b_qzeros + (int64_t)expert_id * expert_zeros_stride);

  const int groupsize = size_k / groups;
  const int n_base0 = n_tile + wave_id * 32;
  const int n_base1 = n_base0 + 16;
  const int col0 = n_base0 + lane_lo;
  const int col1 = n_base1 + lane_lo;
  const bool ok0 = (col0 < size_n);
  const bool ok1 = (col1 < size_n);
  const int oct0 = lane_hi * 2;
  const int oct1 = oct0 + 1;

  v8fp32 c_acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
  v8fp32 c_acc1 = {0, 0, 0, 0, 0, 0, 0, 0};

  half2 ch_z0 = {}, ch_y0 = {}, ch_z1 = {}, ch_y1 = {};
  float cf_z0 = 0.0f, cf_y0 = 0.0f, cf_z1 = 0.0f, cf_y1 = 0.0f;
  int cur_g = 0;
  int next_g_k = 0;

  auto dequant_and_wmma = [&](int k_tile, int col, bool ok,
                              const half2& hz, const half2& hy, float fz,
                              float fy, const V16& a_lo, const V16& a_hi,
                              v8fp32& acc) __attribute__((always_inline)) {
    uint32_t my_u[8];
    if (ok) {
      const int qk = k_tile >> 3;
      const uint32_t qa0 = exp_w[(int64_t)(qk + oct0) * size_n + col];
      const uint32_t qa1 = exp_w[(int64_t)(qk + oct1) * size_n + col];
      uint4 d0, d1;
      if constexpr (std::is_same<T, half>::value) {
        d0 = dequant_4bit_8_fp16_u4(qa0, hz, hy);
        d1 = dequant_4bit_8_fp16_u4(qa1, hz, hy);
      } else {
        d0 = dequant_4bit_8_bf16_u4(qa0, fz, fy);
        d1 = dequant_4bit_8_bf16_u4(qa1, fz, fy);
      }
      my_u[0] = d0.x;
      my_u[1] = d0.y;
      my_u[2] = d0.z;
      my_u[3] = d0.w;
      my_u[4] = d1.x;
      my_u[5] = d1.y;
      my_u[6] = d1.z;
      my_u[7] = d1.w;
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) my_u[r] = 0u;
    }
    uint32_t lo_u[8], hi_u[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const uint32_t peer = __shfl_xor(my_u[r], 16);
      lo_u[r] = (lane_hi == 0) ? my_u[r] : peer;
      hi_u[r] = (lane_hi == 0) ? peer : my_u[r];
    }
    V16 b_lo, b_hi;
    __builtin_memcpy(&b_lo, lo_u, sizeof(V16));
    __builtin_memcpy(&b_hi, hi_u, sizeof(V16));
    acc = wmma_mma(a_lo, b_lo, acc);
    acc = wmma_mma(a_hi, b_hi, acc);
  };

  for (int k_tile = 0; k_tile < size_k; k_tile += 32) {
    if (k_tile == next_g_k) {
      const int g = cur_g++;
      next_g_k += groupsize;
      if (ok0) {
        const uint32_t zv0 =
            SYMMETRIC_ZP
                ? 8u
                : (((exp_z[(int64_t)g * (size_n >> 3) + (col0 >> 3)] >>
                     ((col0 & 7) * 4)) &
                    0xFu) +
                   1u);
        const T sc0 = exp_s[(int64_t)g * size_n + col0];
        if constexpr (std::is_same<T, half>::value)
          prep_zero_scale_fp16_precise(zv0, sc0, ch_z0, ch_y0);
        else
          prep_zero_scale_bf16_f32(zv0, sc0, cf_z0, cf_y0);
      }
      if (ok1) {
        const uint32_t zv1 =
            SYMMETRIC_ZP
                ? 8u
                : (((exp_z[(int64_t)g * (size_n >> 3) + (col1 >> 3)] >>
                     ((col1 & 7) * 4)) &
                    0xFu) +
                   1u);
        const T sc1 = exp_s[(int64_t)g * size_n + col1];
        if constexpr (std::is_same<T, half>::value)
          prep_zero_scale_fp16_precise(zv1, sc1, ch_z1, ch_y1);
        else
          prep_zero_scale_bf16_f32(zv1, sc1, cf_z1, cf_y1);
      }
    }

    V16 a_lo, a_hi;
    if (a_row_ptr != nullptr) {
      __builtin_memcpy(&a_lo, a_row_ptr + k_tile, sizeof(V16));
      __builtin_memcpy(&a_hi, a_row_ptr + k_tile + 16, sizeof(V16));
    } else {
      a_lo = zero_v16<V16>();
      a_hi = zero_v16<V16>();
    }

    dequant_and_wmma(k_tile, col0, ok0, ch_z0, ch_y0, cf_z0, cf_y0, a_lo, a_hi,
                     c_acc0);
    dequant_and_wmma(k_tile, col1, ok1, ch_z1, ch_y1, cf_z1, cf_y1, a_lo, a_hi,
                     c_acc1);
  }

  int32_t out_rows[8];
  float row_tw[8];
  preload_epilogue_rows(sorted_token_ids, topk_weights, offset_m_base, lane_hi,
                        size_m, top_k, mul_topk_weight, output_topk, out_rows,
                        row_tw);
  store_wmma_slice<T, MODE>(c_acc0, c_raw, n_base0, size_n, lane_lo, out_rows,
                            row_tw);
  store_wmma_slice<T, MODE>(c_acc1, c_raw, n_base1, size_n, lane_lo, out_rows,
                            row_tw);
}

// ===========================================================================
// Kernel 2: 32M x 64N, 4 waves (128 threads, 2x2 wave grid), K_STEP = 32
//
// Double-buffered LDS b_lds[2][64][40] (10 KB, 80B stride):
//   - All 4 waves dequant 2 K-octets per thread (1 scale load per 16 weights),
//     writing 16 bytes via 1x ds_store_b128 per octet.
//   - m_wave = wave_id >> 1 (0..1 -> M[0..15], M[16..31])
//   - n_wave = wave_id & 1  (0..1 -> N[0..31], N[32..63])
//   - Empty padding waves still participate in dequant + __syncthreads(),
//     and skip A-loads, LDS reads, WMMAs, and epilogue via __ballot.
// ===========================================================================

template <typename T, bool SYMMETRIC_ZP, OutMode MODE>
__global__ void __launch_bounds__(128) moe_gemm_q4_wmma_32x64_4w(
    const T* __restrict__ a, void* __restrict__ c_raw,
    const uint32_t* __restrict__ b_q_weight, const T* __restrict__ b_scales,
    const uint32_t* __restrict__ b_qzeros,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded, const int num_n_tiles,
    const int size_m, const int size_n, const int size_k, const int groups,
    const int top_k, const int64_t expert_weight_stride,
    const int64_t expert_scales_stride, const int64_t expert_zeros_stride,
    const bool mul_topk_weight, const int output_topk) {
  using V16 = typename WmmaNative<T>::v16;

  const int n_block = blockIdx.x % num_n_tiles;
  const int token_block = blockIdx.x / num_n_tiles;
  const int offset_m_base = token_block * 32;

  if (offset_m_base >= num_tokens_post_padded[0]) return;
  const int expert_id = expert_ids[token_block];
  if (expert_id < 0) return;

  const int n_tile = n_block * 64;
  if (n_tile >= size_n) return;

  const int tid = threadIdx.x;   // 0..127
  const int wave_id = tid >> 5;  // 0..3
  const int lane = tid & 31;
  const int lane_lo = lane & 15;
  const int lane_hi = lane >> 4;
  const int m_wave = wave_id >> 1;  // 0..1
  const int n_wave = wave_id & 1;   // 0..1

  const int m_wave_base = offset_m_base + m_wave * 16;
  const int32_t tok_id_a = sorted_token_ids[m_wave_base + lane_lo];
  const int tok_row_a = tok_id_a / top_k;
  const T* a_row_ptr =
      (tok_row_a < size_m) ? (a + (int64_t)tok_row_a * size_k) : nullptr;
  const bool wave_active = (__ballot(a_row_ptr != nullptr) != 0);

  const uint32_t* exp_w =
      b_q_weight + (int64_t)expert_id * expert_weight_stride;
  const T* exp_s = b_scales + (int64_t)expert_id * expert_scales_stride;
  const uint32_t* exp_z =
      SYMMETRIC_ZP ? nullptr
                   : (b_qzeros + (int64_t)expert_id * expert_zeros_stride);

  const int groupsize = size_k / groups;

  // Row stride = 40 elements = 80 bytes (16B aligned, 20 dwords -> 0 bank
  // conflicts across every 8-lane Wave32 ds_load_b128 / ds_store_b128 group).
  __shared__ alignas(16) T b_lds[2][64][40];

  const int dq_n = wave_id * 16 + lane_lo;  // 0..63
  const int dq_an = n_tile + dq_n;
  const bool dq_ok = (dq_an < size_n);
  const int dq_oct0 = lane_hi * 2;
  const int dq_oct1 = dq_oct0 + 1;
  const int dq_kb0 = dq_oct0 * 8;  // 0 or 16
  const int dq_kb1 = dq_kb0 + 8;   // 8 or 24

  half2 ch_z = {}, ch_y = {};
  float cf_z = 0.0f, cf_y = 0.0f;
  int cur_g = 0;
  int next_g_k = 0;

  auto dequant_into = [&](int buf, int k_tile) __attribute__((always_inline)) {
    if (dq_ok) {
      if (k_tile == next_g_k) {
        const int g = cur_g++;
        next_g_k += groupsize;
        const uint32_t zv =
            SYMMETRIC_ZP
                ? 8u
                : (((exp_z[(int64_t)g * (size_n >> 3) + (dq_an >> 3)] >>
                     ((dq_an & 7) * 4)) &
                    0xFu) +
                   1u);
        const T sc = exp_s[(int64_t)g * size_n + dq_an];
        if constexpr (std::is_same<T, half>::value)
          prep_zero_scale_fp16_precise(zv, sc, ch_z, ch_y);
        else
          prep_zero_scale_bf16_f32(zv, sc, cf_z, cf_y);
      }
      const int qk = k_tile >> 3;
      const uint32_t qa0 = exp_w[(int64_t)(qk + dq_oct0) * size_n + dq_an];
      const uint32_t qa1 = exp_w[(int64_t)(qk + dq_oct1) * size_n + dq_an];
      uint4 d0, d1;
      if constexpr (std::is_same<T, half>::value) {
        d0 = dequant_4bit_8_fp16_u4(qa0, ch_z, ch_y);
        d1 = dequant_4bit_8_fp16_u4(qa1, ch_z, ch_y);
      } else {
        d0 = dequant_4bit_8_bf16_u4(qa0, cf_z, cf_y);
        d1 = dequant_4bit_8_bf16_u4(qa1, cf_z, cf_y);
      }
      *reinterpret_cast<uint4*>(&b_lds[buf][dq_n][dq_kb0]) = d0;
      *reinterpret_cast<uint4*>(&b_lds[buf][dq_n][dq_kb1]) = d1;
    } else {
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&b_lds[buf][dq_n][dq_kb0]) = z4;
      *reinterpret_cast<uint4*>(&b_lds[buf][dq_n][dq_kb1]) = z4;
    }
  };

  v8fp32 c_acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
  v8fp32 c_acc1 = {0, 0, 0, 0, 0, 0, 0, 0};

  dequant_into(0, 0);
  __syncthreads();

  int cur_buf = 0;
  const int nb0 = n_wave * 32 + lane_lo;
  const int nb1 = nb0 + 16;

  for (int k_tile = 0; k_tile < size_k; k_tile += 32) {
    const int next_buf = 1 - cur_buf;
    const int k_next = k_tile + 32;
    if (k_next < size_k) {
      dequant_into(next_buf, k_next);
    }

    if (wave_active) {
      V16 a_lo, a_hi;
      if (a_row_ptr != nullptr) {
        __builtin_memcpy(&a_lo, a_row_ptr + k_tile, sizeof(V16));
        __builtin_memcpy(&a_hi, a_row_ptr + k_tile + 16, sizeof(V16));
      } else {
        a_lo = zero_v16<V16>();
        a_hi = zero_v16<V16>();
      }
      V16 b0, b1;
      __builtin_memcpy(&b0, &b_lds[cur_buf][nb0][0], sizeof(V16));
      __builtin_memcpy(&b1, &b_lds[cur_buf][nb1][0], sizeof(V16));
      c_acc0 = wmma_mma(a_lo, b0, c_acc0);
      c_acc1 = wmma_mma(a_lo, b1, c_acc1);

      __builtin_memcpy(&b0, &b_lds[cur_buf][nb0][16], sizeof(V16));
      __builtin_memcpy(&b1, &b_lds[cur_buf][nb1][16], sizeof(V16));
      c_acc0 = wmma_mma(a_hi, b0, c_acc0);
      c_acc1 = wmma_mma(a_hi, b1, c_acc1);
    }

    __syncthreads();
    cur_buf = next_buf;
  }

  if (!wave_active) return;

  int32_t out_rows[8];
  float row_tw[8];
  preload_epilogue_rows(sorted_token_ids, topk_weights, m_wave_base, lane_hi,
                        size_m, top_k, mul_topk_weight, output_topk, out_rows,
                        row_tw);
  const int n_wave_base = n_tile + n_wave * 32;
  store_wmma_slice<T, MODE>(c_acc0, c_raw, n_wave_base + 0, size_n, lane_lo,
                            out_rows, row_tw);
  store_wmma_slice<T, MODE>(c_acc1, c_raw, n_wave_base + 16, size_n, lane_lo,
                            out_rows, row_tw);
}

// ===========================================================================
// Kernel 3: 64M x 64N, 4 waves (128 threads, 4x1 wave grid), K_STEP = 32
//
// Double-buffered LDS b_lds[2][64][40] (10 KB, 0 bank conflicts):
//   - Wave w (0..3) owns M[16w .. 16w+15] x ALL 64N cols (4 accumulators,
//     8 WMMAs per wave per 32-K iter = 32 WMMAs/block per __syncthreads()).
//   - Loads B fragments two at a time (b0, b1) to keep VGPR count low and
//     maximize CU wave occupancy while hiding LDS latency behind WMMAs.
//   - Empty trailing waves in each expert's last block still run dequant +
//     __syncthreads() and skip all A-loads/WMMAs/stores via __ballot.
// ===========================================================================

template <typename T, bool SYMMETRIC_ZP, OutMode MODE>
__global__ void __launch_bounds__(128) moe_gemm_q4_wmma_64x64_4w(
    const T* __restrict__ a, void* __restrict__ c_raw,
    const uint32_t* __restrict__ b_q_weight, const T* __restrict__ b_scales,
    const uint32_t* __restrict__ b_qzeros,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded, const int num_n_tiles,
    const int size_m, const int size_n, const int size_k, const int groups,
    const int top_k, const int64_t expert_weight_stride,
    const int64_t expert_scales_stride, const int64_t expert_zeros_stride,
    const bool mul_topk_weight, const int output_topk) {
  using V16 = typename WmmaNative<T>::v16;

  const int n_block = blockIdx.x % num_n_tiles;
  const int token_block = blockIdx.x / num_n_tiles;
  const int offset_m_base = token_block * 64;

  if (offset_m_base >= num_tokens_post_padded[0]) return;
  const int expert_id = expert_ids[token_block];
  if (expert_id < 0) return;

  const int n_tile = n_block * 64;
  if (n_tile >= size_n) return;

  const int tid = threadIdx.x;   // 0..127
  const int wave_id = tid >> 5;  // 0..3
  const int lane = tid & 31;
  const int lane_lo = lane & 15;
  const int lane_hi = lane >> 4;

  const int m_wave_base = offset_m_base + wave_id * 16;
  const int32_t tok_id_a = sorted_token_ids[m_wave_base + lane_lo];
  const int tok_row_a = tok_id_a / top_k;
  const T* a_row_ptr =
      (tok_row_a < size_m) ? (a + (int64_t)tok_row_a * size_k) : nullptr;
  const bool wave_active = (__ballot(a_row_ptr != nullptr) != 0);

  const uint32_t* exp_w =
      b_q_weight + (int64_t)expert_id * expert_weight_stride;
  const T* exp_s = b_scales + (int64_t)expert_id * expert_scales_stride;
  const uint32_t* exp_z =
      SYMMETRIC_ZP ? nullptr
                   : (b_qzeros + (int64_t)expert_id * expert_zeros_stride);

  const int groupsize = size_k / groups;

  __shared__ alignas(16) T b_lds[2][64][40];

  const int dq_n = wave_id * 16 + lane_lo;  // 0..63
  const int dq_an = n_tile + dq_n;
  const bool dq_ok = (dq_an < size_n);
  const int dq_oct0 = lane_hi * 2;
  const int dq_oct1 = dq_oct0 + 1;
  const int dq_kb0 = dq_oct0 * 8;
  const int dq_kb1 = dq_kb0 + 8;

  half2 ch_z = {}, ch_y = {};
  float cf_z = 0.0f, cf_y = 0.0f;
  int cur_g = 0;
  int next_g_k = 0;

  auto dequant_into = [&](int buf, int k_tile) __attribute__((always_inline)) {
    if (dq_ok) {
      if (k_tile == next_g_k) {
        const int g = cur_g++;
        next_g_k += groupsize;
        const uint32_t zv =
            SYMMETRIC_ZP
                ? 8u
                : (((exp_z[(int64_t)g * (size_n >> 3) + (dq_an >> 3)] >>
                     ((dq_an & 7) * 4)) &
                    0xFu) +
                   1u);
        const T sc = exp_s[(int64_t)g * size_n + dq_an];
        if constexpr (std::is_same<T, half>::value)
          prep_zero_scale_fp16_precise(zv, sc, ch_z, ch_y);
        else
          prep_zero_scale_bf16_f32(zv, sc, cf_z, cf_y);
      }
      const int qk = k_tile >> 3;
      const uint32_t qa0 = exp_w[(int64_t)(qk + dq_oct0) * size_n + dq_an];
      const uint32_t qa1 = exp_w[(int64_t)(qk + dq_oct1) * size_n + dq_an];
      uint4 d0, d1;
      if constexpr (std::is_same<T, half>::value) {
        d0 = dequant_4bit_8_fp16_u4(qa0, ch_z, ch_y);
        d1 = dequant_4bit_8_fp16_u4(qa1, ch_z, ch_y);
      } else {
        d0 = dequant_4bit_8_bf16_u4(qa0, cf_z, cf_y);
        d1 = dequant_4bit_8_bf16_u4(qa1, cf_z, cf_y);
      }
      *reinterpret_cast<uint4*>(&b_lds[buf][dq_n][dq_kb0]) = d0;
      *reinterpret_cast<uint4*>(&b_lds[buf][dq_n][dq_kb1]) = d1;
    } else {
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&b_lds[buf][dq_n][dq_kb0]) = z4;
      *reinterpret_cast<uint4*>(&b_lds[buf][dq_n][dq_kb1]) = z4;
    }
  };

  v8fp32 c_acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
  v8fp32 c_acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
  v8fp32 c_acc2 = {0, 0, 0, 0, 0, 0, 0, 0};
  v8fp32 c_acc3 = {0, 0, 0, 0, 0, 0, 0, 0};

  dequant_into(0, 0);
  __syncthreads();

  int cur_buf = 0;

  for (int k_tile = 0; k_tile < size_k; k_tile += 32) {
    const int next_buf = 1 - cur_buf;
    const int k_next = k_tile + 32;
    if (k_next < size_k) {
      dequant_into(next_buf, k_next);
    }

    if (wave_active) {
      V16 a_lo, a_hi;
      if (a_row_ptr != nullptr) {
        __builtin_memcpy(&a_lo, a_row_ptr + k_tile, sizeof(V16));
        __builtin_memcpy(&a_hi, a_row_ptr + k_tile + 16, sizeof(V16));
      } else {
        a_lo = zero_v16<V16>();
        a_hi = zero_v16<V16>();
      }

      V16 b0, b1;
      // Lower K half [0..15]: 4 WMMAs (2 B-frags live at a time).
      __builtin_memcpy(&b0, &b_lds[cur_buf][lane_lo + 0][0], sizeof(V16));
      __builtin_memcpy(&b1, &b_lds[cur_buf][lane_lo + 16][0], sizeof(V16));
      c_acc0 = wmma_mma(a_lo, b0, c_acc0);
      c_acc1 = wmma_mma(a_lo, b1, c_acc1);

      __builtin_memcpy(&b0, &b_lds[cur_buf][lane_lo + 32][0], sizeof(V16));
      __builtin_memcpy(&b1, &b_lds[cur_buf][lane_lo + 48][0], sizeof(V16));
      c_acc2 = wmma_mma(a_lo, b0, c_acc2);
      c_acc3 = wmma_mma(a_lo, b1, c_acc3);

      // Upper K half [16..31]: 4 WMMAs.
      __builtin_memcpy(&b0, &b_lds[cur_buf][lane_lo + 0][16], sizeof(V16));
      __builtin_memcpy(&b1, &b_lds[cur_buf][lane_lo + 16][16], sizeof(V16));
      c_acc0 = wmma_mma(a_hi, b0, c_acc0);
      c_acc1 = wmma_mma(a_hi, b1, c_acc1);

      __builtin_memcpy(&b0, &b_lds[cur_buf][lane_lo + 32][16], sizeof(V16));
      __builtin_memcpy(&b1, &b_lds[cur_buf][lane_lo + 48][16], sizeof(V16));
      c_acc2 = wmma_mma(a_hi, b0, c_acc2);
      c_acc3 = wmma_mma(a_hi, b1, c_acc3);
    }

    __syncthreads();
    cur_buf = next_buf;
  }

  if (!wave_active) return;

  int32_t out_rows[8];
  float row_tw[8];
  preload_epilogue_rows(sorted_token_ids, topk_weights, m_wave_base, lane_hi,
                        size_m, top_k, mul_topk_weight, output_topk, out_rows,
                        row_tw);
  store_wmma_slice<T, MODE>(c_acc0, c_raw, n_tile + 0, size_n, lane_lo,
                            out_rows, row_tw);
  store_wmma_slice<T, MODE>(c_acc1, c_raw, n_tile + 16, size_n, lane_lo,
                            out_rows, row_tw);
  store_wmma_slice<T, MODE>(c_acc2, c_raw, n_tile + 32, size_n, lane_lo,
                            out_rows, row_tw);
  store_wmma_slice<T, MODE>(c_acc3, c_raw, n_tile + 48, size_n, lane_lo,
                            out_rows, row_tw);
}

#else  // non-RDNA3 device pass: empty stubs for symbol parity

template <typename T, bool SYMMETRIC_ZP, OutMode MODE>
__global__ void moe_gemm_q4_wmma_16x64_2w(
    const T*, void*, const uint32_t*, const T*, const uint32_t*, const float*,
    const int32_t*, const int32_t*, const int32_t*, const int, const int,
    const int, const int, const int, const int, const int64_t, const int64_t,
    const int64_t, const bool, const int) {}

template <typename T, bool SYMMETRIC_ZP, OutMode MODE>
__global__ void moe_gemm_q4_wmma_32x64_4w(
    const T*, void*, const uint32_t*, const T*, const uint32_t*, const float*,
    const int32_t*, const int32_t*, const int32_t*, const int, const int,
    const int, const int, const int, const int, const int64_t, const int64_t,
    const int64_t, const bool, const int) {}

template <typename T, bool SYMMETRIC_ZP, OutMode MODE>
__global__ void moe_gemm_q4_wmma_64x64_4w(
    const T*, void*, const uint32_t*, const T*, const uint32_t*, const float*,
    const int32_t*, const int32_t*, const int32_t*, const int, const int,
    const int, const int, const int, const int, const int64_t, const int64_t,
    const int64_t, const bool, const int) {}

#endif  // __HIP__RDNA3__ || !__HIP_DEVICE_COMPILE__

// ---------------------------------------------------------------------------
// Dispatch helpers
// ---------------------------------------------------------------------------

template <typename T, bool SYMMETRIC_ZP, OutMode MODE>
void launch_moe_wmma(
    const T* a, void* c_raw, const uint32_t* b_q_weight, const T* b_scales,
    const uint32_t* b_qzeros, const float* topk_weights,
    const int32_t* sorted_token_ids, const int32_t* expert_ids,
    const int32_t* num_tokens_post_padded, int num_token_blocks, int size_m,
    int size_n, int size_k, int groups, int top_k, int block_size_m,
    int64_t expert_weight_stride, int64_t expert_scales_stride,
    int64_t expert_zeros_stride, bool mul_topk_weight, int output_topk,
    cudaStream_t stream) {
  const int num_n_tiles = (size_n + 63) / 64;
  const int total_blocks = num_token_blocks * num_n_tiles;
  if (total_blocks <= 0) return;

  dim3 grid(total_blocks);
  switch (block_size_m) {
    case 16:
      moe_gemm_q4_wmma_16x64_2w<T, SYMMETRIC_ZP, MODE>
          <<<grid, dim3(64), 0, stream>>>(
              a, c_raw, b_q_weight, b_scales, b_qzeros, topk_weights,
              sorted_token_ids, expert_ids, num_tokens_post_padded, num_n_tiles,
              size_m, size_n, size_k, groups, top_k, expert_weight_stride,
              expert_scales_stride, expert_zeros_stride, mul_topk_weight,
              output_topk);
      break;
    case 32:
      moe_gemm_q4_wmma_32x64_4w<T, SYMMETRIC_ZP, MODE>
          <<<grid, dim3(128), 0, stream>>>(
              a, c_raw, b_q_weight, b_scales, b_qzeros, topk_weights,
              sorted_token_ids, expert_ids, num_tokens_post_padded, num_n_tiles,
              size_m, size_n, size_k, groups, top_k, expert_weight_stride,
              expert_scales_stride, expert_zeros_stride, mul_topk_weight,
              output_topk);
      break;
    case 64:
      moe_gemm_q4_wmma_64x64_4w<T, SYMMETRIC_ZP, MODE>
          <<<grid, dim3(128), 0, stream>>>(
              a, c_raw, b_q_weight, b_scales, b_qzeros, topk_weights,
              sorted_token_ids, expert_ids, num_tokens_post_padded, num_n_tiles,
              size_m, size_n, size_k, groups, top_k, expert_weight_stride,
              expert_scales_stride, expert_zeros_stride, mul_topk_weight,
              output_topk);
      break;
    default:
      TORCH_CHECK(false,
                  "moe_gptq_gemm_rdna3_wmma: block_size_m must be 16, 32, or "
                  "64, got ",
                  block_size_m);
  }
}

template <typename T, bool SYMMETRIC_ZP>
void dispatch_moe_wmma_mode(
    const T* a, void* c_raw, OutMode mode, const uint32_t* b_q_weight,
    const T* b_scales, const uint32_t* b_qzeros, const float* topk_weights,
    const int32_t* sorted_token_ids, const int32_t* expert_ids,
    const int32_t* num_tokens_post_padded, int num_token_blocks, int size_m,
    int size_n, int size_k, int groups, int top_k, int block_size_m,
    int64_t expert_weight_stride, int64_t expert_scales_stride,
    int64_t expert_zeros_stride, bool mul_topk_weight, int output_topk,
    cudaStream_t stream) {
  switch (mode) {
    case OutMode::kDirect:
      launch_moe_wmma<T, SYMMETRIC_ZP, OutMode::kDirect>(
          a, c_raw, b_q_weight, b_scales, b_qzeros, topk_weights,
          sorted_token_ids, expert_ids, num_tokens_post_padded,
          num_token_blocks, size_m, size_n, size_k, groups, top_k, block_size_m,
          expert_weight_stride, expert_scales_stride, expert_zeros_stride,
          mul_topk_weight, output_topk, stream);
      break;
    case OutMode::kAtomicF32:
      launch_moe_wmma<T, SYMMETRIC_ZP, OutMode::kAtomicF32>(
          a, c_raw, b_q_weight, b_scales, b_qzeros, topk_weights,
          sorted_token_ids, expert_ids, num_tokens_post_padded,
          num_token_blocks, size_m, size_n, size_k, groups, top_k, block_size_m,
          expert_weight_stride, expert_scales_stride, expert_zeros_stride,
          mul_topk_weight, output_topk, stream);
      break;
    case OutMode::kAtomicPk:
      launch_moe_wmma<T, SYMMETRIC_ZP, OutMode::kAtomicPk>(
          a, c_raw, b_q_weight, b_scales, b_qzeros, topk_weights,
          sorted_token_ids, expert_ids, num_tokens_post_padded,
          num_token_blocks, size_m, size_n, size_k, groups, top_k, block_size_m,
          expert_weight_stride, expert_scales_stride, expert_zeros_stride,
          mul_topk_weight, output_topk, stream);
      break;
  }
}

template <typename T>
void dispatch_moe_wmma_zp(
    const T* a, void* c_raw, OutMode mode, bool symmetric_zp,
    const uint32_t* b_q_weight, const T* b_scales, const uint32_t* b_qzeros,
    const float* topk_weights, const int32_t* sorted_token_ids,
    const int32_t* expert_ids, const int32_t* num_tokens_post_padded,
    int num_token_blocks, int size_m, int size_n, int size_k, int groups,
    int top_k, int block_size_m, int64_t expert_weight_stride,
    int64_t expert_scales_stride, int64_t expert_zeros_stride,
    bool mul_topk_weight, int output_topk, cudaStream_t stream) {
  if (symmetric_zp) {
    dispatch_moe_wmma_mode<T, true>(
        a, c_raw, mode, b_q_weight, b_scales, nullptr, topk_weights,
        sorted_token_ids, expert_ids, num_tokens_post_padded, num_token_blocks,
        size_m, size_n, size_k, groups, top_k, block_size_m,
        expert_weight_stride, expert_scales_stride, 0, mul_topk_weight,
        output_topk, stream);
  } else {
    dispatch_moe_wmma_mode<T, false>(
        a, c_raw, mode, b_q_weight, b_scales, b_qzeros, topk_weights,
        sorted_token_ids, expert_ids, num_tokens_post_padded, num_token_blocks,
        size_m, size_n, size_k, groups, top_k, block_size_m,
        expert_weight_stride, expert_scales_stride, expert_zeros_stride,
        mul_topk_weight, output_topk, stream);
  }
}

}  // namespace moe_gptq_rdna3_wmma
}  // namespace vllm

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

void moe_gptq_gemm_rdna3_wmma(
    torch::Tensor a, torch::Tensor c, torch::Tensor b_q_weight,
    torch::Tensor b_scales, torch::Tensor b_qzeros, torch::Tensor topk_weights,
    torch::Tensor sorted_token_ids, torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_padded, int64_t top_k, int64_t block_size_m,
    bool mul_topk_weight, int64_t output_topk) {
  TORCH_CHECK(a.is_cuda() && c.is_cuda() && b_q_weight.is_cuda() &&
                  b_scales.is_cuda(),
              "moe_gptq_gemm_rdna3_wmma: tensors must be on GPU");
  TORCH_CHECK(a.is_contiguous() && c.is_contiguous() &&
                  b_q_weight.is_contiguous() && b_scales.is_contiguous(),
              "moe_gptq_gemm_rdna3_wmma: tensors must be contiguous");
  TORCH_CHECK(a.dim() == 2 && c.dim() == 2, "a and c must be 2D");
  TORCH_CHECK(b_q_weight.dim() == 3, "b_q_weight must be 3D [E, K/8, N]");
  TORCH_CHECK(b_scales.dim() == 3, "b_scales must be 3D [E, groups, N]");
  TORCH_CHECK(
      a.scalar_type() == torch::kHalf || a.scalar_type() == torch::kBFloat16,
      "a must be half or bfloat16");
  TORCH_CHECK(a.scalar_type() == b_scales.scalar_type(),
              "b_scales dtype must match a");

  const bool symmetric_zp = (b_qzeros.numel() == 0);
  if (!symmetric_zp) {
    TORCH_CHECK(b_qzeros.is_cuda() && b_qzeros.is_contiguous(),
                "b_qzeros must be contiguous GPU tensor");
    TORCH_CHECK(b_qzeros.dim() == 3, "b_qzeros must be 3D [E, groups, N/8]");
  }

  using vllm::moe_gptq_rdna3_wmma::OutMode;
  OutMode mode;
  if (output_topk == 0) {
    TORCH_CHECK(c.scalar_type() == a.scalar_type(),
                "output_topk==0 requires c dtype == a dtype");
    mode = OutMode::kDirect;
  } else if (c.scalar_type() == torch::kFloat) {
    mode = OutMode::kAtomicF32;
  } else {
    TORCH_CHECK(c.scalar_type() == a.scalar_type(),
                "output_topk>0 requires c dtype == a dtype or float32");
    mode = OutMode::kAtomicPk;
  }

  const int size_m = (int)a.size(0);
  const int size_k = (int)a.size(1);
  const int size_n = (int)b_q_weight.size(2);
  const int groups = (int)b_scales.size(1);

  TORCH_CHECK(b_q_weight.size(1) * 8 == size_k,
              "b_q_weight dim 1 must be K/8");
  TORCH_CHECK(c.size(1) == size_n, "c dim 1 must match N");
  TORCH_CHECK(size_n % 16 == 0, "WMMA MoE requires N % 16 == 0, got ", size_n);
  TORCH_CHECK(size_k % 32 == 0, "WMMA MoE requires K % 32 == 0, got ", size_k);
  TORCH_CHECK(groups > 0 && size_k % (groups * 32) == 0,
              "group_size must be a positive multiple of 32, got K=", size_k,
              " groups=", groups);
  TORCH_CHECK(sorted_token_ids.size(0) % block_size_m == 0,
              "sorted_token_ids length must be divisible by block_size_m "
              "(pass pad_sorted_ids=True to moe_align_block_size)");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(a));
  auto stream = at::cuda::getCurrentCUDAStream();

  const int64_t expert_weight_stride = b_q_weight.size(1) * b_q_weight.size(2);
  const int64_t expert_scales_stride = b_scales.size(1) * b_scales.size(2);
  const int64_t expert_zeros_stride =
      symmetric_zp ? 0 : (b_qzeros.size(1) * b_qzeros.size(2));
  const int num_token_blocks = (int)(sorted_token_ids.size(0) / block_size_m);
  const float* topk_w_ptr =
      (topk_weights.numel() > 0) ? topk_weights.data_ptr<float>() : nullptr;
  const uint32_t* qz_ptr =
      symmetric_zp ? nullptr : (const uint32_t*)b_qzeros.data_ptr<int32_t>();

  if (a.scalar_type() == torch::kHalf) {
    vllm::moe_gptq_rdna3_wmma::dispatch_moe_wmma_zp<half>(
        (const half*)a.data_ptr(), c.data_ptr(), mode, symmetric_zp,
        (const uint32_t*)b_q_weight.data_ptr<int32_t>(),
        (const half*)b_scales.data_ptr(), qz_ptr, topk_w_ptr,
        sorted_token_ids.data_ptr<int32_t>(), expert_ids.data_ptr<int32_t>(),
        num_tokens_post_padded.data_ptr<int32_t>(), num_token_blocks, size_m,
        size_n, size_k, groups, (int)top_k, (int)block_size_m,
        expert_weight_stride, expert_scales_stride, expert_zeros_stride,
        mul_topk_weight, (int)output_topk, stream);
  } else {
    using vllm::moe_gptq_rdna3_wmma::bf16_t;
    vllm::moe_gptq_rdna3_wmma::dispatch_moe_wmma_zp<bf16_t>(
        (const bf16_t*)a.data_ptr(), c.data_ptr(), mode, symmetric_zp,
        (const uint32_t*)b_q_weight.data_ptr<int32_t>(),
        (const bf16_t*)b_scales.data_ptr(), qz_ptr, topk_w_ptr,
        sorted_token_ids.data_ptr<int32_t>(), expert_ids.data_ptr<int32_t>(),
        num_tokens_post_padded.data_ptr<int32_t>(), num_token_blocks, size_m,
        size_n, size_k, groups, (int)top_k, (int)block_size_m,
        expert_weight_stride, expert_scales_stride, expert_zeros_stride,
        mul_topk_weight, (int)output_topk, stream);
  }
}
