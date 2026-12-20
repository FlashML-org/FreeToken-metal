// PairCodeBlockLoader: MLX v0.32.3's QuantizedBlockLoader (mlx/backend/metal/kernels/quantized.h
// 571-697, Copyright (c) 2023-2024 Apple Inc., MIT License) for reduction_dim = 1 with a code
// index in place of the scales and biases pointers (affine_pair_codes.h), shared by the
// simdgroup and NAX pair-code kernels. Include it after quantized.h or quantized_nax.h, whose
// dequantize it calls.
#pragma once

#include "moe/affine/affine_pair_codes.h"

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short tgp_size,
    short group_size,
    short bits,
    short code_bits>
struct PairCodeBlockLoader {
  static_assert(BCOLS <= group_size, "The group size should be larger than the columns");
  static_assert(group_size % BCOLS == 0, "The group size should be divisible by the columns");
  static_assert(
      bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8,
      "Template undefined for bits not in {2, 3, 4, 5, 6, 8}");

  MLX_MTL_CONST short pack_factor = get_pack_factor<bits, 8>();
  MLX_MTL_CONST short bytes_per_pack = get_bytes_per_pack<bits>();
  MLX_MTL_CONST short BCOLS_PACKED = BCOLS / pack_factor;
  MLX_MTL_CONST short n_reads =
      (BCOLS_PACKED * BROWS < tgp_size) ? 1 : (BCOLS_PACKED * BROWS) / tgp_size;
  MLX_MTL_CONST short group_steps = group_size / BCOLS;

  static_assert(
      group_size % (n_reads * pack_factor) == 0,
      "The group size must be a multiple of the columns read per thread.");

  const int src_ld;
  const int tile_stride;
  short group_step_cnt;

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;
  // Not in MLX: the expert's codes, the pair table, this thread's row's current code and its
  // scale and bias, looked up on the group's first tile.
  const device uint32_t* codes;
  const device T* pairs;
  uint code;
  T scale;
  T bias;

  PairCodeBlockLoader(
      const device uint8_t* src_,
      const device uint32_t* codes_,
      uint first_code,
      const device T* pairs_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]]) thread
      : src_ld(src_ld_),
        tile_stride(BCOLS_PACKED* bytes_per_pack),
        group_step_cnt(0),
        thread_idx(simd_group_id * 32 + simd_lane_id),
        bi(n_reads* thread_idx / BCOLS_PACKED),
        bj((n_reads * thread_idx) % BCOLS_PACKED),
        dst(dst_ + bi * dst_ld + bj * pack_factor),
        src(src_ + bi * src_ld * bytes_per_pack / pack_factor + bj * bytes_per_pack),
        codes(codes_),
        pairs(pairs_),
        code(first_code + bi * src_ld / group_size) {}

  void look_up_pair() thread {
    if (group_step_cnt == 0) {
      const uint pair = pair_code<code_bits>(codes, code);
      scale = pairs[2 * pair];
      bias = pairs[2 * pair + 1];
    }
  }

  void load_unsafe() thread {
    if (BCOLS_PACKED * BROWS < tgp_size && bi >= BROWS) {
      return;
    }

    look_up_pair();
    for (int i = 0; i < n_reads; i++) {
      dequantize<T, pack_factor, bits>(
          src + i * bytes_per_pack, scale, bias, dst + i * pack_factor);
    }
  }

  void load_safe(short2 src_tile_dim) thread {
    if (BCOLS_PACKED * BROWS < tgp_size && bi >= BROWS) {
      return;
    }

    if (bi >= src_tile_dim.y) {
      for (int i = 0; i < n_reads * pack_factor; i++) {
        dst[i] = T(0);
      }
      return;
    }

    look_up_pair();
    for (int i = 0; i < n_reads; i++) {
      dequantize<T, pack_factor, bits>(
          (device uint8_t*)(src + i * bytes_per_pack), scale, bias, dst + i * pack_factor);
    }
  }

  void next() thread {
    src += tile_stride;
    if (group_steps > 1) {
      group_step_cnt++;
      if (group_step_cnt == group_steps) {
        group_step_cnt = 0;
        code++;
      }
    } else {
      code++;
    }
  }
};
