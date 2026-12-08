// mha_decode: paged flash-decode, one query token per request over the paged K/V pool.
// The {{...}} tokens are substituted per configuration before compilation.
// The grid holds P partitions per (request, kv head); a request of seq_len keys uses the
// first request_partitions(seq_len) of them, so a grid fixed at the longest context (a
// replayed graph) costs a short request only the partitions it would get on its own.
// mha_decode_partials, grid (32 * NSG * P, HKV * HG, B): a threadgroup streams one kv
// head's keys of one partition once for GH = G / HG of its G = Hq / Hkv query heads
// (HG > 1 trades re-reading the keys for fewer registers per lane at a wide head);
// each simdgroup takes a contiguous slice and keeps an online softmax per query head
// whose accumulator is the running weighted mean of V (bounded by max |v|, so a half
// accumulator cannot overflow); the slices merge through threadgroup memory and
// simdgroup 0 writes the partition's unnormalized [GH, D] accumulator and its (max,
// sum) in the log2 domain.
// mha_decode_merge, grid (32 * G, HKV, B): one simdgroup per (request, query head) merges
// the request's partials by log-sum-exp. With SINKS each query head's learned logit (buffer 5,
// [HKV * G], or [B, HKV * G] with SINKS == 2, unscaled) joins the softmax's denominator only.
// With REL_BIAS a key at distance d = seq_len - 1 - t from the query adds the query head's
// bias[d] to its logit, unscaled, for d below the table's extent.
// With KV_INT8 the pools hold int8 codes and buffer 11 each vector's (K, V) scales. A simdgroup
// then takes 32 keys at a time: each lane scores its own key against the staged queries, so a
// head's 32 scores meet in one softmax update, and the lanes then split the head dim over the
// block's values, scaled as they are loaded. Twice the arithmetic per byte makes the per-key
// loop compute-bound on codes (35-49% of the M4 Pro's memory bandwidth at 128k keys, against
// 56-60% in blocks).
#include <metal_stdlib>
using namespace metal;

#define D {{D}}
#define G {{G}}
#define HKV {{HKV}}
#define BS {{BS}}
#define NSG {{NSG}}
#define HG {{HG}}
#define GH (G / HG)
#define PARTITION_TOKENS {{PARTITION_TOKENS}}
#define MIN_PARTITION_TOKENS {{MIN_PARTITION_TOKENS}}
#define MAX_PARTITIONS {{MAX_PARTITIONS}}
#define MIN_THREADGROUPS {{MIN_THREADGROUPS}}
#define SINKS {{SINKS}}
#define REL_BIAS {{REL_BIAS}}
#define KV_INT8 {{KV_INT8}}
#define LPD (D / 32)
#define VW (LPD % 4 == 0 ? 4 : 2)
#define NV (LPD / VW)
typedef {{T}} T;
typedef {{ACC_T}} AccT;
typedef {{STAGE_T}} StageT;
using InVec = vec<T, VW>;
using FloatVec = vec<float, VW>;
using AccVec = vec<AccT, VW>;
#if KV_INT8
typedef char KvT;
using CodeVec = vec<char, VW>;
#define KV_SCALE_ARG , device const float* kv_scale [[buffer(11)]]
// Partitions and simdgroup slices are whole blocks, so only a request's last block runs short.
#define SLICE_KEYS 32

// Codes as floats, exact: code + 128 goes into the mantissa of 2^23. An int to float
// conversion of a char vector runs several times slower.
inline FloatVec code_values(CodeVec codes) {
  const vec<uint, VW> biased = vec<uint, VW>(as_type<vec<uchar, VW>>(codes)) ^ 0x80u;
  return as_type<FloatVec>(biased | 0x4B000000u) - 8388736.0f;
}
#else
typedef T KvT;
#define KV_SCALE_ARG
#define SLICE_KEYS 1
#endif

// The host's partition count (kernel/attention/mha/mha_decode.py) for max_seqlen_k = seq_len, capped at
// the grid's.
inline uint request_partitions(uint seq_len, uint batch_size, uint grid_partitions) {
  uint partitions =
      clamp((seq_len + PARTITION_TOKENS - 1) / PARTITION_TOKENS, 1u, (uint)MAX_PARTITIONS);
  const uint min_partition_limit = (seq_len + MIN_PARTITION_TOKENS - 1) / MIN_PARTITION_TOKENS;
  while (batch_size * HKV * HG * partitions < MIN_THREADGROUPS &&
         partitions < min_partition_limit) {
    partitions *= 2;
  }
  return min(partitions, grid_partitions);
}

// Buffers: 0 q [B, HKV * G, D], 1 k_cache / 2 v_cache [num_pages * BS, HKV, D],
// 3 page_table [B, max_pages] int32, 4 seq_lens [B] int32, 5 part_acc [B, HKV, P, G, D]
// fp32, 6 part_ml [B, HKV, P, G, 2] fp32, 7 max_pages, 8 scale * log2(e), with REL_BIAS
// 9 rel_bias [B, HKV * G, extent] fp32 and 10 extent, with KV_INT8 11 kv_scale
// [num_pages * BS, HKV, 2] fp32 (the pools then int8).
#if REL_BIAS
#define REL_BIAS_ARGS \
  device const float* rel_bias [[buffer(9)]], constant const int& rel_extent [[buffer(10)]],
#else
#define REL_BIAS_ARGS
#endif
[[kernel, max_total_threads_per_threadgroup(NSG * 32)]] void mha_decode_partials(
    device const T* q [[buffer(0)]],
    device const KvT* k_cache [[buffer(1)]],
    device const KvT* v_cache [[buffer(2)]],
    device const int* page_table [[buffer(3)]],
    device const int* seq_lens [[buffer(4)]],
    device float* part_acc [[buffer(5)]],
    device float* part_ml [[buffer(6)]],
    constant const int& max_pages [[buffer(7)]],
    constant const float& scale_log2e [[buffer(8)]] KV_SCALE_ARG,
    REL_BIAS_ARGS
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tptg [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint partition = tgpig.x;
  const uint kv_head = tgpig.y / HG;
  const uint head0 = tgpig.y % HG * GH;
  const uint b = tgpig.z;
  const uint seq_len = seq_lens[b];
  const uint num_partitions = request_partitions(seq_len, tptg.z, tptg.x);
  if (partition >= num_partitions) {
    return;
  }
  const size_t part_row = ((size_t)b * HKV + kv_head) * tptg.x + partition;
  const uint per_part =
      ((seq_len + num_partitions - 1) / num_partitions + SLICE_KEYS - 1) / SLICE_KEYS * SLICE_KEYS;
  const uint t0 = partition * per_part;
  const uint t1 = min(seq_len, t0 + per_part);
  if (t0 >= t1) {
    if (sg == 0 && lane == 0) {
      for (int g = 0; g < GH; ++g) {
        part_ml[(part_row * G + head0 + g) * 2] = -INFINITY;
        part_ml[(part_row * G + head0 + g) * 2 + 1] = 0.0f;
      }
    }
    return;
  }
  const uint per_sg = ((t1 - t0 + NSG - 1) / NSG + SLICE_KEYS - 1) / SLICE_KEYS * SLICE_KEYS;
  const uint s0 = t0 + sg * per_sg;
  const uint s1 = min(t1, s0 + per_sg);

  threadgroup T q_tg[GH * D];
  for (uint i = sg * 32 + lane; i < GH * D; i += NSG * 32) {
    q_tg[i] = q[(((size_t)b * HKV + kv_head) * G + head0) * D + i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float m_g[GH], l_g[GH];
  AccVec acc[GH][NV];
  for (int g = 0; g < GH; ++g) {
    m_g[g] = -INFINITY;
    l_g[g] = 0.0f;
    for (int d = 0; d < NV; ++d) acc[g][d] = AccVec(0);
  }

  const uint lane_off = lane * LPD;
#if KV_INT8
  const device int* page_row = page_table + (size_t)b * max_pages;
  for (uint t = s0; t < s1; t += 32) {
    // The lanes past the slice's last key repeat it, masked.
    const uint own = min(t + lane, s1 - 1);
    const size_t own_row = ((size_t)page_row[own / BS] * BS + own % BS) * HKV + kv_head;
    const float2 own_scale = *(const device packed_float2*)(kv_scale + own_row * 2);
    const device CodeVec* k_vec = (const device CodeVec*)(k_cache + own_row * D);
    float w[GH];
    for (int g = 0; g < GH; ++g) w[g] = 0.0f;
    for (int i = 0; i < D / VW; ++i) {
      const FloatVec k = code_values(k_vec[i]);
      for (int g = 0; g < GH; ++g) {
        w[g] += dot(k, FloatVec(((const threadgroup InVec*)(q_tg + g * D))[i]));
      }
    }
#if REL_BIAS
    const uint distance = seq_len - 1 - own;
    const size_t bias_row = (((size_t)b * HKV + kv_head) * G + head0) * rel_extent + distance;
#endif
    for (int g = 0; g < GH; ++g) {
      float score = t + lane < s1 ? w[g] * (scale_log2e * own_scale.x) : -INFINITY;
#if REL_BIAS
      if (distance < (uint)rel_extent) {
        score += rel_bias[bias_row + (size_t)g * rel_extent] * M_LOG2E_F;
      }
#endif
      const float m_new = max(m_g[g], simd_max(score));
      const float corr = fast::exp2(m_g[g] - m_new);
      const float p = fast::exp2(score - m_new);
      const float l_new = l_g[g] * corr + simd_sum(p);
      const float inv_l = fast::divide(1.0f, l_new);
      const AccT keep = (AccT)(l_g[g] * corr * inv_l);
      for (int d = 0; d < NV; ++d) acc[g][d] *= keep;
      w[g] = p * inv_l;
      l_g[g] = l_new;
      m_g[g] = m_new;
    }
    const uint count = min(32u, s1 - t);
    for (uint j = 0; j < count; ++j) {
      const uint key = t + j;
      const size_t row = ((size_t)page_row[key / BS] * BS + key % BS) * HKV + kv_head;
      const device CodeVec* v_vec = (const device CodeVec*)(v_cache + row * D + lane_off);
      const float v_scale = simd_broadcast(own_scale.y, (ushort)j);
      AccVec v[NV];
      for (int d = 0; d < NV; ++d) v[d] = AccVec(code_values(v_vec[d]) * v_scale);
      for (int g = 0; g < GH; ++g) {
        const AccT take = (AccT)simd_broadcast(w[g], (ushort)j);
        for (int d = 0; d < NV; ++d) acc[g][d] += take * v[d];
      }
    }
  }
#else
  for (uint t = s0; t < s1; ++t) {
    const uint page = page_table[(size_t)b * max_pages + t / BS];
    const size_t base = (((size_t)page * BS + t % BS) * HKV + kv_head) * D + lane_off;
    const device InVec* k_vec = (const device InVec*)(k_cache + base);
    FloatVec kv[NV];
    for (int d = 0; d < NV; ++d) kv[d] = FloatVec(k_vec[d]);
    float w[GH];
    for (int g = 0; g < GH; ++g) {
      const threadgroup InVec* q_vec = (const threadgroup InVec*)(q_tg + g * D + lane_off);
      FloatVec dot = kv[0] * FloatVec(q_vec[0]);
      for (int d = 1; d < NV; ++d) dot += kv[d] * FloatVec(q_vec[d]);
      float partial = 0.0f;
      for (int j = 0; j < VW; ++j) partial += dot[j];
      w[g] = simd_sum(partial) * scale_log2e;
    }
#if REL_BIAS
    const uint distance = seq_len - 1 - t;
    if (distance < (uint)rel_extent) {
      const size_t bias_row = (((size_t)b * HKV + kv_head) * G + head0) * rel_extent + distance;
      for (int g = 0; g < GH; ++g) w[g] += rel_bias[bias_row + (size_t)g * rel_extent] * M_LOG2E_F;
    }
#endif
    const device InVec* v_vec = (const device InVec*)(v_cache + base);
    for (int d = 0; d < NV; ++d) kv[d] = FloatVec(v_vec[d]);
    for (int g = 0; g < GH; ++g) {
      const float m_new = max(m_g[g], w[g]);
      const float corr = fast::exp2(m_g[g] - m_new);
      const float p = fast::exp2(w[g] - m_new);
      const float l_new = l_g[g] * corr + p;
      const float inv_l = fast::divide(1.0f, l_new);
      const AccT keep = (AccT)(l_g[g] * corr * inv_l);
      const AccT take = (AccT)(p * inv_l);
      for (int d = 0; d < NV; ++d) acc[g][d] = acc[g][d] * keep + take * AccVec(kv[d]);
      l_g[g] = l_new;
      m_g[g] = m_new;
    }
  }
#endif

  if (NSG == 1) {
    // One simdgroup has nothing to merge: its accumulator is the partition's.
    for (int g = 0; g < GH; ++g) {
      const size_t out_off = (part_row * G + head0 + g) * D + lane_off;
      for (int d = 0; d < NV; ++d)
        for (int j = 0; j < VW; ++j) part_acc[out_off + d * VW + j] = (float)acc[g][d][j] * l_g[g];
      if (lane == 0) {
        part_ml[(part_row * G + head0 + g) * 2] = m_g[g];
        part_ml[(part_row * G + head0 + g) * 2 + 1] = l_g[g];
      }
    }
    return;
  }
  threadgroup float tg_ml[NSG * GH * 2];
  threadgroup StageT tg_acc[NSG > 1 ? NSG * GH * D : 1];
  for (int g = 0; g < GH; ++g) {
    if (lane == 0) {
      tg_ml[(sg * GH + g) * 2] = m_g[g];
      tg_ml[(sg * GH + g) * 2 + 1] = l_g[g];
    }
    for (int d = 0; d < NV; ++d)
      for (int j = 0; j < VW; ++j)
        tg_acc[(sg * GH + g) * D + lane_off + d * VW + j] = (StageT)acc[g][d][j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0) {
    for (int g = 0; g < GH; ++g) {
      float m_max = -INFINITY;
      for (int s = 0; s < NSG; ++s) m_max = max(m_max, tg_ml[(s * GH + g) * 2]);
      float l_sum = 0.0f, weight[NSG];
      for (int s = 0; s < NSG; ++s) {
        const float m_s = tg_ml[(s * GH + g) * 2];
        weight[s] =
            (m_s == -INFINITY) ? 0.0f : fast::exp2(m_s - m_max) * tg_ml[(s * GH + g) * 2 + 1];
        l_sum += weight[s];
      }
      const size_t out_off = (part_row * G + head0 + g) * D + lane_off;
      for (int i = 0; i < LPD; ++i) {
        float o = 0.0f;
        for (int s = 0; s < NSG; ++s) o += (float)tg_acc[(s * GH + g) * D + lane_off + i] * weight[s];
        part_acc[out_off + i] = o;
      }
      if (lane == 0) {
        part_ml[(part_row * G + head0 + g) * 2] = m_max;
        part_ml[(part_row * G + head0 + g) * 2 + 1] = l_sum;
      }
    }
  }
}

// Buffers: 0 part_acc, 1 part_ml (as above), 2 seq_lens, 3 out [B, HKV * G, D],
// 4 the grid's partition count P, 5 sinks [HKV * G] (SINKS only).
#if SINKS
#define SINKS_ARG , device const T* sinks [[buffer(5)]]
#else
#define SINKS_ARG
#endif
[[kernel]] void mha_decode_merge(
    device const float* part_acc [[buffer(0)]],
    device const float* part_ml [[buffer(1)]],
    device const int* seq_lens [[buffer(2)]],
    device T* out [[buffer(3)]],
    constant const int& grid_partitions [[buffer(4)]] SINKS_ARG,
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tptg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint g = tgpig.x;
  const uint kv_head = tgpig.y;
  const uint b = tgpig.z;
  const uint num_partitions = request_partitions(seq_lens[b], tptg.z, grid_partitions);
  const uint lane_off = lane * LPD;
  const size_t head_row = (size_t)b * HKV + kv_head;

  float m_max = -INFINITY;
  for (uint p = 0; p < num_partitions; ++p)
    m_max = max(m_max, part_ml[((head_row * grid_partitions + p) * G + g) * 2]);
#if SINKS
#if SINKS == 2
  const float sink = static_cast<float>(sinks[head_row * G + g]) * M_LOG2E_F;
#else
  const float sink = static_cast<float>(sinks[kv_head * G + g]) * M_LOG2E_F;
#endif
  m_max = max(m_max, sink);
#endif
  float l_sum = 0.0f;
  float o[LPD];
  for (int i = 0; i < LPD; ++i) o[i] = 0.0f;
  for (uint p = 0; p < num_partitions; ++p) {
    const size_t ml_off = ((head_row * grid_partitions + p) * G + g) * 2;
    const float m_p = part_ml[ml_off];
    if (m_p == -INFINITY) continue;
    const float weight = fast::exp2(m_p - m_max);
    l_sum += part_ml[ml_off + 1] * weight;
    const size_t acc_off = ((head_row * grid_partitions + p) * G + g) * D + lane_off;
    for (int i = 0; i < LPD; ++i) o[i] += part_acc[acc_off + i] * weight;
  }
#if SINKS
  l_sum += fast::exp2(sink - m_max);
#endif
  const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  const size_t out_off = (head_row * G + g) * D + lane_off;
  for (int i = 0; i < LPD; ++i) out[out_off + i] = static_cast<T>(o[i] * inv);
}
