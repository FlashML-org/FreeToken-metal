// Row kernels behind ftmetal.kernel.kvcache.pool_rows. One thread per element (or per vector
// of POOL_ROWS_VECTOR_WIDTH), rows along y. Buffer slots: 0 pool, 1 rows, 2 src_ids,
// 3 dst_ids, 4 lanes per row. The grid is exact (dispatch_threads), so no bounds checks.
// kv_write_int8 quantizes as it writes: one simdgroup per (row, kv head), whose 32 lanes
// split the head dim; a K or V vector becomes int8 codes round(x / scale) with its own
// scale = max |x| / 127. Buffer slots: 0 k_cache / 1 v_cache [slots, HKV, D] int8, 2 kv_scale
// [slots, HKV, 2] fp32 (K scale, V scale), 3 dst_ids, 4 (HKV, D), 5 k / 6 v [rows, HKV, D].
// kv_read_int8 reads listed slots back in the same layout and slots, 3 holding the slots to
// read: k and v get each vector's codes times its scale.
#include <metal_stdlib>
using namespace metal;

#include "kvcache/pool_rows_shared.h"

template <typename T>
[[kernel]] void scatter_rows(
    device T* pool [[buffer(0)]],
    device const T* rows [[buffer(1)]],
    device const int* dst_ids [[buffer(3)]],
    constant const int& lanes [[buffer(4)]],
    uint2 tid [[thread_position_in_grid]]) {
  pool[size_t(dst_ids[tid.y]) * lanes + tid.x] = rows[size_t(tid.y) * lanes + tid.x];
}

template <typename T>
[[kernel]] void copy_rows(
    device T* pool [[buffer(0)]],
    device const int* src_ids [[buffer(2)]],
    device const int* dst_ids [[buffer(3)]],
    constant const int& lanes [[buffer(4)]],
    uint2 tid [[thread_position_in_grid]]) {
  pool[size_t(dst_ids[tid.y]) * lanes + tid.x] = pool[size_t(src_ids[tid.y]) * lanes + tid.x];
}

template <typename T>
[[kernel]] void zero_rows(
    device T* pool [[buffer(0)]],
    device const int* ids [[buffer(3)]],
    constant const int& lanes [[buffer(4)]],
    uint2 tid [[thread_position_in_grid]]) {
  pool[size_t(ids[tid.y]) * lanes + tid.x] = T(0);
}

template <typename T>
inline void write_codes(device char* codes, device const T* x, int count, float inverse_scale) {
  for (int i = 0; i < count; ++i) {
    codes[i] = (char)clamp(rint(float(x[i]) * inverse_scale), -127.0f, 127.0f);
  }
}

template <typename T>
[[kernel]] void kv_write_int8(
    device char* k_cache [[buffer(0)]],
    device char* v_cache [[buffer(1)]],
    device float* kv_scale [[buffer(2)]],
    device const int* dst_ids [[buffer(3)]],
    constant const int2& heads_dim [[buffer(4)]],
    device const T* k [[buffer(5)]],
    device const T* v [[buffer(6)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int num_kv_heads = heads_dim.x;
  const int head_dim = heads_dim.y;
  const int lane_dim = head_dim / 32;
  const size_t src = ((size_t)tgpig.y * num_kv_heads + tgpig.x) * head_dim + lane * lane_dim;
  const size_t dst_head = (size_t)dst_ids[tgpig.y] * num_kv_heads + tgpig.x;
  const size_t dst = dst_head * head_dim + lane * lane_dim;
  float k_max = 0.0f;
  float v_max = 0.0f;
  for (int i = 0; i < lane_dim; ++i) {
    k_max = max(k_max, abs(float(k[src + i])));
    v_max = max(v_max, abs(float(v[src + i])));
  }
  k_max = simd_max(k_max);
  v_max = simd_max(v_max);
  write_codes(k_cache + dst, k + src, lane_dim, k_max > 0.0f ? 127.0f / k_max : 0.0f);
  write_codes(v_cache + dst, v + src, lane_dim, v_max > 0.0f ? 127.0f / v_max : 0.0f);
  if (lane == 0) {
    kv_scale[dst_head * 2] = k_max / 127.0f;
    kv_scale[dst_head * 2 + 1] = v_max / 127.0f;
  }
}

template <typename T>
[[kernel]] void kv_read_int8(
    device const char* k_cache [[buffer(0)]],
    device const char* v_cache [[buffer(1)]],
    device const float* kv_scale [[buffer(2)]],
    device const int* src_ids [[buffer(3)]],
    constant const int2& heads_dim [[buffer(4)]],
    device T* k [[buffer(5)]],
    device T* v [[buffer(6)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int num_kv_heads = heads_dim.x;
  const int head_dim = heads_dim.y;
  const int lane_dim = head_dim / 32;
  const size_t src_head = (size_t)src_ids[tgpig.y] * num_kv_heads + tgpig.x;
  const size_t src = src_head * head_dim + lane * lane_dim;
  const size_t dst = ((size_t)tgpig.y * num_kv_heads + tgpig.x) * head_dim + lane * lane_dim;
  const float2 scale = *(const device packed_float2*)(kv_scale + src_head * 2);
  for (int i = 0; i < lane_dim; ++i) {
    k[dst + i] = T(float(k_cache[src + i]) * scale.x);
    v[dst + i] = T(float(v_cache[src + i]) * scale.y);
  }
}

#define FTMETAL_KV_INT8_INSTANTIATE(T, NAME)                                              \
  template [[host_name("kv_write_int8_" #NAME)]] [[kernel]] void kv_write_int8<T>(        \
      device char*, device char*, device float*, device const int*, constant const int2&, \
      device const T*, device const T*, uint3, uint);                                     \
  template [[host_name("kv_read_int8_" #NAME)]] [[kernel]] void kv_read_int8<T>(          \
      device const char*, device const char*, device const float*, device const int*,     \
      constant const int2&, device T*, device T*, uint3, uint);

FTMETAL_KV_INT8_INSTANTIATE(half, half)
FTMETAL_KV_INT8_INSTANTIATE(bfloat, bfloat)
FTMETAL_KV_INT8_INSTANTIATE(float, float)

#define FTMETAL_POOL_ROWS_INSTANTIATE(T, NAME)                                                \
  template [[host_name("scatter_rows_" #NAME)]] [[kernel]] void scatter_rows<T>(              \
      device T*, device const T*, device const int*, constant const int&, uint2);             \
  template [[host_name("scatter_rows_vec_" #NAME)]] [[kernel]] void                           \
  scatter_rows<vec<T, POOL_ROWS_VECTOR_WIDTH>>(                                               \
      device vec<T, POOL_ROWS_VECTOR_WIDTH>*, device const vec<T, POOL_ROWS_VECTOR_WIDTH>*,   \
      device const int*, constant const int&, uint2);                                         \
  template [[host_name("copy_rows_" #NAME)]] [[kernel]] void copy_rows<T>(                    \
      device T*, device const int*, device const int*, constant const int&, uint2);           \
  template [[host_name("copy_rows_vec_" #NAME)]] [[kernel]] void                              \
  copy_rows<vec<T, POOL_ROWS_VECTOR_WIDTH>>(                                                  \
      device vec<T, POOL_ROWS_VECTOR_WIDTH>*, device const int*, device const int*,           \
      constant const int&, uint2);                                                            \
  template [[host_name("zero_rows_" #NAME)]] [[kernel]] void zero_rows<T>(                    \
      device T*, device const int*, constant const int&, uint2);                              \
  template [[host_name("zero_rows_vec_" #NAME)]] [[kernel]] void                              \
  zero_rows<vec<T, POOL_ROWS_VECTOR_WIDTH>>(                                                  \
      device vec<T, POOL_ROWS_VECTOR_WIDTH>*, device const int*, constant const int&, uint2);

FTMETAL_POOL_ROWS_INSTANTIATE(half, half)
FTMETAL_POOL_ROWS_INSTANTIATE(bfloat, bfloat)
FTMETAL_POOL_ROWS_INSTANTIATE(float, float)
FTMETAL_POOL_ROWS_INSTANTIATE(int, int)
FTMETAL_POOL_ROWS_INSTANTIATE(uint, uint)
