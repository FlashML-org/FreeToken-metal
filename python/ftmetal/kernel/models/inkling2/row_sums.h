// Sums over a threadgroup of whole simdgroups, for the kernels whose row spans several.
#pragma once

// Each thread's COUNT partial sums in values become the threadgroup's totals. COUNT <= 32: lane
// i of the first simdgroup adds sum i up. staged holds num_simdgroups * COUNT floats, totals
// COUNT.
template <int COUNT>
inline void threadgroup_sums(
    thread float* values,
    threadgroup float* staged,
    threadgroup float* totals,
    uint num_simdgroups,
    uint simd_lane,
    uint simd_group) {
  for (int i = 0; i < COUNT; ++i) {
    const float sum = simd_sum(values[i]);
    if (simd_lane == 0) {
      staged[simd_group * COUNT + i] = sum;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group == 0 && simd_lane < COUNT) {
    float total = 0;
    for (uint g = 0; g < num_simdgroups; ++g) {
      total += staged[g * COUNT + simd_lane];
    }
    totals[simd_lane] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = 0; i < COUNT; ++i) {
    values[i] = totals[i];
  }
}
