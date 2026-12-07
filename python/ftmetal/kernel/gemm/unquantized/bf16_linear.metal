// One simdgroup per output value: lane l sums the products of its share of the I columns, a run
// of CHUNK, in fp32.
constexpr uint CHUNK = (I + 31) / 32;
const uint index = thread_position_in_grid.x / 32;
const uint lane = thread_index_in_simdgroup;
auto row = x + size_t(index / O) * I;
auto taps = weight + size_t(index % O) * I;
float sum = 0.0f;
for (uint i = lane * CHUNK; i < min((lane + 1) * CHUNK, uint(I)); ++i) {
  sum += static_cast<float>(row[i]) * static_cast<float>(taps[i]);
}
sum = simd_sum(sum);
if (lane == 0) {
  y[index] = sum;
}
