// One threadgroup per gate and token, four columns a thread: [rmsnorm(x), rmsnorm(m)], no
// weights. x holds one row set per gate, or one all the gates read.
constexpr int READS = 4;
const uint index = threadgroup_position_in_grid.x;
const uint num_rows = m_shape[1];
const uint gate = index / num_rows;
const uint row = index % num_rows;
const uint lane = thread_index_in_simdgroup;
const uint group = simdgroup_index_in_threadgroup;
const uint first = thread_position_in_threadgroup.x * READS;
const size_t x_base = (size_t(gate % x_shape[0]) * num_rows + row) * H;
const size_t m_base = size_t(index) * H;
threadgroup float staged[SIMDGROUPS * 2];
threadgroup float totals[2];

float x_values[READS];
float m_values[READS];
float sums[2] = {0, 0};
for (int i = 0; i < READS; ++i) {
  const uint h = first + i;
  x_values[i] = h < H ? static_cast<float>(x[x_base + h]) : 0.0f;
  m_values[i] = h < H ? static_cast<float>(m[m_base + h]) : 0.0f;
  sums[0] += x_values[i] * x_values[i];
  sums[1] += m_values[i] * m_values[i];
}
threadgroup_sums<2>(sums, staged, totals, SIMDGROUPS, lane, group);
const float x_inv = metal::precise::rsqrt(sums[0] / H + eps);
const float m_inv = metal::precise::rsqrt(sums[1] / H + eps);
for (int i = 0; i < READS; ++i) {
  const uint h = first + i;
  if (h < H) {
    out[size_t(index) * 2 * H + h] = static_cast<OutT>(x_values[i] * x_inv);
    out[size_t(index) * 2 * H + H + h] = static_cast<OutT>(m_values[i] * m_inv);
  }
}
