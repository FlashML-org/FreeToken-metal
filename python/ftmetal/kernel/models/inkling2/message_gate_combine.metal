// One threadgroup per gate and token, four columns a thread: (1 - tanh(forget)) * x +
// tanh(gain) * m from forget_gain's [forget, gain] row, then with NORM its weighted RMS norm.
// x and norm_weight hold one row set per gate, or one all the gates read.
constexpr int READS = 4;
const uint index = threadgroup_position_in_grid.x;
const uint num_rows = m_shape[1];
const uint gate = index / num_rows;
const uint row = index % num_rows;
const uint first = thread_position_in_threadgroup.x * READS;
const size_t x_base = (size_t(gate % x_shape[0]) * num_rows + row) * H;
const size_t m_base = size_t(index) * H;
const size_t gate_base = size_t(index) * 2 * H;
threadgroup float local_sums[32];
threadgroup float local_inv_mean[1];

float values[READS];
float sum_squares = 0;
for (int i = 0; i < READS; ++i) {
  const uint h = first + i;
  float value = 0;
  if (h < H) {
    const float forget = metal::precise::tanh(static_cast<float>(forget_gain[gate_base + h]));
    const float gain = metal::precise::tanh(static_cast<float>(forget_gain[gate_base + H + h]));
    value = (1.0f - forget) * static_cast<float>(x[x_base + h]) +
        gain * static_cast<float>(m[m_base + h]);
  }
  values[i] = value;
  sum_squares += value * value;
}
float inv_rms = 1.0f;
if (NORM) {
  inv_rms = row_inv_rms(
      sum_squares, static_cast<float>(H), norm_eps, local_sums, local_inv_mean,
      thread_index_in_simdgroup, simdgroup_index_in_threadgroup);
}
const size_t weight_base = size_t(gate % norm_weight_shape[0]) * H;
for (int i = 0; i < READS; ++i) {
  const uint h = first + i;
  if (h < H) {
    float value = values[i];
    if (NORM) {
      value = static_cast<float>(norm_weight[weight_base + h]) * (value * inv_rms);
    }
    out[m_base + h] = static_cast<OutT>(value);
  }
}
