// One simdgroup per (expert pair, intermediate row): gate_up GEMV of the routed bf16 experts'
// two rows plus silu(gate)*up. Each lane loads a contiguous chunk of H in vec<T, 8> loads so the
// gate and up streams are coalesced and vectorized. Buffers: x [1, H], weight [E, 2I, H],
// ids [1, K], act [K, I].
const uint row = thread_position_in_grid.x / 32;
const uint lane = thread_index_in_simdgroup;
const uint k = row / I;
const uint i = row % I;
const int expert = ids[k];
const uint chunk = H / 32;
const uint base = lane * chunk;
device const vec<T, 8>* xv = reinterpret_cast<device const vec<T, 8>*>(x + base);
device const vec<T, 8>* gv = reinterpret_cast<device const vec<T, 8>*>(
    weight + (size_t(expert) * 2 * I + i) * H + base);
device const vec<T, 8>* uv = reinterpret_cast<device const vec<T, 8>*>(
    weight + (size_t(expert) * 2 * I + I + i) * H + base);
float sum_g = 0.0f;
float sum_u = 0.0f;
for (uint j = 0; j < chunk / 8; ++j) {
  const vec<T, 8> xa = xv[j];
  const vec<T, 8> ga = gv[j];
  const vec<T, 8> ua = uv[j];
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    const float xf = static_cast<float>(xa[u]);
    sum_g += xf * static_cast<float>(ga[u]);
    sum_u += xf * static_cast<float>(ua[u]);
  }
}
sum_g = simd_sum(sum_g);
sum_u = simd_sum(sum_u);
if (lane == 0) {
  // Round the projections to the bank dtype before the activation, as the two-step path does.
  const float g = static_cast<float>(static_cast<T>(sum_g));
  const float u = static_cast<float>(static_cast<T>(sum_u));
  const float s = g / (1.0f + exp(-g));
  act[row] = static_cast<T>(s * u);
}
