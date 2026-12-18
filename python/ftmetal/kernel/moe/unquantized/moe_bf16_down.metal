// One simdgroup per output column: down projection of each of the K routed bf16 experts and the
// routing-weighted sum, in fp32. Each lane loads a contiguous chunk of I in vec<T, 4> loads.
// Buffers: act [K, I], weight [E, H, I], ids [1, K], weights [1, K], out [1, H].
const uint h = thread_position_in_grid.x / 32;
const uint lane = thread_index_in_simdgroup;
float acc = 0.0f;
for (int k = 0; k < K; ++k) {
  const int expert = ids[k];
  const device vec<T, 4>* wv = reinterpret_cast<device const vec<T, 4>*>(
      weight + (size_t(expert) * H + h) * I);
  const device vec<T, 4>* av = reinterpret_cast<device const vec<T, 4>*>(act + k * I);
  const vec<T, 4> a4 = av[lane];
  const vec<T, 4> w4 = wv[lane];
  float part = 0.0f;
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    part += static_cast<float>(a4[u]) * static_cast<float>(w4[u]);
  }
  acc += static_cast<float>(weights[k]) * part;
}
acc = simd_sum(acc);
if (lane == 0) {
  out[h] = static_cast<T>(acc);
}
