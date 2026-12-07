// One threadgroup per token, four columns a thread. The sources are the NB blocks, then the
// partial row (partial + partial2). One reduction gives each source's sum of squares and its
// dot with each query, so a source is read once: a score is dot * inv_rms / sqrt(H), and a
// mixed row the sources under softmax(score) * inv_rms. With NORM a second reduction norms
// each mixed row.
constexpr int READS = 4;
constexpr int MAX_SOURCES = 7;
constexpr int S = NB + 1;
constexpr int COUNT = S * (NQ + 1);
const uint row = threadgroup_position_in_grid.x;
const uint num_rows = partial_shape[0];
const uint lane = thread_index_in_simdgroup;
const uint group = simdgroup_index_in_threadgroup;
const uint first = thread_position_in_threadgroup.x * READS;
const size_t base = size_t(row) * H;
threadgroup float staged[SIMDGROUPS * COUNT];
threadgroup float totals[COUNT];

float values[MAX_SOURCES][READS];
float sums[COUNT];
for (int i = 0; i < COUNT; ++i) {
  sums[i] = 0;
}
for (int i = 0; i < READS; ++i) {
  const uint h = first + i;
  const bool live = h < H;
  if (NB > 0) values[0][i] = live ? static_cast<float>(b0[base + h]) : 0.0f;
  if (NB > 1) values[1][i] = live ? static_cast<float>(b1[base + h]) : 0.0f;
  if (NB > 2) values[2][i] = live ? static_cast<float>(b2[base + h]) : 0.0f;
  if (NB > 3) values[3][i] = live ? static_cast<float>(b3[base + h]) : 0.0f;
  if (NB > 4) values[4][i] = live ? static_cast<float>(b4[base + h]) : 0.0f;
  if (NB > 5) values[5][i] = live ? static_cast<float>(b5[base + h]) : 0.0f;
  float tail = live ? static_cast<float>(partial[base + h]) : 0.0f;
  if (HAS_PART2 && live) {
    tail += static_cast<float>(partial2[base + h]);
  }
  values[NB][i] = tail;
  for (int s = 0; s < S; ++s) {
    const float value = values[s][i];
    sums[s] += value * value;
    for (int q = 0; q < NQ; ++q) {
      sums[S * (q + 1) + s] += live ? value * static_cast<float>(queries[q * H + h]) : 0.0f;
    }
  }
}
threadgroup_sums<COUNT>(sums, staged, totals, SIMDGROUPS, lane, group);

float inv_rms[MAX_SOURCES];
for (int s = 0; s < S; ++s) {
  inv_rms[s] = metal::precise::rsqrt(sums[s] / H + eps);
}
const float score_scale = metal::precise::rsqrt(static_cast<float>(H));
float mixed[NQ][READS];
float squares[NQ];
for (int q = 0; q < NQ; ++q) {
  float weights[MAX_SOURCES];
  float top = -INFINITY;
  for (int s = 0; s < S; ++s) {
    weights[s] = sums[S * (q + 1) + s] * inv_rms[s] * score_scale;
    top = max(top, weights[s]);
  }
  float total = 0;
  for (int s = 0; s < S; ++s) {
    weights[s] = metal::precise::exp(weights[s] - top);
    total += weights[s];
  }
  squares[q] = 0;
  for (int i = 0; i < READS; ++i) {
    float value = 0;
    for (int s = 0; s < S; ++s) {
      value += weights[s] / total * inv_rms[s] * values[s][i];
    }
    mixed[q][i] = value;
    squares[q] += value * value;
  }
}
if (NORM) {
  threadgroup_sums<NQ>(squares, staged, totals, SIMDGROUPS, lane, group);
}
for (int q = 0; q < NQ; ++q) {
  const float inv = NORM ? metal::precise::rsqrt(squares[q] / H + norm_eps) : 1.0f;
  for (int i = 0; i < READS; ++i) {
    const uint h = first + i;
    if (h < H) {
      float value = mixed[q][i];
      if (NORM) {
        value = static_cast<float>(norm_weight[q * H + h]) * (value * inv);
      }
      out[(size_t(q) * num_rows + row) * H + h] = static_cast<OutT>(value);
    }
  }
}
