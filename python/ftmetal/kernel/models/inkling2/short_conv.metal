// One simdgroup per token and CHUNK channels, CHUNK / 32 channels a lane. Tap lag of a token
// is row tap_index[token, lag] of [the pool rows at prev_rows, the step's rows x]. With DYNAMIC
// a chunk is a head and adds its own tap weights. The epilogue reduces over the chunk: an L2
// clip to epi_arg (EPI 1), an RMS norm with eps epi_arg (EPI 2), or adds residual (+
// residual2) (EPI 3).
constexpr int READS = CHUNK / 32;
constexpr float CLIP_EPS = 1e-6f;
const uint token = thread_position_in_grid.y;
const uint chunk = threadgroup_position_in_grid.x;
const uint lane = thread_index_in_simdgroup;
const uint first = chunk * CHUNK + lane * READS;
const int num_prev = prev_rows_shape[0];

float acc[READS];
for (int i = 0; i < READS; ++i) {
  acc[i] = 0;
}
for (int lag = 0; lag < K; ++lag) {
  const int tap = tap_index[size_t(token) * K + lag];
  const bool is_pooled = tap < num_prev;
  const device T* source = is_pooled ? rows : x;
  const size_t base = size_t(is_pooled ? prev_rows[tap] : tap - num_prev) * C;
  float tap_weight = lag == 0 ? 1.0f : 0.0f;
  if (DYNAMIC) {
    tap_weight += static_cast<float>(dynamic[(size_t(token) * (C / CHUNK) + chunk) * K + lag]);
  }
  for (int i = 0; i < READS; ++i) {
    const uint c = first + i;
    if (c < C) {
      const float w = static_cast<float>(weight[c * K + lag]) + tap_weight;
      acc[i] += w * static_cast<float>(source[base + c]);
    }
  }
}
float sum_squares = 0;
for (int i = 0; i < READS; ++i) {
  acc[i] *= scale;
  sum_squares += acc[i] * acc[i];
}
float factor = 1.0f;
if (EPI == 1) {
  const float norm = metal::precise::sqrt(simd_sum(sum_squares));
  factor = min(epi_arg / (norm + CLIP_EPS), 1.0f);
} else if (EPI == 2) {
  factor = metal::precise::rsqrt(simd_sum(sum_squares) / CHUNK + epi_arg);
}
for (int i = 0; i < READS; ++i) {
  const uint c = first + i;
  if (c < C) {
    const size_t at = size_t(token) * C + c;
    float value = acc[i] * factor;
    if (EPI == 3) {
      value += static_cast<float>(residual[at]);
      if (HAS_RES2) {
        value += static_cast<float>(residual2[at]);
      }
    }
    out[at] = static_cast<OutT>(value);
  }
}
