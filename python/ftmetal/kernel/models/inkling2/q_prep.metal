// One simdgroup per token and query head, over the fused projection row qs: the query columns
// scaled and L2-clipped to q_clip, the relative state's (at REL_OFF) scaled and clipped to
// rel_clip, both times tau(position) with LOG_SCALING, and the head's sink logit (at SINK_OFF)
// copied out.
constexpr int READS = D / 32;
constexpr int REL_READS = (DR + 31) / 32;
constexpr float CLIP_EPS = 1e-6f;
const uint token = thread_position_in_grid.y;
const uint head = threadgroup_position_in_grid.x;
const uint lane = thread_index_in_simdgroup;
const size_t row = size_t(token) * WIDTH;
const size_t out_row = size_t(token) * HQ + head;

float tau = 1.0f;
if (LOG_SCALING) {
  const float count = static_cast<float>(positions[token] + 1);
  tau = 1.0f + tau_alpha * metal::precise::log(max(count / tau_floor, 1.0f));
}

float values[READS];
float sum_squares = 0;
for (int i = 0; i < READS; ++i) {
  const uint d = head * D + lane * READS + i;
  values[i] = static_cast<float>(qs[row + d]) * static_cast<float>(q_scale[d]);
  sum_squares += values[i] * values[i];
}
float norm = metal::precise::sqrt(simd_sum(sum_squares));
float factor = min(q_clip / (norm + CLIP_EPS), 1.0f) * tau;
for (int i = 0; i < READS; ++i) {
  q[out_row * D + lane * READS + i] = static_cast<T>(values[i] * factor);
}

float rel_values[REL_READS];
sum_squares = 0;
for (int i = 0; i < REL_READS; ++i) {
  const uint r = lane + 32 * i;
  rel_values[i] = 0;
  if (r < DR) {
    rel_values[i] = static_cast<float>(qs[row + REL_OFF + head * DR + r]) *
        static_cast<float>(rel_scale[head * DR + r]);
  }
  sum_squares += rel_values[i] * rel_values[i];
}
norm = metal::precise::sqrt(simd_sum(sum_squares));
factor = min(rel_clip / (norm + CLIP_EPS), 1.0f) * tau;
for (int i = 0; i < REL_READS; ++i) {
  const uint r = lane + 32 * i;
  if (r < DR) {
    rel[out_row * DR + r] = rel_values[i] * factor;
  }
}
if (lane == 0) {
  sinks[out_row] = qs[row + SINK_OFF + head];
}
