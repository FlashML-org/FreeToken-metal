// One thread per (row, kv head, 1 / 32 of the head dim), over a [HKV * 32, rows] grid.
const uint kv_head = thread_position_in_grid.x / LANES;
const uint lane = thread_position_in_grid.x % LANES;
const uint row = thread_position_in_grid.y;
const size_t src_head = size_t(src_ids[row]) * HKV + kv_head;
const size_t src = src_head * D + lane * (D / LANES);
const size_t dst = (size_t(row) * HKV + kv_head) * D + lane * (D / LANES);
const float k_scale = kv_scale[src_head * 2];
const float v_scale = kv_scale[src_head * 2 + 1];
for (int i = 0; i < D / LANES; ++i) {
  k[dst + i] = static_cast<T>(static_cast<float>(k_cache[src + i]) * k_scale);
  v[dst + i] = static_cast<T>(static_cast<float>(v_cache[src + i]) * v_scale);
}
