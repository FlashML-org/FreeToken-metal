#include "attention/mha/mha_decode.h"

#include <cmath>
#include <stdexcept>

#include "common/metal_primitive.h"
#include "mlx/allocator.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"

namespace ftmetal {

namespace {

std::string mha_decode_source;
const int SIMD_WIDTH = 32;
// From this head dim up 16-bit inputs accumulate in half: fp32 accumulators cost
// occupancy and ran 2x slower at D=256 on the M4 Pro.
const int HALF_ACCUMULATOR_HEAD_DIM = 256;

} // namespace

void init_mha_decode_library(const std::string& source) {
  mha_decode_source = source;
}

mx::array flash_decode(
    const mx::array& q,
    const mx::array& k_cache,
    const mx::array& v_cache,
    const mx::array& page_table,
    const mx::array& seq_lens,
    int page_size,
    int num_partitions,
    int partition_tokens,
    int min_partition_tokens,
    int max_partitions,
    int min_threadgroups,
    int num_head_groups,
    int num_simdgroups,
    float scale,
    const std::optional<mx::array>& sinks,
    const std::optional<mx::array>& rel_bias,
    const std::optional<mx::array>& kv_scale,
    mx::StreamOrDevice s) {
  if (q.ndim() != 3 || k_cache.ndim() != 3 || v_cache.ndim() != 3 || page_table.ndim() != 2 ||
      seq_lens.ndim() != 1) {
    throw std::invalid_argument(
        "ftmetal mha_decode: q [B, Hq, D], k/v cache [slots, Hkv, D], page_table [B, P], seq_lens [B]");
  }
  int batch = q.shape(0);
  int num_heads = q.shape(1);
  int head_dim = q.shape(2);
  int num_kv_heads = k_cache.shape(1);
  metal_type(q.dtype(), "mha_decode");
  check_kv_dtype(q, k_cache, v_cache, kv_scale, "mha_decode");
  if (k_cache.shape() != v_cache.shape() || k_cache.shape(2) != head_dim) {
    throw std::invalid_argument("ftmetal mha_decode: k/v cache shape mismatch");
  }
  if (num_kv_heads <= 0 || num_heads % num_kv_heads != 0) {
    throw std::invalid_argument("ftmetal mha_decode: Hq must be a multiple of Hkv");
  }
  if (head_dim % (2 * SIMD_WIDTH) != 0) {
    throw std::invalid_argument("ftmetal mha_decode: head_dim must be a multiple of 64");
  }
  if (page_size <= 0 || (page_size & (page_size - 1)) != 0) {
    throw std::invalid_argument("ftmetal mha_decode: page size must be a power of two");
  }
  if (page_table.dtype() != mx::int32 || seq_lens.dtype() != mx::int32) {
    throw std::invalid_argument("ftmetal mha_decode: page_table and seq_lens must be int32");
  }
  if (page_table.shape(0) != batch || seq_lens.shape(0) != batch) {
    throw std::invalid_argument("ftmetal mha_decode: page_table and seq_lens must have B rows");
  }
  if (num_partitions < 1 || num_simdgroups < 1) {
    throw std::invalid_argument("ftmetal mha_decode: partitions and simdgroups must be >= 1");
  }
  if (num_head_groups < 1 || (num_heads / num_kv_heads) % num_head_groups != 0) {
    throw std::invalid_argument("ftmetal mha_decode: num_head_groups must divide Hq / Hkv");
  }
  if (partition_tokens < 1 || min_partition_tokens < 1 || max_partitions < 1) {
    throw std::invalid_argument("ftmetal mha_decode: partition rule values must be >= 1");
  }
  int sinks_mode = 0;
  if (sinks) {
    bool per_head = sinks->ndim() == 1 && sinks->shape(0) == num_heads;
    bool per_request =
        sinks->ndim() == 2 && sinks->shape(0) == batch && sinks->shape(1) == num_heads;
    if (!(per_head || per_request) || sinks->dtype() != q.dtype()) {
      throw std::invalid_argument("ftmetal mha_decode: sinks must be [Hq] or [B, Hq] in q's dtype");
    }
    sinks_mode = per_head ? 1 : 2;
  }
  if (rel_bias &&
      (rel_bias->ndim() != 3 || rel_bias->shape(0) != batch || rel_bias->shape(1) != num_heads ||
       rel_bias->shape(2) < 1 || rel_bias->dtype() != mx::float32)) {
    throw std::invalid_argument("ftmetal mha_decode: rel_bias must be [B, Hq, extent] fp32");
  }
  auto stream = mx::to_stream(s);
  FlashDecodeConfig config{
      head_dim,
      num_heads / num_kv_heads,
      num_kv_heads,
      page_size,
      num_partitions,
      {partition_tokens, min_partition_tokens, max_partitions, min_threadgroups},
      num_head_groups,
      num_simdgroups,
      scale,
      sinks_mode,
      rel_bias.has_value(),
      kv_scale.has_value()};
  auto inputs = paged_attention_inputs(q, k_cache, v_cache, page_table, seq_lens, stream);
  if (kv_scale) {
    inputs.push_back(*kv_scale);
  }
  if (sinks) {
    inputs.push_back(mx::contiguous(*sinks, false, stream));
  }
  if (rel_bias) {
    inputs.push_back(mx::contiguous(*rel_bias, false, stream));
  }
  return mx::array(
      q.shape(), q.dtype(), std::make_shared<FlashDecode>(stream, config), std::move(inputs));
}

bool FlashDecode::is_equivalent(const mx::Primitive& other) const {
  auto* o = dynamic_cast<const FlashDecode*>(&other);
  return o != nullptr && o->config_.head_dim == config_.head_dim &&
      o->config_.group == config_.group && o->config_.num_kv_heads == config_.num_kv_heads &&
      o->config_.page_size == config_.page_size &&
      o->config_.num_partitions == config_.num_partitions && o->config_.rule == config_.rule &&
      o->config_.num_head_groups == config_.num_head_groups &&
      o->config_.num_simdgroups == config_.num_simdgroups && o->config_.scale == config_.scale &&
      o->config_.sinks_mode == config_.sinks_mode &&
      o->config_.has_rel_bias == config_.has_rel_bias &&
      o->config_.has_kv_scale == config_.has_kv_scale;
}

void FlashDecode::eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) {
  throw std::runtime_error("ftmetal mha_decode: GPU only");
}

void FlashDecode::eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) {
  check_pools_row_contiguous(inputs, "mha_decode", config_.has_kv_scale);
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));
  int batch = inputs[0].shape(0);
  if (batch == 0) {
    return;
  }
  const auto& c = config_;
  auto dtype = out.dtype();
  // 16-bit inputs stage the cross-simdgroup merge in half; fp32 inputs stay fp32.
  std::string type = metal_type(dtype, "mha_decode");
  std::string stage_type = dtype == mx::float32 ? "float" : "half";
  std::string acc_type = c.head_dim >= HALF_ACCUMULATOR_HEAD_DIM ? stage_type : "float";
  std::string library_name = "ftmetal_mha_decode_" + type + "_" + acc_type + "_" +
      std::to_string(c.head_dim) + "_" + std::to_string(c.group) + "_" +
      std::to_string(c.num_kv_heads) + "_" + std::to_string(c.page_size) + "_" +
      std::to_string(c.num_head_groups) + "_" + std::to_string(c.num_simdgroups) + "_" +
      std::to_string(c.rule.partition_tokens) + "_" + std::to_string(c.rule.min_partition_tokens) +
      "_" + std::to_string(c.rule.max_partitions) + "_" + std::to_string(c.rule.min_threadgroups) +
      (c.sinks_mode > 0 ? "_sinks" + std::to_string(c.sinks_mode) : "") +
      (c.has_rel_bias ? "_relbias" : "") + (c.has_kv_scale ? "_int8" : "");

  auto s = stream();
  auto& d = mx::metal::device(s.device);
  auto* library = d.get_library(library_name, [&]() {
    std::string source = mha_decode_source;
    replace_all(source, "{{T}}", type);
    replace_all(source, "{{ACC_T}}", acc_type);
    replace_all(source, "{{STAGE_T}}", stage_type);
    replace_all(source, "{{D}}", std::to_string(c.head_dim));
    replace_all(source, "{{G}}", std::to_string(c.group));
    replace_all(source, "{{HKV}}", std::to_string(c.num_kv_heads));
    replace_all(source, "{{BS}}", std::to_string(c.page_size));
    replace_all(source, "{{NSG}}", std::to_string(c.num_simdgroups));
    replace_all(source, "{{HG}}", std::to_string(c.num_head_groups));
    replace_all(source, "{{PARTITION_TOKENS}}", std::to_string(c.rule.partition_tokens));
    replace_all(source, "{{MIN_PARTITION_TOKENS}}", std::to_string(c.rule.min_partition_tokens));
    replace_all(source, "{{MAX_PARTITIONS}}", std::to_string(c.rule.max_partitions));
    replace_all(source, "{{MIN_THREADGROUPS}}", std::to_string(c.rule.min_threadgroups));
    replace_all(source, "{{SINKS}}", std::to_string(c.sinks_mode));
    replace_all(source, "{{REL_BIAS}}", c.has_rel_bias ? "1" : "0");
    replace_all(source, "{{KV_INT8}}", c.has_kv_scale ? "1" : "0");
    return source;
  });

  auto& encoder = mx::metal::get_command_encoder(s);
  auto [part_acc, part_ml] =
      split_partials({batch, c.num_kv_heads, c.num_partitions, c.group}, c.head_dim, encoder);

  int max_pages = inputs[3].shape(1);
  float scale_log2e = c.scale * static_cast<float>(M_LOG2E);
  encoder.set_compute_pipeline_state(d.get_kernel("mha_decode_partials", library));
  for (int i = 0; i < 5; ++i) {
    encoder.set_input_array(inputs[i], i);
  }
  encoder.set_output_array(part_acc, 5);
  encoder.set_output_array(part_ml, 6);
  encoder.set_bytes(max_pages, 7);
  encoder.set_bytes(scale_log2e, 8);
  // The inputs past the shared five: the scales of int8 pools, the sinks, the bias table.
  if (c.has_rel_bias) {
    const auto& rel_bias = inputs.back();
    int rel_extent = rel_bias.shape(2);
    encoder.set_input_array(rel_bias, 9);
    encoder.set_bytes(rel_extent, 10);
  }
  if (c.has_kv_scale) {
    encoder.set_input_array(inputs[5], 11);
  }
  encoder.dispatch_threadgroups(
      MTL::Size(c.num_partitions, c.num_kv_heads * c.num_head_groups, batch),
      MTL::Size(SIMD_WIDTH * c.num_simdgroups, 1, 1));

  encoder.set_compute_pipeline_state(d.get_kernel("mha_decode_merge", library));
  encoder.set_input_array(part_acc, 0);
  encoder.set_input_array(part_ml, 1);
  encoder.set_input_array(inputs[4], 2);
  encoder.set_output_array(out, 3);
  encoder.set_bytes(c.num_partitions, 4);
  if (c.sinks_mode > 0) {
    encoder.set_input_array(inputs[c.has_kv_scale ? 6 : 5], 5);
  }
  encoder.dispatch_threadgroups(
      MTL::Size(c.group, c.num_kv_heads, batch), MTL::Size(SIMD_WIDTH, 1, 1));
}

} // namespace ftmetal
