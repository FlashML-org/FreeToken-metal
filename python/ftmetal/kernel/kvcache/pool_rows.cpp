#include "kvcache/pool_rows.h"

#include <algorithm>
#include <stdexcept>

#include "kvcache/pool_rows_shared.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"

namespace ftmetal {

namespace {

std::string pool_rows_source;
const char* LIBRARY_NAME = "ftmetal_pool_rows";

std::string metal_type(mx::Dtype dtype) {
  switch (dtype) {
    case mx::float16:
      return "half";
    case mx::bfloat16:
      return "bfloat";
    case mx::float32:
      return "float";
    case mx::int32:
      return "int";
    case mx::uint32:
      return "uint";
    default:
      throw std::invalid_argument(
          "ftmetal pool_rows: unsupported pool dtype " + mx::type_to_name(dtype));
  }
}

void check_ids(const mx::array& ids, const char* what) {
  if (ids.dtype() != mx::int32) {
    throw std::invalid_argument(std::string("ftmetal pool_rows: ") + what + " must be int32");
  }
  if (ids.ndim() != 1) {
    throw std::invalid_argument(std::string("ftmetal pool_rows: ") + what + " must be 1-D");
  }
}

void check_rows(const mx::array& pool, const mx::array& rows, const mx::array& ids) {
  if (pool.ndim() < 2) {
    throw std::invalid_argument("ftmetal pool_rows: pool must be [num_rows, ...]");
  }
  if (rows.dtype() != pool.dtype()) {
    throw std::invalid_argument("ftmetal pool_rows: rows and pool dtypes differ");
  }
  if (rows.ndim() != pool.ndim() || rows.shape(0) != ids.shape(0)) {
    throw std::invalid_argument("ftmetal pool_rows: rows must be [len(ids), *pool.shape[1:]]");
  }
  for (int i = 1; i < pool.ndim(); ++i) {
    if (rows.shape(i) != pool.shape(i)) {
      throw std::invalid_argument("ftmetal pool_rows: rows must be [len(ids), *pool.shape[1:]]");
    }
  }
}

void check_int8_pools(
    const mx::array& k_cache,
    const mx::array& v_cache,
    const mx::array& kv_scale,
    const std::string& kernel) {
  if (k_cache.dtype() != mx::int8 || v_cache.dtype() != mx::int8 ||
      kv_scale.dtype() != mx::float32) {
    throw std::invalid_argument("ftmetal " + kernel + ": int8 k/v caches and an fp32 kv_scale");
  }
  if (k_cache.ndim() != 3 || v_cache.shape() != k_cache.shape() || kv_scale.ndim() != 3 ||
      kv_scale.shape(0) != k_cache.shape(0) || kv_scale.shape(1) != k_cache.shape(1) ||
      kv_scale.shape(2) != 2) {
    throw std::invalid_argument(
        "ftmetal " + kernel + ": k/v cache [slots, Hkv, D] and kv_scale [slots, Hkv, 2]");
  }
  if (k_cache.shape(2) % 32 != 0) {
    throw std::invalid_argument("ftmetal " + kernel + ": head_dim must be a multiple of 32");
  }
}

void check_float_dtype(mx::Dtype dtype, const std::string& kernel) {
  if (dtype != mx::float16 && dtype != mx::bfloat16 && dtype != mx::float32) {
    throw std::invalid_argument("ftmetal " + kernel + ": k and v are half, bfloat or float");
  }
}

} // namespace

void init_pool_rows_library(const std::string& source) {
  pool_rows_source = source;
}

mx::array scatter_rows(
    const mx::array& pool,
    const mx::array& rows,
    const mx::array& dst_ids,
    mx::StreamOrDevice s) {
  check_ids(dst_ids, "dst_ids");
  check_rows(pool, rows, dst_ids);
  auto stream = mx::to_stream(s);
  return mx::array(
      pool.shape(),
      pool.dtype(),
      std::make_shared<PoolRows>(stream, RowsKind::Scatter),
      {pool, mx::contiguous(rows, false, stream), mx::contiguous(dst_ids, false, stream)});
}

mx::array copy_rows(
    const mx::array& pool,
    const mx::array& src_ids,
    const mx::array& dst_ids,
    mx::StreamOrDevice s) {
  check_ids(src_ids, "src_ids");
  check_ids(dst_ids, "dst_ids");
  if (pool.ndim() < 2) {
    throw std::invalid_argument("ftmetal pool_rows: pool must be [num_rows, ...]");
  }
  if (src_ids.shape(0) != dst_ids.shape(0)) {
    throw std::invalid_argument("ftmetal pool_rows: src_ids and dst_ids differ in length");
  }
  auto stream = mx::to_stream(s);
  return mx::array(
      pool.shape(),
      pool.dtype(),
      std::make_shared<PoolRows>(stream, RowsKind::Copy),
      {pool, mx::contiguous(src_ids, false, stream), mx::contiguous(dst_ids, false, stream)});
}

mx::array zero_rows(const mx::array& pool, const mx::array& ids, mx::StreamOrDevice s) {
  check_ids(ids, "ids");
  if (pool.ndim() < 2) {
    throw std::invalid_argument("ftmetal pool_rows: pool must be [num_rows, ...]");
  }
  auto stream = mx::to_stream(s);
  return mx::array(
      pool.shape(),
      pool.dtype(),
      std::make_shared<PoolRows>(stream, RowsKind::Zero),
      {pool, mx::contiguous(ids, false, stream)});
}

std::vector<mx::array> kv_write(
    const mx::array& k_cache,
    const mx::array& v_cache,
    const mx::array& k,
    const mx::array& v,
    const mx::array& out_loc,
    mx::StreamOrDevice s) {
  check_ids(out_loc, "out_loc");
  check_rows(k_cache, k, out_loc);
  check_rows(v_cache, v, out_loc);
  auto stream = mx::to_stream(s);
  return mx::array::make_arrays(
      {k_cache.shape(), v_cache.shape()},
      {k_cache.dtype(), v_cache.dtype()},
      std::make_shared<PoolRows>(stream, RowsKind::KVWrite),
      {k_cache,
       v_cache,
       mx::contiguous(k, false, stream),
       mx::contiguous(v, false, stream),
       mx::contiguous(out_loc, false, stream)});
}

std::vector<mx::array> kv_write_int8(
    const mx::array& k_cache,
    const mx::array& v_cache,
    const mx::array& kv_scale,
    const mx::array& k,
    const mx::array& v,
    const mx::array& out_loc,
    mx::StreamOrDevice s) {
  check_ids(out_loc, "out_loc");
  check_int8_pools(k_cache, v_cache, kv_scale, "kv_write_int8");
  check_float_dtype(k.dtype(), "kv_write_int8");
  if (v.dtype() != k.dtype()) {
    throw std::invalid_argument("ftmetal kv_write_int8: k and v share a dtype");
  }
  if (k.ndim() != 3 || k.shape() != v.shape() || k.shape(0) != out_loc.shape(0) ||
      k.shape(1) != k_cache.shape(1) || k.shape(2) != k_cache.shape(2)) {
    throw std::invalid_argument("ftmetal kv_write_int8: k and v must be [len(out_loc), Hkv, D]");
  }
  auto stream = mx::to_stream(s);
  return mx::array::make_arrays(
      {k_cache.shape(), v_cache.shape(), kv_scale.shape()},
      {k_cache.dtype(), v_cache.dtype(), kv_scale.dtype()},
      std::make_shared<PoolRows>(stream, RowsKind::KVWriteInt8),
      {k_cache,
       v_cache,
       kv_scale,
       mx::contiguous(k, false, stream),
       mx::contiguous(v, false, stream),
       mx::contiguous(out_loc, false, stream)});
}

std::vector<mx::array> kv_read_int8(
    const mx::array& k_cache,
    const mx::array& v_cache,
    const mx::array& kv_scale,
    const mx::array& src_ids,
    mx::Dtype dtype,
    mx::StreamOrDevice s) {
  check_ids(src_ids, "src_ids");
  check_int8_pools(k_cache, v_cache, kv_scale, "kv_read_int8");
  check_float_dtype(dtype, "kv_read_int8");
  mx::Shape shape = {src_ids.shape(0), k_cache.shape(1), k_cache.shape(2)};
  auto stream = mx::to_stream(s);
  return mx::array::make_arrays(
      {shape, shape},
      {dtype, dtype},
      std::make_shared<PoolRows>(stream, RowsKind::KVReadInt8, dtype),
      {k_cache, v_cache, kv_scale, mx::contiguous(src_ids, false, stream)});
}

const char* PoolRows::name() const {
  switch (kind_) {
    case RowsKind::Scatter:
      return "ScatterRows";
    case RowsKind::Copy:
      return "CopyRows";
    case RowsKind::Zero:
      return "ZeroRows";
    case RowsKind::KVWrite:
      return "KVWrite";
    case RowsKind::KVWriteInt8:
      return "KVWriteInt8";
    case RowsKind::KVReadInt8:
      return "KVReadInt8";
  }
  return "PoolRows";
}

bool PoolRows::is_equivalent(const mx::Primitive& other) const {
  auto* rows = dynamic_cast<const PoolRows*>(&other);
  return rows != nullptr && rows->kind_ == kind_ && rows->rows_dtype_ == rows_dtype_;
}

void PoolRows::eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) {
  throw std::runtime_error("ftmetal pool_rows: GPU only");
}

void PoolRows::eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) {
  switch (kind_) {
    case RowsKind::Scatter:
      outputs[0].copy_shared_buffer(inputs[0]);
      encode(outputs[0], &inputs[1], nullptr, inputs[2]);
      break;
    case RowsKind::Copy:
      outputs[0].copy_shared_buffer(inputs[0]);
      encode(outputs[0], nullptr, &inputs[1], inputs[2]);
      break;
    case RowsKind::Zero:
      outputs[0].copy_shared_buffer(inputs[0]);
      encode(outputs[0], nullptr, nullptr, inputs[1]);
      break;
    case RowsKind::KVWrite:
      outputs[0].copy_shared_buffer(inputs[0]);
      outputs[1].copy_shared_buffer(inputs[1]);
      encode(outputs[0], &inputs[2], nullptr, inputs[4]);
      encode(outputs[1], &inputs[3], nullptr, inputs[4]);
      break;
    case RowsKind::KVWriteInt8:
      for (int i = 0; i < 3; ++i) {
        outputs[i].copy_shared_buffer(inputs[i]);
      }
      encode_kv_write_int8(inputs, outputs);
      break;
    case RowsKind::KVReadInt8:
      for (auto& rows : outputs) {
        rows.set_data(mx::allocator::malloc(rows.nbytes()));
      }
      encode_kv_read_int8(inputs, outputs);
      break;
  }
}

void PoolRows::encode_kv_read_int8(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& rows) {
  int num_rows = rows[0].shape(0);
  if (num_rows == 0) {
    return;
  }
  for (int i = 0; i < 3; ++i) {
    if (!inputs[i].flags().row_contiguous) {
      throw std::runtime_error("ftmetal kv_read_int8: pools must be row contiguous");
    }
  }
  int heads_dim[2] = {rows[0].shape(1), rows[0].shape(2)};

  auto s = stream();
  auto& d = mx::metal::device(s.device);
  auto* library = d.get_library(LIBRARY_NAME, [&]() { return pool_rows_source; });
  auto* kernel = d.get_kernel("kv_read_int8_" + metal_type(rows[0].dtype()), library);

  auto& encoder = mx::metal::get_command_encoder(s);
  encoder.set_compute_pipeline_state(kernel);
  for (int i = 0; i < 4; ++i) {
    encoder.set_input_array(inputs[i], i);
  }
  encoder.set_bytes(heads_dim, 2, 4);
  encoder.set_output_array(rows[0], 5);
  encoder.set_output_array(rows[1], 6);
  // One simdgroup per (row, kv head).
  encoder.dispatch_threadgroups(MTL::Size(heads_dim[0], num_rows, 1), MTL::Size(32, 1, 1));
}

void PoolRows::encode_kv_write_int8(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& pools) {
  const auto& k = inputs[3];
  int num_rows = k.shape(0);
  if (num_rows == 0) {
    return;
  }
  for (auto& pool : pools) {
    if (!pool.flags().row_contiguous) {
      throw std::runtime_error("ftmetal kv_write_int8: pools must be row contiguous");
    }
  }
  int heads_dim[2] = {k.shape(1), k.shape(2)};

  auto s = stream();
  auto& d = mx::metal::device(s.device);
  auto* library = d.get_library(LIBRARY_NAME, [&]() { return pool_rows_source; });
  auto* kernel = d.get_kernel("kv_write_int8_" + metal_type(k.dtype()), library);

  auto& encoder = mx::metal::get_command_encoder(s);
  encoder.set_compute_pipeline_state(kernel);
  for (int i = 0; i < 3; ++i) {
    encoder.set_output_array(pools[i], i);
  }
  encoder.set_input_array(inputs[5], 3);
  encoder.set_bytes(heads_dim, 2, 4);
  encoder.set_input_array(k, 5);
  encoder.set_input_array(inputs[4], 6);
  // One simdgroup per (row, kv head).
  encoder.dispatch_threadgroups(MTL::Size(heads_dim[0], num_rows, 1), MTL::Size(32, 1, 1));
}

void PoolRows::encode(
    const mx::array& pool_out,
    const mx::array* rows,
    const mx::array* src_ids,
    const mx::array& dst_ids) {
  int num_rows = static_cast<int>(dst_ids.size());
  if (num_rows == 0) {
    return;
  }
  if (!pool_out.flags().row_contiguous) {
    throw std::runtime_error("ftmetal pool_rows: pool must be row contiguous");
  }
  int row_elems = static_cast<int>(pool_out.size() / pool_out.shape(0));
  bool vectorized = row_elems % POOL_ROWS_VECTOR_WIDTH == 0;
  int lanes = vectorized ? row_elems / POOL_ROWS_VECTOR_WIDTH : row_elems;

  const char* base =
      rows != nullptr ? "scatter_rows" : (src_ids != nullptr ? "copy_rows" : "zero_rows");
  std::string kernel_name =
      std::string(base) + (vectorized ? "_vec_" : "_") + metal_type(pool_out.dtype());

  auto s = stream();
  auto& d = mx::metal::device(s.device);
  auto* library = d.get_library(LIBRARY_NAME, [&]() { return pool_rows_source; });
  auto* kernel = d.get_kernel(kernel_name, library);

  auto& encoder = mx::metal::get_command_encoder(s);
  encoder.set_compute_pipeline_state(kernel);
  // Same buffer index layout for every kernel; unused slots stay unbound.
  auto pool_mutable = pool_out;
  encoder.set_output_array(pool_mutable, 0);
  if (rows != nullptr) {
    encoder.set_input_array(*rows, 1);
  }
  if (src_ids != nullptr) {
    encoder.set_input_array(*src_ids, 2);
  }
  encoder.set_input_array(dst_ids, 3);
  encoder.set_bytes(lanes, 4);

  int group_x = std::min<int>(lanes, static_cast<int>(kernel->maxTotalThreadsPerThreadgroup()));
  encoder.dispatch_threads(MTL::Size(lanes, num_rows, 1), MTL::Size(group_x, 1, 1));
}

} // namespace ftmetal
