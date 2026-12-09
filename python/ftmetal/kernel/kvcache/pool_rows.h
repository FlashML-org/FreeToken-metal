// In-place row writes into preallocated pools (KV pages, GDN state slots,
// the token pool). Every write returns the pool array itself: the output aliases
// the input buffer, so MLX orders readers after the write while the pool is
// never copied. Callers rebind, pool = op(pool, ...). Pools are taken as they are,
// never through mx::contiguous: it copies an input whose buffer is more than 16 KiB
// larger than the array (a buffer reused from MLX's cache can be), and the write would
// land in the copy.
#pragma once

#include <string>
#include <vector>

#include "mlx/ops.h"
#include "mlx/primitives.h"

namespace mx = mlx::core;

namespace ftmetal {

// Register the Metal source of the row kernels; compiled on first use.
void init_pool_rows_library(const std::string& source);

// pool[dst_ids[i]] = rows[i]
mx::array scatter_rows(
    const mx::array& pool,
    const mx::array& rows,
    const mx::array& dst_ids,
    mx::StreamOrDevice s = {});

// pool[dst_ids[i]] = pool[src_ids[i]]
mx::array copy_rows(
    const mx::array& pool,
    const mx::array& src_ids,
    const mx::array& dst_ids,
    mx::StreamOrDevice s = {});

// pool[ids[i]] = 0
mx::array zero_rows(const mx::array& pool, const mx::array& ids, mx::StreamOrDevice s = {});

// k_cache[out_loc[i]] = k[i]; v_cache[out_loc[i]] = v[i]; returns (k_cache, v_cache)
std::vector<mx::array> kv_write(
    const mx::array& k_cache,
    const mx::array& v_cache,
    const mx::array& k,
    const mx::array& v,
    const mx::array& out_loc,
    mx::StreamOrDevice s = {});

// kv_write into int8 pools: every [D] vector of k and v is stored as codes round(x / scale)
// with its own scale = max |x| / 127, the (K, V) scales in kv_scale [slots, Hkv, 2] fp32. D is
// a multiple of 32. Returns (k_cache, v_cache, kv_scale).
std::vector<mx::array> kv_write_int8(
    const mx::array& k_cache,
    const mx::array& v_cache,
    const mx::array& kv_scale,
    const mx::array& k,
    const mx::array& v,
    const mx::array& out_loc,
    mx::StreamOrDevice s = {});

// Its inverse over listed slots: (k, v) [len(src_ids), Hkv, D] in dtype, each vector its codes
// times its scale.
std::vector<mx::array> kv_read_int8(
    const mx::array& k_cache,
    const mx::array& v_cache,
    const mx::array& kv_scale,
    const mx::array& src_ids,
    mx::Dtype dtype,
    mx::StreamOrDevice s = {});

enum class RowsKind { Scatter, Copy, Zero, KVWrite, KVWriteInt8, KVReadInt8 };

class PoolRows : public mx::Primitive {
 public:
  // rows_dtype: what KVReadInt8 returns its rows in, the one output dtype no input carries.
  PoolRows(mx::Stream stream, RowsKind kind, mx::Dtype rows_dtype = mx::float32)
      : mx::Primitive(stream), kind_(kind), rows_dtype_(rows_dtype) {}

  void eval_cpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override;
  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override;

  const char* name() const override;

  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  void encode(
      const mx::array& pool_out,
      const mx::array* rows,
      const mx::array* src_ids,
      const mx::array& dst_ids);
  void encode_kv_write_int8(const std::vector<mx::array>& inputs, std::vector<mx::array>& pools);
  void encode_kv_read_int8(const std::vector<mx::array>& inputs, std::vector<mx::array>& rows);

  RowsKind kind_;
  mx::Dtype rows_dtype_;
};

} // namespace ftmetal
