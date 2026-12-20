// SlotLru: the bookkeeping of the routed-expert slot cache. The MoE layers are grouped into
// pools, each a run of slots with a token-granular LRU (or LRFU: lrfu_half_life) of its own over
// its layers' experts.
// An expert is named by its flat id layer_id * num_experts + expert. slot_of
// [num_layers * num_experts] int32 (-1: absent) and last_use [num_slots] uint32 (the step a
// slot was last used, 0: never) are mx.arrays the GPU reads, written here in place through
// their data pointers; id_of_slot (-1: free) lives only here. The two prefill buffers of
// buffer_size experts each (0: none) hold an overlap prefill layer's absent experts; a pool's
// first volatile slots lie under them, and their experts are dropped as each overlap prefill
// begins. A miss evicts a slot of its own pool, never one used earlier in the same step: the
// step's command buffer could read the old row from the GPU caches. Every expert leaving a
// slot, evicted or dropped, is reported with the slot whose row still holds its bytes, for the
// victim cache (victim_cache.h) to keep. A held slot (the service's spares and deferred stores)
// is never a victim.
#pragma once

#include <compare>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "mlx/array.h"

namespace mx = mlx::core;

namespace ftmetal {

// The CPU address of an evaluated, row-contiguous array the caller writes in place; name
// says which argument is wrong.
void* shared_data(const mx::array& array, const std::string& name);

// (expert, slot): one expert of a layer to read into one bank slot.
using ExpertLoad = std::pair<int32_t, int32_t>;

// (flat id, slot): an expert leaving the slot whose row holds it.
using SlotExpert = std::pair<int32_t, int32_t>;

struct SlotAssignment {
  std::vector<int32_t> slots;
  std::vector<ExpertLoad> loads;
  // Loads into a slot that held another expert.
  int64_t num_evicted = 0;
  // The experts those loads evict.
  std::vector<SlotExpert> evicted;
};

class SlotLru {
 public:
  // layer_pools: each layer's pool; pool_bounds: the pools' first slots in slot order, then
  // the slot count; pool_volatile: each pool's first slots under the prefill buffers.
  SlotLru(
      int num_layers,
      int num_experts,
      int buffer_size,
      const std::vector<int32_t>& layer_pools,
      const std::vector<int32_t>& pool_bounds,
      const std::vector<int32_t>& pool_volatile,
      mx::array slot_of,
      mx::array last_use,
      double lrfu_half_life = 0);

  int num_slots() const {
    return pool_bounds_.back();
  }

  // Empty the cache, then place each of flat_ids in the next slot of its layer's pool;
  // returns their slots.
  std::vector<int32_t> fill(const std::vector<int32_t>& flat_ids);

  // The slot of each of one layer's distinct experts at step (from 1), loading the misses
  // into the least recently used slots of the layer's pool that this call does not use.
  SlotAssignment resolve(int layer_id, const std::vector<int32_t>& expert_ids, uint32_t step);

  // Drop every expert held in a slot under the prefill buffers; returns them, the most
  // recently used first.
  std::vector<SlotExpert> invalidate_prefill_buffers();

  // Every expert of the layer: its slot when resident, else -1 - its row in the prefill buffer
  // its call reads it into, the absent taking rows 0, 1, ... in expert order, which the loads list
  // as (expert, row). The LRU is not touched.
  SlotAssignment prefill_slot_map(int layer_id) const;

  // ExpertService's deferred victim stores: a held slot is never a victim. A free slot of the
  // pool that this call and step do not use, held (a spare), or -1 when there is none.
  int32_t claim_free_slot(int32_t pool, uint32_t step);
  // The expert resolve just loaded into slot from moves to the held free slot to (its slot_of
  // and last use); from is left free, never used and held: its row still holds the evicted
  // expert's bytes until the caller copies them out.
  void move_load(int32_t from, int32_t to);
  void release_held(int32_t slot) {
    is_held_[slot] = 0;
  }
  int32_t slot_of(int32_t flat_id) const {
    return slot_of_data_[flat_id];
  }
  int32_t pool_of_layer(int layer_id) const {
    return layer_pools_[layer_id];
  }
  int32_t pool_slots(int32_t pool) const {
    return pool_ends_[pool] - pool_bounds_[pool];
  }
  int32_t pool_end(int32_t pool) const {
    return pool_ends_[pool];
  }

  // Elastic pools: the pool's slots in use become [its first slot, end), end within its capacity
  // and past its volatile slots; a shrink empties the slots it gives up, none of them held.
  void set_pool_end(int32_t pool, int32_t end);
  // Hold a free slot of the pool in [from, end) that no step used, or -1 when there is none.
  int32_t claim_unused_slot(int32_t pool, int32_t from);
  // Map flat_id into the held slot its row was read into, used at step; false (the slot left
  // held) when the expert became resident meanwhile.
  bool place_held(int32_t slot, int32_t flat_id, uint32_t step);
  int32_t num_pools() const {
    return static_cast<int32_t>(pool_bounds_.size()) - 1;
  }
  bool is_resident(int32_t flat_id) const {
    return slot_of_data_[flat_id] >= 0;
  }

  // LRFU (lrfu_half_life > 0): forget the use counts, each slot scoring as if used once at its
  // last use (LRU's order until it is used again).
  void reset_scores();

  // Decode refill (ExpertService::refill): up to count slots of the pool in use in victim order,
  // skipping held slots and those holding a flat id marked in is_protected; each is emptied
  // and held until place_held. Only while no step runs.
  std::vector<int32_t>
  take_victims(int32_t pool, int64_t count, const std::vector<uint8_t>& is_protected);

 private:
  // Victim order: least recently used first, then a free slot (flat id -1), then the lowest
  // flat id, then the lowest slot.
  struct Candidate {
    uint32_t last_use;
    int32_t flat_id;
    int32_t slot;

    auto operator<=>(const Candidate&) const = default;
  };

  void check_layer(int layer_id, const char* method) const;

  int num_layers_;
  int num_experts_;
  int buffer_size_;
  std::vector<int32_t> layer_pools_;
  std::vector<int32_t> pool_bounds_;
  // Each pool's end in use (set_pool_end), its capacity bound by default.
  std::vector<int32_t> pool_ends_;
  std::vector<int32_t> pool_volatile_;
  mx::array slot_of_;
  mx::array last_use_;
  int32_t* slot_of_data_;
  uint32_t* last_use_data_;
  std::vector<int32_t> id_of_slot_;
  std::vector<uint8_t> is_held_;
  // LRFU: count the uses last_use recorded since the last count, at a step's first miss: a use
  // in a step of hits alone counts at the next count, unless its slot is used again first.
  void count_uses(uint32_t step);
  void score_load(int32_t slot, uint32_t step);
  // Victim order: LRU's, or LRFU's free slots, then the lowest score, then LRU's.
  bool is_victim_before(const Candidate& a, const Candidate& b) const;
  // LRFU: half-life in steps (0: off); per slot log2(score) + last counted use / half-life.
  double half_life_ = 0;
  std::vector<double> score_;
  std::vector<uint32_t> counted_use_;
  uint32_t counted_step_ = 0;
  // Per-call marks: a slot this call uses, an expert this call names.
  uint32_t call_ = 0;
  std::vector<uint32_t> slot_call_;
  std::vector<uint32_t> expert_call_;
  std::vector<size_t> misses_;
  std::vector<Candidate> candidates_;
};

} // namespace ftmetal
