// ExpertService: the CPU side of the routed-expert slot cache. It owns the SlotLru and a
// pool of IO threads that read expert rows straight from the checkpoint into the bank
// slots: raw read-around (each read widened to 4 KiB boundaries, F_NOCACHE, no read-ahead)
// into a per-thread aligned staging buffer, then one memcpy per expert into its row. A run
// of consecutive experts whose bytes follow on in one file is one read, and in a record layer
// (a pack's: every segment of an expert in one record) a run of consecutive records is; a part
// the checkpoint does not store is filled as the read is submitted instead. Idle threads block; a
// caller waits for its reads by spinning on a completion counter. A coordinator thread
// answers the GPU lookups' mailbox requests (see moe/moe_lookup.h) with the same reads, and a
// watchdog thread fails a request the coordinator leaves unanswered. With a victim cache
// (victim_cache.h), the experts leaving their slots are copied into its entries and a miss it
// holds is copied back instead of read: the reads of the other misses start first, their row
// writes held until the evicted rows are stored, and the hits land after the stores, since a
// hit may take an evicted slot. An overlap prefill copies the absent experts the cache holds
// into its prefill buffer on the IO threads, keeping them cached, and the experts dropped from
// the slots under the buffers as it begins are stored first. Only where a slot's bytes come
// from changes: the GPU side never sees the cache. Public methods other than arm,
// check_healthy and shutdown are called from one thread at a time.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "common/mailbox.h"
#include "mlx/array.h"
#include "service/expert/expert_lru.h"
#include "service/expert/victim_cache.h"

namespace mx = mlx::core;

namespace ftmetal {

// Each IO thread's aligned staging buffer, which one read fills.
constexpr int64_t EXPERT_STAGING_BYTES = 8 << 20;

// One checkpoint part of one bank, per MoE layer: each expert's expert_bytes bytes land at
// row_offset in a row of bank bank_index.
struct ExpertSegment {
  int64_t bank_index;
  int64_t row_offset;
  int64_t expert_bytes;
};

// The file_index of a part the checkpoint does not store: every byte of it is file_offset.
constexpr int64_t FILL_FILE = -1;

// Where one expert's bytes of one segment start: file_offset of file file_index, or FILL_FILE.
struct ExpertLocation {
  int64_t file_index;
  int64_t file_offset;
};

// Per MoE layer. hits and misses count the experts of ensure_experts and of the answered
// lookup requests; experts_read and bytes_read (read-around included) count their reads from
// the checkpoint and the prefill buffers', not the initial fill; read_wait_ns is the time
// spent waiting for them (the victim cache's copies overlap it). lookups and lookup_hits are
// the GPU's counts: lookups run, experts found resident.
struct ExpertServiceStats {
  std::vector<int64_t> hits;
  std::vector<int64_t> misses;
  // Reads of the misses of one lookup (ensure_experts call or mailbox request): one IO wait.
  std::vector<int64_t> requests;
  std::vector<int64_t> experts_read;
  std::vector<int64_t> bytes_read;
  std::vector<int64_t> read_wait_ns;
  // The coordinator's time from claiming a mailbox request to its slots being ready.
  std::vector<int64_t> serve_ns;
  std::vector<int64_t> lookups;
  std::vector<int64_t> lookup_hits;
  // The victim cache's: misses copied from it, absent experts copied from it into a prefill
  // buffer, experts leaving their slots stored in it, and entries found purged.
  std::vector<int64_t> victim_hits;
  std::vector<int64_t> victim_buffer_hits;
  std::vector<int64_t> victim_stores;
  std::vector<int64_t> victim_drops;
  // Victim hits that took a spare slot, their evicted resident's store deferred past the
  // answer (pool_spares); victim_stores counts the store once it is done.
  std::vector<int64_t> deferred_stores;
  // A prefill layer's absent experts it never read or copied: unrouted, their reads dropped
  // before they began (route_prefill_layer); and those read or copied though unrouted.
  std::vector<int64_t> experts_dropped;
  std::vector<int64_t> experts_wasted;
  // Time spent copying to and from its entries, over every thread; its entries and bytes.
  int64_t victim_copy_ns = 0;
  int64_t victim_entries = 0;
  int64_t victim_bytes = 0;
  // Of those, the bytes wired (anonymous memory).
  int64_t victim_locked_bytes = 0;
  // The warm fill's experts mapped, read but not mapped, and bytes read; not in the counts above.
  int64_t warm_placed = 0;
  int64_t warm_discarded = 0;
  int64_t warm_bytes_read = 0;
};

// A read from the checkpoint failed; the cache maps slots whose rows are incomplete.
struct ReadError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// The reads of some of one layer's experts, into slots or into the rows of one prefill
// buffer.
struct ReadBatch {
  int layer_id = -1;
  // The prefill buffer read into, -1 for slots.
  int buffer = -1;
  int64_t experts_read = 0;
  // The slot (or buffer row) of each expert being read, -1 for the others.
  std::vector<int32_t> index_of_expert;
  std::atomic<int64_t> remaining{0};
  std::atomic<int64_t> bytes_read{0};
  std::mutex error_mutex;
  std::string error;
  // While set, the reads hold their row writes (the rows' evicted experts are being stored),
  // and submit leaves its fills, (segment index, expert), to held_fills.
  std::atomic<bool> is_held{false};
  std::vector<std::pair<int64_t, int32_t>> held_fills;
  // A warm fill's: its reads wait behind every other read (ExpertService::work).
  bool is_warm = false;
};

// A layer whose stored segments lie, for every expert, inside one record of one file (a
// pack's), expert e's record at first + e * stride and bytes long; stride 0: no record layer.
struct RecordLayout {
  int64_t file_index = 0;
  int64_t first = 0;
  int64_t stride = 0;
  int64_t bytes = 0;
};

// The bytes [begin, end) of file file_index for one segment of the batch's layer, all inside
// one run of the batch's experts, expert e of the run at base + e * expert_bytes, or for
// segment -1 the records of a run of experts of a record layer; or, with entry set, a copy
// between that victim cache entry and the batch layer's row at index (a slot, or a row of the
// batch's buffer), into the entry when is_store. A load of exactly one expert (a record, or a
// victim cache copy into a row) names it: route_prefill_layer may drop it before it begins.
struct ReadTask {
  ReadBatch* batch = nullptr;
  int segment = 0;
  int64_t file_index = 0;
  int64_t base = 0;
  int64_t begin = 0;
  int64_t end = 0;
  uint8_t* entry = nullptr;
  int32_t index = 0;
  bool is_store = false;
  int32_t expert = -1;
};

// The prefill buffer of the layers of one parity: the layer it holds or is reading.
struct PrefillBuffer {
  int layer_id = -1;
  bool is_waited = true;
  std::vector<int32_t> slot_map;
  std::unique_ptr<ReadBatch> batch = std::make_unique<ReadBatch>();
  // The victim cache entries being copied into it, pinned until it is waited.
  std::vector<int32_t> entries;
  // Read ahead in order: each absent expert's victim cache entry (NO_ENTRY: a record read),
  // and the absent experts not queued yet, which its routing queues or drops.
  std::vector<int32_t> entry_of_expert;
  std::vector<int32_t> unqueued;
};

class ExpertService {
 public:
  // buffer_size, layer_pools, pool_bounds and pool_volatile lay out the slots (SlotLru);
  // mailbox uint32 [MAILBOX_WORDS] and hit_stats uint32 [num_layers, 2] are the lookups';
  // banks: one evaluated row-contiguous byte buffer per bank; segments: num_layers *
  // segments-per-layer entries, layer-major, and locations: each segment's num_experts
  // entries, in segment order; destinations: per layer and bank, the byte
  // offset of slot 0's row and the row's bytes (slot s at offset + s * row); buffer_bytes:
  // each prefill buffer's bytes in each bank, from byte 0; victim_cache_bytes: the victim
  // cache's budget (0: none), in victim_memory. The watchdog fails a request left unanswered
  // for stall_timeout_s; without run_coordinator nobody answers (a stalled coordinator, for
  // tests). pool_spares: each pool's spare slots for deferred victim stores (empty: none);
  // lrfu_half_life: SlotLru's (0: LRU); ssd_keepalive_us: while the coordinator is hot, a small
  // read of an expert file every this many microseconds keeps the SSD awake (0: none).
  ExpertService(
      int num_layers,
      int num_experts,
      int buffer_size,
      const std::vector<int32_t>& layer_pools,
      const std::vector<int32_t>& pool_bounds,
      const std::vector<int32_t>& pool_volatile,
      mx::array slot_of,
      mx::array last_use,
      mx::array mailbox,
      mx::array hit_stats,
      std::vector<mx::array> banks,
      const std::vector<std::string>& files,
      std::vector<ExpertSegment> segments,
      std::vector<ExpertLocation> locations,
      std::vector<int64_t> destinations,
      std::vector<int64_t> buffer_bytes,
      int64_t victim_cache_bytes,
      int io_threads,
      double stall_timeout_s,
      bool run_coordinator,
      VictimMemory victim_memory = VictimMemory::Purgeable,
      std::vector<int32_t> pool_spares = {},
      double lrfu_half_life = 0,
      int64_t ssd_keepalive_us = 0,
      std::vector<int64_t> bank_bytes = {});
  ~ExpertService();

  ExpertService(const ExpertService&) = delete;
  ExpertService& operator=(const ExpertService&) = delete;

  // SlotLru::fill, then read every placed expert.
  void fill_initial(const std::vector<int32_t>& flat_ids);

  // SlotLru::resolve, then read the misses; returns each expert's slot.
  std::vector<int32_t>
  ensure_experts(int layer_id, const std::vector<int32_t>& expert_ids, uint32_t step);

  // Drain the prefill buffers' reads, forget the layers they hold and drop the experts their
  // slots hold, into the victim cache.
  void begin_prefill();
  // SlotLru::reset_scores, before a new conversation's prefill.
  void reset_scores();

  // Start reading the layer's non-resident experts into prefill buffer buffer_id (negative:
  // layer_id % 2; a forward that runs a layer more than once names its call's); returns its
  // slot map (SlotLru::prefill_slot_map). With an order (every expert once) and records, the
  // absent experts among order's first reads_ahead (negative: all), in order, one load each,
  // the victim cache's copies first; the others wait for the layer's routing. Without either,
  // every absent expert, record runs merged.
  std::vector<int32_t> prefetch_prefill_layer(
      int layer_id,
      const std::vector<int32_t>& order = {},
      int reads_ahead = -1,
      int buffer_id = -1);

  // The layer's routing is known, before its buffer is waited: drop its buffer's loads of the
  // experts not in routed that have not begun (one-expert loads: records and victim cache
  // copies; without records, only the copies) and queue the routed ones not queued yet;
  // returns how many it dropped.
  int64_t route_prefill_layer(int layer_id, const std::vector<int32_t>& routed, int buffer_id = -1);

  // Wait for the layer's prefill buffer reads.
  void wait_prefill_layer(int layer_id, int buffer_id = -1);

  // Decode refill (FTMETAL_DECODE_REFILL), once a prefill's GPU work is done and before its
  // decode: plan[layer] lists the experts decode is likely to need, most likely first. The
  // absent ones the victim cache does not hold are read in the background, a group of ranks of
  // every layer at a time, into slots taken in victim order that hold no planned expert, at
  // most half of each pool. A slot is held while read and mapped only once its read is done,
  // by the next lookup request (serve: the GPU asked for none of them), or as the load of a
  // miss on its expert, which waits for that read instead of reading again: outputs never see
  // a partial row. tail (an elastic grow's warm order, flat ids): after the plan, its absent
  // unplanned experts are read the same way into the pool's unused slots from tail_from on,
  // evicting nothing. Returns the reads submitted; a refill or warm fill still running is
  // stopped first.
  int64_t refill(
      const std::vector<std::vector<int32_t>>& plan,
      int group,
      const std::vector<int32_t>& tail = {},
      int32_t tail_from = 0);

  ExpertServiceStats stats();

  // Keep the coordinator spinning, instead of dozing, until 50 ms after the later of now and
  // its last answer; the engine arms it before submitting a forward with lookups.
  void arm();

  // Raise the first failure (a read, a broken or unanswered request, the shutdown); the
  // engine calls it once per forward.
  void check_healthy() const;

  // Answer a waiting lookup with SHUTDOWN and refuse later ones, then stop the threads.
  void shutdown();

  // Elastic pools, no victim cache. set_banks: the same banks (same data pointers) as arrays of
  // another length covering the slots in use, or with bank_bytes, each bank's slot bytes from its
  // data where its host memory runs on past its array; empty detaches them until the next call.
  // set_pool_end: the pool's slots in use become [its first slot, end).
  void set_banks(std::vector<mx::array> banks, std::vector<int64_t> bank_bytes = {});
  void set_pool_end(int32_t pool, int32_t end);
  // Read flat_ids, in order, into the pool's unused slots from slot from on, on a thread of its
  // own, at most max_in_flight reads at once and only while no miss waits. A read row is mapped,
  // as used at step, by the next lookup request (serve). Replaces a running fill.
  void warm_fill(
      std::vector<int32_t> flat_ids,
      int32_t pool,
      int32_t from,
      uint32_t step,
      int max_in_flight);
  // Stop the warm fill and free the slots of its unmapped reads.
  void stop_warm_fill();
  // For tests: discard the victim cache's bytes as memory pressure would, and the flat ids it
  // holds.
  void purge_victim_cache();

  // For tests: while paused, the IO threads take no new reads (those begun finish).
  void pause_reads(bool is_paused);
  std::vector<int32_t> victim_cache_ids();

 private:
  std::atomic_ref<uint32_t> mailbox_word(MailboxWord word) const;
  void check_layer(int layer_id, const char* method) const;
  void fail(MailboxError error, const std::string& message);
  // SlotLru::resolve, then read the misses; call_mutex_ held.
  SlotAssignment serve(int layer_id, const std::vector<int32_t>& expert_ids, uint32_t step);
  void coordinate();
  void answer();
  void watch();
  // Read loads (expert, slot) into slots, or (expert, row) into prefill buffer buffer, and run
  // copies (victim cache copy tasks) with them.
  // is_background: behind every other read, on at most max_background_ threads at once.
  void submit(
      ReadBatch& batch,
      int layer_id,
      const std::vector<ExpertLoad>& loads,
      int buffer = -1,
      std::vector<ReadTask> copies = {},
      bool is_background = false);
  void finish_buffer(PrefillBuffer& buffer, int64_t wait_ns);
  // Reset the batch for loads (expert, slot or row) of the layer into buffer (-1: slots).
  void
  begin_batch(ReadBatch& batch, int layer_id, const std::vector<ExpertLoad>& loads, int buffer);
  // Fill the rows of the batch's experts' segments the checkpoint does not store.
  void fill_rows(const ReadBatch& batch);
  void enqueue(ReadBatch& batch, std::vector<ReadTask> tasks, bool is_background = false);
  // Queue the buffer's loads of these experts in order, its victim cache copies first.
  void queue_prefill_experts(PrefillBuffer& buffer, const std::vector<int32_t>& experts);
  void work(int thread_index);
  void read(const ReadTask& task, uint8_t* staging);
  // Fill the segment's bytes of the expert, which the checkpoint does not store.
  void fill(const ReadBatch& batch, int64_t segment_index, int32_t expert);
  // Where the segment's bytes of the expert land in the batch's slot or buffer row.
  uint8_t* expert_row(const ReadBatch& batch, const ExpertSegment& segment, int64_t expert) const;
  // The prefill buffer a call names: buffer_id, or the layer's own (layer_id % 2) when negative.
  int prefill_buffer_id(int layer_id, int buffer_id, const char* what) const;
  // The layer's row at index in the bank: a slot, or (buffer >= 0) a row of that buffer.
  uint8_t* bank_row(int layer_id, int64_t bank, int buffer, int64_t index) const;
  // Copy between the entry and the layer's row at index in every bank, into the entry when
  // is_store.
  void copy_entry(uint8_t* entry, int layer_id, int buffer, int32_t index, bool is_store);
  // The loads of the layer the victim cache does not hold; each one it holds is pinned and
  // added to hits as (entry, slot or row), its expert to hit_experts when given.
  std::vector<ExpertLoad> split_victim_hits(
      int layer_id,
      const std::vector<ExpertLoad>& loads,
      std::vector<std::pair<int32_t, int32_t>>& hits,
      std::vector<int32_t>* hit_experts = nullptr);
  // A victim hit that evicts a resident takes a spare slot of its pool, and the evicted expert
  // is stored once the request is answered: the GPU waits for one copy, not two. A pool holds
  // at most its pool_spares slots, spares and deferred stores together, and none after a step
  // ran short of victims for them (serve). Store the deferred victims, their slots back to
  // spares; call_mutex_ held.
  // try_finish_deferred_stores: the coordinator's, when it idles.
  void finish_deferred_stores();
  void try_finish_deferred_stores();
  // Finish the deferred stores and give the spares back (before a prefill or a fill).
  void release_spares();
  // Refill (call_mutex_ held): map every refill whose reads are done at step; drop the reads
  // not begun, wait for the others and free the slots of whatever is not mapped.
  void publish_done_refills(uint32_t step);
  void drop_refills();

  SlotLru lru_;
  int num_layers_;
  int num_experts_;
  std::vector<mx::array> banks_;
  std::vector<uint8_t*> bank_data_;
  // Each bank's bytes from its data that hold slots: its array's, or more where the bank's host
  // memory runs on past the array (elastic split banks).
  std::vector<int64_t> bank_bytes_;
  // [num_layers][num_banks] (slot 0's row offset, row bytes), flat.
  std::vector<int64_t> destinations_;
  std::vector<int64_t> buffer_bytes_;
  std::vector<std::string> files_;
  std::vector<int> file_descriptors_;
  std::vector<ExpertSegment> segments_;
  std::vector<ExpertLocation> locations_;
  int segments_per_layer_;
  // Per layer: read a record (or a run of records) at a time, the fills as the reads submit.
  std::vector<RecordLayout> records_;

  std::mutex call_mutex_;
  ReadBatch ensure_batch_;
  PrefillBuffer buffers_[2];
  ExpertServiceStats stats_;
  // Null without a victim cache.
  std::unique_ptr<VictimCache> victims_;
  std::atomic<int64_t> victim_copy_ns_{0};
  // Deferred stores: the spares wanted per pool, the spare slots, the stores still to do
  // (slot, flat id), each pending flat id's slot.
  std::vector<int32_t> pool_spares_;
  std::vector<std::vector<int32_t>> spares_;
  std::vector<uint8_t> can_claim_spares_;
  std::vector<std::pair<int32_t, int32_t>> pending_stores_;
  std::vector<int32_t> pending_slot_of_;
  std::atomic<bool> has_pending_stores_{false};
  // Decode refill: its reads by (layer, group of ranks), each one's loads (expert, held slot)
  // and whether it is mapped; each flat id's refill read (-1: none). Shared: a miss that
  // joined a read waits for it after refills_ may have been cleared.
  struct Refill {
    std::shared_ptr<ReadBatch> batch;
    std::vector<ExpertLoad> loads;
    bool is_published = false;
  };
  std::vector<Refill> refills_;
  std::vector<int32_t> refill_of_;

  std::mutex queue_mutex_;
  std::condition_variable queue_ready_;
  std::deque<ReadTask> queue_;
  // The refill's reads, taken when queue_ is empty by at most max_background_ threads.
  std::deque<ReadTask> background_;
  int background_running_ = 0;
  int max_background_ = 1;
  bool is_stopping_ = false;
  bool is_paused_ = false;
  std::vector<std::unique_ptr<uint8_t, void (*)(void*)>> staging_;
  std::vector<std::thread> threads_;

  mx::array mailbox_;
  uint32_t* mailbox_data_;
  mx::array hit_stats_;
  uint32_t* hit_stats_data_;
  std::chrono::nanoseconds stall_timeout_;
  // The first failure; every later call and request fails with it.
  std::atomic<bool> has_failed_{false};
  mutable std::mutex failure_mutex_;
  std::string failure_;
  MailboxError failure_error_ = MailboxError::None;
  // Requests the coordinator finished, answered or not (the watchdog's progress signal).
  std::atomic<int64_t> num_answered_{0};
  // steady_clock nanoseconds of the last arm.
  std::atomic<int64_t> armed_at_ns_{0};
  std::atomic<bool> is_dozing_{false};
  std::atomic<bool> is_stopping_coordination_{false};
  std::mutex wake_mutex_;
  std::condition_variable coordinator_wake_;
  std::condition_variable watchdog_wake_;
  std::thread coordinator_;
  std::thread watchdog_;
  // The SSD keepalive's reads (ssd_keepalive_us).
  std::thread ssd_keepalive_;
  std::atomic<bool> is_stopping_keepalive_{false};
  std::mutex keepalive_mutex_;
  std::condition_variable keepalive_wake_;
  void keep_ssd_awake(int64_t interval_us);
  // queue_mutex_ guards warm_queue_, warm_in_flight_ and warm_limit_; call_mutex_ warm_read_.
  void warm_loop();
  void cancel_warm_reads();
  // Map the warm reads done (call_mutex_ held), but those of the request's experts: the GPU
  // found them absent, so they stay misses.
  void publish_warm(int layer_id, const std::vector<int32_t>& expert_ids);
  // Done warm reads not yet mapped: (flat id, held slot).
  std::vector<std::pair<int32_t, int32_t>> warm_read_;
  std::thread warm_thread_;
  std::atomic<bool> is_stopping_warm_{false};
  std::vector<int32_t> warm_ids_;
  int32_t warm_pool_ = 0;
  int32_t warm_from_ = 0;
  uint32_t warm_step_ = 0;
  ReadBatch warm_batch_;
  std::deque<ReadTask> warm_queue_;
  int warm_in_flight_ = 0;
  int warm_limit_ = 0;
  std::once_flag shutdown_once_;
};

} // namespace ftmetal
