#include "service/expert/expert_service.h"

#include <fcntl.h>
#include <pthread/qos.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <ranges>
#include <tuple>

namespace ftmetal {

namespace {

// Reads are widened to this boundary, which F_NOCACHE transfers go straight to the device at.
const int64_t READ_ALIGNMENT = 4096;
// The VM page, so a staging buffer starts on a page of its own.
const size_t STAGING_ALIGNMENT = 16384;
// The longest wanted range of one read, so that its widened range fits the staging buffer.
const int64_t MAX_READ_BYTES = EXPERT_STAGING_BYTES - 2 * READ_ALIGNMENT;
// A refill tail's experts per read batch, of one layer (as the warm fill's).
const size_t REFILL_TAIL_BATCH = 8;

void wait_for(const ReadBatch& batch) {
  while (batch.remaining.load(std::memory_order_acquire) != 0) {
  }
}

// Each bank's slot bytes: its array's when none are given, else at least the array's.
std::vector<int64_t> checked_bank_bytes(
    const std::vector<mx::array>& banks,
    std::vector<int64_t> bank_bytes) {
  if (bank_bytes.empty()) {
    for (const mx::array& bank : banks) {
      bank_bytes.push_back(static_cast<int64_t>(bank.nbytes()));
    }
    return bank_bytes;
  }
  if (bank_bytes.size() != banks.size()) {
    throw std::invalid_argument("ExpertService: one bank_bytes per bank");
  }
  for (size_t b = 0; b < banks.size(); ++b) {
    if (bank_bytes[b] < static_cast<int64_t>(banks[b].nbytes())) {
      throw std::invalid_argument("ExpertService: a bank_bytes is shorter than its bank");
    }
  }
  return bank_bytes;
}

int64_t nanoseconds_since(std::chrono::steady_clock::time_point started) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now() - started)
      .count();
}

std::string error_text(int error_number) {
  char text[256];
  strerror_r(error_number, text, sizeof(text));
  return text;
}

} // namespace

ExpertService::ExpertService(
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
    VictimMemory victim_memory,
    std::vector<int32_t> pool_spares,
    double lrfu_half_life,
    int64_t ssd_keepalive_us,
    std::vector<int64_t> bank_bytes)
    : lru_(
          num_layers,
          num_experts,
          buffer_size,
          layer_pools,
          pool_bounds,
          pool_volatile,
          std::move(slot_of),
          std::move(last_use),
          lrfu_half_life),
      num_layers_(num_layers),
      num_experts_(num_experts),
      banks_(std::move(banks)),
      destinations_(std::move(destinations)),
      buffer_bytes_(std::move(buffer_bytes)),
      files_(files),
      segments_(std::move(segments)),
      locations_(std::move(locations)),
      segments_per_layer_(static_cast<int>(segments_.size()) / num_layers),
      mailbox_(std::move(mailbox)),
      mailbox_data_(static_cast<uint32_t*>(shared_data(mailbox_, "mailbox"))),
      hit_stats_(std::move(hit_stats)),
      hit_stats_data_(static_cast<uint32_t*>(shared_data(hit_stats_, "hit_stats"))),
      stall_timeout_(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::duration<double>(stall_timeout_s))) {
  warm_batch_.is_warm = true;
  if (io_threads < 1) {
    throw std::invalid_argument("ExpertService: io_threads must be positive");
  }
  if (!(stall_timeout_s > 0)) {
    throw std::invalid_argument("ExpertService: stall_timeout_s must be positive");
  }
  if (victim_cache_bytes < 0) {
    throw std::invalid_argument("ExpertService: victim_cache_bytes must not be negative");
  }
  if (mailbox_.dtype() != mx::uint32 || mailbox_.size() != MAILBOX_WORDS) {
    throw std::invalid_argument("ExpertService: mailbox must be uint32 [1024]");
  }
  if (hit_stats_.dtype() != mx::uint32 || hit_stats_.shape() != mx::Shape{num_layers, 2}) {
    throw std::invalid_argument("ExpertService: hit_stats must be uint32 [num_layers, 2]");
  }
  if (segments_.empty() || segments_.size() % num_layers != 0) {
    throw std::invalid_argument("ExpertService: segments must hold the same count per layer");
  }
  if (locations_.size() != segments_.size() * num_experts) {
    throw std::invalid_argument("ExpertService: locations must hold num_experts per segment");
  }
  int64_t num_banks = static_cast<int64_t>(banks_.size());
  if (destinations_.size() != static_cast<size_t>(num_layers * num_banks * 2) ||
      buffer_bytes_.size() != static_cast<size_t>(num_banks)) {
    throw std::invalid_argument(
        "ExpertService: destinations must be [num_layers, num_banks, 2] and buffer_bytes "
        "[num_banks]");
  }
  for (int64_t b = 0; b < num_banks; ++b) {
    std::string name = "bank " + std::to_string(b);
    bank_data_.push_back(static_cast<uint8_t*>(shared_data(banks_[b], name)));
    if (2 * buffer_bytes_[b] > static_cast<int64_t>(banks_[b].nbytes())) {
      throw std::invalid_argument("ExpertService: the prefill buffers outgrow a bank");
    }
  }
  bank_bytes_ = checked_bank_bytes(banks_, std::move(bank_bytes));
  // Every slot of a layer's pool, and a whole layer in each prefill buffer, inside the bank.
  for (int layer_id = 0; layer_id < num_layers; ++layer_id) {
    int32_t pool = layer_pools[layer_id];
    for (int64_t b = 0; b < num_banks; ++b) {
      int64_t offset = destinations_[2 * (layer_id * num_banks + b)];
      int64_t row = destinations_[2 * (layer_id * num_banks + b) + 1];
      if (row < 1 || offset + pool_bounds[pool] * row < 0 ||
          offset + pool_bounds[pool + 1] * row > bank_bytes_[b] ||
          buffer_size * row > buffer_bytes_[b]) {
        throw std::invalid_argument(
            "ExpertService: layer " + std::to_string(layer_id) + "'s rows of bank " +
            std::to_string(b) + " fall outside it or its prefill buffers");
      }
    }
  }
  // Each layer's segments must tile every bank row exactly, so a read expert is whole.
  for (int layer_id = 0; layer_id < num_layers; ++layer_id) {
    std::vector<std::tuple<int64_t, int64_t, int64_t>> pieces;
    for (int s = 0; s < segments_per_layer_; ++s) {
      int64_t segment_index = layer_id * segments_per_layer_ + s;
      const ExpertSegment& segment = segments_[segment_index];
      bool is_valid =
          segment.bank_index >= 0 && segment.bank_index < num_banks && segment.expert_bytes >= 1;
      for (int e = 0; e < num_experts; ++e) {
        const ExpertLocation& location = locations_[segment_index * num_experts + e];
        is_valid = is_valid &&
            (location.file_index == FILL_FILE
                 ? location.file_offset >= 0 && location.file_offset <= 0xFF
                 : location.file_index >= 0 &&
                     location.file_index < static_cast<int64_t>(files.size()) &&
                     location.file_offset >= 0);
      }
      if (!is_valid) {
        throw std::invalid_argument(
            "ExpertService: segment " + std::to_string(s) + " of layer " +
            std::to_string(layer_id) + " names no bank, an empty range or an expert in no file");
      }
      pieces.emplace_back(segment.bank_index, segment.row_offset, segment.expert_bytes);
    }
    std::sort(pieces.begin(), pieces.end());
    std::vector<int64_t> covered(num_banks, 0);
    bool is_tiled = true;
    for (const auto& [bank_index, row_offset, row_bytes] : pieces) {
      is_tiled = is_tiled && row_offset == covered[bank_index];
      covered[bank_index] += row_bytes;
    }
    for (int64_t b = 0; b < num_banks; ++b) {
      is_tiled = is_tiled && covered[b] == destinations_[2 * (layer_id * num_banks + b) + 1];
    }
    if (!is_tiled) {
      throw std::invalid_argument(
          "ExpertService: the segments of layer " + std::to_string(layer_id) +
          " do not tile every bank row exactly once");
    }
  }
  // A record layer: each stored segment of every expert in one file at one offset from the
  // expert's record start, the records evenly spaced and no longer than their spacing (a
  // checkpoint's parts, each a tensor of its own, are not).
  records_.assign(num_layers, RecordLayout{});
  for (int layer_id = 0; layer_id < num_layers; ++layer_id) {
    const ExpertLocation* layer_locations =
        &locations_[static_cast<size_t>(layer_id) * segments_per_layer_ * num_experts];
    std::vector<int> stored;
    bool is_record = true;
    for (int s = 0; s < segments_per_layer_; ++s) {
      bool is_fill = layer_locations[s * num_experts].file_index == FILL_FILE;
      for (int e = 0; e < num_experts; ++e) {
        is_record =
            is_record && (layer_locations[s * num_experts + e].file_index == FILL_FILE) == is_fill;
      }
      if (!is_fill) {
        stored.push_back(s);
      }
    }
    if (!is_record || stored.empty()) {
      continue;
    }
    RecordLayout record;
    record.file_index = layer_locations[stored[0] * num_experts].file_index;
    std::vector<int64_t> starts(num_experts, INT64_MAX);
    std::vector<int64_t> ends(num_experts, 0);
    for (int s : stored) {
      int64_t expert_bytes = segments_[layer_id * segments_per_layer_ + s].expert_bytes;
      for (int e = 0; e < num_experts; ++e) {
        const ExpertLocation& location = layer_locations[s * num_experts + e];
        is_record = is_record && location.file_index == record.file_index;
        starts[e] = std::min(starts[e], location.file_offset);
        ends[e] = std::max(ends[e], location.file_offset + expert_bytes);
      }
    }
    record.first = starts[0];
    record.bytes = ends[0] - starts[0];
    record.stride = num_experts > 1 ? starts[1] - starts[0] : record.bytes;
    for (int s : stored) {
      int64_t record_offset = layer_locations[s * num_experts].file_offset - starts[0];
      for (int e = 0; e < num_experts; ++e) {
        is_record = is_record &&
            layer_locations[s * num_experts + e].file_offset - starts[e] == record_offset &&
            starts[e] == record.first + e * record.stride;
      }
    }
    if (is_record && record.bytes <= record.stride && record.bytes <= MAX_READ_BYTES) {
      records_[layer_id] = record;
    }
  }
  stats_.hits.assign(num_layers, 0);
  stats_.misses.assign(num_layers, 0);
  stats_.requests.assign(num_layers, 0);
  stats_.experts_read.assign(num_layers, 0);
  stats_.bytes_read.assign(num_layers, 0);
  stats_.read_wait_ns.assign(num_layers, 0);
  stats_.serve_ns.assign(num_layers, 0);
  stats_.victim_hits.assign(num_layers, 0);
  stats_.victim_buffer_hits.assign(num_layers, 0);
  stats_.victim_stores.assign(num_layers, 0);
  stats_.victim_drops.assign(num_layers, 0);
  stats_.deferred_stores.assign(num_layers, 0);
  stats_.experts_dropped.assign(num_layers, 0);
  stats_.experts_wasted.assign(num_layers, 0);
  size_t num_pools = pool_bounds.size() - 1;
  if (!pool_spares.empty() && pool_spares.size() != num_pools) {
    throw std::invalid_argument("ExpertService: pool_spares must hold one count per pool");
  }
  pool_spares_ = pool_spares.empty() ? std::vector<int32_t>(num_pools, 0) : std::move(pool_spares);
  for (size_t pool = 0; pool < num_pools; ++pool) {
    if (pool_spares_[pool] < 0 || pool_spares_[pool] >= pool_bounds[pool + 1] - pool_bounds[pool]) {
      throw std::invalid_argument(
          "ExpertService: pool " + std::to_string(pool) + "'s spares must be in [0, its slots)");
    }
  }
  if (ssd_keepalive_us < 0) {
    throw std::invalid_argument("ExpertService: ssd_keepalive_us must not be negative");
  }
  spares_.resize(pool_bounds.size() - 1);
  can_claim_spares_.assign(pool_bounds.size() - 1, 1);
  pending_slot_of_.assign(static_cast<size_t>(num_layers) * num_experts, -1);
  refill_of_.assign(static_cast<size_t>(num_layers) * num_experts, -1);
  // The refill's reads leave the other half of the IO threads to decode misses.
  max_background_ = std::max(1, io_threads / 2);
  if (victim_cache_bytes > 0) {
    // An entry holds a row of every bank, whose bytes a pool's layers share.
    std::vector<int64_t> entry_bytes(num_pools, 0);
    std::vector<int64_t> pool_slots(num_pools);
    for (size_t pool = 0; pool < num_pools; ++pool) {
      pool_slots[pool] = pool_bounds[pool + 1] - pool_bounds[pool];
    }
    for (int layer_id = 0; layer_id < num_layers; ++layer_id) {
      int64_t layer_bytes = 0;
      for (int64_t b = 0; b < num_banks; ++b) {
        layer_bytes += destinations_[2 * (layer_id * num_banks + b) + 1];
      }
      int64_t& pool_bytes = entry_bytes[layer_pools[layer_id]];
      if (pool_bytes != 0 && pool_bytes != layer_bytes) {
        throw std::invalid_argument(
            "ExpertService: the layers of pool " + std::to_string(layer_pools[layer_id]) +
            " have rows of different bytes");
      }
      pool_bytes = layer_bytes;
    }
    victims_ = std::make_unique<VictimCache>(
        num_experts, layer_pools, entry_bytes, pool_slots, victim_cache_bytes, victim_memory);
    if (victims_->num_entries() == 0) {
      // A budget below one entry per pool is no cache: the plain path, without the hold.
      victims_.reset();
    }
  }
  std::fill(mailbox_data_, mailbox_data_ + MAILBOX_WORDS, 0u);
  mailbox_word(MailboxWord::SpinLimit).store(MAILBOX_SPIN_LIMIT, std::memory_order_release);
  try {
    for (const std::string& file : files_) {
      int descriptor = open(file.c_str(), O_RDONLY | O_CLOEXEC);
      if (descriptor < 0) {
        throw std::runtime_error("ExpertService: opening " + file + ": " + error_text(errno));
      }
      file_descriptors_.push_back(descriptor);
      if (fcntl(descriptor, F_NOCACHE, 1) != 0 || fcntl(descriptor, F_RDAHEAD, 0) != 0) {
        throw std::runtime_error(
            "ExpertService: uncached reads of " + file + ": " + error_text(errno));
      }
    }
    // A file cut short under its header fails here, not at the first miss mid-serve.
    std::vector<int64_t> file_bytes;
    for (size_t f = 0; f < files_.size(); ++f) {
      struct stat status;
      if (fstat(file_descriptors_[f], &status) != 0) {
        throw std::runtime_error("ExpertService: stat of " + files_[f] + ": " + error_text(errno));
      }
      file_bytes.push_back(status.st_size);
    }
    for (size_t i = 0; i < locations_.size(); ++i) {
      const ExpertLocation& location = locations_[i];
      int64_t expert_bytes = segments_[i / num_experts].expert_bytes;
      if (location.file_index != FILL_FILE &&
          location.file_offset + expert_bytes > file_bytes[location.file_index]) {
        throw std::runtime_error(
            "ExpertService: " + files_[location.file_index] + " ends before expert " +
            std::to_string(i % num_experts) + "'s bytes at " +
            std::to_string(location.file_offset));
      }
    }
    for (int i = 0; i < io_threads; ++i) {
      void* memory = nullptr;
      if (posix_memalign(&memory, STAGING_ALIGNMENT, EXPERT_STAGING_BYTES) != 0) {
        throw std::bad_alloc();
      }
      staging_.emplace_back(static_cast<uint8_t*>(memory), std::free);
    }
    for (int i = 0; i < io_threads; ++i) {
      threads_.emplace_back(&ExpertService::work, this, i);
    }
    watchdog_ = std::thread(&ExpertService::watch, this);
    // Without a coordinator (tests) nothing dozes: no keepalive.
    if (ssd_keepalive_us > 0 && run_coordinator) {
      ssd_keepalive_ = std::thread(&ExpertService::keep_ssd_awake, this, ssd_keepalive_us);
    }
    if (run_coordinator) {
      coordinator_ = std::thread(&ExpertService::coordinate, this);
    }
  } catch (...) {
    shutdown();
    throw;
  }
}

ExpertService::~ExpertService() {
  shutdown();
}

void ExpertService::keep_ssd_awake(int64_t interval_us) {
  // While the coordinator is hot, a 16 KiB read of an expert file, then interval_us asleep:
  // after >= 0.5 ms idle the SSD answers a read ~0.05 ms slower, and decode's misses come one
  // layer at a time with idle gaps between them.
  const int64_t read_bytes = 16384;
  std::vector<std::pair<int, int64_t>> files;
  for (int descriptor : file_descriptors_) {
    off_t size = descriptor >= 0 ? lseek(descriptor, 0, SEEK_END) : -1;
    if (size > 2 * read_bytes) {
      files.emplace_back(descriptor, static_cast<int64_t>(size) / read_bytes - 1);
    }
  }
  void* memory = nullptr;
  if (files.empty() || posix_memalign(&memory, STAGING_ALIGNMENT, read_bytes) != 0) {
    return;
  }
  uint64_t state = 0x9E3779B97F4A7C15ull;
  while (!is_stopping_keepalive_.load(std::memory_order_acquire)) {
    // Idle between requests (the coordinator dozes): no reads, the device may sleep.
    if (is_dozing_.load(std::memory_order_relaxed)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      continue;
    }
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    const auto& [descriptor, blocks] = files[(state >> 33) % files.size()];
    off_t offset = static_cast<off_t>((state >> 11) % static_cast<uint64_t>(blocks)) * read_bytes;
    (void)!pread(descriptor, memory, read_bytes, offset);
    std::unique_lock<std::mutex> lock(keepalive_mutex_);
    keepalive_wake_.wait_for(lock, std::chrono::microseconds(interval_us), [this] {
      return is_stopping_keepalive_.load(std::memory_order_acquire);
    });
  }
  std::free(memory);
}

void ExpertService::shutdown() {
  std::call_once(shutdown_once_, [this] {
    // Its reads need the IO threads stopped below.
    stop_warm_fill();
    {
      std::lock_guard<std::mutex> lock(keepalive_mutex_);
      is_stopping_keepalive_.store(true, std::memory_order_release);
    }
    keepalive_wake_.notify_all();
    if (ssd_keepalive_.joinable()) {
      ssd_keepalive_.join();
    }
    fail(MailboxError::Shutdown, "the service was shut down");
    is_stopping_coordination_.store(true, std::memory_order_release);
    // The shutdown word first: a lookup that has not posted yet posts nothing, and one that
    // posts anyway (it read the word just before) leaves its wait on it. State last: a waiting
    // GPU leaves on SHUTDOWN, and a coordinator still answering finds its request taken and
    // leaves the reply alone.
    mailbox_word(MailboxWord::Shutdown).store(1, std::memory_order_release);
    mailbox_word(MailboxWord::Error)
        .store(static_cast<uint32_t>(MailboxError::Shutdown), std::memory_order_relaxed);
    mailbox_word(MailboxWord::Acknowledged)
        .store(
            mailbox_word(MailboxWord::Sequence).load(std::memory_order_acquire),
            std::memory_order_release);
    mailbox_word(MailboxWord::State)
        .store(static_cast<uint32_t>(MailboxState::Shutdown), std::memory_order_release);
    {
      std::lock_guard<std::mutex> lock(wake_mutex_);
    }
    coordinator_wake_.notify_all();
    watchdog_wake_.notify_all();
    for (std::thread* thread : {&coordinator_, &watchdog_}) {
      if (thread->joinable()) {
        thread->join();
      }
    }
    {
      std::lock_guard<std::mutex> lock(queue_mutex_);
      is_stopping_ = true;
    }
    queue_ready_.notify_all();
    for (std::thread& thread : threads_) {
      if (thread.joinable()) {
        thread.join();
      }
    }
    for (int descriptor : file_descriptors_) {
      close(descriptor);
    }
    file_descriptors_.clear();
  });
}

void ExpertService::check_layer(int layer_id, const char* method) const {
  if (layer_id < 0 || layer_id >= num_layers_) {
    throw std::out_of_range(
        std::string("ExpertService.") + method + ": layer " + std::to_string(layer_id) +
        " is not in [0, " + std::to_string(num_layers_) + ")");
  }
}

void ExpertService::submit(
    ReadBatch& batch,
    int layer_id,
    const std::vector<ExpertLoad>& loads,
    int buffer,
    std::vector<ReadTask> copies,
    bool is_background) {
  begin_batch(batch, layer_id, loads, buffer);
  bool is_held = batch.is_held.load(std::memory_order_relaxed);
  const RecordLayout& record = records_[layer_id];
  // The victim cache's copies first: they take no device time.
  std::vector<ReadTask> tasks;
  for (ReadTask& copy : copies) {
    copy.batch = &batch;
    tasks.push_back(copy);
  }
  for (int s = 0; s < segments_per_layer_; ++s) {
    int64_t segment_index = layer_id * segments_per_layer_ + s;
    const ExpertSegment& segment = segments_[segment_index];
    const ExpertLocation* locations = &locations_[segment_index * num_experts_];
    if (record.stride > 0 && locations[0].file_index != FILL_FILE) {
      // Read with the records below.
      continue;
    }
    for (int32_t first = 0; first < num_experts_;) {
      const ExpertLocation& start = locations[first];
      if (batch.index_of_expert[first] < 0) {
        ++first;
        continue;
      } else if (start.file_index == FILL_FILE) {
        if (is_held) {
          batch.held_fills.emplace_back(segment_index, first);
        } else {
          fill(batch, segment_index, first);
        }
        ++first;
        continue;
      }
      int32_t last = first + 1;
      while (last < num_experts_ && batch.index_of_expert[last] >= 0 &&
             locations[last].file_index == start.file_index &&
             locations[last].file_offset ==
                 start.file_offset + (last - first) * segment.expert_bytes) {
        ++last;
      }
      int64_t base = start.file_offset - first * segment.expert_bytes;
      int64_t run_end = base + last * segment.expert_bytes;
      for (int64_t begin = start.file_offset; begin < run_end; begin += MAX_READ_BYTES) {
        tasks.push_back(
            {&batch, s, start.file_index, base, begin, std::min(begin + MAX_READ_BYTES, run_end)});
      }
      first = last;
    }
  }
  if (record.stride > 0) {
    // The records one read takes: the last one's bytes, a stride for each of the others.
    int32_t records_per_read =
        static_cast<int32_t>(1 + (MAX_READ_BYTES - record.bytes) / record.stride);
    for (int32_t first = 0; first < num_experts_;) {
      if (batch.index_of_expert[first] < 0) {
        ++first;
        continue;
      }
      int32_t last = first + 1;
      while (last < num_experts_ && last - first < records_per_read &&
             batch.index_of_expert[last] >= 0) {
        ++last;
      }
      int64_t begin = record.first + first * record.stride;
      int64_t end = begin + (last - 1 - first) * record.stride + record.bytes;
      tasks.push_back(
          {.batch = &batch,
           .segment = -1,
           .file_index = record.file_index,
           .base = record.first,
           .begin = begin,
           .end = end,
           .expert = last - first == 1 ? first : -1});
      first = last;
    }
  }
  enqueue(batch, std::move(tasks), is_background);
}

void ExpertService::begin_batch(
    ReadBatch& batch,
    int layer_id,
    const std::vector<ExpertLoad>& loads,
    int buffer) {
  batch.layer_id = layer_id;
  batch.buffer = buffer;
  batch.experts_read = static_cast<int64_t>(loads.size());
  batch.index_of_expert.assign(num_experts_, -1);
  for (const auto& [expert, index] : loads) {
    batch.index_of_expert[expert] = index;
  }
  batch.bytes_read.store(0, std::memory_order_relaxed);
  batch.remaining.store(0, std::memory_order_relaxed);
  batch.error.clear();
  batch.held_fills.clear();
}

void ExpertService::fill_rows(const ReadBatch& batch) {
  for (int s = 0; s < segments_per_layer_; ++s) {
    int64_t segment_index = batch.layer_id * segments_per_layer_ + s;
    const ExpertLocation* locations = &locations_[segment_index * num_experts_];
    for (int32_t expert = 0; expert < num_experts_; ++expert) {
      if (batch.index_of_expert[expert] >= 0 && locations[expert].file_index == FILL_FILE) {
        fill(batch, segment_index, expert);
      }
    }
  }
}

void ExpertService::enqueue(ReadBatch& batch, std::vector<ReadTask> tasks, bool is_background) {
  if (tasks.empty()) {
    return;
  }
  // Counted before any can finish.
  batch.remaining.fetch_add(static_cast<int64_t>(tasks.size()), std::memory_order_release);
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    std::deque<ReadTask>& queue =
        is_background ? background_ : (batch.is_warm ? warm_queue_ : queue_);
    queue.insert(queue.end(), tasks.begin(), tasks.end());
  }
  queue_ready_.notify_all();
}

void ExpertService::queue_prefill_experts(
    PrefillBuffer& buffer,
    const std::vector<int32_t>& experts) {
  ReadBatch& batch = *buffer.batch;
  const RecordLayout& record = records_[batch.layer_id];
  std::vector<ReadTask> tasks;
  for (int32_t expert : experts) {
    int32_t entry = buffer.entry_of_expert[expert];
    if (entry != NO_ENTRY) {
      tasks.push_back(
          {.batch = &batch,
           .entry = victims_->data(entry),
           .index = batch.index_of_expert[expert],
           .expert = expert});
    }
  }
  for (int32_t expert : experts) {
    if (buffer.entry_of_expert[expert] == NO_ENTRY) {
      int64_t begin = record.first + expert * record.stride;
      tasks.push_back(
          {.batch = &batch,
           .segment = -1,
           .file_index = record.file_index,
           .base = record.first,
           .begin = begin,
           .end = begin + record.bytes,
           .expert = expert});
    }
  }
  enqueue(batch, std::move(tasks));
}

void ExpertService::work(int thread_index) {
  // A lookup spins on the GPU until these reads land.
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
  uint8_t* staging = staging_[thread_index].get();
  for (;;) {
    ReadTask task;
    bool is_background = false;
    bool is_warm = false;
    {
      std::unique_lock<std::mutex> lock(queue_mutex_);
      queue_ready_.wait(lock, [this] {
        return is_stopping_ ||
            (!is_paused_ &&
             (!queue_.empty() || (!background_.empty() && background_running_ < max_background_) ||
              (!warm_queue_.empty() && warm_in_flight_ < warm_limit_)));
      });
      if (is_stopping_) {
        return;
      }
      // Misses first, then the refill's reads, then the warm fill's.
      is_background =
          queue_.empty() && !background_.empty() && background_running_ < max_background_;
      is_warm = queue_.empty() && !is_background;
      std::deque<ReadTask>& queue = is_background ? background_ : (is_warm ? warm_queue_ : queue_);
      task = queue.front();
      queue.pop_front();
      background_running_ += is_background;
      warm_in_flight_ += is_warm;
    }
    if (task.entry != nullptr) {
      copy_entry(task.entry, task.batch->layer_id, task.batch->buffer, task.index, task.is_store);
    } else {
      read(task, staging);
    }
    if (is_warm) {
      {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        --warm_in_flight_;
      }
      queue_ready_.notify_all();
    }
    task.batch->remaining.fetch_sub(1, std::memory_order_release);
    if (is_background) {
      {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        --background_running_;
      }
      queue_ready_.notify_one();
    }
  }
}

void ExpertService::read(const ReadTask& task, uint8_t* staging) {
  ReadBatch& batch = *task.batch;
  int64_t aligned_begin = task.begin / READ_ALIGNMENT * READ_ALIGNMENT;
  int64_t aligned_end = (task.end + READ_ALIGNMENT - 1) / READ_ALIGNMENT * READ_ALIGNMENT;
  int descriptor = file_descriptors_[task.file_index];
  // The widened end may pass the end of the file; only the wanted bytes must arrive.
  int64_t done = 0;
  while (done < task.end - aligned_begin) {
    ssize_t count =
        pread(descriptor, staging + done, aligned_end - aligned_begin - done, aligned_begin + done);
    if (count < 0 && errno == EINTR) {
      continue;
    }
    if (count <= 0) {
      std::string reason = count < 0 ? error_text(errno) : "unexpected end of file";
      std::lock_guard<std::mutex> lock(batch.error_mutex);
      if (batch.error.empty()) {
        batch.error = "ExpertService: reading " + files_[task.file_index] + " at " +
            std::to_string(aligned_begin + done) + ": " + reason;
      }
      return;
    }
    done += count;
  }
  batch.bytes_read.fetch_add(done, std::memory_order_relaxed);
  while (batch.is_held.load(std::memory_order_acquire)) {
    __builtin_arm_yield();
  }
  if (task.segment < 0) {
    const RecordLayout& record = records_[batch.layer_id];
    int64_t first = (task.begin - task.base) / record.stride;
    int64_t last = (task.end - 1 - task.base) / record.stride;
    for (int64_t expert = first; expert <= last; ++expert) {
      for (int s = 0; s < segments_per_layer_; ++s) {
        int64_t segment_index = batch.layer_id * segments_per_layer_ + s;
        const ExpertLocation& location = locations_[segment_index * num_experts_ + expert];
        if (location.file_index != FILL_FILE) {
          const ExpertSegment& segment = segments_[segment_index];
          std::memcpy(
              expert_row(batch, segment, expert),
              staging + (location.file_offset - aligned_begin),
              segment.expert_bytes);
        }
      }
    }
  } else {
    const ExpertSegment& segment = segments_[batch.layer_id * segments_per_layer_ + task.segment];
    int64_t first = (task.begin - task.base) / segment.expert_bytes;
    int64_t last = (task.end - 1 - task.base) / segment.expert_bytes;
    for (int64_t expert = first; expert <= last; ++expert) {
      int64_t expert_begin = task.base + expert * segment.expert_bytes;
      int64_t piece_begin = std::max(task.begin, expert_begin);
      int64_t piece_end = std::min(task.end, expert_begin + segment.expert_bytes);
      std::memcpy(
          expert_row(batch, segment, expert) + (piece_begin - expert_begin),
          staging + (piece_begin - aligned_begin),
          piece_end - piece_begin);
    }
  }
}

void ExpertService::fill(const ReadBatch& batch, int64_t segment_index, int32_t expert) {
  const ExpertSegment& segment = segments_[segment_index];
  std::memset(
      expert_row(batch, segment, expert),
      static_cast<int>(locations_[segment_index * num_experts_ + expert].file_offset),
      segment.expert_bytes);
}

uint8_t* ExpertService::expert_row(
    const ReadBatch& batch,
    const ExpertSegment& segment,
    int64_t expert) const {
  return bank_row(batch.layer_id, segment.bank_index, batch.buffer, batch.index_of_expert[expert]) +
      segment.row_offset;
}

uint8_t* ExpertService::bank_row(int layer_id, int64_t bank, int buffer, int64_t index) const {
  size_t destination = 2 * (layer_id * bank_data_.size() + bank);
  int64_t row_zero = buffer < 0 ? destinations_[destination] : buffer * buffer_bytes_[bank];
  return bank_data_[bank] + row_zero + index * destinations_[destination + 1];
}

void ExpertService::copy_entry(
    uint8_t* entry,
    int layer_id,
    int buffer,
    int32_t index,
    bool is_store) {
  auto started = std::chrono::steady_clock::now();
  for (size_t b = 0; b < bank_data_.size(); ++b) {
    int64_t row_bytes = destinations_[2 * (layer_id * bank_data_.size() + b) + 1];
    uint8_t* row = bank_row(layer_id, static_cast<int64_t>(b), buffer, index);
    if (is_store) {
      std::memcpy(entry, row, row_bytes);
    } else {
      std::memcpy(row, entry, row_bytes);
    }
    entry += row_bytes;
  }
  victim_copy_ns_.fetch_add(nanoseconds_since(started), std::memory_order_relaxed);
}

void ExpertService::finish_deferred_stores() {
  for (const auto& [slot, flat_id] : pending_stores_) {
    int layer_id = flat_id / num_experts_;
    int32_t entry = victims_->claim(flat_id);
    if (entry != NO_ENTRY) {
      copy_entry(victims_->data(entry), layer_id, -1, slot, true);
      victims_->unpin(entry);
      stats_.victim_stores[layer_id] += 1;
    }
    pending_slot_of_[flat_id] = -1;
    // Its slot is the pool's next spare, the held slots at most pool_spares_.
    int32_t pool = lru_.pool_of_layer(layer_id);
    if (spares_[pool].size() < static_cast<size_t>(pool_spares_[pool])) {
      spares_[pool].push_back(slot);
    } else {
      lru_.release_held(slot);
    }
  }
  pending_stores_.clear();
}

void ExpertService::try_finish_deferred_stores() {
  std::unique_lock<std::mutex> lock(call_mutex_, std::try_to_lock);
  if (!lock.owns_lock()) {
    return;
  }
  try {
    if (victims_) {
      finish_deferred_stores();
    }
  } catch (const std::exception& error) {
    pending_stores_.clear();
    fail(MailboxError::Io, std::string("ExpertService: victim cache: ") + error.what());
  }
  has_pending_stores_.store(false, std::memory_order_relaxed);
}

void ExpertService::release_spares() {
  if (victims_) {
    finish_deferred_stores();
  }
  has_pending_stores_.store(false, std::memory_order_relaxed);
  for (std::vector<int32_t>& spares : spares_) {
    for (int32_t spare : spares) {
      lru_.release_held(spare);
    }
    spares.clear();
  }
  std::fill(can_claim_spares_.begin(), can_claim_spares_.end(), 1);
}

std::vector<ExpertLoad> ExpertService::split_victim_hits(
    int layer_id,
    const std::vector<ExpertLoad>& loads,
    std::vector<std::pair<int32_t, int32_t>>& hits,
    std::vector<int32_t>* hit_experts) {
  std::vector<ExpertLoad> reads;
  for (const auto& [expert, index] : loads) {
    bool is_purged = false;
    int32_t entry = victims_->pin(layer_id * num_experts_ + expert, is_purged);
    stats_.victim_drops[layer_id] += is_purged;
    if (entry == NO_ENTRY) {
      reads.emplace_back(expert, index);
    } else {
      hits.emplace_back(entry, index);
      if (hit_experts != nullptr) {
        hit_experts->push_back(expert);
      }
    }
  }
  return reads;
}

void ExpertService::finish_buffer(PrefillBuffer& buffer, int64_t wait_ns) {
  buffer.is_waited = true;
  ReadBatch& batch = *buffer.batch;
  stats_.read_wait_ns[batch.layer_id] += wait_ns;
  stats_.experts_read[batch.layer_id] += batch.experts_read;
  stats_.bytes_read[batch.layer_id] += batch.bytes_read.load(std::memory_order_relaxed);
  if (victims_) {
    for (int32_t entry : buffer.entries) {
      victims_->unpin(entry);
    }
    stats_.victim_buffer_hits[batch.layer_id] += static_cast<int64_t>(buffer.entries.size());
    buffer.entries.clear();
  }
}

void ExpertService::fill_initial(const std::vector<int32_t>& flat_ids) {
  stop_warm_fill();
  std::lock_guard<std::mutex> lock(call_mutex_);
  check_healthy();
  drop_refills();
  release_spares();
  for (PrefillBuffer& buffer : buffers_) {
    if (!buffer.is_waited) {
      auto started = std::chrono::steady_clock::now();
      wait_for(*buffer.batch);
      finish_buffer(buffer, nanoseconds_since(started));
    }
    buffer.layer_id = -1;
  }
  if (victims_) {
    victims_->clear();
  }
  std::vector<int32_t> slots = lru_.fill(flat_ids);
  std::vector<std::vector<ExpertLoad>> loads(num_layers_);
  for (size_t j = 0; j < flat_ids.size(); ++j) {
    loads[flat_ids[j] / num_experts_].emplace_back(flat_ids[j] % num_experts_, slots[j]);
  }
  std::vector<std::unique_ptr<ReadBatch>> batches;
  for (int layer_id = 0; layer_id < num_layers_; ++layer_id) {
    if (!loads[layer_id].empty()) {
      batches.push_back(std::make_unique<ReadBatch>());
      submit(*batches.back(), layer_id, loads[layer_id]);
    }
  }
  std::string error;
  for (const auto& batch : batches) {
    wait_for(*batch);
    if (error.empty()) {
      error = batch->error;
    }
  }
  if (!error.empty()) {
    fail(MailboxError::Io, error);
    throw ReadError(error);
  }
}

std::vector<int32_t>
ExpertService::ensure_experts(int layer_id, const std::vector<int32_t>& expert_ids, uint32_t step) {
  std::lock_guard<std::mutex> lock(call_mutex_);
  check_healthy();
  return std::move(serve(layer_id, expert_ids, step).slots);
}

SlotAssignment
ExpertService::serve(int layer_id, const std::vector<int32_t>& expert_ids, uint32_t step) {
  for (const PrefillBuffer& buffer : buffers_) {
    if (!buffer.is_waited) {
      throw std::logic_error(
          "ExpertService: prefill layer " + std::to_string(buffer.layer_id) +
          " is still being read into its prefill buffer; wait for it first");
    }
  }
  if (!warm_read_.empty()) {
    publish_warm(layer_id, expert_ids);
  }
  if (victims_ && !pending_stores_.empty()) {
    // An expert whose store is still deferred is wanted again: store it first (a victim hit).
    for (int32_t expert : expert_ids) {
      if (pending_slot_of_[layer_id * num_experts_ + expert] >= 0) {
        finish_deferred_stores();
        break;
      }
    }
  }
  // A miss on an expert the refill is reading takes that read (moved ahead of the background)
  // and its slot instead of reading it again: it stays a load, as the GPU found it absent.
  // The other finished refill reads are mapped; the GPU asked for none of them.
  std::vector<std::pair<int32_t, int32_t>> joined;
  std::vector<std::shared_ptr<ReadBatch>> joined_batches;
  if (!refills_.empty()) {
    for (int32_t expert : expert_ids) {
      int32_t flat_id = layer_id * num_experts_ + expert;
      int32_t i = refill_of_[flat_id];
      if (i < 0) {
        continue;
      }
      Refill& refill = refills_[i];
      auto load = std::find_if(refill.loads.begin(), refill.loads.end(), [expert](const auto& l) {
        return l.first == expert;
      });
      joined.emplace_back(expert, load->second);
      refill.loads.erase(load);
      refill_of_[flat_id] = -1;
      ReadBatch* batch = refill.batch.get();
      if (std::find(joined_batches.begin(), joined_batches.end(), refill.batch) ==
          joined_batches.end()) {
        joined_batches.push_back(refill.batch);
        std::lock_guard<std::mutex> queue_lock(queue_mutex_);
        auto moved = std::stable_partition(
            background_.begin(), background_.end(), [batch](const ReadTask& task) {
              return task.batch == batch;
            });
        queue_.insert(queue_.begin(), background_.begin(), moved);
        background_.erase(background_.begin(), moved);
      }
    }
    if (!joined_batches.empty()) {
      queue_ready_.notify_all();
    }
    publish_done_refills(step);
  }
  SlotAssignment assignment;
  try {
    assignment = lru_.resolve(layer_id, expert_ids, step);
  } catch (const std::runtime_error&) {
    // The scheduler fits a step's experts to its pools counting every slot: the held ones
    // (refill reads, spares and deferred stores) go back, and the pool holds none until the
    // next prefill.
    int32_t pool = lru_.pool_of_layer(layer_id);
    bool has_spares = victims_ && !(spares_[pool].empty() && pending_stores_.empty());
    if (refills_.empty() && !has_spares) {
      throw;
    }
    drop_refills();
    if (has_spares) {
      release_spares();
      can_claim_spares_[pool] = 0;
    }
    assignment = lru_.resolve(layer_id, expert_ids, step);
  }
  int64_t num_loads = static_cast<int64_t>(assignment.loads.size());
  stats_.hits[layer_id] += static_cast<int64_t>(expert_ids.size()) - num_loads;
  stats_.misses[layer_id] += num_loads;
  if (num_loads == 0) {
    return assignment;
  }
  // A joined expert moves from its victim slot, left free and unread, to its refill slot.
  std::vector<ExpertLoad> to_read;
  for (auto& load : assignment.loads) {
    auto join = std::find_if(
        joined.begin(), joined.end(), [&load](const auto& j) { return j.first == load.first; });
    if (join == joined.end()) {
      to_read.push_back(load);
      continue;
    }
    int32_t victim = load.second;
    lru_.move_load(victim, join->second);
    lru_.release_held(victim);
    std::replace(assignment.slots.begin(), assignment.slots.end(), victim, join->second);
    load.second = join->second;
  }
  stats_.requests[layer_id] += 1;
  auto started = std::chrono::steady_clock::now();
  if (!victims_) {
    submit(ensure_batch_, layer_id, to_read);
  } else {
    // A read's or a hit's slot may be an evicted one: the reads' row writes wait for the
    // evicted rows to be stored, and the hits are copied in after.
    try {
      std::vector<std::pair<int32_t, int32_t>> hits;
      std::vector<ExpertLoad> reads = split_victim_hits(layer_id, to_read, hits);
      ensure_batch_.is_held.store(true, std::memory_order_relaxed);
      submit(ensure_batch_, layer_id, reads);
      std::vector<int32_t>& spares = spares_[lru_.pool_of_layer(layer_id)];
      for (const auto& [flat_id, slot] : assignment.evicted) {
        auto hit = std::find_if(
            hits.begin(), hits.end(), [slot](const auto& h) { return h.second == slot; });
        if (hit != hits.end() && !spares.empty()) {
          // A victim hit evicting a resident: the hit goes to a spare slot now, and the
          // evicted expert is copied out of its slot (the next spare) once answered.
          int32_t spare = spares.back();
          spares.pop_back();
          lru_.move_load(slot, spare);
          hit->second = spare;
          for (auto& load : assignment.loads) {
            if (load.second == slot) {
              load.second = spare;
            }
          }
          for (int32_t& assigned : assignment.slots) {
            if (assigned == slot) {
              assigned = spare;
            }
          }
          pending_stores_.emplace_back(slot, flat_id);
          pending_slot_of_[flat_id] = slot;
          stats_.deferred_stores[layer_id] += 1;
          continue;
        }
        int32_t entry = victims_->claim(flat_id);
        if (entry != NO_ENTRY) {
          copy_entry(victims_->data(entry), layer_id, -1, slot, true);
          victims_->unpin(entry);
          stats_.victim_stores[layer_id] += 1;
        }
      }
      if (!pending_stores_.empty()) {
        has_pending_stores_.store(true, std::memory_order_relaxed);
      }
      // Spares come from free slots (a prefill leaves some), then circulate; no scan for them
      // once none is left.
      int32_t pool = lru_.pool_of_layer(layer_id);
      auto held = [&] {
        size_t pending = 0;
        for (const auto& [slot, flat_id] : pending_stores_) {
          pending += lru_.pool_of_layer(flat_id / num_experts_) == pool;
        }
        return spares.size() + pending;
      };
      while (can_claim_spares_[pool] && held() < static_cast<size_t>(pool_spares_[pool])) {
        int32_t spare = lru_.claim_free_slot(pool, step);
        if (spare < 0) {
          can_claim_spares_[pool] = 0;
          break;
        }
        spares.push_back(spare);
      }
      ensure_batch_.is_held.store(false, std::memory_order_release);
      for (const auto& [segment_index, expert] : ensure_batch_.held_fills) {
        fill(ensure_batch_, segment_index, expert);
      }
      for (const auto& [entry, slot] : hits) {
        copy_entry(victims_->data(entry), layer_id, -1, slot, false);
        victims_->release(entry);
      }
      stats_.victim_hits[layer_id] += static_cast<int64_t>(hits.size());
    } catch (const std::exception& error) {
      // slot_of already maps the loads, whose rows may be incomplete: no IO thread may wait
      // on the hold, the batch's reads end before the batch is reused, and the cache fails.
      ensure_batch_.is_held.store(false, std::memory_order_release);
      wait_for(ensure_batch_);
      fail(MailboxError::Io, std::string("ExpertService: victim cache: ") + error.what());
      throw;
    }
  }
  for (const std::shared_ptr<ReadBatch>& batch : joined_batches) {
    wait_for(*batch);
    if (!batch->error.empty()) {
      fail(MailboxError::Io, batch->error);
      wait_for(ensure_batch_);
      throw ReadError(batch->error);
    }
  }
  wait_for(ensure_batch_);
  // The checkpoint's reads alone; a miss the victim cache served is no read.
  if (ensure_batch_.experts_read > 0) {
    stats_.read_wait_ns[layer_id] += nanoseconds_since(started);
  }
  stats_.experts_read[layer_id] += ensure_batch_.experts_read;
  stats_.bytes_read[layer_id] += ensure_batch_.bytes_read.load(std::memory_order_relaxed);
  if (!ensure_batch_.error.empty()) {
    fail(MailboxError::Io, ensure_batch_.error);
    throw ReadError(ensure_batch_.error);
  }
  return assignment;
}

void ExpertService::reset_scores() {
  std::lock_guard<std::mutex> lock(call_mutex_);
  lru_.reset_scores();
}

int ExpertService::prefill_buffer_id(int layer_id, int buffer_id, const char* what) const {
  if (buffer_id < 0) {
    return layer_id % 2;
  }
  if (buffer_id > 1) {
    throw std::out_of_range(
        std::string("ExpertService.") + what + ": prefill buffer " + std::to_string(buffer_id) +
        " is neither 0 nor 1");
  }
  return buffer_id;
}

void ExpertService::begin_prefill() {
  stop_warm_fill();
  std::lock_guard<std::mutex> lock(call_mutex_);
  check_healthy();
  // Refill slots may lie under the prefill buffers.
  drop_refills();
  release_spares();
  for (PrefillBuffer& buffer : buffers_) {
    if (!buffer.is_waited) {
      auto started = std::chrono::steady_clock::now();
      wait_for(*buffer.batch);
      finish_buffer(buffer, nanoseconds_since(started));
    }
    buffer.layer_id = -1;
  }
  std::vector<SlotExpert> dropped = lru_.invalidate_prefill_buffers();
  if (victims_) {
    // Their rows hold them until the next prefetch. Each pool keeps its most recently used,
    // stored least recently used first so they end up its newest entries.
    std::vector<int64_t> taken(victims_->num_pools(), 0);
    std::vector<SlotExpert> kept;
    for (const auto& [flat_id, slot] : dropped) {
      int32_t pool = victims_->pool_of(flat_id);
      if (taken[pool] < victims_->capacity(pool)) {
        ++taken[pool];
        kept.emplace_back(flat_id, slot);
      }
    }
    std::vector<std::vector<ReadTask>> stores(num_layers_);
    std::vector<int32_t> entries;
    std::vector<std::unique_ptr<ReadBatch>> batches;
    try {
      for (const auto& [flat_id, slot] : std::views::reverse(kept)) {
        int32_t entry = victims_->claim(flat_id);
        if (entry != NO_ENTRY) {
          int layer_id = flat_id / num_experts_;
          stores[layer_id].push_back(
              {.entry = victims_->data(entry), .index = slot, .is_store = true});
          entries.push_back(entry);
          stats_.victim_stores[layer_id] += 1;
        }
      }
      for (int layer_id = 0; layer_id < num_layers_; ++layer_id) {
        if (!stores[layer_id].empty()) {
          batches.push_back(std::make_unique<ReadBatch>());
          submit(*batches.back(), layer_id, {}, -1, std::move(stores[layer_id]));
        }
      }
      for (const auto& batch : batches) {
        wait_for(*batch);
      }
      for (int32_t entry : entries) {
        victims_->unpin(entry);
      }
    } catch (const std::exception& error) {
      // The submitted stores end before their batches go; the cache fails.
      for (const auto& batch : batches) {
        wait_for(*batch);
      }
      fail(MailboxError::Io, std::string("ExpertService: victim cache: ") + error.what());
      throw;
    }
  }
}

std::vector<int32_t> ExpertService::prefetch_prefill_layer(
    int layer_id,
    const std::vector<int32_t>& order,
    int reads_ahead,
    int buffer_id) {
  std::lock_guard<std::mutex> lock(call_mutex_);
  check_healthy();
  check_layer(layer_id, "prefetch_prefill_layer");
  buffer_id = prefill_buffer_id(layer_id, buffer_id, "prefetch_prefill_layer");
  if (!order.empty()) {
    std::vector<uint8_t> seen(num_experts_, 0);
    for (int32_t expert : order) {
      if (expert < 0 || expert >= num_experts_ || seen[expert]) {
        throw std::invalid_argument(
            "ExpertService.prefetch_prefill_layer: the order must name every expert once");
      }
      seen[expert] = 1;
    }
    if (order.size() != static_cast<size_t>(num_experts_)) {
      throw std::invalid_argument(
          "ExpertService.prefetch_prefill_layer: the order must name every expert once");
    }
  }
  PrefillBuffer& buffer = buffers_[buffer_id];
  // Not once waited: a forward that runs the layer again reads it again.
  if (buffer.layer_id == layer_id && !buffer.is_waited) {
    return buffer.slot_map;
  }
  if (!buffer.is_waited) {
    throw std::logic_error(
        "ExpertService.prefetch_prefill_layer: prefill buffer " + std::to_string(buffer_id) +
        " still reads layer " + std::to_string(buffer.layer_id) + ", which was never waited");
  }
  SlotAssignment assignment = lru_.prefill_slot_map(layer_id);
  buffer.layer_id = layer_id;
  buffer.slot_map = std::move(assignment.slots);
  buffer.is_waited = false;
  buffer.unqueued.clear();
  // A cached expert is copied in and stays cached, pinned until the buffer is waited.
  try {
    std::vector<std::pair<int32_t, int32_t>> hits;
    std::vector<int32_t> hit_experts;
    std::vector<ExpertLoad> reads = victims_
        ? split_victim_hits(layer_id, assignment.loads, hits, &hit_experts)
        : assignment.loads;
    buffer.entry_of_expert.assign(num_experts_, NO_ENTRY);
    for (size_t j = 0; j < hits.size(); ++j) {
      buffer.entry_of_expert[hit_experts[j]] = hits[j].first;
      buffer.entries.push_back(hits[j].first);
    }
    if (order.empty() || records_[layer_id].stride == 0) {
      std::vector<ReadTask> copies;
      for (size_t j = 0; j < hits.size(); ++j) {
        const auto& [entry, row] = hits[j];
        copies.push_back({.entry = victims_->data(entry), .index = row, .expert = hit_experts[j]});
      }
      submit(*buffer.batch, layer_id, reads, buffer_id, std::move(copies));
      return buffer.slot_map;
    }
    // In order: every absent expert has its row; the first reads_ahead are queued.
    ReadBatch& batch = *buffer.batch;
    begin_batch(batch, layer_id, assignment.loads, buffer_id);
    batch.experts_read = static_cast<int64_t>(reads.size());
    fill_rows(batch);
    size_t head =
        reads_ahead < 0 ? order.size() : std::min(order.size(), static_cast<size_t>(reads_ahead));
    std::vector<int32_t> ahead;
    for (size_t j = 0; j < order.size(); ++j) {
      if (buffer.slot_map[order[j]] < 0) {
        (j < head ? ahead : buffer.unqueued).push_back(order[j]);
      }
    }
    queue_prefill_experts(buffer, ahead);
  } catch (const std::exception& error) {
    // The pool already maps the layer's experts to buffer rows nothing will fill.
    fail(MailboxError::Io, std::string("ExpertService: victim cache: ") + error.what());
    throw;
  }
  return buffer.slot_map;
}

int64_t ExpertService::route_prefill_layer(
    int layer_id,
    const std::vector<int32_t>& routed,
    int buffer_id) {
  std::lock_guard<std::mutex> lock(call_mutex_);
  check_healthy();
  check_layer(layer_id, "route_prefill_layer");
  PrefillBuffer& buffer = buffers_[prefill_buffer_id(layer_id, buffer_id, "route_prefill_layer")];
  if (buffer.layer_id != layer_id || buffer.is_waited) {
    throw std::logic_error(
        "ExpertService.route_prefill_layer: layer " + std::to_string(layer_id) +
        " is not prefetched, or already waited");
  }
  std::vector<uint8_t> is_routed(num_experts_, 0);
  for (int32_t expert : routed) {
    if (expert < 0 || expert >= num_experts_) {
      throw std::out_of_range(
          "ExpertService.route_prefill_layer: expert " + std::to_string(expert) +
          " is out of range");
    }
    is_routed[expert] = 1;
  }
  ReadBatch& batch = *buffer.batch;
  // The queued loads of unrouted experts that have not begun.
  std::vector<int32_t> dropped;
  int64_t dropped_tasks = 0;
  {
    std::lock_guard<std::mutex> queue_lock(queue_mutex_);
    auto kept_end = std::remove_if(queue_.begin(), queue_.end(), [&](const ReadTask& task) {
      if (task.batch != &batch || task.expert < 0 || is_routed[task.expert]) {
        return false;
      }
      dropped.push_back(task.expert);
      return true;
    });
    dropped_tasks = static_cast<int64_t>(queue_.end() - kept_end);
    queue_.erase(kept_end, queue_.end());
  }
  batch.remaining.fetch_sub(dropped_tasks, std::memory_order_release);
  // The unqueued: the routed ones now, the others never.
  std::vector<int32_t> late;
  for (int32_t expert : buffer.unqueued) {
    (is_routed[expert] ? late : dropped).push_back(expert);
  }
  buffer.unqueued.clear();
  queue_prefill_experts(buffer, late);
  // Dropped copies give their entries back; dropped reads are no reads.
  for (int32_t expert : dropped) {
    int32_t entry = buffer.entry_of_expert[expert];
    if (entry != NO_ENTRY) {
      victims_->unpin(entry);
      buffer.entries.erase(std::find(buffer.entries.begin(), buffer.entries.end(), entry));
      buffer.entry_of_expert[expert] = NO_ENTRY;
    } else {
      batch.experts_read -= 1;
    }
  }
  int64_t unrouted = 0;
  for (int32_t expert = 0; expert < num_experts_; ++expert) {
    unrouted += buffer.slot_map[expert] < 0 && !is_routed[expert];
  }
  int64_t num_dropped = static_cast<int64_t>(dropped.size());
  stats_.experts_dropped[layer_id] += num_dropped;
  stats_.experts_wasted[layer_id] += unrouted - num_dropped;
  return num_dropped;
}

void ExpertService::wait_prefill_layer(int layer_id, int buffer_id) {
  std::lock_guard<std::mutex> lock(call_mutex_);
  check_healthy();
  check_layer(layer_id, "wait_prefill_layer");
  PrefillBuffer& buffer = buffers_[prefill_buffer_id(layer_id, buffer_id, "wait_prefill_layer")];
  if (buffer.layer_id != layer_id) {
    throw std::logic_error(
        "ExpertService.wait_prefill_layer: layer " + std::to_string(layer_id) +
        " is not prefetched");
  }
  if (buffer.is_waited) {
    return;
  }
  auto started = std::chrono::steady_clock::now();
  wait_for(*buffer.batch);
  finish_buffer(buffer, nanoseconds_since(started));
  if (!buffer.batch->error.empty()) {
    buffer.layer_id = -1;
    throw std::runtime_error(buffer.batch->error);
  }
}

int64_t ExpertService::refill(
    const std::vector<std::vector<int32_t>>& plan,
    int group,
    const std::vector<int32_t>& tail,
    int32_t tail_from) {
  // A warm fill claims slots on its own thread: the refill replaces it.
  stop_warm_fill();
  std::lock_guard<std::mutex> lock(call_mutex_);
  check_healthy();
  if (plan.size() != static_cast<size_t>(num_layers_) || group < 1) {
    throw std::invalid_argument(
        "ExpertService.refill: the plan must list each layer's experts, group must be >= 1");
  }
  for (int32_t flat_id : tail) {
    if (flat_id < 0 || flat_id >= num_layers_ * num_experts_) {
      throw std::out_of_range(
          "ExpertService.refill: tail flat id " + std::to_string(flat_id) + " is out of range");
    }
  }
  drop_refills();
  for (const PrefillBuffer& buffer : buffers_) {
    if (!buffer.is_waited) {
      throw std::logic_error("ExpertService.refill: a prefill buffer is still being read");
    }
  }
  if (victims_) {
    // An expert is never both in a slot and in the victim cache: a deferred store's expert
    // is stored now, and the victim cache's experts are left to its hits.
    finish_deferred_stores();
    has_pending_stores_.store(false, std::memory_order_relaxed);
  }
  // Every planned expert stays: none is a victim of another's read.
  std::vector<uint8_t> is_protected(static_cast<size_t>(num_layers_) * num_experts_, 0);
  size_t num_ranks = 0;
  for (int layer_id = 0; layer_id < num_layers_; ++layer_id) {
    for (int32_t expert : plan[layer_id]) {
      if (expert < 0 || expert >= num_experts_) {
        throw std::out_of_range(
            "ExpertService.refill: expert " + std::to_string(expert) + " is out of range");
      }
      is_protected[layer_id * num_experts_ + expert] = 1;
    }
    num_ranks = std::max(num_ranks, plan[layer_id].size());
  }
  // The absent planned experts per pool, in read order: rank groups, then layers.
  std::vector<std::vector<int32_t>> wanted(lru_.num_pools());
  for (size_t first = 0; first < num_ranks; first += group) {
    for (int layer_id = 0; layer_id < num_layers_; ++layer_id) {
      const std::vector<int32_t>& experts = plan[layer_id];
      for (size_t rank = first; rank < std::min(first + group, experts.size()); ++rank) {
        int32_t flat_id = layer_id * num_experts_ + experts[rank];
        if (!lru_.is_resident(flat_id) && !(victims_ && victims_->holds(flat_id))) {
          wanted[lru_.pool_of_layer(layer_id)].push_back(flat_id);
        }
      }
    }
  }
  // Each pool's victims go to its wanted experts in order; the rest are not read.
  std::vector<int32_t> slot_of_wanted(static_cast<size_t>(num_layers_) * num_experts_, -1);
  for (int32_t pool = 0; pool < lru_.num_pools(); ++pool) {
    int64_t count =
        std::min<int64_t>(static_cast<int64_t>(wanted[pool].size()), lru_.pool_slots(pool) / 2);
    std::vector<int32_t> slots = lru_.take_victims(pool, count, is_protected);
    for (size_t j = 0; j < slots.size(); ++j) {
      slot_of_wanted[wanted[pool][j]] = slots[j];
    }
  }
  // The evicted experts' rows are overwritten without a victim cache store: only speed changes.
  int64_t num_reads = 0;
  for (size_t first = 0; first < num_ranks; first += group) {
    for (int layer_id = 0; layer_id < num_layers_; ++layer_id) {
      const std::vector<int32_t>& experts = plan[layer_id];
      std::vector<ExpertLoad> loads;
      for (size_t rank = first; rank < std::min(first + group, experts.size()); ++rank) {
        int32_t flat_id = layer_id * num_experts_ + experts[rank];
        if (slot_of_wanted[flat_id] >= 0) {
          loads.emplace_back(experts[rank], slot_of_wanted[flat_id]);
          refill_of_[flat_id] = static_cast<int32_t>(refills_.size());
        }
      }
      if (loads.empty()) {
        continue;
      }
      std::sort(loads.begin(), loads.end());
      num_reads += static_cast<int64_t>(loads.size());
      refills_.push_back({std::make_shared<ReadBatch>(), loads});
      submit(*refills_.back().batch, layer_id, loads, -1, {}, true);
    }
  }
  // Elastic grow: the tail's absent experts not planned above go, in order, into the unused
  // slots from tail_from on (the decode-only ones), evicting nothing; read behind the plan's.
  std::vector<std::vector<ExpertLoad>> tail_loads(num_layers_);
  auto submit_tail = [&](int layer_id) {
    std::vector<ExpertLoad> loads = std::move(tail_loads[layer_id]);
    tail_loads[layer_id].clear();
    if (loads.empty()) {
      return;
    }
    std::sort(loads.begin(), loads.end());
    for (const auto& [expert, slot] : loads) {
      refill_of_[layer_id * num_experts_ + expert] = static_cast<int32_t>(refills_.size());
    }
    num_reads += static_cast<int64_t>(loads.size());
    refills_.push_back({std::make_shared<ReadBatch>(), loads});
    submit(*refills_.back().batch, layer_id, loads, -1, {}, true);
  };
  std::vector<int32_t> next_from(lru_.num_pools(), tail_from);
  for (int32_t flat_id : tail) {
    int layer_id = flat_id / num_experts_;
    int32_t pool = lru_.pool_of_layer(layer_id);
    if (is_protected[flat_id] || lru_.is_resident(flat_id) ||
        (victims_ && victims_->holds(flat_id)) || next_from[pool] < 0) {
      continue;
    }
    is_protected[flat_id] = 1;
    int32_t slot = lru_.claim_unused_slot(pool, next_from[pool]);
    next_from[pool] = slot < 0 ? -1 : slot + 1;
    if (slot < 0) {
      continue;
    }
    tail_loads[layer_id].emplace_back(flat_id % num_experts_, slot);
    if (tail_loads[layer_id].size() == REFILL_TAIL_BATCH) {
      submit_tail(layer_id);
    }
  }
  for (int layer_id = 0; layer_id < num_layers_; ++layer_id) {
    submit_tail(layer_id);
  }
  return num_reads;
}

void ExpertService::publish_done_refills(uint32_t step) {
  bool is_all_published = true;
  for (Refill& refill : refills_) {
    if (refill.is_published) {
      continue;
    }
    const ReadBatch& batch = *refill.batch;
    if (batch.remaining.load(std::memory_order_acquire) != 0) {
      is_all_published = false;
      continue;
    }
    for (const auto& [expert, slot] : refill.loads) {
      int32_t flat_id = batch.layer_id * num_experts_ + expert;
      refill_of_[flat_id] = -1;
      // A failed read maps nothing (a miss reads its expert again), nor does a read whose
      // expert a miss loaded meanwhile.
      if (!batch.error.empty() || !lru_.place_held(slot, flat_id, step)) {
        lru_.release_held(slot);
      }
    }
    refill.is_published = true;
  }
  if (is_all_published) {
    refills_.clear();
  }
}

void ExpertService::drop_refills() {
  if (refills_.empty()) {
    return;
  }
  {
    std::lock_guard<std::mutex> queue_lock(queue_mutex_);
    for (const ReadTask& task : background_) {
      task.batch->remaining.fetch_sub(1, std::memory_order_release);
    }
    background_.clear();
  }
  for (Refill& refill : refills_) {
    wait_for(*refill.batch);
    if (refill.is_published) {
      continue;
    }
    // Its rows may be partial: the slots go back empty.
    for (const auto& [expert, slot] : refill.loads) {
      refill_of_[refill.batch->layer_id * num_experts_ + expert] = -1;
      lru_.release_held(slot);
    }
  }
  refills_.clear();
}

ExpertServiceStats ExpertService::stats() {
  ExpertServiceStats stats;
  {
    std::lock_guard<std::mutex> lock(call_mutex_);
    stats = stats_;
    if (victims_) {
      stats.victim_entries = victims_->num_entries();
      stats.victim_bytes = victims_->num_bytes();
      stats.victim_locked_bytes = victims_->locked_bytes();
    }
  }
  stats.victim_copy_ns = victim_copy_ns_.load(std::memory_order_relaxed);
  for (int layer_id = 0; layer_id < num_layers_; ++layer_id) {
    // The GPU's counts, read without synchronizing: an older value is fine.
    stats.lookups.push_back(
        std::atomic_ref<uint32_t>(hit_stats_data_[2 * layer_id]).load(std::memory_order_relaxed));
    stats.lookup_hits.push_back(
        std::atomic_ref<uint32_t>(hit_stats_data_[2 * layer_id + 1])
            .load(std::memory_order_relaxed));
  }
  return stats;
}

void ExpertService::purge_victim_cache() {
  std::lock_guard<std::mutex> lock(call_mutex_);
  if (victims_) {
    victims_->purge();
  }
}

void ExpertService::pause_reads(bool is_paused) {
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    is_paused_ = is_paused;
  }
  queue_ready_.notify_all();
}

std::vector<int32_t> ExpertService::victim_cache_ids() {
  std::lock_guard<std::mutex> lock(call_mutex_);
  return victims_ ? victims_->flat_ids() : std::vector<int32_t>();
}

void ExpertService::set_banks(std::vector<mx::array> banks, std::vector<int64_t> bank_bytes) {
  stop_warm_fill();
  std::lock_guard<std::mutex> lock(call_mutex_);
  // A refill's reads write the rows a detach leaves reclaimable.
  drop_refills();
  for (PrefillBuffer& buffer : buffers_) {
    if (!buffer.is_waited) {
      auto started = std::chrono::steady_clock::now();
      wait_for(*buffer.batch);
      finish_buffer(buffer, nanoseconds_since(started));
    }
  }
  if (banks.empty()) {
    // Detached between two mappings of the banks: no read may run until the next set_banks.
    banks_.clear();
    bank_bytes_.clear();
    return;
  }
  int64_t num_banks = static_cast<int64_t>(bank_data_.size());
  if (static_cast<int64_t>(banks.size()) != num_banks) {
    throw std::invalid_argument("ExpertService.set_banks: one array per bank");
  }
  for (int64_t b = 0; b < num_banks; ++b) {
    if (static_cast<uint8_t*>(shared_data(banks[b], "bank " + std::to_string(b))) !=
        bank_data_[b]) {
      throw std::invalid_argument(
          "ExpertService.set_banks: bank " + std::to_string(b) +
          " moved; only its length may change");
    }
    if (2 * buffer_bytes_[b] > static_cast<int64_t>(banks[b].nbytes())) {
      throw std::invalid_argument("ExpertService.set_banks: the prefill buffers outgrow a bank");
    }
  }
  std::vector<int64_t> new_bytes = checked_bank_bytes(banks, std::move(bank_bytes));
  for (int layer_id = 0; layer_id < num_layers_; ++layer_id) {
    int32_t end = lru_.pool_end(lru_.pool_of_layer(layer_id));
    for (int64_t b = 0; b < num_banks; ++b) {
      int64_t offset = destinations_[2 * (layer_id * num_banks + b)];
      int64_t row = destinations_[2 * (layer_id * num_banks + b) + 1];
      if (offset + end * row > new_bytes[b]) {
        throw std::invalid_argument(
            "ExpertService.set_banks: bank " + std::to_string(b) + " ends before layer " +
            std::to_string(layer_id) + "'s slots in use; shrink the pool first");
      }
    }
  }
  banks_ = std::move(banks);
  bank_bytes_ = std::move(new_bytes);
}

void ExpertService::set_pool_end(int32_t pool, int32_t end) {
  stop_warm_fill();
  std::lock_guard<std::mutex> lock(call_mutex_);
  check_healthy();
  if (victims_) {
    throw std::logic_error("ExpertService.set_pool_end: elastic pools take no victim cache");
  }
  // Its held slots may lie past a shrink's end.
  drop_refills();
  release_spares();
  for (PrefillBuffer& buffer : buffers_) {
    if (!buffer.is_waited) {
      auto started = std::chrono::steady_clock::now();
      wait_for(*buffer.batch);
      finish_buffer(buffer, nanoseconds_since(started));
    }
  }
  int64_t num_banks = static_cast<int64_t>(bank_data_.size());
  if (static_cast<int64_t>(banks_.size()) != num_banks) {
    throw std::logic_error("ExpertService.set_pool_end: the banks are detached (set_banks)");
  }
  for (int layer_id = 0; layer_id < num_layers_; ++layer_id) {
    if (lru_.pool_of_layer(layer_id) != pool) {
      continue;
    }
    for (int64_t b = 0; b < num_banks; ++b) {
      int64_t offset = destinations_[2 * (layer_id * num_banks + b)];
      int64_t row = destinations_[2 * (layer_id * num_banks + b) + 1];
      if (offset + static_cast<int64_t>(end) * row > bank_bytes_[b]) {
        throw std::invalid_argument(
            "ExpertService.set_pool_end: bank " + std::to_string(b) + " ends before slot " +
            std::to_string(end) + "; grow the banks first (set_banks)");
      }
    }
  }
  lru_.set_pool_end(pool, end);
}

void ExpertService::warm_fill(
    std::vector<int32_t> flat_ids,
    int32_t pool,
    int32_t from,
    uint32_t step,
    int max_in_flight) {
  stop_warm_fill();
  check_healthy();
  if (victims_) {
    throw std::logic_error("ExpertService.warm_fill: elastic pools take no victim cache");
  }
  if (max_in_flight < 1) {
    throw std::invalid_argument("ExpertService.warm_fill: max_in_flight must be positive");
  }
  int32_t num_ids = num_layers_ * num_experts_;
  for (int32_t flat_id : flat_ids) {
    if (flat_id < 0 || flat_id >= num_ids) {
      throw std::invalid_argument("ExpertService.warm_fill: flat id out of range");
    }
  }
  warm_ids_ = std::move(flat_ids);
  warm_pool_ = pool;
  warm_from_ = from;
  warm_step_ = step;
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    warm_limit_ = max_in_flight;
  }
  is_stopping_warm_.store(false, std::memory_order_release);
  warm_thread_ = std::thread(&ExpertService::warm_loop, this);
}

void ExpertService::stop_warm_fill() {
  if (!warm_thread_.joinable()) {
    return;
  }
  is_stopping_warm_.store(true, std::memory_order_release);
  warm_thread_.join();
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    warm_limit_ = 0;
  }
  std::lock_guard<std::mutex> lock(call_mutex_);
  for (const auto& [flat_id, slot] : warm_read_) {
    lru_.release_held(slot);
    stats_.warm_discarded += 1;
  }
  warm_read_.clear();
}

void ExpertService::publish_warm(int layer_id, const std::vector<int32_t>& expert_ids) {
  for (const auto& [flat_id, slot] : warm_read_) {
    bool is_requested = flat_id / num_experts_ == layer_id &&
        std::find(expert_ids.begin(), expert_ids.end(), flat_id % num_experts_) != expert_ids.end();
    if (!is_requested && lru_.place_held(slot, flat_id, warm_step_)) {
      stats_.warm_placed += 1;
    } else {
      lru_.release_held(slot);
      stats_.warm_discarded += 1;
    }
  }
  warm_read_.clear();
}

void ExpertService::cancel_warm_reads() {
  int64_t cancelled = 0;
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    cancelled = static_cast<int64_t>(warm_queue_.size());
    warm_queue_.clear();
  }
  warm_batch_.remaining.fetch_sub(cancelled, std::memory_order_release);
}

void ExpertService::warm_loop() {
  // Behind the IO threads and the coordinator: decode's misses come first.
  pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
  // One layer's experts a batch (a ReadBatch reads one layer), from a window of the list.
  const size_t batch_experts = 8;
  const size_t window = 256;
  std::vector<uint8_t> is_taken(warm_ids_.size(), 0);
  size_t next = 0;
  bool is_out_of_slots = false;
  while (!is_out_of_slots && !is_stopping_warm_.load(std::memory_order_acquire)) {
    std::vector<ExpertLoad> loads;
    int layer_id = -1;
    {
      std::lock_guard<std::mutex> lock(call_mutex_);
      if (has_failed_.load(std::memory_order_acquire)) {
        return;
      }
      while (next < warm_ids_.size() && is_taken[next]) {
        ++next;
      }
      if (next == warm_ids_.size()) {
        return;
      }
      layer_id = warm_ids_[next] / num_experts_;
      for (size_t j = next; j < warm_ids_.size() && j < next + window; ++j) {
        if (loads.size() == batch_experts) {
          break;
        }
        int32_t flat_id = warm_ids_[j];
        if (is_taken[j] || flat_id / num_experts_ != layer_id) {
          continue;
        }
        is_taken[j] = 1;
        if (lru_.slot_of(flat_id) >= 0) {
          continue;
        }
        int32_t slot = lru_.claim_unused_slot(warm_pool_, warm_from_);
        if (slot < 0) {
          is_out_of_slots = true;
          break;
        }
        loads.emplace_back(flat_id % num_experts_, slot);
      }
      if (loads.empty()) {
        continue;
      }
      submit(warm_batch_, layer_id, loads);
    }
    bool is_cancelled = false;
    while (warm_batch_.remaining.load(std::memory_order_acquire) != 0) {
      if (!is_cancelled && is_stopping_warm_.load(std::memory_order_acquire)) {
        cancel_warm_reads();
        is_cancelled = true;
        continue;
      }
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    std::lock_guard<std::mutex> lock(call_mutex_);
    bool is_whole = !is_cancelled && warm_batch_.error.empty();
    for (const auto& [expert, slot] : loads) {
      if (is_whole) {
        // Mapped only in serve, before its reply: mapped mid-step, a row the GPU found absent
        // would be a miss the cache no longer sees.
        warm_read_.emplace_back(layer_id * num_experts_ + expert, slot);
      } else {
        lru_.release_held(slot);
        stats_.warm_discarded += 1;
      }
    }
    stats_.warm_bytes_read += warm_batch_.bytes_read.load(std::memory_order_relaxed);
    if (!warm_batch_.error.empty()) {
      fail(MailboxError::Io, warm_batch_.error);
      return;
    }
  }
}

} // namespace ftmetal
