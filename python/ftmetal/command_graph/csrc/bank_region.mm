#include "bank_region.h"

#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string>

#include "mlx/allocator.h"

namespace ftmetal {

namespace {

int64_t page_bytes() {
  return static_cast<int64_t>(sysconf(_SC_PAGESIZE));
}

int64_t whole_pages(int64_t nbytes) {
  int64_t page = page_bytes();
  return (nbytes + page - 1) / page * page;
}

void check_range(uintptr_t address, int64_t nbytes, const char* what) {
  if (address == 0 || address % static_cast<uintptr_t>(page_bytes()) != 0 || nbytes <= 0) {
    throw std::invalid_argument(std::string(what) + ": a page-aligned address and bytes > 0");
  }
}

} // namespace

uintptr_t region_allocate(int64_t nbytes) {
  if (nbytes <= 0) {
    throw std::invalid_argument("region_allocate: bytes must be positive");
  }
  void* data =
      mmap(nullptr, whole_pages(nbytes), PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
  if (data == MAP_FAILED) {
    throw std::runtime_error(std::string("region_allocate: mmap: ") + std::strerror(errno));
  }
  return reinterpret_cast<uintptr_t>(data);
}

void region_advise(uintptr_t address, int64_t nbytes, bool is_reusable) {
  check_range(address, nbytes, "region_advise");
  int advice = is_reusable ? MADV_FREE_REUSABLE : MADV_FREE_REUSE;
  if (madvise(reinterpret_cast<void*>(address), whole_pages(nbytes), advice) != 0) {
    throw std::runtime_error(std::string("region_advise: madvise: ") + std::strerror(errno));
  }
}

mx::array region_array(uintptr_t address, int64_t nbytes, int64_t width) {
  check_range(address, nbytes, "region_array");
  if (width <= 0 || nbytes % width != 0 || nbytes / width > INT32_MAX) {
    throw std::invalid_argument("region_array: bytes must be whole rows of width, < 2^31 rows");
  }
  // A copy here would double the bank: fail instead of MLX's copying fallback.
  mx::allocator::Buffer buffer =
      mx::allocator::make_buffer(reinterpret_cast<void*>(address), whole_pages(nbytes));
  if (buffer.ptr() == nullptr) {
    throw std::runtime_error("region_array: Metal refused a no-copy buffer over the range");
  }
  return mx::array(
      buffer,
      mx::Shape{static_cast<int32_t>(nbytes / width), static_cast<int32_t>(width)},
      mx::uint8,
      [](mx::allocator::Buffer released) { mx::allocator::release(released); });
}

} // namespace ftmetal
