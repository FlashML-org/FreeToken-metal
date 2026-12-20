// Elastic expert banks: one anonymous VM range per bank, mapped as MLX arrays of two lengths over
// the same addresses, so a bank grows or shrinks without moving a row.
#pragma once

#include <cstdint>

#include "mlx/array.h"

namespace mx = mlx::core;

namespace ftmetal {

// A page-aligned anonymous range of nbytes rounded up to whole pages, never unmapped.
uintptr_t region_allocate(int64_t nbytes);

// MADV_FREE_REUSABLE (the OS may take the pages, contents lost) or MADV_FREE_REUSE.
void region_advise(uintptr_t address, int64_t nbytes, bool is_reusable);

// An evaluated uint8 [nbytes / width, width] array over the range on a no-copy MLX buffer.
mx::array region_array(uintptr_t address, int64_t nbytes, int64_t width);

} // namespace ftmetal
