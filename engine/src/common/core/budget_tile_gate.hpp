#pragma once

// A TileMemoryGate backed by the reservation-based MemoryBudget.
//
// TiledRasterStore calls acquire() before it holds a decoded or compressed
// buffer and keeps the returned token alive while the buffer is resident. This
// adapter turns each acquire() into a MemoryBudget reservation, so a store's
// cache and streaming buffers are counted against the same budget the task
// runner publishes. Dropping the token releases the reservation.
//
// The gate is a thin seam: it owns no memory itself and adds no policy beyond
// the budget's own limit. A zero-byte request returns a null token (nothing to
// account for).

#include <chrono>
#include <cstdint>
#include <memory>

#include "common/core/memory_budget.hpp"
#include "model/raster/tiled_raster_store.hpp"

namespace alphashape::core {

/// The budget a task should charge against: the one the task runner published
/// for the current thread, or the process-wide global budget outside a task.
MemoryBudget& active_budget();

/// Reserves from a MemoryBudget for every buffer a TiledRasterStore holds.
class BudgetTileGate : public TileMemoryGate {
public:
    /// `timeout` bounds how long a single acquire() waits for room. A request
    /// larger than the whole budget throws BudgetError immediately (the
    /// budget's own rule); a request that cannot fit within the timeout also
    /// throws BudgetError.
    explicit BudgetTileGate(MemoryBudget& budget,
                            std::chrono::milliseconds timeout = std::chrono::seconds(30));

    /// Reserve `bytes` and return a token that releases them on destruction.
    /// Returns nullptr for a zero-byte request.
    std::shared_ptr<void> acquire(std::uint64_t bytes) override;

private:
    MemoryBudget* budget_;
    std::chrono::milliseconds timeout_;
};

}  // namespace alphashape::core
