#include "common/core/budget_tile_gate.hpp"

#include <memory>
#include <utility>

namespace alphashape::core {

MemoryBudget& active_budget() {
    MemoryBudget* published = current_budget();
    return published != nullptr ? *published : MemoryBudget::global();
}

BudgetTileGate::BudgetTileGate(MemoryBudget& budget, std::chrono::milliseconds timeout)
    : budget_(&budget), timeout_(timeout) {}

std::shared_ptr<void> BudgetTileGate::acquire(std::uint64_t bytes) {
    if (bytes == 0) {
        return nullptr;
    }
    // The permit is move-only; wrap it in a shared_ptr so the store can hold it
    // as an opaque token and release the reservation when the buffer dies.
    auto permit = std::make_shared<BudgetPermit>(budget_->reserve(bytes, {}, timeout_));
    return std::static_pointer_cast<void>(permit);
}

}  // namespace alphashape::core
