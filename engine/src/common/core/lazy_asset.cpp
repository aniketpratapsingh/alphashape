#include "common/core/lazy_asset.hpp"

namespace alphashape {

namespace {
std::atomic<std::uint64_t> g_loaded{0};
std::atomic<std::uint64_t> g_carried{0};
}  // namespace

LazyAsset::LazyAsset(std::shared_ptr<LazySource> source, std::vector<LazyRecord> records,
                     Loader loader)
    : source_(std::move(source)), records_(std::move(records)), loader_(std::move(loader)) {}

void LazyAsset::ensure(void* target) const {
    if (loaded()) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (loaded_.load(std::memory_order_relaxed)) {
        return;
    }
    loader_(target, records_);
    g_loaded.fetch_add(1, std::memory_order_relaxed);
    loaded_.store(true, std::memory_order_release);
}

std::uint64_t LazyAsset::payloads_loaded() { return g_loaded.load(); }
void LazyAsset::reset_payloads_loaded() { g_loaded.store(0); }
std::uint64_t LazyAsset::payloads_carried() { return g_carried.load(); }
void LazyAsset::reset_payloads_carried() { g_carried.store(0); }
void LazyAsset::count_carried() { g_carried.fetch_add(1, std::memory_order_relaxed); }

}  // namespace alphashape
