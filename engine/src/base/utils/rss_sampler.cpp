#include "base/utils/rss_sampler.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "base/platform/memory.hpp"

namespace alphashape::base {

RssSampler::RssSampler(std::chrono::milliseconds interval, std::size_t capacity)
    : interval_(interval.count() > 0 ? interval : std::chrono::milliseconds(1)),
      capacity_(capacity == 0 ? 1 : capacity),
      start_(std::chrono::steady_clock::now()) {
    ring_.resize(capacity_);
    thread_ = std::thread([this] { run(); });
}

RssSampler::~RssSampler() { stop(); }

void RssSampler::run() {
    std::unique_lock<std::mutex> lock(mutex_);
    while (!stop_.load(std::memory_order_acquire)) {
        // Wait for the interval, but wake early when stop() asks us to.
        cv_.wait_for(lock, interval_, [this] { return stop_.load(std::memory_order_acquire); });
        if (stop_.load(std::memory_order_acquire)) {
            break;
        }
        const auto now = std::chrono::steady_clock::now();
        const auto elapsed =
            std::chrono::duration_cast<std::chrono::milliseconds>(now - start_).count();
        const std::uint64_t rss = platform::current_resident_set_bytes();
        ring_[next_] = RssSample{static_cast<std::int64_t>(elapsed), rss};
        next_ = (next_ + 1) % capacity_;
        if (count_ < capacity_) {
            ++count_;
        }
        peak_ = std::max(peak_, rss);
    }
}

std::uint64_t RssSampler::peak() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return peak_;
}

std::vector<RssSample> RssSampler::samples() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    std::vector<RssSample> out;
    out.reserve(count_);
    // Oldest first: when the ring has wrapped, the oldest live sample sits at
    // next_ (the slot about to be overwritten).
    const std::size_t begin = count_ < capacity_ ? 0 : next_;
    for (std::size_t i = 0; i < count_; ++i) {
        out.push_back(ring_[(begin + i) % capacity_]);
    }
    return out;
}

void RssSampler::stop() {
    if (stop_.exchange(true, std::memory_order_acq_rel)) {
        return;  // already stopped
    }
    // Take the lock before notifying so a worker that has just evaluated its
    // predicate but not yet entered wait_for cannot miss the wake-up.
    {
        const std::lock_guard<std::mutex> lock(mutex_);
    }
    cv_.notify_all();
    if (thread_.joinable()) {
        thread_.join();
    }
}

bool RssSampler::to_csv(const std::string& path) const {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) {
        return false;
    }
    file << "elapsed_ms,rss_bytes\n";
    for (const RssSample& sample : samples()) {
        file << sample.elapsed_ms << ',' << sample.rss_bytes << '\n';
    }
    return static_cast<bool>(file);
}

}  // namespace alphashape::base
