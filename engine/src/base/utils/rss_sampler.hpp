#pragma once

// A background sampler of this process's resident set size.
//
// A long task can record how its memory grew over time without instrumenting
// every allocation: a worker thread reads the platform's RSS figure on a fixed
// interval and stores (elapsed_ms, rss_bytes) pairs in a fixed-size ring. The
// ring bounds memory use, so a sampler left running for hours cannot itself
// grow without limit; once full it overwrites the oldest sample.
//
// The thread is a plain std::thread with an atomic stop flag and a condition
// variable, rather than std::jthread: the toolchains this builds under (clang-cl
// and libc++ on macOS) do not all provide jthread, and the explicit form is
// portable everywhere.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace alphashape::base {

/// One reading: milliseconds since the sampler started, and the RSS then.
struct RssSample {
    std::int64_t elapsed_ms = 0;
    std::uint64_t rss_bytes = 0;
};

class RssSampler {
public:
    /// Start sampling every `interval`, keeping at most `capacity` samples.
    explicit RssSampler(std::chrono::milliseconds interval = std::chrono::milliseconds(200),
                        std::size_t capacity = 4096);
    ~RssSampler();
    RssSampler(const RssSampler&) = delete;
    RssSampler& operator=(const RssSampler&) = delete;

    /// The highest RSS seen so far, or 0 when no sample has been taken.
    std::uint64_t peak() const;

    /// The samples taken so far, oldest first. When the ring has wrapped, only
    /// the most recent `capacity` readings are present.
    std::vector<RssSample> samples() const;

    /// Stop the worker and join it. Idempotent; the destructor calls it.
    void stop();

    /// Write the samples as CSV ("elapsed_ms,rss_bytes") to `path`. Returns
    /// false when the file cannot be opened.
    bool to_csv(const std::string& path) const;

private:
    void run();

    std::chrono::milliseconds interval_;
    std::size_t capacity_;

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::vector<RssSample> ring_;
    std::size_t next_ = 0;   ///< write cursor into ring_
    std::size_t count_ = 0;  ///< number of valid samples (<= capacity_)
    std::uint64_t peak_ = 0;

    std::atomic<bool> stop_{false};
    std::thread thread_;
    std::chrono::steady_clock::time_point start_;
};

}  // namespace alphashape::base
