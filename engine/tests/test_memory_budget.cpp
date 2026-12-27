// Reservation-based memory budget and the RSS sampler.
//
// The budget tests use small, explicit limits so they never depend on how much
// RAM the machine has. The one test that touches real memory (RssSampler.PeakMonotone)
// skips itself when the platform cannot report RSS.

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "base/platform/env.hpp"
#include "base/platform/memory.hpp"
#include "base/utils/rss_sampler.hpp"
#include "common/core/budget_tile_gate.hpp"
#include "common/core/memory_budget.hpp"
#include "common/tasks/registry.hpp"
#include "common/tasks/task.hpp"

namespace alphashape {
namespace {

using core::BudgetError;
using core::BudgetPermit;
using core::MemoryBudget;

constexpr std::uint64_t kMb = 1024ULL * 1024ULL;

/// A task that records whether a budget was published while it ran.
class BudgetProbeTask : public AbstractTask {
public:
    std::string name() const override { return "BudgetProbe"; }
    void declare_params(Params& /*params*/) const override {}
    TargetType target_type() const override { return TargetType::Chunk; }
    void apply(Document& /*document*/, Params& /*params*/, const Progress& /*progress*/) override {
        seen_budget = core::current_budget();
    }
    bool budget_aware() const override { return true; }

    core::MemoryBudget* seen_budget = nullptr;
};

Document document_with_active_chunk() {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("chunk");
    document.set_active_chunk_id(chunk.id());
    return document;
}

TEST(Budget, ReservationIsEnforced) {
    MemoryBudget budget(100 * kMb, "test");
    BudgetPermit first = budget.reserve(60 * kMb);
    EXPECT_TRUE(first.valid());
    EXPECT_EQ(budget.in_use(), 60 * kMb);

    // A second 60 MB cannot fit in the remaining 40 MB; a short timeout makes
    // the wait end quickly.
    EXPECT_THROW(budget.reserve(60 * kMb, {}, std::chrono::milliseconds(10)), BudgetError);
    EXPECT_EQ(budget.in_use(), 60 * kMb);
}

TEST(Budget, ReleaseOnDestruction) {
    MemoryBudget budget(100 * kMb, "test");
    {
        BudgetPermit permit = budget.reserve(80 * kMb);
        EXPECT_EQ(budget.in_use(), 80 * kMb);
    }
    EXPECT_EQ(budget.in_use(), 0U);
    EXPECT_EQ(budget.available_bytes(), 100 * kMb);
}

TEST(Budget, MoveSemantics) {
    MemoryBudget budget(100 * kMb, "test");
    BudgetPermit source = budget.reserve(50 * kMb);
    ASSERT_TRUE(source.valid());

    BudgetPermit moved = std::move(source);
    EXPECT_FALSE(source.valid());
    EXPECT_EQ(source.bytes(), 0U);
    EXPECT_TRUE(moved.valid());
    EXPECT_EQ(moved.bytes(), 50 * kMb);
    EXPECT_EQ(budget.in_use(), 50 * kMb);

    // Move-assigning over a live permit releases the target's old claim first.
    BudgetPermit other = budget.reserve(20 * kMb);
    EXPECT_EQ(budget.in_use(), 70 * kMb);
    other = std::move(moved);
    EXPECT_EQ(budget.in_use(), 50 * kMb);
    EXPECT_FALSE(moved.valid());
    EXPECT_EQ(other.bytes(), 50 * kMb);
}

TEST(Budget, WaitWakesOnRelease) {
    MemoryBudget budget(100 * kMb, "test");
    auto held = std::make_unique<BudgetPermit>(budget.reserve(80 * kMb));

    std::atomic<bool> acquired{false};
    std::thread waiter([&] {
        BudgetPermit permit = budget.reserve(60 * kMb, {}, std::chrono::seconds(5));
        acquired.store(permit.valid());
    });

    // Give the waiter time to block, then release the 80 MB claim.
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    held.reset();
    waiter.join();
    EXPECT_TRUE(acquired.load());
    EXPECT_EQ(budget.in_use(), 0U);
}

TEST(Budget, CancellationAbortsWait) {
    MemoryBudget budget(100 * kMb, "test");
    BudgetPermit held = budget.reserve(80 * kMb);

    std::atomic<bool> cancelled{false};
    Progress progress;
    progress.cancelled = [&] { return cancelled.load(); };

    std::atomic<bool> threw{false};
    std::thread waiter([&] {
        try {
            (void)budget.reserve(60 * kMb, progress, std::chrono::seconds(5));
        } catch (const CancelledError&) {
            threw.store(true);
        }
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    cancelled.store(true);
    waiter.join();
    EXPECT_TRUE(threw.load());
}

TEST(Budget, OversizeThrowsImmediately) {
    MemoryBudget budget(100 * kMb, "test");
    const auto start = std::chrono::steady_clock::now();
    EXPECT_THROW(budget.reserve(200 * kMb, {}, std::chrono::seconds(5)), BudgetError);
    const auto elapsed = std::chrono::steady_clock::now() - start;
    // It must not have waited for the timeout.
    EXPECT_LT(elapsed, std::chrono::seconds(1));
}

TEST(Budget, ProcessMemoryPositive) {
    const core::MemoryStats stats = core::process_memory();
    // RSS is always positive for a running process on every supported platform.
    EXPECT_GT(stats.rss_bytes, 0U);
    EXPECT_GT(stats.peak_rss_bytes, 0U);
    // Peak and current are read at slightly different instants and at different
    // granularities (getrusage reports KB, statm reports pages), so the peak can
    // trail the current figure by a page or two. Allow a small tolerance rather
    // than demanding peak >= current exactly.
    EXPECT_GE(stats.peak_rss_bytes + kMb, stats.rss_bytes);
}

TEST(Budget, GlobalDefaultFromEnv) {
    const std::string previous = platform::get_env("ALPHASHAPE_MEMORY_LIMIT_MB");
    ASSERT_TRUE(platform::set_env("ALPHASHAPE_MEMORY_LIMIT_MB", "123"));
    // A fresh budget with limit 0 re-reads the environment.
    MemoryBudget budget(0, "env");
    EXPECT_EQ(budget.limit(), 123 * kMb);
    EXPECT_NE(core::describe_memory_limit().find("ALPHASHAPE_MEMORY_LIMIT_MB"),
              std::string::npos);
    // Restore whatever was there before.
    platform::set_env("ALPHASHAPE_MEMORY_LIMIT_MB", previous);
}

TEST(Budget, CurrentBudgetSetDuringRunTask) {
    EXPECT_EQ(core::current_budget(), nullptr);

    TaskRegistry registry;
    auto probe = std::make_shared<BudgetProbeTask>();
    registry.register_task(probe);

    Document document = document_with_active_chunk();
    Params params = make_params(registry.require("BudgetProbe"));
    run_task(registry, document, "BudgetProbe", params);

    EXPECT_EQ(probe->seen_budget, &MemoryBudget::global());
    // The guard restored the previous (null) value.
    EXPECT_EQ(core::current_budget(), nullptr);
}

TEST(Budget, ReserveCost) {
    MemoryBudget budget(0, "cost");  // limit 0: no enforcement, pure accounting
    constexpr int kIterations = 100000;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < kIterations; ++i) {
        BudgetPermit permit = budget.reserve(4096);
        (void)permit;
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    const double ns_per_op =
        static_cast<double>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count()) /
        static_cast<double>(kIterations);
    std::cout << "[reserve-cost] " << ns_per_op << " ns/op over " << kIterations
              << " reserve/release pairs\n";
    RecordProperty("reserve_ns_per_op", static_cast<int>(ns_per_op));
#if !defined(ALPHASHAPE_SANITIZED_BUILD)
    EXPECT_LE(ns_per_op, 5000.0);
#endif
}

TEST(Budget, TileGateReservesAndReleases) {
    // The gate turns a store's buffer accounting into budget reservations: a
    // live token holds its bytes, dropping it returns them, and a zero-byte
    // request is a no-op.
    MemoryBudget budget(64 * kMb, "gate");
    core::BudgetTileGate gate(budget);
    EXPECT_EQ(budget.in_use(), 0U);

    std::shared_ptr<void> token = gate.acquire(8 * kMb);
    ASSERT_NE(token, nullptr);
    EXPECT_EQ(budget.in_use(), 8 * kMb);

    std::shared_ptr<void> second = gate.acquire(16 * kMb);
    ASSERT_NE(second, nullptr);
    EXPECT_EQ(budget.in_use(), 24 * kMb);

    token.reset();
    EXPECT_EQ(budget.in_use(), 16 * kMb);
    second.reset();
    EXPECT_EQ(budget.in_use(), 0U);

    EXPECT_EQ(gate.acquire(0), nullptr);
    EXPECT_EQ(budget.in_use(), 0U);
}

TEST(Budget, TileGateRejectsOversize) {
    MemoryBudget budget(4 * kMb, "gate-small");
    core::BudgetTileGate gate(budget);
    EXPECT_THROW(gate.acquire(8 * kMb), BudgetError);
    EXPECT_EQ(budget.in_use(), 0U);
}

TEST(RssSampler, PeakMonotone) {
    if (platform::current_resident_set_bytes() == 0) {
        GTEST_SKIP() << "platform cannot report RSS";
    }
    const std::uint64_t baseline = platform::current_resident_set_bytes();

    base::RssSampler sampler(std::chrono::milliseconds(20), 256);
    // Touch 100 MB of pages so the resident set grows.
    constexpr std::size_t kTouchBytes = 100 * 1024 * 1024;
    std::vector<unsigned char> block(kTouchBytes, 0);
    for (std::size_t i = 0; i < block.size(); i += 4096) {
        block[i] = static_cast<unsigned char>(i & 0xFFU);
    }
    // Let the sampler take a reading after the pages are resident.
    std::this_thread::sleep_for(std::chrono::milliseconds(120));
    sampler.stop();

    const std::uint64_t peak = sampler.peak();
    EXPECT_GE(peak, baseline);
    EXPECT_GE(peak, baseline + 80 * kMb);
    EXPECT_FALSE(sampler.samples().empty());
    // Keep the block alive until after the measurement.
    EXPECT_EQ(block.front(), 0U);
}

}  // namespace
}  // namespace alphashape
