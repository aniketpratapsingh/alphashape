// RunLengthLabels: the per-row run container that replaces the dense int32
// seam-label vector. Every operation must agree with a dense reference, and the
// canonical run form must make operator== a structural compare.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "common/core/run_length_labels.hpp"

namespace alphashape {
namespace {

std::vector<std::int32_t> random_labels(int width, int height, std::uint32_t seed,
                                        std::uint32_t max_run) {
    std::mt19937 rng(seed);
    std::vector<std::int32_t> out(static_cast<std::size_t>(width) *
                                  static_cast<std::size_t>(height));
    for (int r = 0; r < height; ++r) {
        int col = 0;
        while (col < width) {
            const int run =
                std::min(width - col, 1 + static_cast<int>(rng() % max_run));
            const std::int32_t label = static_cast<std::int32_t>(rng() % 5U) - 1;
            for (int k = 0; k < run; ++k) {
                out[static_cast<std::size_t>(r) * static_cast<std::size_t>(width) +
                    static_cast<std::size_t>(col + k)] = label;
            }
            col += run;
        }
    }
    return out;
}

TEST(RunLengthLabels, FillConstructor) {
    const RunLengthLabels labels(7, 4, -1);
    EXPECT_EQ(labels.width(), 7);
    EXPECT_EQ(labels.height(), 4);
    EXPECT_EQ(labels.size(), 28U);
    EXPECT_FALSE(labels.empty());
    for (std::size_t i = 0; i < labels.size(); ++i) {
        EXPECT_EQ(labels[i], -1) << i;
    }
    EXPECT_EQ(labels.at(3, 2), -1);
    // One run per row: the storage is a handful of bytes per row, far below the
    // 4 B/cell a dense vector would need.
    EXPECT_LT(labels.memory_bytes(), labels.size() * sizeof(std::int32_t));
}

TEST(RunLengthLabels, EmptyIsZeroByZero) {
    const RunLengthLabels labels;
    EXPECT_EQ(labels.width(), 0);
    EXPECT_EQ(labels.height(), 0);
    EXPECT_EQ(labels.size(), 0U);
    EXPECT_TRUE(labels.empty());
    EXPECT_EQ(labels.begin(), labels.end());
}

TEST(RunLengthLabels, FromDenseRoundTrip) {
    for (const std::uint32_t max_run : {1U, 3U, 50U}) {
        const std::vector<std::int32_t> dense = random_labels(37, 11, 1234U, max_run);
        const RunLengthLabels labels = RunLengthLabels::from_dense(37, 11, dense);
        EXPECT_EQ(labels.to_dense(), dense) << "max_run " << max_run;
        EXPECT_EQ(labels.size(), dense.size());
        for (std::size_t i = 0; i < dense.size(); ++i) {
            EXPECT_EQ(labels[i], dense[i]) << "cell " << i;
        }
    }
}

TEST(RunLengthLabels, IteratorEqualsDense) {
    const std::vector<std::int32_t> dense = random_labels(23, 9, 99U, 4);
    const RunLengthLabels labels = RunLengthLabels::from_dense(23, 9, dense);
    std::vector<std::int32_t> walked;
    for (const std::int32_t label : labels) {
        walked.push_back(label);
    }
    EXPECT_EQ(walked, dense);
}

TEST(RunLengthLabels, ReadRowSegments) {
    const std::vector<std::int32_t> dense = random_labels(31, 6, 7U, 5);
    const RunLengthLabels labels = RunLengthLabels::from_dense(31, 6, dense);
    for (int r = 0; r < 6; ++r) {
        for (const int x0 : {0, 1, 5, 17, 30}) {
            for (const int count : {1, 4, 31 - 30}) {
                if (x0 + count > 31) {
                    continue;
                }
                std::vector<std::int32_t> got(static_cast<std::size_t>(count), 0);
                labels.read_row(r, x0, count, got.data());
                for (int k = 0; k < count; ++k) {
                    EXPECT_EQ(got[static_cast<std::size_t>(k)],
                              dense[static_cast<std::size_t>(r) * 31U +
                                    static_cast<std::size_t>(x0 + k)])
                        << "row " << r << " x0 " << x0 << " k " << k;
                }
            }
        }
    }
}

TEST(RunLengthLabels, WriteRowSplices) {
    const int w = 20;
    const int h = 3;
    std::vector<std::int32_t> dense(static_cast<std::size_t>(w) * static_cast<std::size_t>(h), 0);
    RunLengthLabels labels = RunLengthLabels::from_dense(w, h, dense);

    const auto splice = [&](int row, int x0, const std::vector<std::int32_t>& seg) {
        labels.write_row(row, x0, static_cast<int>(seg.size()), seg.data());
        for (std::size_t k = 0; k < seg.size(); ++k) {
            dense[static_cast<std::size_t>(row) * static_cast<std::size_t>(w) +
                  static_cast<std::size_t>(x0) + k] = seg[k];
        }
        EXPECT_EQ(labels.to_dense(), dense) << "row " << row << " x0 " << x0;
    };

    splice(0, 0, {1, 1, 1});                 // start
    splice(0, 8, {2, 2, 2, 2});              // middle
    splice(0, 17, {3, 3, 3});                // end
    splice(1, 0, std::vector<std::int32_t>(w, 4));  // whole row
    splice(2, 5, {5});                       // single cell
    splice(2, 4, {6, 6, 6, 6});              // across an existing boundary
    splice(2, 0, {7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7});
}

TEST(RunLengthLabels, WriteRowMergesCanonically) {
    // Two different write orders that produce the same content must compare
    // equal, because the runs are canonical.
    RunLengthLabels a(10, 1, 0);
    RunLengthLabels b(10, 1, 0);
    const std::vector<std::int32_t> ones(4, 1);
    const std::vector<std::int32_t> twos(3, 2);
    a.write_row(0, 2, 4, ones.data());
    a.write_row(0, 6, 3, twos.data());
    b.write_row(0, 6, 3, twos.data());
    b.write_row(0, 2, 4, ones.data());
    EXPECT_EQ(a, b);
    EXPECT_EQ(a.to_dense(), b.to_dense());
}

TEST(RunLengthLabels, BuilderChunkSizes) {
    const int w = 17;
    const int h = 5;
    const std::vector<std::int32_t> dense = random_labels(w, h, 4242U, 6);
    const RunLengthLabels expected = RunLengthLabels::from_dense(w, h, dense);
    for (const std::size_t chunk : {std::size_t{1}, std::size_t{7},
                                    static_cast<std::size_t>(w),
                                    static_cast<std::size_t>(3 * w + 5)}) {
        RunLengthLabelsBuilder builder(w, h);
        std::size_t at = 0;
        while (at < dense.size()) {
            const std::size_t n = std::min(chunk, dense.size() - at);
            builder.push(dense.data() + at, n);
            at += n;
        }
        const RunLengthLabels got = builder.finish();
        EXPECT_EQ(got, expected) << "chunk " << chunk;
        EXPECT_EQ(got.to_dense(), dense) << "chunk " << chunk;
    }
}

TEST(RunLengthLabels, BuilderRejectsWrongCount) {
    RunLengthLabelsBuilder short_builder(4, 2);
    const std::vector<std::int32_t> few(3, 0);
    short_builder.push(few.data(), few.size());
    EXPECT_THROW(short_builder.finish(), std::invalid_argument);

    RunLengthLabelsBuilder long_builder(4, 2);
    const std::vector<std::int32_t> many(9, 0);
    EXPECT_THROW(long_builder.push(many.data(), many.size()), std::invalid_argument);
}

TEST(RunLengthLabels, BlockyImageIsMuchSmallerThanDense) {
    // A blocky label image: a few dozen runs per row over a wide grid.
    const int w = 4000;
    const int h = 4000;
    std::vector<std::int32_t> dense(static_cast<std::size_t>(w) * static_cast<std::size_t>(h));
    for (int r = 0; r < h; ++r) {
        for (int c = 0; c < w; ++c) {
            dense[static_cast<std::size_t>(r) * static_cast<std::size_t>(w) +
                  static_cast<std::size_t>(c)] = static_cast<std::int32_t>((c / 100) % 8);
        }
    }
    const RunLengthLabels labels = RunLengthLabels::from_dense(w, h, dense);
    const std::size_t dense_bytes = dense.size() * sizeof(std::int32_t);
    EXPECT_LT(labels.memory_bytes() * 20U, dense_bytes);
    EXPECT_EQ(labels.to_dense(), dense);
}

}  // namespace
}  // namespace alphashape
