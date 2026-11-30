#pragma once

// RunLengthLabels: a row-major grid of int32 labels stored as per-row runs.
//
// The orthomosaic seam labels are piecewise constant over large regions: a
// native-resolution grid can be hundreds of millions of cells, but each row
// holds only a few dozen to a few hundred runs. Storing one int32 per cell
// costs 4 B/cell (2.7 GB on a 671 M-cell grid); a run container costs a
// fraction of that while presenting the same per-cell view.
//
// Runs are kept canonical: adjacent runs with equal labels are merged, so two
// containers with the same decoded content have identical run vectors and
// operator== is a structural compare.

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <iterator>
#include <vector>

namespace alphashape {

class RunLengthLabelsBuilder;

class RunLengthLabels {
public:
    /// One run: `end` is the exclusive column, `label` the value over
    /// [previous run's end, end).
    struct Run {
        std::uint32_t end;
        std::int32_t label;
    };

    /// Forward iterator over every cell in row-major order, yielding the label
    /// by value, so `for (std::int32_t l : labels)` works.
    class const_iterator {
    public:
        using iterator_category = std::forward_iterator_tag;
        using value_type = std::int32_t;
        using difference_type = std::ptrdiff_t;
        using pointer = const std::int32_t*;
        using reference = std::int32_t;

        const_iterator() = default;

        std::int32_t operator*() const {
            return owner_->rows_[static_cast<std::size_t>(row_)][run_].label;
        }
        const_iterator& operator++() {
            advance();
            return *this;
        }
        const_iterator operator++(int) {
            const_iterator copy = *this;
            advance();
            return copy;
        }
        bool operator==(const const_iterator& other) const {
            return row_ == other.row_ && run_ == other.run_ && col_ == other.col_;
        }
        bool operator!=(const const_iterator& other) const { return !(*this == other); }

    private:
        friend class RunLengthLabels;
        const RunLengthLabels* owner_ = nullptr;
        int row_ = 0;
        std::size_t run_ = 0;
        int col_ = 0;

        const_iterator(const RunLengthLabels* owner, int row, std::size_t run, int col)
            : owner_(owner), row_(row), run_(run), col_(col) {}

        void advance() {
            if (row_ >= owner_->height_) {
                return;  // already at end()
            }
            ++col_;
            if (col_ >= static_cast<int>(
                            owner_->rows_[static_cast<std::size_t>(row_)][run_].end)) {
                ++run_;
                if (run_ >= owner_->rows_[static_cast<std::size_t>(row_)].size()) {
                    ++row_;
                    run_ = 0;
                    col_ = 0;
                }
            }
        }
    };

    /// Empty, 0x0.
    RunLengthLabels() = default;

    /// Every cell = `fill`, one run per row.
    RunLengthLabels(int width, int height, std::int32_t fill);

    /// Build from a dense row-major vector of width*height cells.
    static RunLengthLabels from_dense(int width, int height,
                                      const std::vector<std::int32_t>& v);

    int width() const { return width_; }
    int height() const { return height_; }
    std::size_t size() const {
        return static_cast<std::size_t>(width_) * static_cast<std::size_t>(height_);
    }
    bool empty() const { return size() == 0; }

    /// The label at a flat row-major index (binary search within the row).
    std::int32_t operator[](std::size_t flat_index) const;

    /// The label at (col, row).
    std::int32_t at(int col, int row) const;

    /// Decode `count` cells of `row` starting at column `x0` into `out`.
    void read_row(int row, int x0, int count, std::int32_t* out) const;

    /// Splice `count` cells into `row` starting at column `x0`, merging equal
    /// neighbours so the row stays canonical.
    void write_row(int row, int x0, int count, const std::int32_t* in);

    /// The whole grid as a dense row-major vector.
    std::vector<std::int32_t> to_dense() const;

    /// Actual heap bytes held by the run storage (row vector + run vectors).
    std::size_t memory_bytes() const;

    /// Compare decoded content. Canonical runs make this a structural compare.
    bool operator==(const RunLengthLabels& other) const;
    bool operator!=(const RunLengthLabels& other) const { return !(*this == other); }

    const_iterator begin() const;
    const_iterator end() const;

private:
    friend class RunLengthLabelsBuilder;
    int width_ = 0;
    int height_ = 0;
    std::vector<std::vector<Run>> rows_;
};

/// Streaming builder for loaders: accepts the row-major cell stream in
/// arbitrary-size chunks and never materialises a dense vector.
class RunLengthLabelsBuilder {
public:
    RunLengthLabelsBuilder(int width, int height);

    /// Append `n` cells of the row-major stream.
    void push(const std::int32_t* cells, std::size_t n);

    /// Close the last run and return the container. Throws std::invalid_argument
    /// if fewer than width*height cells were pushed.
    RunLengthLabels finish();

private:
    int width_;
    int height_;
    std::vector<std::vector<RunLengthLabels::Run>> rows_;
    std::vector<RunLengthLabels::Run> current_row_;
    std::int32_t current_label_ = 0;
    std::uint32_t current_end_ = 0;  ///< exclusive column of the open run
    bool run_open_ = false;
    std::size_t pushed_ = 0;
    std::size_t expected_ = 0;
};

/// gtest pretty-printer: a short summary so EXPECT_EQ prints sanely.
void PrintTo(const RunLengthLabels& labels, std::ostream* os);
std::ostream& operator<<(std::ostream& os, const RunLengthLabels& labels);

}  // namespace alphashape
