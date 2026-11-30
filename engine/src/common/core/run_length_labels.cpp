#include "common/core/run_length_labels.hpp"

#include <algorithm>
#include <ostream>
#include <stdexcept>

namespace alphashape {

namespace {

/// The run of `runs` that contains column `col`, or `runs.end()` when `col` is
/// past the last run. Runs are canonical and contiguous, so the first run whose
/// exclusive end is greater than `col` is the one that holds it.
std::vector<RunLengthLabels::Run>::const_iterator run_at(
    const std::vector<RunLengthLabels::Run>& runs, int col) {
    return std::upper_bound(
        runs.begin(), runs.end(), col,
        [](int c, const RunLengthLabels::Run& r) { return c < static_cast<int>(r.end); });
}

}  // namespace

RunLengthLabels::RunLengthLabels(int width, int height, std::int32_t fill) {
    if (width <= 0 || height <= 0) {
        return;  // stays 0x0
    }
    width_ = width;
    height_ = height;
    rows_.assign(static_cast<std::size_t>(height),
                 std::vector<Run>{{static_cast<std::uint32_t>(width), fill}});
}

RunLengthLabels RunLengthLabels::from_dense(int width, int height,
                                            const std::vector<std::int32_t>& v) {
    RunLengthLabels out;
    if (width <= 0 || height <= 0) {
        return out;
    }
    out.width_ = width;
    out.height_ = height;
    out.rows_.resize(static_cast<std::size_t>(height));
    for (int r = 0; r < height; ++r) {
        std::vector<Run>& runs = out.rows_[static_cast<std::size_t>(r)];
        const std::int32_t* row =
            v.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(width);
        for (int c = 0; c < width; ++c) {
            if (!runs.empty() && runs.back().label == row[c]) {
                runs.back().end = static_cast<std::uint32_t>(c + 1);
            } else {
                runs.push_back(Run{static_cast<std::uint32_t>(c + 1), row[c]});
            }
        }
    }
    return out;
}

std::int32_t RunLengthLabels::operator[](std::size_t flat_index) const {
    if (width_ <= 0) {
        return -1;
    }
    const int row = static_cast<int>(flat_index / static_cast<std::size_t>(width_));
    const int col = static_cast<int>(flat_index % static_cast<std::size_t>(width_));
    return at(col, row);
}

std::int32_t RunLengthLabels::at(int col, int row) const {
    const std::vector<Run>& runs = rows_[static_cast<std::size_t>(row)];
    const auto it = run_at(runs, col);
    return it == runs.end() ? -1 : it->label;
}

void RunLengthLabels::read_row(int row, int x0, int count, std::int32_t* out) const {
    if (count <= 0) {
        return;
    }
    const std::vector<Run>& runs = rows_[static_cast<std::size_t>(row)];
    auto it = run_at(runs, x0);
    int col = x0;
    for (int i = 0; i < count; ++i) {
        while (it != runs.end() && col >= static_cast<int>(it->end)) {
            ++it;
        }
        out[i] = it == runs.end() ? -1 : it->label;
        ++col;
    }
}

void RunLengthLabels::write_row(int row, int x0, int count, const std::int32_t* in) {
    if (count <= 0) {
        return;
    }
    const std::vector<Run>& old = rows_[static_cast<std::size_t>(row)];
    std::vector<Run> out;
    out.reserve(old.size() + 2);
    const auto emit = [&out](std::uint32_t end, std::int32_t label) {
        if (!out.empty() && out.back().label == label) {
            out.back().end = end;
        } else {
            out.push_back(Run{end, label});
        }
    };
    const int end_x = x0 + count;

    // 1. Old runs entirely before x0, plus the part of the run straddling x0
    //    that lies before it.
    std::size_t i = 0;
    int start = 0;
    for (; i < old.size(); ++i) {
        const int run_end = static_cast<int>(old[i].end);
        if (run_end <= x0) {
            emit(old[i].end, old[i].label);
            start = run_end;
            continue;
        }
        if (start < x0) {
            emit(static_cast<std::uint32_t>(x0), old[i].label);
        }
        break;
    }

    // 2. The new segment.
    for (int k = 0; k < count; ++k) {
        emit(static_cast<std::uint32_t>(x0 + k + 1), in[k]);
    }

    // 3. Old runs from end_x onward. `i` still points at the run straddling x0
    //    (or old.size() when x0 is past the row). A run that ends at or before
    //    end_x is fully covered by the new segment; the first run that reaches
    //    past end_x contributes its tail, and every later run is kept whole.
    for (; i < old.size(); ++i) {
        if (static_cast<int>(old[i].end) <= end_x) {
            continue;
        }
        emit(old[i].end, old[i].label);
        for (++i; i < old.size(); ++i) {
            emit(old[i].end, old[i].label);
        }
        break;
    }

    rows_[static_cast<std::size_t>(row)] = std::move(out);
}

std::vector<std::int32_t> RunLengthLabels::to_dense() const {
    std::vector<std::int32_t> out;
    out.reserve(size());
    for (const std::vector<Run>& runs : rows_) {
        std::uint32_t prev_end = 0;
        for (const Run& run : runs) {
            const std::size_t run_cells =
                static_cast<std::size_t>(run.end) - static_cast<std::size_t>(prev_end);
            out.insert(out.end(), run_cells, run.label);
            prev_end = run.end;
        }
    }
    return out;
}

std::size_t RunLengthLabels::memory_bytes() const {
    std::size_t bytes = rows_.capacity() * sizeof(std::vector<Run>);
    for (const std::vector<Run>& runs : rows_) {
        bytes += runs.capacity() * sizeof(Run);
    }
    return bytes;
}

bool RunLengthLabels::operator==(const RunLengthLabels& other) const {
    if (width_ != other.width_ || height_ != other.height_) {
        return false;
    }
    if (rows_.size() != other.rows_.size()) {
        return false;
    }
    for (std::size_t r = 0; r < rows_.size(); ++r) {
        const std::vector<Run>& a = rows_[r];
        const std::vector<Run>& b = other.rows_[r];
        if (a.size() != b.size()) {
            return false;
        }
        for (std::size_t k = 0; k < a.size(); ++k) {
            if (a[k].end != b[k].end || a[k].label != b[k].label) {
                return false;
            }
        }
    }
    return true;
}

RunLengthLabels::const_iterator RunLengthLabels::begin() const {
    if (empty()) {
        return end();
    }
    return const_iterator(this, 0, 0, 0);
}

RunLengthLabels::const_iterator RunLengthLabels::end() const {
    return const_iterator(this, height_, 0, 0);
}

RunLengthLabelsBuilder::RunLengthLabelsBuilder(int width, int height) {
    if (width <= 0 || height <= 0) {
        return;  // 0x0
    }
    width_ = width;
    height_ = height;
    rows_.resize(static_cast<std::size_t>(height));
    expected_ = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
}

void RunLengthLabelsBuilder::push(const std::int32_t* cells, std::size_t n) {
    for (std::size_t k = 0; k < n; ++k) {
        if (pushed_ >= expected_) {
            throw std::invalid_argument(
                "RunLengthLabelsBuilder: more cells than width*height");
        }
        const int row = static_cast<int>(pushed_ / static_cast<std::size_t>(width_));
        const int col = static_cast<int>(pushed_ % static_cast<std::size_t>(width_));
        const std::int32_t label = cells[k];
        if (!run_open_) {
            current_label_ = label;
            current_end_ = static_cast<std::uint32_t>(col + 1);
            run_open_ = true;
        } else if (label == current_label_) {
            current_end_ = static_cast<std::uint32_t>(col + 1);
        } else {
            rows_[static_cast<std::size_t>(row)].push_back(
                RunLengthLabels::Run{current_end_, current_label_});
            current_label_ = label;
            current_end_ = static_cast<std::uint32_t>(col + 1);
        }
        ++pushed_;
        if (col + 1 == width_) {
            rows_[static_cast<std::size_t>(row)].push_back(
                RunLengthLabels::Run{current_end_, current_label_});
            run_open_ = false;
        }
    }
}

RunLengthLabels RunLengthLabelsBuilder::finish() {
    if (pushed_ != expected_) {
        throw std::invalid_argument(
            "RunLengthLabelsBuilder: fewer cells than width*height");
    }
    RunLengthLabels out;
    out.width_ = width_;
    out.height_ = height_;
    out.rows_ = std::move(rows_);
    return out;
}

void PrintTo(const RunLengthLabels& labels, std::ostream* os) {
    *os << "RunLengthLabels(" << labels.width() << "x" << labels.height() << ", "
        << labels.size() << " cells, " << labels.memory_bytes() << " B)";
}

std::ostream& operator<<(std::ostream& os, const RunLengthLabels& labels) {
    PrintTo(labels, &os);
    return os;
}

}  // namespace alphashape
