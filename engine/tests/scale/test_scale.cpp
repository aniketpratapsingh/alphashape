// Scale validation of a full pipeline run (label "scale"; skipped unless
// ALPHASHAPE_SCALE_DATA is set).
//
// These tests do not run the pipeline. They judge the measurements a run left behind:
// tools/scale_run.sh appends one row per stage to a results CSV (the scale.yml workflow
// collects them), and ALPHASHAPE_SCALE_DATA names that file. The memory budgets are
// read from tools/scale/budgets.csv, the same file the workflow's final check uses.
//
//   ALPHASHAPE_SCALE_DATA     results CSV of one run (required, or every test skips)
//   ALPHASHAPE_SCALE_DATA_B   results CSV of a second run of the same block (optional;
//                             DeterministicAcrossRuns skips without it)
//
// Run with: ctest -L scale

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace alphashape {
namespace {

using Row = std::map<std::string, std::string>;

const char* const kStages[] = {"align", "depth", "cloud", "mesh", "dem", "ortho"};

std::string env_value(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr ? std::string(value) : std::string();
}

std::vector<std::string> split_commas(const std::string& line) {
    std::vector<std::string> fields;
    std::string field;
    std::istringstream stream(line);
    while (std::getline(stream, field, ',')) {
        fields.push_back(field);
    }
    // getline drops a trailing empty field; the CSV has empty cells at the end of a row.
    if (!line.empty() && line.back() == ',') {
        fields.emplace_back();
    }
    return fields;
}

/// Rows keyed by their first column (the stage). A stage that appears more than
/// once (the chained depth stage: one row per link) is aggregated the same way
/// tools/scale/check_results.py does: seconds summed, peak and scratch the
/// worst link, product counts and exit code the last link. Empty when the file
/// cannot be read.
std::map<std::string, Row> read_table(const std::string& path) {
    std::map<std::string, Row> table;
    std::ifstream in(path);
    std::string line;
    if (!in || !std::getline(in, line)) {
        return table;
    }
    const std::vector<std::string> header = split_commas(line);
    const auto value = [](const Row& row, const char* key) {
        const auto it = row.find(key);
        return it == row.end() || it->second.empty() ? 0.0 : std::strtod(it->second.c_str(), nullptr);
    };
    const auto cell = [](const Row& row, const char* key) {
        const auto it = row.find(key);
        return it == row.end() ? std::string() : it->second;
    };
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        const std::vector<std::string> fields = split_commas(line);
        Row row;
        for (std::size_t i = 0; i < header.size(); ++i) {
            row[header[i]] = i < fields.size() ? fields[i] : std::string();
        }
        const std::string stage = fields.empty() ? std::string() : fields[0];
        const auto found = table.find(stage);
        if (found == table.end()) {
            table[stage] = row;
            continue;
        }
        const Row& previous = found->second;
        Row merged = row;
        merged["seconds"] = std::to_string(value(previous, "seconds") + value(row, "seconds"));
        merged["peak_mb"] = std::to_string(std::max(value(previous, "peak_mb"), value(row, "peak_mb")));
        merged["scratch_bytes_after"] =
            std::to_string(std::max(value(previous, "scratch_bytes_after"),
                                    value(row, "scratch_bytes_after")));
        merged["scratch_files"] =
            std::to_string(std::max(value(previous, "scratch_files"), value(row, "scratch_files")));
        for (const char* key : {"points", "faces", "dem_cells", "cameras"}) {
            if (cell(row, key).empty()) {
                merged[key] = cell(previous, key);
            }
        }
        const int previous_code = static_cast<int>(value(previous, "exit_code"));
        if (previous_code != 0 && previous_code != 3) {
            merged["exit_code"] = cell(previous, "exit_code");
        }
        found->second = merged;
    }
    return table;
}

double number(const Row& row, const std::string& key) {
    const auto it = row.find(key);
    if (it == row.end() || it->second.empty()) {
        return 0.0;
    }
    return std::strtod(it->second.c_str(), nullptr);
}

std::string text(const Row& row, const std::string& key) {
    const auto it = row.find(key);
    return it == row.end() ? std::string() : it->second;
}

/// The results of the run under test; a skip (with the reason) when none was given.
class Scale : public ::testing::Test {
protected:
    void SetUp() override {
        const std::string path = env_value("ALPHASHAPE_SCALE_DATA");
        if (path.empty()) {
            GTEST_SKIP() << "ALPHASHAPE_SCALE_DATA is not set";
        }
        results_ = read_table(path);
        ASSERT_FALSE(results_.empty()) << "no rows could be read from " << path;
    }

    std::map<std::string, Row> results_;
};

TEST_F(Scale, StagesWithinBudget) {
    const std::map<std::string, Row> budgets =
        read_table(std::string(ALPHASHAPE_SOURCE_DIR) + "/../tools/scale/budgets.csv");
    ASSERT_FALSE(budgets.empty()) << "tools/scale/budgets.csv could not be read";

    double largest_peak = 0.0;
    for (const char* stage : kStages) {
        SCOPED_TRACE(stage);
        const auto row = results_.find(stage);
        ASSERT_NE(row, results_.end()) << "the stage has no result row";
        EXPECT_EQ(number(row->second, "exit_code"), 0.0) << "the stage failed";
        const auto budget = budgets.find(stage);
        ASSERT_NE(budget, budgets.end()) << "the stage has no budget";
        const double peak = number(row->second, "peak_mb");
        EXPECT_GT(peak, 0.0) << "the stage's peak was not measured";
        EXPECT_LE(peak, number(budget->second, "max_peak_mb"))
            << "peak resident memory (MB) is over the stage's budget";
        largest_peak = std::max(largest_peak, peak);
    }
    const auto overall = budgets.find("overall");
    ASSERT_NE(overall, budgets.end());
    EXPECT_LE(largest_peak, number(overall->second, "max_peak_mb"))
        << "the largest stage peak (MB) is over the overall budget";
}

TEST_F(Scale, NoScratchLeak) {
    for (const char* stage : kStages) {
        SCOPED_TRACE(stage);
        const auto row = results_.find(stage);
        ASSERT_NE(row, results_.end()) << "the stage has no result row";
        EXPECT_EQ(number(row->second, "scratch_bytes_after"), 0.0)
            << "bytes left in scratch after the stage";
        EXPECT_EQ(number(row->second, "scratch_files"), 0.0)
            << "files left in scratch after the stage";
    }
}

TEST_F(Scale, DeterministicAcrossRuns) {
    const std::string other_path = env_value("ALPHASHAPE_SCALE_DATA_B");
    if (other_path.empty()) {
        GTEST_SKIP() << "ALPHASHAPE_SCALE_DATA_B is not set (needs a second run)";
    }
    const std::map<std::string, Row> other = read_table(other_path);
    ASSERT_FALSE(other.empty()) << "no rows could be read from " << other_path;
    for (const char* stage : kStages) {
        SCOPED_TRACE(stage);
        const auto first = results_.find(stage);
        const auto second = other.find(stage);
        ASSERT_NE(first, results_.end());
        ASSERT_NE(second, other.end());
        for (const char* key : {"points", "faces", "dem_cells", "cameras"}) {
            EXPECT_EQ(text(first->second, key), text(second->second, key))
                << key << " differs between the two runs";
        }
    }
}

}  // namespace
}  // namespace alphashape
