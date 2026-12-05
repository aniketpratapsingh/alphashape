#include "common/algorithm/match/hctree.hpp"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

namespace alphashape::match::detail {
namespace {

// One hash table: a key is `bits` sampled descriptor bits (two bits from each
// of several random bytes), buckets are stored in compressed-row form so a
// bucket is a contiguous run of ascending descriptor indices.
struct Table {
    std::vector<std::uint16_t> positions;  // sampled bit positions, 0..503
    std::vector<std::uint32_t> offsets;    // 2^bits + 1 bucket boundaries
    std::vector<std::uint32_t> entries;    // descriptor indices grouped by key

    std::uint32_t key(const PackedDescriptor& d) const {
        std::uint32_t value = 0;
        for (std::size_t k = 0; k < positions.size(); ++k) {
            const std::uint32_t p = positions[k];
            value |= static_cast<std::uint32_t>((d[p >> 6] >> (p & 63U)) & 1U) << k;
        }
        return value;
    }
};

class HCTreeIndex final : public DescriptorIndex {
public:
    HCTreeIndex(const std::vector<Descriptor>& descriptors, const TreeOptions& options)
        : budget_(std::max(1, options.checks) * 4) {
        packed_.reserve(descriptors.size());
        for (const Descriptor& d : descriptors) packed_.push_back(pack_descriptor(d));
        if (packed_.size() < 2) return;

        const int bits = std::clamp(options.hc_bits, 1, 20);
        const int tables = std::max(1, options.hc_tables);
        const std::size_t buckets = std::size_t{1} << bits;
        tables_.resize(static_cast<std::size_t>(tables));
        for (std::size_t t = 0; t < tables_.size(); ++t) {
            SplitMix64 rng(options.seed + 0x2545F4914F6CDD1DULL * (t + 1));
            Table& table = tables_[t];
            table.positions = sample_positions(bits, rng);

            std::vector<std::uint32_t> keys(packed_.size());
            table.offsets.assign(buckets + 1, 0);
            for (std::size_t i = 0; i < packed_.size(); ++i) {
                keys[i] = table.key(packed_[i]);
                ++table.offsets[keys[i] + 1];
            }
            for (std::size_t k = 0; k < buckets; ++k) table.offsets[k + 1] += table.offsets[k];
            // Counting sort in ascending index order keeps each bucket ordered.
            std::vector<std::uint32_t> cursor(table.offsets.begin(), table.offsets.end() - 1);
            table.entries.resize(packed_.size());
            for (std::size_t i = 0; i < packed_.size(); ++i) {
                table.entries[cursor[keys[i]]++] = static_cast<std::uint32_t>(i);
            }
        }
    }

    void knn2(const Descriptor& query, int& best, int& second) const override {
        best = -1;
        second = -1;
        if (packed_.size() < 2) return;
        const PackedDescriptor q = pack_descriptor(query);

        Top2 top;
        int examined = 0;
        for (const Table& table : tables_) {
            const std::uint32_t key = table.key(q);
            for (std::uint32_t slot = table.offsets[key]; slot < table.offsets[key + 1]; ++slot) {
                if (examined >= budget_) break;
                const std::uint32_t index = table.entries[slot];
                top.offer(packed_distance(q, packed_[index]), static_cast<int>(index));
                ++examined;
            }
            if (examined >= budget_) break;
        }

        // A query whose buckets held fewer than two descriptors still needs a
        // second distance for the ratio test: add a fixed, evenly spread sample
        // of the set (a typical-distance stand-in; deterministic). The true
        // second-nearest distance is at most the sampled one, so the ratio test
        // then runs against an upper bound for the second distance (lenient).
        if (top.second < 0) {
            const std::size_t n = packed_.size();
            const std::size_t samples = std::min<std::size_t>(n, 16);
            for (std::size_t s = 0; s < samples; ++s) {
                const std::size_t index = s * n / samples;
                top.offer(packed_distance(q, packed_[index]), static_cast<int>(index));
            }
        }
        best = top.best;
        second = top.second;
    }

    const char* kind() const override { return "hctree"; }

private:
    // `bits` distinct bit positions: ceil(bits / 2) distinct random bytes of
    // the 63, two distinct random bits from each (trimmed to `bits`).
    static std::vector<std::uint16_t> sample_positions(int bits, SplitMix64& rng) {
        const std::size_t byte_count = static_cast<std::size_t>((bits + 1) / 2);
        std::vector<std::uint32_t> pool(Descriptor::kBytes);
        std::iota(pool.begin(), pool.end(), 0U);
        std::vector<std::uint16_t> positions;
        for (std::size_t i = 0; i < byte_count; ++i) {
            // Partial Fisher-Yates: draw the i-th byte from the unused tail.
            const std::uint32_t pick =
                static_cast<std::uint32_t>(i) +
                rng.below(static_cast<std::uint32_t>(pool.size() - i));
            std::swap(pool[i], pool[pick]);
            const std::uint32_t first = rng.below(8);
            const std::uint32_t other = (first + 1 + rng.below(7)) % 8;
            positions.push_back(static_cast<std::uint16_t>(pool[i] * 8 + first));
            positions.push_back(static_cast<std::uint16_t>(pool[i] * 8 + other));
        }
        positions.resize(static_cast<std::size_t>(bits));
        return positions;
    }

    std::vector<PackedDescriptor> packed_;
    std::vector<Table> tables_;
    int budget_;
};

}  // namespace

std::unique_ptr<DescriptorIndex> make_hctree(const std::vector<Descriptor>& descriptors,
                                             const TreeOptions& options) {
    return std::make_unique<HCTreeIndex>(descriptors, options);
}

}  // namespace alphashape::match::detail
