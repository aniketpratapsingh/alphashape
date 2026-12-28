#include "common/algorithm/elevation/dem_sample_spool.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <system_error>
#include <utility>

#include "base/utils/error.hpp"

namespace alphashape::elevation {
namespace {

/// Fixed-layout on-disk record, so the file never depends on PlaneSample's padding.
struct Record {
    double x = 0.0;
    double y = 0.0;
    double h = 0.0;
    float confidence = 0.0F;
    std::uint32_t repaired = 0;
};
static_assert(sizeof(Record) == 32, "the spill record must stay packed");

constexpr std::size_t kReadChunkSamples = 1U << 18;  // 256k records, 8 MiB on disk

Record to_record(const PlaneSample& s) {
    Record r;
    r.x = s.p.x();
    r.y = s.p.y();
    r.h = s.h;
    r.confidence = s.confidence;
    r.repaired = s.repaired ? 1U : 0U;
    return r;
}

PlaneSample from_record(const Record& r) {
    PlaneSample s;
    s.p = Eigen::Vector2d(r.x, r.y);
    s.h = r.h;
    s.confidence = r.confidence;
    s.repaired = r.repaired != 0U;
    return s;
}

void append_records(std::ofstream& out, const PlaneSample* begin, const PlaneSample* end) {
    std::vector<Record> block;
    block.reserve(std::min<std::size_t>(static_cast<std::size_t>(end - begin), kReadChunkSamples));
    for (const PlaneSample* it = begin; it != end;) {
        block.clear();
        for (; it != end && block.size() < kReadChunkSamples; ++it) {
            block.push_back(to_record(*it));
        }
        out.write(reinterpret_cast<const char*>(block.data()),
                  static_cast<std::streamsize>(block.size() * sizeof(Record)));
    }
    if (!out) {
        throw Error("BuildDem: writing the sample spill file failed (disk full?)");
    }
}

}  // namespace

SampleSpool::SampleSpool(std::uint64_t memory_bytes, std::filesystem::path project_path,
                         std::optional<PlaneRect> clip)
    : cap_samples_(memory_bytes == 0 ? 0 : std::max<std::uint64_t>(1, memory_bytes / sizeof(PlaneSample))),
      project_path_(std::move(project_path)),
      clip_(clip) {}

void SampleSpool::push(const PlaneSample& sample) {
    ++offered_;
    if (clip_.has_value() && !clip_->contains(sample.p)) {
        return;
    }
    memory_.push_back(sample);
    ++total_;
    if (cap_samples_ != 0 && memory_.size() >= cap_samples_) {
        spill_memory();
    }
}

ScratchDir& SampleSpool::scratch() {
    if (!scratch_) {
        scratch_ = std::make_unique<ScratchDir>(project_path_, "dem-samples");
    }
    return *scratch_;
}

void SampleSpool::spill_memory() {
    if (!spilled_) {
        file_ = scratch().file("samples.bin");
        out_.open(file_, std::ios::binary | std::ios::trunc);
        if (!out_) {
            throw Error("BuildDem: cannot create the sample spill file " + file_.string());
        }
        spilled_ = true;
    }
    append_records(out_, memory_.data(), memory_.data() + memory_.size());
    memory_.clear();
}

void SampleSpool::finish() {
    if (spilled_) {
        if (!memory_.empty()) {
            spill_memory();
        }
        out_.flush();
        std::vector<PlaneSample>().swap(memory_);  // give the buffer back
    }
}

void SampleSpool::for_each_chunk(const ChunkFn& fn) const {
    if (!spilled_) {
        if (!memory_.empty()) {
            fn(memory_.data(), memory_.data() + memory_.size());
        }
        return;
    }
    std::ifstream in(file_, std::ios::binary);
    if (!in) {
        throw Error("BuildDem: cannot reopen the sample spill file " + file_.string());
    }
    std::vector<Record> records(kReadChunkSamples);
    std::vector<PlaneSample> chunk;
    chunk.reserve(kReadChunkSamples);
    while (in) {
        in.read(reinterpret_cast<char*>(records.data()),
                static_cast<std::streamsize>(records.size() * sizeof(Record)));
        const std::size_t got = static_cast<std::size_t>(in.gcount()) / sizeof(Record);
        if (got == 0) {
            break;
        }
        chunk.clear();
        for (std::size_t i = 0; i < got; ++i) {
            chunk.push_back(from_record(records[i]));
        }
        fn(chunk.data(), chunk.data() + chunk.size());
    }
}

std::vector<PlaneSample> SampleSpool::take_all() {
    if (!spilled_) {
        return std::move(memory_);
    }
    finish();
    std::vector<PlaneSample> all;
    all.reserve(total_);
    for_each_chunk([&all](const PlaneSample* begin, const PlaneSample* end) {
        all.insert(all.end(), begin, end);
    });
    discard_file();
    return all;
}

void SampleSpool::discard_file() {
    if (spilled_) {
        out_.close();
        std::error_code ec;
        std::filesystem::remove(file_, ec);
    }
}

TileBuckets::TileBuckets(const std::filesystem::path& directory, std::size_t count,
                         std::uint64_t buffer_bytes)
    : directory_(directory),
      cap_samples_(std::max<std::uint64_t>(1, buffer_bytes / sizeof(PlaneSample))),
      buffers_(count),
      written_(count, 0U) {
    std::error_code ec;
    std::filesystem::create_directories(directory_, ec);
}

std::filesystem::path TileBuckets::path_of(std::size_t bucket) const {
    return directory_ / ("bucket_" + std::to_string(bucket) + ".bin");
}

void TileBuckets::add(std::size_t bucket, const PlaneSample& sample) {
    buffers_[bucket].push_back(sample);
    if (++buffered_ >= cap_samples_) {
        flush_all();
    }
}

void TileBuckets::flush_all() {
    for (std::size_t b = 0; b < buffers_.size(); ++b) {
        std::vector<PlaneSample>& buffer = buffers_[b];
        if (buffer.empty()) {
            continue;
        }
        std::ofstream out(path_of(b), std::ios::binary | std::ios::app);
        if (!out) {
            throw Error("BuildDem: cannot open a tile bucket file " + path_of(b).string());
        }
        append_records(out, buffer.data(), buffer.data() + buffer.size());
        written_[b] = 1U;
        std::vector<PlaneSample>().swap(buffer);
    }
    buffered_ = 0;
}

void TileBuckets::finish() { flush_all(); }

std::vector<PlaneSample> TileBuckets::read(std::size_t bucket) const {
    std::vector<PlaneSample> out;
    if (written_[bucket] == 0U) {
        return out;
    }
    std::ifstream in(path_of(bucket), std::ios::binary | std::ios::ate);
    if (!in) {
        throw Error("BuildDem: cannot reopen a tile bucket file " + path_of(bucket).string());
    }
    const std::size_t count = static_cast<std::size_t>(in.tellg()) / sizeof(Record);
    in.seekg(0);
    out.reserve(count);
    std::vector<Record> records(std::min<std::size_t>(count, kReadChunkSamples));
    std::size_t remaining = count;
    while (remaining > 0) {
        const std::size_t want = std::min(remaining, records.size());
        in.read(reinterpret_cast<char*>(records.data()),
                static_cast<std::streamsize>(want * sizeof(Record)));
        if (static_cast<std::size_t>(in.gcount()) != want * sizeof(Record)) {
            throw Error("BuildDem: a tile bucket file is truncated");
        }
        for (std::size_t i = 0; i < want; ++i) {
            out.push_back(from_record(records[i]));
        }
        remaining -= want;
    }
    return out;
}

}  // namespace alphashape::elevation
