#include "model/cloud/point_cloud_store.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <numeric>
#include <queue>
#include <sstream>
#include <string>
#include <system_error>
#include <unordered_map>
#include <utility>

#include "base/io/scratch_dir.hpp"
#include "base/utils/error.hpp"
#include "base/utils/log.hpp"

namespace alphashape {
namespace fs = std::filesystem;

namespace {

constexpr std::size_t kKeyBytes = 24;
constexpr std::uint64_t kHeaderBytes = 64;
constexpr char kRecordsMagic[4] = {'A', 'P', 'S', '1'};
constexpr char kIndexMagic[4] = {'A', 'P', 'I', '1'};
constexpr std::uint32_t kStoreVersion = 1;
constexpr std::uint64_t kIndexStride = 4096;
constexpr std::uint64_t kDefaultBudget = 256ULL * 1024ULL * 1024ULL;
constexpr std::size_t kMaxFanIn = 64;
constexpr std::size_t kIoBytes = 1U << 20U;

// Record field offsets (bytes). The key occupies [0, 24).
constexpr std::size_t kOffPosition = 24;
constexpr std::size_t kOffNormal = 48;
constexpr std::size_t kOffColour = 60;
constexpr std::size_t kOffClass = 63;
constexpr std::size_t kOffConfidence = 64;
constexpr std::size_t kOffSelected = 68;
constexpr std::size_t kOffReturnNumber = 69;
constexpr std::size_t kOffNumberOfReturns = 70;
constexpr std::size_t kOffLasFlags = 71;
constexpr std::size_t kOffScannerChannel = 72;
constexpr std::size_t kOffUserData = 73;
constexpr std::size_t kOffIntensity = 74;
constexpr std::size_t kOffPointSourceId = 76;
constexpr std::size_t kOffNir = 78;
constexpr std::size_t kOffSourceCamera = 80;
constexpr std::size_t kOffScanAngle = 84;
constexpr std::size_t kOffGpsTime = 88;
static_assert(kOffGpsTime + sizeof(double) == kCloudRecordBytes, "record layout");

template <class T>
void put(std::uint8_t* rec, std::size_t off, T value) {
    std::memcpy(rec + off, &value, sizeof(T));
}

template <class T>
T get(const std::uint8_t* rec, std::size_t off) {
    T value;
    std::memcpy(&value, rec + off, sizeof(T));
    return value;
}

void put_key(std::uint8_t* rec, const CloudCellKey& key) {
    const std::int64_t k[3] = {key.x, key.y, key.z};
    std::memcpy(rec, k, kKeyBytes);
}

CloudCellKey get_key(const std::uint8_t* rec) {
    std::int64_t k[3];
    std::memcpy(k, rec, kKeyBytes);
    return CloudCellKey{k[0], k[1], k[2]};
}

bool key_less(const std::uint8_t* a, const std::uint8_t* b) {
    return get_key(a) < get_key(b);
}

[[noreturn]] void io_fail(const std::string& what, const fs::path& path) {
    throw ProjectIOError("point cloud store: " + what + " '" + path.string() + "'");
}

/// Write `data` to `path` atomically: temporary name, then rename.
void write_text_atomic(const fs::path& path, const std::string& text) {
    const fs::path tmp = path.string() + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) {
            io_fail("cannot write", tmp);
        }
        out.write(text.data(), static_cast<std::streamsize>(text.size()));
        out.flush();
        if (!out) {
            io_fail("failed writing", tmp);
        }
    }
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec) {
        io_fail("cannot rename into place", path);
    }
}

// -- record <-> cloud ------------------------------------------------------

void pack_point(const PointCloud& part, std::size_t i, std::uint32_t mask,
                const CloudCellKey& key, std::uint8_t* rec) {
    std::memset(rec, 0, kCloudRecordBytes);
    put_key(rec, key);
    const Eigen::Vector3d& p = part.points[i];
    put<double>(rec, kOffPosition, p.x());
    put<double>(rec, kOffPosition + 8, p.y());
    put<double>(rec, kOffPosition + 16, p.z());
    namespace a = cloud_attr;
    if ((mask & a::kNormals) != 0) {
        const Eigen::Vector3f& n = part.normals[i];
        put<float>(rec, kOffNormal, n.x());
        put<float>(rec, kOffNormal + 4, n.y());
        put<float>(rec, kOffNormal + 8, n.z());
    }
    if ((mask & a::kColours) != 0) {
        std::memcpy(rec + kOffColour, part.colours.data() + i * 3U, 3);
    }
    if ((mask & a::kClasses) != 0) put<std::uint8_t>(rec, kOffClass, part.classes[i]);
    if ((mask & a::kConfidence) != 0) put<float>(rec, kOffConfidence, part.confidence[i]);
    if ((mask & a::kSelected) != 0) put<std::uint8_t>(rec, kOffSelected, part.selected[i]);
    if ((mask & a::kSourceCamera) != 0) {
        put<std::int32_t>(rec, kOffSourceCamera, part.source_camera[i]);
    }
    const LasAttributes& las = part.las_attributes;
    if ((mask & a::kIntensity) != 0) put<std::uint16_t>(rec, kOffIntensity, las.intensity[i]);
    if ((mask & a::kGpsTime) != 0) put<double>(rec, kOffGpsTime, las.gps_time[i]);
    if ((mask & a::kReturnNumber) != 0) {
        put<std::uint8_t>(rec, kOffReturnNumber, las.return_number[i]);
    }
    if ((mask & a::kNumberOfReturns) != 0) {
        put<std::uint8_t>(rec, kOffNumberOfReturns, las.number_of_returns[i]);
    }
    if ((mask & a::kLasFlags) != 0) put<std::uint8_t>(rec, kOffLasFlags, las.flags[i]);
    if ((mask & a::kScannerChannel) != 0) {
        put<std::uint8_t>(rec, kOffScannerChannel, las.scanner_channel[i]);
    }
    if ((mask & a::kScanAngle) != 0) put<float>(rec, kOffScanAngle, las.scan_angle[i]);
    if ((mask & a::kUserData) != 0) put<std::uint8_t>(rec, kOffUserData, las.user_data[i]);
    if ((mask & a::kPointSourceId) != 0) {
        put<std::uint16_t>(rec, kOffPointSourceId, las.point_source_id[i]);
    }
    if ((mask & a::kNir) != 0) put<std::uint16_t>(rec, kOffNir, las.nir[i]);
}

/// Append the `n` records at `recs` to `part` (whose vectors were sized by
/// reserve_part()).
void unpack_records(const std::uint8_t* recs, std::size_t n, std::uint32_t mask,
                    PointCloud& part) {
    namespace a = cloud_attr;
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint8_t* rec = recs + i * kCloudRecordBytes;
        part.points.emplace_back(get<double>(rec, kOffPosition), get<double>(rec, kOffPosition + 8),
                                 get<double>(rec, kOffPosition + 16));
        if ((mask & a::kNormals) != 0) {
            part.normals.emplace_back(get<float>(rec, kOffNormal), get<float>(rec, kOffNormal + 4),
                                      get<float>(rec, kOffNormal + 8));
        }
        if ((mask & a::kColours) != 0) {
            part.colours.insert(part.colours.end(), rec + kOffColour, rec + kOffColour + 3);
        }
        if ((mask & a::kClasses) != 0) part.classes.push_back(get<std::uint8_t>(rec, kOffClass));
        if ((mask & a::kConfidence) != 0) {
            part.confidence.push_back(get<float>(rec, kOffConfidence));
        }
        if ((mask & a::kSelected) != 0) {
            part.selected.push_back(get<std::uint8_t>(rec, kOffSelected));
        }
        if ((mask & a::kSourceCamera) != 0) {
            part.source_camera.push_back(get<std::int32_t>(rec, kOffSourceCamera));
        }
        LasAttributes& las = part.las_attributes;
        if ((mask & a::kIntensity) != 0) {
            las.intensity.push_back(get<std::uint16_t>(rec, kOffIntensity));
        }
        if ((mask & a::kGpsTime) != 0) las.gps_time.push_back(get<double>(rec, kOffGpsTime));
        if ((mask & a::kReturnNumber) != 0) {
            las.return_number.push_back(get<std::uint8_t>(rec, kOffReturnNumber));
        }
        if ((mask & a::kNumberOfReturns) != 0) {
            las.number_of_returns.push_back(get<std::uint8_t>(rec, kOffNumberOfReturns));
        }
        if ((mask & a::kLasFlags) != 0) las.flags.push_back(get<std::uint8_t>(rec, kOffLasFlags));
        if ((mask & a::kScannerChannel) != 0) {
            las.scanner_channel.push_back(get<std::uint8_t>(rec, kOffScannerChannel));
        }
        if ((mask & a::kScanAngle) != 0) las.scan_angle.push_back(get<float>(rec, kOffScanAngle));
        if ((mask & a::kUserData) != 0) {
            las.user_data.push_back(get<std::uint8_t>(rec, kOffUserData));
        }
        if ((mask & a::kPointSourceId) != 0) {
            las.point_source_id.push_back(get<std::uint16_t>(rec, kOffPointSourceId));
        }
        if ((mask & a::kNir) != 0) las.nir.push_back(get<std::uint16_t>(rec, kOffNir));
    }
}

void reserve_part(PointCloud& part, std::size_t n, std::uint32_t mask) {
    namespace a = cloud_attr;
    part.points.reserve(n);
    if ((mask & a::kNormals) != 0) part.normals.reserve(n);
    if ((mask & a::kColours) != 0) part.colours.reserve(n * 3U);
    if ((mask & a::kConfidence) != 0) part.confidence.reserve(n);
    if ((mask & a::kClasses) != 0) part.classes.reserve(n);
    if ((mask & a::kSelected) != 0) part.selected.reserve(n);
    if ((mask & a::kSourceCamera) != 0) part.source_camera.reserve(n);
}

// -- merge machinery -------------------------------------------------------

/// One sorted stream of records: a spilled run file or an in-memory range.
class RunSource {
public:
    virtual ~RunSource() = default;
    /// The current record, or null at the end.
    virtual const std::uint8_t* head() const = 0;
    virtual void advance() = 0;
};

class FileRun : public RunSource {
public:
    FileRun(fs::path path, std::size_t record_size)
        : path_(std::move(path)), rs_(record_size) {
        file_.open(path_, std::ios::binary);
        if (!file_) {
            io_fail("cannot read run", path_);
        }
        capacity_ = std::max<std::size_t>(1, (256U * 1024U) / rs_);
        buf_.resize(capacity_ * rs_);
        fill();
    }
    const std::uint8_t* head() const override {
        return pos_ < n_ ? buf_.data() + pos_ * rs_ : nullptr;
    }
    void advance() override {
        ++pos_;
        if (pos_ >= n_) {
            fill();
        }
    }
    const fs::path& path() const { return path_; }
    void close() { file_.close(); }

private:
    void fill() {
        pos_ = 0;
        n_ = 0;
        if (!file_) {
            return;
        }
        file_.read(reinterpret_cast<char*>(buf_.data()),
                   static_cast<std::streamsize>(buf_.size()));
        const std::streamsize got = file_.gcount();
        n_ = static_cast<std::size_t>(got) / rs_;
        if (got % static_cast<std::streamsize>(rs_) != 0) {
            io_fail("truncated run", path_);
        }
    }

    fs::path path_;
    std::size_t rs_;
    std::ifstream file_;
    std::vector<std::uint8_t> buf_;
    std::size_t capacity_ = 0;
    std::size_t pos_ = 0;
    std::size_t n_ = 0;
};

/// A sorted view of an in-memory buffer through an index permutation.
class MemRun : public RunSource {
public:
    MemRun(std::vector<std::uint8_t> buf, std::vector<std::uint32_t> order, std::size_t rs)
        : buf_(std::move(buf)), order_(std::move(order)), rs_(rs) {}
    const std::uint8_t* head() const override {
        return pos_ < order_.size() ? buf_.data() + static_cast<std::size_t>(order_[pos_]) * rs_
                                    : nullptr;
    }
    void advance() override { ++pos_; }

private:
    std::vector<std::uint8_t> buf_;
    std::vector<std::uint32_t> order_;
    std::size_t rs_;
    std::size_t pos_ = 0;
};

/// K-way merge of sorted sources. Ties go to the lower source index, which keeps
/// the merge stable when the sources are consecutive runs of one append order.
class MergeReader : public RecordSorter::Reader {
public:
    MergeReader(std::vector<std::unique_ptr<RunSource>> sources, std::size_t record_size,
                std::vector<fs::path> files_to_delete)
        : sources_(std::move(sources)), rs_(record_size), files_(std::move(files_to_delete)) {
        for (std::size_t i = 0; i < sources_.size(); ++i) {
            if (sources_[i]->head() != nullptr) {
                heap_.push(i);
            }
        }
    }
    ~MergeReader() override {
        sources_.clear();  // closes the files before they are removed
        for (const fs::path& f : files_) {
            std::error_code ec;
            fs::remove(f, ec);
        }
    }
    bool next(std::uint8_t* out) override {
        if (heap_.empty()) {
            return false;
        }
        const std::size_t top = heap_.top();
        heap_.pop();
        std::memcpy(out, sources_[top]->head(), rs_);
        sources_[top]->advance();
        if (sources_[top]->head() != nullptr) {
            heap_.push(top);
        }
        return true;
    }

private:
    struct After {
        const MergeReader* self;
        bool operator()(std::size_t a, std::size_t b) const {
            const std::uint8_t* ha = self->sources_[a]->head();
            const std::uint8_t* hb = self->sources_[b]->head();
            if (key_less(hb, ha)) return true;   // b strictly before a
            if (key_less(ha, hb)) return false;  // a strictly before b
            return a > b;                        // equal keys: lower source first
        }
    };

    std::vector<std::unique_ptr<RunSource>> sources_;
    std::size_t rs_;
    std::vector<fs::path> files_;
    std::priority_queue<std::size_t, std::vector<std::size_t>, After> heap_{After{this}};
};

}  // namespace

CloudCellKey cloud_cell_key(const Eigen::Vector3d& position, double cell_size) {
    return CloudCellKey{static_cast<std::int64_t>(std::floor(position.x() / cell_size)),
                        static_cast<std::int64_t>(std::floor(position.y() / cell_size)),
                        static_cast<std::int64_t>(std::floor(position.z() / cell_size))};
}

std::uint32_t cloud_attributes_of(const PointCloud& cloud) {
    namespace a = cloud_attr;
    std::uint32_t mask = 0;
    if (!cloud.normals.empty()) mask |= a::kNormals;
    if (!cloud.colours.empty()) mask |= a::kColours;
    if (!cloud.confidence.empty()) mask |= a::kConfidence;
    if (!cloud.classes.empty()) mask |= a::kClasses;
    if (!cloud.selected.empty()) mask |= a::kSelected;
    if (!cloud.source_camera.empty()) mask |= a::kSourceCamera;
    const LasAttributes& las = cloud.las_attributes;
    if (!las.intensity.empty()) mask |= a::kIntensity;
    if (!las.gps_time.empty()) mask |= a::kGpsTime;
    if (!las.return_number.empty()) mask |= a::kReturnNumber;
    if (!las.number_of_returns.empty()) mask |= a::kNumberOfReturns;
    if (!las.flags.empty()) mask |= a::kLasFlags;
    if (!las.scanner_channel.empty()) mask |= a::kScannerChannel;
    if (!las.scan_angle.empty()) mask |= a::kScanAngle;
    if (!las.user_data.empty()) mask |= a::kUserData;
    if (!las.point_source_id.empty()) mask |= a::kPointSourceId;
    if (!las.nir.empty()) mask |= a::kNir;
    return mask;
}

std::uint64_t cloud_bytes_per_point(std::uint32_t mask) {
    namespace a = cloud_attr;
    std::uint64_t bytes = 3 * sizeof(double);
    if ((mask & a::kNormals) != 0) bytes += 3 * sizeof(float);
    if ((mask & a::kColours) != 0) bytes += 3;
    if ((mask & a::kConfidence) != 0) bytes += sizeof(float);
    if ((mask & a::kClasses) != 0) bytes += 1;
    if ((mask & a::kSelected) != 0) bytes += 1;
    if ((mask & a::kSourceCamera) != 0) bytes += sizeof(std::int32_t);
    if ((mask & a::kIntensity) != 0) bytes += 2;
    if ((mask & a::kGpsTime) != 0) bytes += sizeof(double);
    if ((mask & a::kReturnNumber) != 0) bytes += 1;
    if ((mask & a::kNumberOfReturns) != 0) bytes += 1;
    if ((mask & a::kLasFlags) != 0) bytes += 1;
    if ((mask & a::kScannerChannel) != 0) bytes += 1;
    if ((mask & a::kScanAngle) != 0) bytes += sizeof(float);
    if ((mask & a::kUserData) != 0) bytes += 1;
    if ((mask & a::kPointSourceId) != 0) bytes += 2;
    if ((mask & a::kNir) != 0) bytes += 2;
    return bytes;
}

// ---------------------------------------------------------------------------
// RecordSorter
// ---------------------------------------------------------------------------

struct RecordSorter::Impl {
    fs::path dir;
    std::size_t rs = 0;
    std::size_t run_records = 1;
    std::vector<std::uint8_t> buf;
    std::size_t buf_n = 0;
    std::vector<fs::path> runs;
    std::uint64_t total = 0;
    std::size_t next_id = 0;
    bool finished = false;
    bool dir_made = false;

    fs::path new_run_path() {
        if (!dir_made) {
            std::error_code ec;
            fs::create_directories(dir, ec);
            if (ec) {
                io_fail("cannot create sort directory", dir);
            }
            dir_made = true;
        }
        return dir / ("run-" + std::to_string(next_id++) + ".bin");
    }

    std::vector<std::uint32_t> sorted_order() const {
        std::vector<std::uint32_t> idx(buf_n);
        std::iota(idx.begin(), idx.end(), 0U);
        const std::uint8_t* base = buf.data();
        const std::size_t size = rs;
        std::stable_sort(idx.begin(), idx.end(), [base, size](std::uint32_t a, std::uint32_t b) {
            return key_less(base + static_cast<std::size_t>(a) * size,
                            base + static_cast<std::size_t>(b) * size);
        });
        return idx;
    }

    void flush_run() {
        if (buf_n == 0) {
            return;
        }
        const std::vector<std::uint32_t> idx = sorted_order();
        const fs::path path = new_run_path();
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) {
            io_fail("cannot write run", path);
        }
        std::vector<std::uint8_t> stage;
        stage.reserve(kIoBytes + rs);
        for (const std::uint32_t i : idx) {
            const std::uint8_t* rec = buf.data() + static_cast<std::size_t>(i) * rs;
            stage.insert(stage.end(), rec, rec + rs);
            if (stage.size() >= kIoBytes) {
                out.write(reinterpret_cast<const char*>(stage.data()),
                          static_cast<std::streamsize>(stage.size()));
                stage.clear();
            }
        }
        out.write(reinterpret_cast<const char*>(stage.data()),
                  static_cast<std::streamsize>(stage.size()));
        out.flush();
        if (!out) {
            io_fail("failed writing run", path);
        }
        runs.push_back(path);
        buf_n = 0;
    }

    /// Merge the runs [begin, end) into one new run file.
    fs::path merge_group(std::size_t begin, std::size_t end) {
        std::vector<std::unique_ptr<RunSource>> sources;
        std::vector<fs::path> inputs;
        for (std::size_t i = begin; i < end; ++i) {
            sources.push_back(std::make_unique<FileRun>(runs[i], rs));
            inputs.push_back(runs[i]);
        }
        const fs::path path = new_run_path();
        {
            MergeReader reader(std::move(sources), rs, inputs);
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            if (!out) {
                io_fail("cannot write run", path);
            }
            std::vector<std::uint8_t> stage;
            stage.reserve(kIoBytes + rs);
            std::vector<std::uint8_t> rec(rs);
            while (reader.next(rec.data())) {
                stage.insert(stage.end(), rec.begin(), rec.end());
                if (stage.size() >= kIoBytes) {
                    out.write(reinterpret_cast<const char*>(stage.data()),
                              static_cast<std::streamsize>(stage.size()));
                    stage.clear();
                }
            }
            out.write(reinterpret_cast<const char*>(stage.data()),
                      static_cast<std::streamsize>(stage.size()));
            out.flush();
            if (!out) {
                io_fail("failed writing run", path);
            }
        }
        return path;
    }
};

RecordSorter::RecordSorter(fs::path dir, std::size_t record_size, std::uint64_t run_bytes)
    : impl_(std::make_unique<Impl>()) {
    if (record_size < kKeyBytes) {
        throw ValueError("RecordSorter: records must hold the 24-byte key");
    }
    impl_->dir = std::move(dir);
    impl_->rs = record_size;
    const std::uint64_t bytes = std::max<std::uint64_t>(run_bytes, 1U << 20U);
    impl_->run_records = static_cast<std::size_t>(std::min<std::uint64_t>(
        std::max<std::uint64_t>(1, bytes / record_size), 0xFFFFFFFFULL));
}

RecordSorter::~RecordSorter() {
    for (const fs::path& run : impl_->runs) {
        std::error_code ec;
        fs::remove(run, ec);
    }
}

void RecordSorter::add(const std::uint8_t* record) {
    Impl& s = *impl_;
    if (s.finished) {
        throw ValueError("RecordSorter: add after finish");
    }
    if (s.buf.empty()) {
        // Grow towards the run size as records arrive instead of reserving it all
        // for a sorter that never fills.
        s.buf.reserve(std::min<std::size_t>(s.run_records, 4096U) * s.rs);
    }
    if (s.buf_n == s.run_records) {
        s.flush_run();
    }
    const std::size_t need = (s.buf_n + 1) * s.rs;
    if (s.buf.size() < need) {
        s.buf.resize(std::max(need, std::min(s.buf.size() * 2, s.run_records * s.rs)));
    }
    std::memcpy(s.buf.data() + s.buf_n * s.rs, record, s.rs);
    ++s.buf_n;
    ++s.total;
}

std::uint64_t RecordSorter::count() const { return impl_->total; }

std::size_t RecordSorter::spilled_runs() const { return impl_->runs.size(); }

std::unique_ptr<RecordSorter::Reader> RecordSorter::finish() {
    Impl& s = *impl_;
    if (s.finished) {
        throw ValueError("RecordSorter: finish called twice");
    }
    s.finished = true;
    if (s.runs.empty()) {
        std::vector<std::uint32_t> order = s.sorted_order();
        s.buf.resize(s.buf_n * s.rs);
        std::vector<std::unique_ptr<RunSource>> sources;
        sources.push_back(std::make_unique<MemRun>(std::move(s.buf), std::move(order), s.rs));
        s.buf = {};
        return std::make_unique<MergeReader>(std::move(sources), s.rs, std::vector<fs::path>{});
    }
    s.flush_run();
    s.buf = {};
    // Fold consecutive groups until one merge can read every run at once.
    while (s.runs.size() > kMaxFanIn) {
        std::vector<fs::path> next;
        for (std::size_t begin = 0; begin < s.runs.size(); begin += kMaxFanIn) {
            const std::size_t end = std::min(s.runs.size(), begin + kMaxFanIn);
            if (end - begin == 1) {
                next.push_back(s.runs[begin]);
            } else {
                next.push_back(s.merge_group(begin, end));
            }
        }
        s.runs = std::move(next);
    }
    std::vector<std::unique_ptr<RunSource>> sources;
    for (const fs::path& run : s.runs) {
        sources.push_back(std::make_unique<FileRun>(run, s.rs));
    }
    std::vector<fs::path> files = std::move(s.runs);
    s.runs.clear();
    return std::make_unique<MergeReader>(std::move(sources), s.rs, std::move(files));
}

// ---------------------------------------------------------------------------
// PointCloudStore
// ---------------------------------------------------------------------------

struct PointCloudStore::Impl {
    struct IndexEntry {
        CloudCellKey key;
        std::uint64_t first = 0;
    };

    fs::path root;
    std::uint64_t budget = kDefaultBudget;
    Options options;
    bool final = false;
    std::uint64_t count = 0;
    std::uint64_t disk_bytes = 0;

    // Writing state.
    std::ofstream out;
    fs::path data_tmp;
    std::vector<std::uint8_t> stage;
    std::unique_ptr<RecordSorter> sorter;
    CloudCellKey last_key;
    bool have_last = false;
    std::vector<IndexEntry> index;

    fs::path data_path() const { return root / "records.aps"; }
    fs::path index_path() const { return root / "cells.idx"; }
    fs::path manifest_path() const { return root / "manifest.txt"; }

    bool keyed() const { return options.order == Order::CellKey; }

    std::string header_bytes() const {
        std::string h(kHeaderBytes, '\0');
        char* p = h.data();
        std::memcpy(p, kRecordsMagic, 4);
        const std::uint32_t version = kStoreVersion;
        const std::uint32_t rs = static_cast<std::uint32_t>(kCloudRecordBytes);
        const std::uint32_t order = static_cast<std::uint32_t>(options.order);
        std::memcpy(p + 4, &version, 4);
        std::memcpy(p + 8, &rs, 4);
        std::memcpy(p + 12, &options.attributes, 4);
        std::memcpy(p + 16, &count, 8);
        std::memcpy(p + 24, &options.cell_size, 8);
        std::memcpy(p + 32, &order, 4);
        return h;
    }

    void emit(const std::uint8_t* rec) {
        if (keyed() && count % kIndexStride == 0) {
            index.push_back(IndexEntry{get_key(rec), count});
        }
        stage.insert(stage.end(), rec, rec + kCloudRecordBytes);
        ++count;
        if (stage.size() >= kIoBytes) {
            flush_stage();
        }
    }

    void flush_stage() {
        if (stage.empty()) {
            return;
        }
        out.write(reinterpret_cast<const char*>(stage.data()),
                  static_cast<std::streamsize>(stage.size()));
        stage.clear();
        if (!out) {
            io_fail("failed writing", data_tmp);
        }
    }

    void write_records(const PointCloud& part, const CloudCellKey* keys) {
        if (final) {
            throw ValueError("PointCloudStore: append to a finalised store");
        }
        const std::uint32_t mask = options.attributes;
        const std::size_t n = part.points.size();
        namespace a = cloud_attr;
        const auto need = [n](bool ok, const char* what) {
            if (!ok) {
                throw ValueError(std::string("PointCloudStore: the part lacks ") + what +
                                 " the store carries");
            }
        };
        if ((mask & a::kNormals) != 0) need(part.normals.size() == n, "normals");
        if ((mask & a::kColours) != 0) need(part.colours.size() == n * 3U, "colours");
        if ((mask & a::kConfidence) != 0) need(part.confidence.size() == n, "confidence");
        if ((mask & a::kClasses) != 0) need(part.classes.size() == n, "classes");
        if ((mask & a::kSelected) != 0) need(part.selected.size() == n, "selection flags");
        if ((mask & a::kSourceCamera) != 0) need(part.source_camera.size() == n, "source cameras");
        const LasAttributes& las = part.las_attributes;
        if ((mask & a::kIntensity) != 0) need(las.intensity.size() == n, "intensity");
        if ((mask & a::kGpsTime) != 0) need(las.gps_time.size() == n, "GPS time");
        if ((mask & a::kReturnNumber) != 0) need(las.return_number.size() == n, "return numbers");
        if ((mask & a::kNumberOfReturns) != 0) {
            need(las.number_of_returns.size() == n, "return counts");
        }
        if ((mask & a::kLasFlags) != 0) need(las.flags.size() == n, "LAS flags");
        if ((mask & a::kScannerChannel) != 0) {
            need(las.scanner_channel.size() == n, "scanner channels");
        }
        if ((mask & a::kScanAngle) != 0) need(las.scan_angle.size() == n, "scan angles");
        if ((mask & a::kUserData) != 0) need(las.user_data.size() == n, "user data");
        if ((mask & a::kPointSourceId) != 0) need(las.point_source_id.size() == n, "source ids");
        if ((mask & a::kNir) != 0) need(las.nir.size() == n, "NIR");

        std::uint8_t rec[kCloudRecordBytes];
        for (std::size_t i = 0; i < n; ++i) {
            CloudCellKey key;
            if (keyed()) {
                key = keys != nullptr ? keys[i]
                                      : cloud_cell_key(part.points[i], options.cell_size);
            }
            pack_point(part, i, mask, key, rec);
            if (!keyed()) {
                emit(rec);
            } else if (options.sorted_input) {
                if (have_last && key < last_key) {
                    throw ValueError(
                        "PointCloudStore: sorted_input append went backwards in cell-key order");
                }
                last_key = key;
                have_last = true;
                emit(rec);
            } else {
                sorter->add(rec);
            }
        }
    }

    /// Read `n` records starting at record `first` into `dst`.
    void read_records(std::ifstream& in, std::uint64_t first, std::size_t n,
                      std::uint8_t* dst) const {
        in.clear();
        in.seekg(static_cast<std::streamoff>(kHeaderBytes + first * kCloudRecordBytes));
        in.read(reinterpret_cast<char*>(dst),
                static_cast<std::streamsize>(n * kCloudRecordBytes));
        if (static_cast<std::size_t>(in.gcount()) != n * kCloudRecordBytes) {
            io_fail("short read from", data_path());
        }
    }
};

PointCloudStore::PointCloudStore(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
PointCloudStore::~PointCloudStore() = default;

std::shared_ptr<PointCloudStore> PointCloudStore::create(const fs::path& root,
                                                         std::uint64_t budget_bytes,
                                                         const Options& options) {
    if ((options.attributes & ~cloud_attr::kAll) != 0) {
        throw ValueError("PointCloudStore: unknown attribute bits");
    }
    if (options.order == Order::CellKey && !(options.cell_size > 0.0 &&
                                              std::isfinite(options.cell_size))) {
        throw ValueError("PointCloudStore: cell_size must be positive for cell-key order");
    }
    if (options.order == Order::Insertion && options.sorted_input) {
        throw ValueError("PointCloudStore: sorted_input applies to cell-key order only");
    }
    std::error_code ec;
    fs::create_directories(root, ec);
    if (ec) {
        io_fail("cannot create", root);
    }
    auto impl = std::make_unique<Impl>();
    impl->root = root;
    impl->budget = budget_bytes == 0 ? kDefaultBudget : budget_bytes;
    impl->options = options;
    impl->data_tmp = root / "records.aps.tmp";
    // A previous, unfinished store at this root is replaced.
    fs::remove(impl->manifest_path(), ec);
    fs::remove(impl->data_path(), ec);
    fs::remove(impl->index_path(), ec);
    impl->out.open(impl->data_tmp, std::ios::binary | std::ios::trunc);
    if (!impl->out) {
        io_fail("cannot write", impl->data_tmp);
    }
    const std::string header = impl->header_bytes();
    impl->out.write(header.data(), static_cast<std::streamsize>(header.size()));
    impl->stage.reserve(kIoBytes + kCloudRecordBytes);
    if (options.order == Order::CellKey && !options.sorted_input) {
        impl->sorter = std::make_unique<RecordSorter>(root / "sort", kCloudRecordBytes,
                                                      impl->budget / 4);
    }
    return std::shared_ptr<PointCloudStore>(new PointCloudStore(std::move(impl)));
}

void PointCloudStore::append(const PointCloud& part) { impl_->write_records(part, nullptr); }

void PointCloudStore::append(const PointCloud& part, const std::vector<CloudCellKey>& keys) {
    if (keys.size() != part.points.size()) {
        throw ValueError("PointCloudStore: one key per point is required");
    }
    impl_->write_records(part, keys.data());
}

void PointCloudStore::finalize() {
    Impl& s = *impl_;
    if (s.final) {
        return;
    }
    if (s.sorter != nullptr) {
        std::unique_ptr<RecordSorter::Reader> reader = s.sorter->finish();
        std::uint8_t rec[kCloudRecordBytes];
        while (reader->next(rec)) {
            s.emit(rec);
        }
        reader.reset();
        s.sorter.reset();
        std::error_code ec;
        fs::remove(s.root / "sort", ec);
    }
    s.flush_stage();
    const std::string header = s.header_bytes();
    s.out.seekp(0);
    s.out.write(header.data(), static_cast<std::streamsize>(header.size()));
    s.out.flush();
    if (!s.out) {
        io_fail("failed finishing", s.data_tmp);
    }
    s.out.close();
    std::error_code ec;
    fs::rename(s.data_tmp, s.data_path(), ec);
    if (ec) {
        io_fail("cannot rename into place", s.data_path());
    }
    s.disk_bytes = kHeaderBytes + s.count * kCloudRecordBytes;

    if (s.keyed()) {
        std::string idx(24, '\0');
        std::memcpy(idx.data(), kIndexMagic, 4);
        const std::uint32_t version = kStoreVersion;
        const std::uint64_t stride = kIndexStride;
        const std::uint64_t entries = s.index.size();
        std::memcpy(idx.data() + 4, &version, 4);
        std::memcpy(idx.data() + 8, &stride, 8);
        std::memcpy(idx.data() + 16, &entries, 8);
        for (const Impl::IndexEntry& e : s.index) {
            const std::int64_t k[3] = {e.key.x, e.key.y, e.key.z};
            idx.append(reinterpret_cast<const char*>(k), sizeof k);
            idx.append(reinterpret_cast<const char*>(&e.first), sizeof e.first);
        }
        write_text_atomic(s.index_path(), idx);
    }
    std::ostringstream manifest;
    manifest.precision(17);
    manifest << "version=" << kStoreVersion << "\n"
             << "count=" << s.count << "\n"
             << "record_size=" << kCloudRecordBytes << "\n"
             << "attributes=" << s.options.attributes << "\n"
             << "order=" << static_cast<std::uint32_t>(s.options.order) << "\n"
             << "cell_size=" << s.options.cell_size << "\n"
             << "index_stride=" << (s.keyed() ? kIndexStride : 0) << "\n"
             << "index_entries=" << (s.keyed() ? s.index.size() : 0) << "\n";
    write_text_atomic(s.manifest_path(), manifest.str());
    s.final = true;
    s.stage = {};
}

bool PointCloudStore::finalised() const { return impl_->final; }

std::shared_ptr<PointCloudStore> PointCloudStore::open(const fs::path& root,
                                                       std::uint64_t budget_bytes) {
    auto impl = std::make_unique<Impl>();
    impl->root = root;
    impl->budget = budget_bytes == 0 ? kDefaultBudget : budget_bytes;
    std::ifstream man(impl->manifest_path());
    if (!man) {
        io_fail("no manifest in", root);
    }
    std::unordered_map<std::string, std::string> kv;
    std::string line;
    while (std::getline(man, line)) {
        const std::size_t eq = line.find('=');
        if (eq != std::string::npos) {
            kv[line.substr(0, eq)] = line.substr(eq + 1);
        }
    }
    const auto field = [&](const char* name) -> const std::string& {
        const auto it = kv.find(name);
        if (it == kv.end()) {
            io_fail(std::string("manifest lacks '") + name + "' in", root);
        }
        return it->second;
    };
    try {
        if (std::stoul(field("version")) != kStoreVersion) {
            io_fail("unsupported version in", root);
        }
        if (std::stoul(field("record_size")) != kCloudRecordBytes) {
            io_fail("record size mismatch in", root);
        }
        impl->count = std::stoull(field("count"));
        impl->options.attributes = static_cast<std::uint32_t>(std::stoul(field("attributes")));
        impl->options.order = static_cast<Order>(std::stoul(field("order")));
        impl->options.cell_size = std::stod(field("cell_size"));
    } catch (const std::logic_error&) {
        io_fail("malformed manifest in", root);
    }
    if ((impl->options.attributes & ~cloud_attr::kAll) != 0 ||
        (impl->options.order != Order::Insertion && impl->options.order != Order::CellKey)) {
        io_fail("manifest holds unknown values in", root);
    }
    std::error_code ec;
    const std::uintmax_t size = fs::file_size(impl->data_path(), ec);
    if (ec || size != kHeaderBytes + impl->count * kCloudRecordBytes) {
        io_fail("records file is missing or truncated in", root);
    }
    {
        std::ifstream in(impl->data_path(), std::ios::binary);
        char head[kHeaderBytes];
        in.read(head, sizeof head);
        std::uint64_t count = 0;
        std::memcpy(&count, head + 16, 8);
        if (!in || std::memcmp(head, kRecordsMagic, 4) != 0 || count != impl->count) {
            io_fail("bad records header in", root);
        }
    }
    impl->disk_bytes = size;
    if (impl->options.order == Order::CellKey) {
        std::ifstream in(impl->index_path(), std::ios::binary);
        char head[24];
        in.read(head, sizeof head);
        std::uint64_t stride = 0;
        std::uint64_t entries = 0;
        if (!in || std::memcmp(head, kIndexMagic, 4) != 0) {
            io_fail("bad cell index in", root);
        }
        std::memcpy(&stride, head + 8, 8);
        std::memcpy(&entries, head + 16, 8);
        if (stride != kIndexStride || entries != (impl->count + stride - 1) / stride) {
            io_fail("cell index disagrees with the manifest in", root);
        }
        impl->index.resize(static_cast<std::size_t>(entries));
        for (Impl::IndexEntry& e : impl->index) {
            std::int64_t k[3];
            in.read(reinterpret_cast<char*>(k), sizeof k);
            in.read(reinterpret_cast<char*>(&e.first), sizeof e.first);
            e.key = CloudCellKey{k[0], k[1], k[2]};
        }
        if (!in) {
            io_fail("truncated cell index in", root);
        }
    }
    impl->final = true;
    return std::shared_ptr<PointCloudStore>(new PointCloudStore(std::move(impl)));
}

std::uint64_t PointCloudStore::size() const { return impl_->count; }
std::uint32_t PointCloudStore::attributes() const { return impl_->options.attributes; }
PointCloudStore::Order PointCloudStore::order() const { return impl_->options.order; }
double PointCloudStore::cell_size() const { return impl_->options.cell_size; }
const fs::path& PointCloudStore::root() const { return impl_->root; }
std::uint64_t PointCloudStore::memory_budget() const { return impl_->budget; }
std::uint64_t PointCloudStore::disk_bytes() const { return impl_->disk_bytes; }

void PointCloudStore::foreach_chunk(std::size_t max_points, const ChunkVisitor& fn) const {
    if (max_points == 0) {
        throw ValueError("PointCloudStore: max_points must be positive");
    }
    const Impl& s = *impl_;
    if (!s.final) {
        throw ValueError("PointCloudStore: read before finalize");
    }
    std::ifstream in(s.data_path(), std::ios::binary);
    if (!in) {
        io_fail("cannot read", s.data_path());
    }
    std::vector<std::uint8_t> raw;
    for (std::uint64_t first = 0; first < s.count;) {
        const std::size_t n =
            static_cast<std::size_t>(std::min<std::uint64_t>(max_points, s.count - first));
        raw.resize(n * kCloudRecordBytes);
        s.read_records(in, first, n, raw.data());
        PointCloud part;
        reserve_part(part, n, s.options.attributes);
        unpack_records(raw.data(), n, s.options.attributes, part);
        fn(part, first);
        first += n;
    }
}

PointCloud PointCloudStore::read_range(std::uint64_t first, std::uint64_t count) const {
    const Impl& s = *impl_;
    PointCloud part;
    if (first >= s.count || count == 0) {
        return part;
    }
    const std::size_t n = static_cast<std::size_t>(std::min<std::uint64_t>(count, s.count - first));
    std::ifstream in(s.data_path(), std::ios::binary);
    if (!in) {
        io_fail("cannot read", s.data_path());
    }
    std::vector<std::uint8_t> raw(n * kCloudRecordBytes);
    s.read_records(in, first, n, raw.data());
    reserve_part(part, n, s.options.attributes);
    unpack_records(raw.data(), n, s.options.attributes, part);
    return part;
}

std::vector<CloudCellKey> PointCloudStore::read_keys(std::uint64_t first,
                                                     std::uint64_t count) const {
    const Impl& s = *impl_;
    std::vector<CloudCellKey> keys;
    if (first >= s.count || count == 0) {
        return keys;
    }
    const std::size_t n = static_cast<std::size_t>(std::min<std::uint64_t>(count, s.count - first));
    std::ifstream in(s.data_path(), std::ios::binary);
    std::vector<std::uint8_t> raw(n * kCloudRecordBytes);
    s.read_records(in, first, n, raw.data());
    keys.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        keys.push_back(get_key(raw.data() + i * kCloudRecordBytes));
    }
    return keys;
}

PointCloud PointCloudStore::read_cell(const CloudCellKey& key) const {
    const Impl& s = *impl_;
    if (s.options.order != Order::CellKey) {
        throw ValueError("PointCloudStore: read_cell needs cell-key order");
    }
    // The last index entry whose key is below the target starts the scan; the
    // cell's records cannot begin before it.
    std::uint64_t start = 0;
    const auto it = std::lower_bound(
        s.index.begin(), s.index.end(), key,
        [](const Impl::IndexEntry& e, const CloudCellKey& k) { return e.key < k; });
    if (it != s.index.begin()) {
        start = std::prev(it)->first;
    }
    PointCloud result;
    constexpr std::size_t kBlock = 8192;
    std::ifstream in(s.data_path(), std::ios::binary);
    std::vector<std::uint8_t> raw;
    for (std::uint64_t first = start; first < s.count;) {
        const std::size_t n =
            static_cast<std::size_t>(std::min<std::uint64_t>(kBlock, s.count - first));
        raw.resize(n * kCloudRecordBytes);
        s.read_records(in, first, n, raw.data());
        std::vector<std::uint8_t> hit;
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint8_t* rec = raw.data() + i * kCloudRecordBytes;
            const CloudCellKey k = get_key(rec);
            if (key < k) {
                unpack_records(hit.data(), hit.size() / kCloudRecordBytes, s.options.attributes,
                               result);
                return result;
            }
            if (k == key) {
                hit.insert(hit.end(), rec, rec + kCloudRecordBytes);
            }
        }
        unpack_records(hit.data(), hit.size() / kCloudRecordBytes, s.options.attributes, result);
        first += n;
    }
    return result;
}

PointCloud PointCloudStore::read_all_bounded(std::uint64_t budget_bytes) const {
    const Impl& s = *impl_;
    const std::uint64_t per_point = cloud_bytes_per_point(s.options.attributes);
    const long double need = static_cast<long double>(s.count) * per_point;
    if (need > static_cast<long double>(budget_bytes)) {
        throw BudgetError("point cloud of " + std::to_string(s.count) + " points needs " +
                          std::to_string(static_cast<std::uint64_t>(need)) +
                          " bytes in memory, over the " + std::to_string(budget_bytes) +
                          " byte budget; stream it with foreach_chunk instead");
    }
    PointCloud all;
    reserve_part(all, static_cast<std::size_t>(s.count), s.options.attributes);
    foreach_chunk(1U << 18U, [&](const PointCloud& part, std::uint64_t) {
        all.points.insert(all.points.end(), part.points.begin(), part.points.end());
        all.normals.insert(all.normals.end(), part.normals.begin(), part.normals.end());
        all.colours.insert(all.colours.end(), part.colours.begin(), part.colours.end());
        all.confidence.insert(all.confidence.end(), part.confidence.begin(),
                              part.confidence.end());
        all.classes.insert(all.classes.end(), part.classes.begin(), part.classes.end());
        all.selected.insert(all.selected.end(), part.selected.begin(), part.selected.end());
        all.source_camera.insert(all.source_camera.end(), part.source_camera.begin(),
                                 part.source_camera.end());
        LasAttributes& dst = all.las_attributes;
        const LasAttributes& src = part.las_attributes;
        dst.intensity.insert(dst.intensity.end(), src.intensity.begin(), src.intensity.end());
        dst.gps_time.insert(dst.gps_time.end(), src.gps_time.begin(), src.gps_time.end());
        dst.return_number.insert(dst.return_number.end(), src.return_number.begin(),
                                 src.return_number.end());
        dst.number_of_returns.insert(dst.number_of_returns.end(), src.number_of_returns.begin(),
                                     src.number_of_returns.end());
        dst.flags.insert(dst.flags.end(), src.flags.begin(), src.flags.end());
        dst.scanner_channel.insert(dst.scanner_channel.end(), src.scanner_channel.begin(),
                                   src.scanner_channel.end());
        dst.scan_angle.insert(dst.scan_angle.end(), src.scan_angle.begin(), src.scan_angle.end());
        dst.user_data.insert(dst.user_data.end(), src.user_data.begin(), src.user_data.end());
        dst.point_source_id.insert(dst.point_source_id.end(), src.point_source_id.begin(),
                                   src.point_source_id.end());
        dst.nir.insert(dst.nir.end(), src.nir.begin(), src.nir.end());
    });
    return all;
}

PointCloud make_store_backed_cloud(std::shared_ptr<PointCloudStore> store,
                                   std::shared_ptr<ScratchDir> scratch) {
    PointCloud cloud;
    cloud.store = std::move(store);
    cloud.store_scratch = std::move(scratch);
    return cloud;
}

// ---------------------------------------------------------------------------
// PointCloud: the store-aware members
// ---------------------------------------------------------------------------

std::size_t PointCloud::size() const {
    return store != nullptr ? static_cast<std::size_t>(store->size()) : points.size();
}

bool PointCloud::has_normals() const {
    return store != nullptr ? (store->attributes() & cloud_attr::kNormals) != 0 : !normals.empty();
}
bool PointCloud::has_colours() const {
    return store != nullptr ? (store->attributes() & cloud_attr::kColours) != 0 : !colours.empty();
}
bool PointCloud::has_confidence() const {
    return store != nullptr ? (store->attributes() & cloud_attr::kConfidence) != 0
                            : !confidence.empty();
}
bool PointCloud::has_classes() const {
    return store != nullptr ? (store->attributes() & cloud_attr::kClasses) != 0 : !classes.empty();
}
bool PointCloud::has_selected() const {
    return store != nullptr ? (store->attributes() & cloud_attr::kSelected) != 0
                            : !selected.empty();
}
bool PointCloud::has_source_camera() const {
    return store != nullptr ? (store->attributes() & cloud_attr::kSourceCamera) != 0
                            : !source_camera.empty();
}

PointCloud PointCloud::materialise() const {
    if (store == nullptr) {
        return *this;
    }
    if (Log::enabled(LogLevel::Warn)) {
        log(LogLevel::Warn) << "PointCloud: materialising a store-backed cloud of "
                            << store->size() << " points ("
                            << store->size() * cloud_bytes_per_point(store->attributes())
                            << " bytes) into memory; streaming it with foreach_chunk would "
                               "avoid this";
    }
    return store->read_all_bounded(std::numeric_limits<std::uint64_t>::max());
}

const PointCloud& PointCloud::full() const {
    if (store == nullptr) {
        return *this;
    }
    if (materialised_cache == nullptr) {
        materialised_cache = std::make_shared<PointCloud>(materialise());
    }
    return *materialised_cache;
}

void PointCloud::ensure_in_memory() {
    if (store == nullptr) {
        return;
    }
    PointCloud whole = materialise();
    *this = std::move(whole);
}

bool PointCloud::operator==(const PointCloud& other) const {
    if (store != nullptr || other.store != nullptr) {
        if (store != nullptr && store == other.store) {
            return true;
        }
        return full() == other.full();
    }
    return points == other.points && normals == other.normals && colours == other.colours &&
           confidence == other.confidence && classes == other.classes &&
           selected == other.selected && source_camera == other.source_camera &&
           las_attributes == other.las_attributes;
}

}  // namespace alphashape
