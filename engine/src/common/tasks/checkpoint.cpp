#include "common/tasks/checkpoint.hpp"

#include <cctype>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <system_error>

#include "base/platform/env.hpp"
#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/core/assets.hpp"
#include "common/core/frame.hpp"

namespace alphashape {

namespace fs = std::filesystem;

// -- hashing -------------------------------------------------------------------

Fnv1a& Fnv1a::add_bytes(const void* data, std::size_t size) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < size; ++i) {
        state_ ^= bytes[i];
        state_ *= 1099511628211ULL;
    }
    return *this;
}

Fnv1a& Fnv1a::add(std::string_view text) {
    // The length goes first so ("ab","c") and ("a","bc") hash differently.
    add(static_cast<std::uint64_t>(text.size()));
    return add_bytes(text.data(), text.size());
}

Fnv1a& Fnv1a::add(std::uint64_t value) {
    unsigned char bytes[8];
    for (int i = 0; i < 8; ++i) {
        bytes[i] = static_cast<unsigned char>((value >> (8 * i)) & 0xFFU);
    }
    return add_bytes(bytes, sizeof(bytes));
}

Fnv1a& Fnv1a::add(std::int64_t value) {
    return add(static_cast<std::uint64_t>(value));
}

Fnv1a& Fnv1a::add(double value) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return add(bits);
}

std::string hex64(std::uint64_t value) {
    static const char digits[] = "0123456789abcdef";
    std::string out(16, '0');
    for (int i = 15; i >= 0; --i) {
        out[static_cast<std::size_t>(i)] = digits[value & 0xFU];
        value >>= 4;
    }
    return out;
}

std::uint64_t params_fingerprint(const Params& params, const std::vector<std::string>& exclude) {
    Fnv1a hash;
    for (const ParamSpec& spec : params.specs()) {
        bool skipped = false;
        for (const std::string& name : exclude) {
            skipped = skipped || name == spec.name;
        }
        if (skipped) {
            continue;
        }
        hash.add(spec.name);
        try {
            hash.add(format_param_value(params.get(spec.name)));
        } catch (const Error&) {
            hash.add(std::string_view("<unset>"));
        }
    }
    return hash.value();
}

namespace {

void hash_meta(Fnv1a& hash, const Meta& meta) {
    hash.add(static_cast<std::uint64_t>(meta.items.size()));
    for (const auto& item : meta.items) {
        hash.add(item.first);
        hash.add(item.second);
    }
}

template <class Slot>
void hash_slot(Fnv1a& hash, const Slot& slot) {
    hash.add(static_cast<std::int64_t>(slot.id));
    hash.add(slot.label);
    hash.add(static_cast<std::int64_t>(slot.enabled ? 1 : 0));
    hash_meta(hash, slot.meta);
}

}  // namespace

namespace {

void hash_cameras(Fnv1a& hash, const Chunk& chunk) {
    hash.add(static_cast<std::uint64_t>(chunk.cameras().size()));
    for (const Camera& camera : chunk.cameras()) {
        hash.add(static_cast<std::int64_t>(camera.id));
        hash.add(static_cast<std::int64_t>(camera.sensor_id));
        hash.add(static_cast<std::int64_t>(camera.enabled ? 1 : 0));
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                hash.add(camera.pose(r, c));
            }
        }
    }
    hash.add(static_cast<std::uint64_t>(chunk.sensors().size()));
    for (const Sensor& sensor : chunk.sensors()) {
        hash.add(sensor.width).add(sensor.height);
        hash.add(sensor.calibration.f).add(sensor.calibration.cx).add(sensor.calibration.cy);
        hash.add(sensor.calibration.k1).add(sensor.calibration.k2).add(sensor.calibration.k3);
    }
    // Input photographs: their path and geometry, never their pixels.
    hash.add(static_cast<std::uint64_t>(chunk.frames().size()));
    for (const std::shared_ptr<Frame>& frame : chunk.frames()) {
        if (!frame) {
            hash.add(std::int64_t{-1});
            continue;
        }
        hash.add(static_cast<std::int64_t>(frame->id()));
        hash.add(frame->path());
        hash.add(static_cast<std::int64_t>(frame->width()));
        hash.add(static_cast<std::int64_t>(frame->height()));
        hash.add(static_cast<std::int64_t>(frame->camera_id()));
    }
}

}  // namespace

std::uint64_t camera_input_hash(const Chunk& chunk) {
    Fnv1a hash;
    hash_cameras(hash, chunk);
    return hash.value();
}

std::uint64_t chunk_input_hash(const Chunk& chunk) {
    Fnv1a hash;
    hash_cameras(hash, chunk);
    hash.add(static_cast<std::uint64_t>(chunk.depth_map_sets().size()));
    for (const DepthMapsAsset& slot : chunk.depth_map_sets()) {
        hash_slot(hash, slot);
        hash.add(static_cast<std::uint64_t>(slot.data ? slot.data->size() : 0U));
    }
    hash.add(static_cast<std::int64_t>(chunk.active_depth_maps_id()));
    hash.add(static_cast<std::uint64_t>(chunk.point_clouds().size()));
    for (const PointCloudAsset& slot : chunk.point_clouds()) {
        hash_slot(hash, slot);
        hash.add(static_cast<std::uint64_t>(slot.data ? slot.data->points.size() : 0U));
    }
    hash.add(static_cast<std::int64_t>(chunk.active_point_cloud_id()));
    hash.add(static_cast<std::uint64_t>(chunk.models().size()));
    for (const ModelAsset& slot : chunk.models()) {
        hash_slot(hash, slot);
        hash.add(static_cast<std::uint64_t>(slot.data ? slot.data->faces.size() : 0U));
    }
    hash.add(static_cast<std::int64_t>(chunk.active_model_id()));
    hash.add(static_cast<std::uint64_t>(chunk.elevations().size()));
    for (const ElevationAsset& slot : chunk.elevations()) {
        hash_slot(hash, slot);
        if (slot.data) {
            hash.add(slot.data->raster.grid.width).add(slot.data->raster.grid.height);
        }
    }
    hash.add(static_cast<std::int64_t>(chunk.active_elevation_id()));
    hash.add(static_cast<std::uint64_t>(chunk.orthomosaics().size()));
    for (const OrthomosaicAsset& slot : chunk.orthomosaics()) {
        hash_slot(hash, slot);
    }
    hash.add(static_cast<std::int64_t>(chunk.active_orthomosaic_id()));
    return hash.value();
}

ScratchDir open_resume_scratch(const fs::path& project_path, const std::string& task,
                               std::uint64_t params_hash) {
    std::string base = "resume-" + task + "-" + hex64(params_hash);
    if (project_path.empty()) {
        base += "-p" + std::to_string(platform::process_id());
    }
    // The folder of an interrupted run holds a progress file and is reused. A folder
    // without one is something else (a finished build whose store is now an asset's,
    // or debris), so it is left alone and the next free name is used.
    const fs::path parent = project_path.empty() ? system_scratch_parent()
                                                 : project_scratch_parent(project_path);
    std::string name = base;
    for (int suffix = 1; suffix < 10000; ++suffix) {
        std::error_code ec;
        const fs::path candidate = parent / name;
        if (!fs::exists(candidate, ec) || fs::exists(candidate / "progress.json", ec)) {
            break;
        }
        name = base + "-" + std::to_string(suffix);
    }
    return ScratchDir::persistent(project_path, name);
}

// -- progress.json ---------------------------------------------------------------

namespace {

void append_escaped(std::string& out, const std::string& text) {
    out.push_back('"');
    for (const char c : text) {
        const unsigned char byte = static_cast<unsigned char>(c);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (byte < 0x20U) {
                    char buffer[8];
                    std::snprintf(buffer, sizeof(buffer), "\\u%04x", static_cast<unsigned>(byte));
                    out += buffer;
                } else {
                    out.push_back(c);
                }
        }
    }
    out.push_back('"');
}

/// A parser for exactly the document Checkpoint writes: an object whose values are
/// strings, integers or an array of objects of strings. Anything else is an error.
class Reader {
public:
    explicit Reader(const std::string& text) : text_(text) {}

    void skip_space() {
        while (pos_ < text_.size() && std::isspace(static_cast<unsigned char>(text_[pos_])) != 0) {
            ++pos_;
        }
    }
    bool peek(char c) {
        skip_space();
        return pos_ < text_.size() && text_[pos_] == c;
    }
    bool take(char c) {
        if (peek(c)) {
            ++pos_;
            return true;
        }
        return false;
    }
    bool at_end() {
        skip_space();
        return pos_ == text_.size();
    }
    bool read_string(std::string& out) {
        if (!take('"')) {
            return false;
        }
        out.clear();
        while (pos_ < text_.size()) {
            const char c = text_[pos_++];
            if (c == '"') {
                return true;
            }
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (pos_ >= text_.size()) {
                return false;
            }
            const char e = text_[pos_++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (pos_ + 4 > text_.size()) {
                        return false;
                    }
                    unsigned value = 0;
                    for (int i = 0; i < 4; ++i) {
                        const char h = text_[pos_++];
                        value <<= 4;
                        if (h >= '0' && h <= '9') {
                            value |= static_cast<unsigned>(h - '0');
                        } else if (h >= 'a' && h <= 'f') {
                            value |= static_cast<unsigned>(h - 'a' + 10);
                        } else if (h >= 'A' && h <= 'F') {
                            value |= static_cast<unsigned>(h - 'A' + 10);
                        } else {
                            return false;
                        }
                    }
                    if (value > 0xFFU) {
                        return false;  // the writer only escapes control bytes
                    }
                    out.push_back(static_cast<char>(value));
                    break;
                }
                default: return false;
            }
        }
        return false;
    }
    bool read_int(long long& out) {
        skip_space();
        const std::size_t start = pos_;
        if (pos_ < text_.size() && text_[pos_] == '-') {
            ++pos_;
        }
        while (pos_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[pos_])) != 0) {
            ++pos_;
        }
        if (pos_ == start) {
            return false;
        }
        try {
            out = std::stoll(text_.substr(start, pos_ - start));
        } catch (...) {
            return false;
        }
        return true;
    }

private:
    const std::string& text_;
    std::size_t pos_ = 0;
};

struct Parsed {
    long long version = 0;
    std::string task;
    std::string params_hash;
    std::string input_hash;
    std::vector<std::pair<std::string, std::string>> units;
};

bool parse_progress(const std::string& text, Parsed& out) {
    Reader reader(text);
    if (!reader.take('{')) {
        return false;
    }
    bool first = true;
    while (!reader.take('}')) {
        if (!first && !reader.take(',')) {
            return false;
        }
        first = false;
        std::string name;
        if (!reader.read_string(name) || !reader.take(':')) {
            return false;
        }
        if (name == "version") {
            if (!reader.read_int(out.version)) {
                return false;
            }
        } else if (name == "task") {
            if (!reader.read_string(out.task)) {
                return false;
            }
        } else if (name == "params_hash") {
            if (!reader.read_string(out.params_hash)) {
                return false;
            }
        } else if (name == "input_revision_hash") {
            if (!reader.read_string(out.input_hash)) {
                return false;
            }
        } else if (name == "units") {
            if (!reader.take('[')) {
                return false;
            }
            bool first_unit = true;
            while (!reader.take(']')) {
                if (!first_unit && !reader.take(',')) {
                    return false;
                }
                first_unit = false;
                if (!reader.take('{')) {
                    return false;
                }
                std::string key;
                std::string output;
                bool have_key = false;
                bool first_field = true;
                while (!reader.take('}')) {
                    if (!first_field && !reader.take(',')) {
                        return false;
                    }
                    first_field = false;
                    std::string field;
                    std::string value;
                    if (!reader.read_string(field) || !reader.take(':') ||
                        !reader.read_string(value)) {
                        return false;
                    }
                    if (field == "key") {
                        key = value;
                        have_key = true;
                    } else if (field == "output") {
                        output = value;
                    } else {
                        return false;
                    }
                }
                if (!have_key) {
                    return false;
                }
                out.units.emplace_back(std::move(key), std::move(output));
            }
        } else {
            return false;
        }
    }
    return reader.at_end();
}

}  // namespace

// -- Checkpoint --------------------------------------------------------------------

Checkpoint::Checkpoint(fs::path directory, std::string task, std::uint64_t params_hash,
                       std::uint64_t input_revision_hash)
    : directory_(std::move(directory)),
      task_(std::move(task)),
      params_hash_(params_hash),
      input_hash_(input_revision_hash) {
    std::error_code ec;
    fs::create_directories(directory_, ec);
    if (ec) {
        throw Error("checkpoint: cannot create '" + platform::path_to_utf8(directory_) +
                    "': " + ec.message());
    }
    std::string reason;
    if (load(reason)) {
        resumed_ = true;
        return;
    }
    rejection_ = reason;
    if (!reason.empty()) {
        Log::write(LogLevel::Warn, "checkpoint: ignoring progress for " + task_ + " in '" +
                                       platform::path_to_utf8(directory_) + "' (" + reason +
                                       "); starting from scratch");
    }
    wipe_directory();
    flush();
}

Checkpoint::~Checkpoint() {
    if (finished_ || unflushed_ == 0) {
        return;
    }
    try {
        flush();
    } catch (...) {
        // A destructor must not throw; the units simply are not recorded.
    }
}

bool Checkpoint::load(std::string& reason) {
    std::error_code ec;
    if (!fs::is_regular_file(file_path(), ec)) {
        reason.clear();
        return false;
    }
    std::ifstream in(file_path(), std::ios::binary);
    if (!in) {
        reason = "the file cannot be read";
        return false;
    }
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    Parsed parsed;
    if (!parse_progress(text, parsed)) {
        reason = "the file is corrupt";
        return false;
    }
    if (parsed.version != kVersion) {
        reason = "it was written by another version";
        return false;
    }
    if (parsed.task != task_) {
        reason = "it belongs to task " + parsed.task;
        return false;
    }
    if (parsed.params_hash != hex64(params_hash_)) {
        reason = "the parameters changed";
        return false;
    }
    if (parsed.input_hash != hex64(input_hash_)) {
        reason = "the inputs changed";
        return false;
    }
    units_.clear();
    index_.clear();
    for (auto& unit : parsed.units) {
        if (index_.count(unit.first) != 0) {
            reason = "the file is corrupt";
            units_.clear();
            index_.clear();
            return false;
        }
        index_.emplace(unit.first, units_.size());
        units_.push_back(std::move(unit));
    }
    return true;
}

std::string Checkpoint::unit_key(std::string_view unit_id) const {
    Fnv1a hash;
    hash.add(unit_id);
    hash.add(input_hash_);
    hash.add(params_hash_);
    return hex64(hash.value());
}

bool Checkpoint::done(const std::string& key) const {
    return index_.count(key) != 0;
}

std::string Checkpoint::output(const std::string& key) const {
    const auto found = index_.find(key);
    return found == index_.end() ? std::string() : units_[found->second].second;
}

void Checkpoint::mark(const std::string& key, const std::string& text) {
    const auto found = index_.find(key);
    if (found != index_.end()) {
        units_[found->second].second = text;
    } else {
        index_.emplace(key, units_.size());
        units_.emplace_back(key, text);
    }
    if (++unflushed_ >= kFlushInterval) {
        flush();
    }
}

void Checkpoint::forget(const std::string& key) {
    const auto found = index_.find(key);
    if (found == index_.end()) {
        return;
    }
    units_.erase(units_.begin() + static_cast<std::ptrdiff_t>(found->second));
    index_.clear();
    for (std::size_t i = 0; i < units_.size(); ++i) {
        index_.emplace(units_[i].first, i);
    }
    ++unflushed_;
}

void Checkpoint::flush() {
    if (finished_) {
        return;
    }
    std::string text = "{\"version\":" + std::to_string(kVersion) + ",\"task\":";
    append_escaped(text, task_);
    text += ",\"params_hash\":\"" + hex64(params_hash_) + "\",\"input_revision_hash\":\"" +
            hex64(input_hash_) + "\",\"units\":[";
    for (std::size_t i = 0; i < units_.size(); ++i) {
        if (i != 0) {
            text.push_back(',');
        }
        text += "{\"key\":";
        append_escaped(text, units_[i].first);
        text += ",\"output\":";
        append_escaped(text, units_[i].second);
        text.push_back('}');
    }
    text += "]}\n";
    const fs::path temporary = directory_ / "progress.json.tmp";
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw Error("checkpoint: cannot write '" + platform::path_to_utf8(temporary) + "'");
        }
        out.write(text.data(), static_cast<std::streamsize>(text.size()));
        out.flush();
        if (!out) {
            throw Error("checkpoint: cannot write '" + platform::path_to_utf8(temporary) + "'");
        }
    }
    std::error_code ec;
    fs::rename(temporary, file_path(), ec);
    if (ec) {
        throw Error("checkpoint: cannot replace '" + platform::path_to_utf8(file_path()) +
                    "': " + ec.message());
    }
    unflushed_ = 0;
    ++flush_count_;
}

void Checkpoint::wipe_directory() noexcept {
    std::error_code ec;
    std::vector<fs::path> entries;
    for (fs::directory_iterator it(directory_, ec), end; !ec && it != end; it.increment(ec)) {
        if (it->path().filename() != "pid") {
            entries.push_back(it->path());
        }
    }
    for (const fs::path& entry : entries) {
        std::error_code remove_ec;
        fs::remove_all(entry, remove_ec);
    }
}

void Checkpoint::reset() {
    units_.clear();
    index_.clear();
    unflushed_ = 0;
    resumed_ = false;
    wipe_directory();
    flush();
}

void Checkpoint::finish() noexcept {
    finished_ = true;
    std::error_code ec;
    fs::remove(file_path(), ec);
    fs::remove(directory_ / "progress.json.tmp", ec);
}

}  // namespace alphashape
