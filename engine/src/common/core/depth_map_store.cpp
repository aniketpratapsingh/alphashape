#include "common/core/depth_map_store.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <utility>

#include <zlib.h>

#include "base/platform/page_allocator.hpp"
#include "base/utils/error.hpp"
#include "common/core/memory_budget.hpp"

namespace alphashape {

namespace {

namespace fs = std::filesystem;

constexpr std::size_t kHeaderBytes = 20;
constexpr char kMagic[4] = {'D', 'M', 'T', '2'};
constexpr const char* kManifestName = "depth_maps.json";
constexpr int kManifestVersion = 2;

static_assert(sizeof(float) == 4, "depth tiles assume 32-bit float");
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__)
static_assert(__BYTE_ORDER__ != __ORDER_BIG_ENDIAN__,
              "depth map store assumes a little-endian host");
#endif

void put_u16(std::uint8_t* p, std::uint16_t v) {
    p[0] = static_cast<std::uint8_t>(v & 0xFFU);
    p[1] = static_cast<std::uint8_t>((v >> 8) & 0xFFU);
}

void put_u32(std::uint8_t* p, std::uint32_t v) {
    p[0] = static_cast<std::uint8_t>(v & 0xFFU);
    p[1] = static_cast<std::uint8_t>((v >> 8) & 0xFFU);
    p[2] = static_cast<std::uint8_t>((v >> 16) & 0xFFU);
    p[3] = static_cast<std::uint8_t>((v >> 24) & 0xFFU);
}

std::uint16_t get_u16(const std::uint8_t* p) {
    return static_cast<std::uint16_t>(static_cast<std::uint16_t>(p[0]) |
                                      (static_cast<std::uint16_t>(p[1]) << 8));
}

std::uint32_t get_u32(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) |
           (static_cast<std::uint32_t>(p[3]) << 24);
}

std::int32_t get_i32(const std::uint8_t* p) {
    const std::uint32_t u = get_u32(p);
    std::int32_t v = 0;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

bool is_power_of_two(int v) { return v >= 1 && (v & (v - 1)) == 0; }

int tile_cols_for(int width, int tile_size) {
    return width <= 0 ? 0 : (width + tile_size - 1) / tile_size;
}
int tile_rows_for(int height, int tile_size) {
    return height <= 0 ? 0 : (height + tile_size - 1) / tile_size;
}

// -- manifest --------------------------------------------------------------
//
// A flat JSON object of string values, one line per key, so a reader can parse
// it without a JSON library. The per-camera records are encoded as a single
// "cameras" string of ";"-separated "k=v,k=v" groups.

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (const char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
        }
        out.push_back(c);
    }
    return out;
}

std::map<std::string, std::string> parse_flat_json(const std::string& s) {
    std::map<std::string, std::string> out;
    std::size_t i = 0;
    const auto skip = [&]() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' ||
                                s[i] == '\t')) {
            ++i;
        }
    };
    const auto expect = [&](char c) {
        skip();
        if (i >= s.size() || s[i] != c) {
            throw ProjectIOError("depth map store: malformed manifest");
        }
        ++i;
    };
    const auto parse_string = [&]() -> std::string {
        skip();
        if (i >= s.size() || s[i] != '"') {
            throw ProjectIOError("depth map store: malformed manifest string");
        }
        ++i;
        std::string v;
        while (i < s.size() && s[i] != '"') {
            char c = s[i++];
            if (c == '\\') {
                if (i >= s.size()) {
                    throw ProjectIOError("depth map store: truncated manifest escape");
                }
                c = s[i++];
            }
            v.push_back(c);
        }
        if (i >= s.size()) {
            throw ProjectIOError("depth map store: unterminated manifest string");
        }
        ++i;
        return v;
    };
    expect('{');
    skip();
    if (i < s.size() && s[i] == '}') {
        ++i;
        return out;
    }
    while (true) {
        const std::string key = parse_string();
        expect(':');
        const std::string value = parse_string();
        out[key] = value;
        skip();
        if (i < s.size() && s[i] == ',') {
            ++i;
            continue;
        }
        expect('}');
        break;
    }
    return out;
}

std::string manifest_get(const std::map<std::string, std::string>& m,
                         const std::string& key) {
    const auto it = m.find(key);
    if (it == m.end()) {
        throw ProjectIOError("depth map store: manifest missing key '" + key + "'");
    }
    return it->second;
}

long long manifest_int(const std::map<std::string, std::string>& m,
                       const std::string& key) {
    const std::string v = manifest_get(m, key);
    try {
        return std::stoll(v);
    } catch (const std::exception&) {
        throw ProjectIOError("depth map store: manifest key '" + key + "' is not an integer");
    }
}

std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::string cur;
    for (const char c : s) {
        if (c == sep) {
            out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    out.push_back(cur);
    return out;
}

std::string encode_cameras(const std::vector<DepthMapInfo>& infos) {
    std::string out;
    for (std::size_t i = 0; i < infos.size(); ++i) {
        const DepthMapInfo& info = infos[i];
        if (i != 0) {
            out.push_back(';');
        }
        out += "camera_id=" + std::to_string(info.camera_id);
        out += ",width=" + std::to_string(info.width);
        out += ",height=" + std::to_string(info.height);
        out += ",downscale=" + std::to_string(info.downscale);
        out += ",tile_size=" + std::to_string(info.tile_size);
        out += ",tile_cols=" + std::to_string(info.tile_cols);
        out += ",tile_rows=" + std::to_string(info.tile_rows);
        out += ",has_normals=" + std::to_string(info.has_normals ? 1 : 0);
        out += ",has_confidence=" + std::to_string(info.has_confidence ? 1 : 0);
        out += ",has_flags=" + std::to_string(info.has_flags ? 1 : 0);
        out += ",filter_mode=" + std::to_string(info.filter_mode);
        // Decimal string: a u64 above 2^53 would lose precision as a JSON
        // number, and the manifest is a flat string map anyway.
        out += ",alignment_fingerprint=" + std::to_string(info.alignment_fingerprint);
        out += ",revision=" + std::to_string(info.revision);
    }
    return out;
}

std::vector<DepthMapInfo> decode_cameras(const std::string& text) {
    std::vector<DepthMapInfo> out;
    if (text.empty()) {
        return out;
    }
    for (const std::string& group : split(text, ';')) {
        std::map<std::string, std::string> kv;
        for (const std::string& pair : split(group, ',')) {
            const std::size_t eq = pair.find('=');
            if (eq == std::string::npos) {
                throw ProjectIOError("depth map store: malformed camera record");
            }
            kv[pair.substr(0, eq)] = pair.substr(eq + 1);
        }
        const auto get = [&](const std::string& key) -> long long {
            const auto it = kv.find(key);
            if (it == kv.end()) {
                throw ProjectIOError("depth map store: camera record missing '" + key + "'");
            }
            try {
                return std::stoll(it->second);
            } catch (const std::exception&) {
                throw ProjectIOError("depth map store: camera field '" + key + "' is not an integer");
            }
        };
        // The fingerprint is a full 64-bit unsigned value; stoll would reject
        // anything above INT64_MAX, so parse it unsigned.
        const auto get_u64 = [&](const std::string& key) -> std::uint64_t {
            const auto it = kv.find(key);
            if (it == kv.end()) {
                throw ProjectIOError("depth map store: camera record missing '" + key + "'");
            }
            try {
                return std::stoull(it->second);
            } catch (const std::exception&) {
                throw ProjectIOError("depth map store: camera field '" + key +
                                     "' is not an unsigned integer");
            }
        };
        DepthMapInfo info;
        info.camera_id = static_cast<std::int32_t>(get("camera_id"));
        info.width = static_cast<int>(get("width"));
        info.height = static_cast<int>(get("height"));
        info.downscale = static_cast<int>(get("downscale"));
        info.tile_size = static_cast<int>(get("tile_size"));
        info.tile_cols = static_cast<int>(get("tile_cols"));
        info.tile_rows = static_cast<int>(get("tile_rows"));
        info.has_normals = get("has_normals") != 0;
        info.has_confidence = get("has_confidence") != 0;
        info.has_flags = get("has_flags") != 0;
        info.filter_mode = static_cast<int>(get("filter_mode"));
        info.alignment_fingerprint = get_u64("alignment_fingerprint");
        info.revision = get("revision");
        out.push_back(info);
    }
    return out;
}

std::vector<std::uint8_t> read_file_bytes(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) {
        return {};
    }
    f.seekg(0, std::ios::end);
    const std::streamoff n = f.tellg();
    if (n <= 0) {
        return {};
    }
    f.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> b(static_cast<std::size_t>(n));
    f.read(reinterpret_cast<char*>(b.data()), n);
    if (!f) {
        throw ProjectIOError("depth map store: cannot read " + p.string());
    }
    return b;
}

}  // namespace

// -- cache key hash --------------------------------------------------------

std::size_t DepthMapStore::CacheKeyHash::operator()(const CacheKey& k) const noexcept {
    constexpr std::size_t kMix = static_cast<std::size_t>(0x9E3779B97F4A7C15ULL);
    std::size_t h = static_cast<std::size_t>(k.camera_id) * kMix;
    h ^= static_cast<std::size_t>(k.tx) + kMix + (h << 6U) + (h >> 2U);
    h ^= static_cast<std::size_t>(k.ty) + kMix + (h << 6U) + (h >> 2U);
    return h;
}

// -- construction ----------------------------------------------------------

DepthMapStore DepthMapStore::create(const fs::path& root,
                                    const std::vector<DepthMapInfo>& infos,
                                    core::MemoryBudget* budget) {
    for (const DepthMapInfo& mi : infos) {
        if (mi.width < 0 || mi.height < 0) {
            throw ValueError("depth map store: negative map dimensions");
        }
        if (!is_power_of_two(mi.downscale)) {
            throw ValueError("depth map store: downscale is not a power of two");
        }
        if (mi.tile_size <= 0) {
            throw ValueError("depth map store: tile size must be positive");
        }
    }
    std::error_code ec;
    fs::create_directories(root, ec);
    if (ec) {
        throw ProjectIOError("depth map store: cannot create " + root.string() + ": " +
                             ec.message());
    }
    DepthMapStore store;
    store.root_ = root;
    store.infos_ = infos;
    for (DepthMapInfo& mi : store.infos_) {
        mi.tile_cols = tile_cols_for(mi.width, mi.tile_size);
        mi.tile_rows = tile_rows_for(mi.height, mi.tile_size);
    }
    if (budget != nullptr) {
        store.cache_permit_ =
            std::make_unique<core::BudgetPermit>(budget->reserve(store.cache_cap_bytes_));
    }
    store.write_manifest();
    return store;
}

DepthMapStore DepthMapStore::open(const fs::path& root, core::MemoryBudget* budget) {
    const fs::path manifest = root / kManifestName;
    std::ifstream f(manifest, std::ios::binary);
    if (!f) {
        throw ProjectIOError("depth map store: no manifest at " + manifest.string());
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    const auto m = parse_flat_json(ss.str());
    if (manifest_get(m, "format") != "depth-map-store") {
        throw ProjectIOError("depth map store: unrecognised manifest format");
    }
    if (manifest_int(m, "version") != kManifestVersion) {
        throw ProjectIOError("depth map store: unsupported manifest version");
    }
    DepthMapStore store;
    store.root_ = root;
    store.infos_ = decode_cameras(manifest_get(m, "cameras"));
    if (budget != nullptr) {
        store.cache_permit_ =
            std::make_unique<core::BudgetPermit>(budget->reserve(store.cache_cap_bytes_));
    }
    return store;
}

DepthMapStore DepthMapStore::open_owned(const fs::path& root, core::MemoryBudget* budget) {
    DepthMapStore store = open(root, budget);
    store.owns_root_ = true;
    return store;
}

DepthMapStore::DepthMapStore(DepthMapStore&& other) noexcept
    : root_(std::move(other.root_)),
      infos_(std::move(other.infos_)),
      cache_cap_bytes_(other.cache_cap_bytes_),
      cache_permit_(std::move(other.cache_permit_)),
      owns_root_(other.owns_root_),
      band_hook_(std::move(other.band_hook_)),
      lazy_(std::move(other.lazy_)),
      lru_(std::move(other.lru_)),
      cache_(std::move(other.cache_)),
      cache_bytes_(other.cache_bytes_) {
    other.cache_bytes_ = 0;
    other.owns_root_ = false;
}

DepthMapStore& DepthMapStore::operator=(DepthMapStore&& other) noexcept {
    if (this != &other) {
        if (owns_root_) {
            std::error_code ec;
            fs::remove_all(root_, ec);
        }
        root_ = std::move(other.root_);
        infos_ = std::move(other.infos_);
        cache_cap_bytes_ = other.cache_cap_bytes_;
        cache_permit_ = std::move(other.cache_permit_);
        owns_root_ = other.owns_root_;
        band_hook_ = std::move(other.band_hook_);
        lazy_ = std::move(other.lazy_);
        lru_ = std::move(other.lru_);
        cache_ = std::move(other.cache_);
        cache_bytes_ = other.cache_bytes_;
        other.cache_bytes_ = 0;
        other.owns_root_ = false;
    }
    return *this;
}

DepthMapStore::~DepthMapStore() {
    if (owns_root_) {
        std::error_code ec;
        fs::remove_all(root_, ec);
    }
}

// -- geometry --------------------------------------------------------------

const DepthMapInfo* DepthMapStore::info(std::int32_t camera_id) const {
    return find_info(camera_id);
}

const DepthMapInfo* DepthMapStore::find_info(std::int32_t camera_id) const {
    for (const DepthMapInfo& mi : infos_) {
        if (mi.camera_id == camera_id) {
            return &mi;
        }
    }
    return nullptr;
}

fs::path DepthMapStore::tile_path(std::int32_t camera_id, int tx, int ty) const {
    return root_ / std::to_string(camera_id) /
           (std::to_string(ty) + "_" + std::to_string(tx) + ".dmt");
}

int DepthMapStore::tile_width(const DepthMapInfo& mi, int tx) const {
    const int x0 = tx * mi.tile_size;
    return std::min(mi.tile_size, mi.width - x0);
}

int DepthMapStore::tile_height(const DepthMapInfo& mi, int ty) const {
    const int y0 = ty * mi.tile_size;
    return std::min(mi.tile_size, mi.height - y0);
}

fs::path DepthMapStore::tile_file(std::int32_t camera_id, int tx, int ty) const {
    ensure_tile(camera_id, tx, ty);
    return tile_path(camera_id, tx, ty);
}

void DepthMapStore::set_lazy_tiles(LazyTileSource source) {
    auto state = std::make_shared<LazyState>();
    state->source = std::move(source);
    lazy_ = std::move(state);
}

std::uint64_t DepthMapStore::lazy_tiles_extracted() const {
    return lazy_ == nullptr ? 0 : lazy_->extracted.load();
}

void DepthMapStore::ensure_tile(std::int32_t camera_id, int tx, int ty) const {
    if (lazy_ == nullptr || lazy_->done.load(std::memory_order_acquire)) {
        return;
    }
    const fs::path path = tile_path(camera_id, tx, ty);
    std::error_code ec;
    if (fs::is_regular_file(path, ec)) {
        return;
    }
    std::lock_guard<std::mutex> lock(lazy_->mutex);
    if (fs::is_regular_file(path, ec) || !lazy_->source.has(camera_id, tx, ty)) {
        return;
    }
    fs::create_directories(path.parent_path(), ec);
    if (ec) {
        throw ProjectIOError("depth map store: cannot create " + path.parent_path().string());
    }
    // Extracted beside the tile and renamed into place, so a reader on another
    // thread never sees a half-written file.
    const fs::path partial = path.string() + ".lazy";
    try {
        lazy_->source.fetch(camera_id, tx, ty, partial);
        fs::rename(partial, path, ec);
        if (ec) {
            throw ProjectIOError("depth map store: cannot write " + path.string());
        }
    } catch (...) {
        std::error_code remove_ec;
        fs::remove(partial, remove_ec);
        throw;
    }
    lazy_->extracted.fetch_add(1, std::memory_order_relaxed);
}

void DepthMapStore::extract_all_lazy_tiles() const {
    if (lazy_ == nullptr || lazy_->done.load(std::memory_order_acquire)) {
        return;
    }
    for (const DepthMapInfo& info : infos_) {
        for (int ty = 0; ty < info.tile_rows; ++ty) {
            for (int tx = 0; tx < info.tile_cols; ++tx) {
                ensure_tile(info.camera_id, tx, ty);
            }
        }
    }
    lazy_->done.store(true, std::memory_order_release);
}

bool DepthMapStore::is_complete(std::int32_t camera_id) const {
    const DepthMapInfo* mi = find_info(camera_id);
    if (mi == nullptr) {
        return false;
    }
    for (int ty = 0; ty < mi->tile_rows; ++ty) {
        for (int tx = 0; tx < mi->tile_cols; ++tx) {
            std::error_code ec;
            if (fs::is_regular_file(tile_path(camera_id, tx, ty), ec) && !ec) {
                continue;
            }
            // A tile still in the archive counts as present without extracting it.
            if (lazy_ == nullptr || lazy_->done.load(std::memory_order_acquire) ||
                !lazy_->source.has(camera_id, tx, ty)) {
                return false;
            }
        }
    }
    return true;
}

// -- tile IO ---------------------------------------------------------------

void DepthMapStore::write_tile(std::int32_t camera_id, int tx, int ty,
                               const DepthTile& tile) {
    const DepthMapInfo* mi = find_info(camera_id);
    if (mi == nullptr) {
        throw ValueError("depth map store: no map for camera " + std::to_string(camera_id));
    }
    if (tx < 0 || ty < 0 || tx >= mi->tile_cols || ty >= mi->tile_rows) {
        throw ValueError("depth map store: tile index out of range");
    }
    const int tw = tile_width(*mi, tx);
    const int th = tile_height(*mi, ty);
    if (tile.width != tw || tile.height != th) {
        throw ValueError("depth map store: tile dimensions do not match the map");
    }
    const std::size_t pixels = static_cast<std::size_t>(tw) * static_cast<std::size_t>(th);
    if (tile.depth.size() != pixels) {
        throw ValueError("depth map store: tile depth size does not match its geometry");
    }
    const bool has_normals = mi->has_normals;
    const bool has_confidence = mi->has_confidence;
    const bool has_flags = mi->has_flags;
    if (has_normals && tile.normals.size() != pixels * 3U) {
        throw ValueError("depth map store: tile normals size does not match its geometry");
    }
    if (has_confidence && tile.confidence.size() != pixels) {
        throw ValueError("depth map store: tile confidence size does not match its geometry");
    }
    if (has_flags && tile.flags.size() != pixels) {
        throw ValueError("depth map store: tile flags size does not match its geometry");
    }

    // Interleave depth, normals and confidence into one float buffer, then
    // append the per-pixel flag bytes after the floats.
    platform::PageVector<float> samples;
    samples.reserve(pixels * (1U + (has_normals ? 3U : 0U) + (has_confidence ? 1U : 0U)));
    for (std::size_t i = 0; i < pixels; ++i) {
        samples.push_back(tile.depth[i]);
        if (has_normals) {
            samples.push_back(tile.normals[i * 3U + 0U]);
            samples.push_back(tile.normals[i * 3U + 1U]);
            samples.push_back(tile.normals[i * 3U + 2U]);
        }
        if (has_confidence) {
            samples.push_back(tile.confidence[i]);
        }
    }
    const std::size_t sample_bytes = samples.size() * sizeof(float);
    const std::size_t flag_bytes = has_flags ? pixels : 0U;
    const std::size_t raw_bytes = sample_bytes + flag_bytes;
    if (raw_bytes > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
        throw ValueError("depth map store: tile payload too large");
    }

    platform::PageVector<std::uint8_t> raw(raw_bytes);
    if (sample_bytes != 0U) {
        std::memcpy(raw.data(), samples.data(), sample_bytes);
    }
    if (flag_bytes != 0U) {
        std::memcpy(raw.data() + sample_bytes, tile.flags.data(), flag_bytes);
    }

    uLongf out_len = compressBound(static_cast<uLong>(raw_bytes));
    platform::PageVector<std::uint8_t> payload(static_cast<std::size_t>(out_len));
    const int rc = compress2(payload.data(), &out_len,
                             reinterpret_cast<const Bytef*>(raw.data()),
                             static_cast<uLong>(raw_bytes), Z_DEFAULT_COMPRESSION);
    if (rc != Z_OK) {
        throw ProjectIOError("depth map store: compression failed");
    }
    payload.resize(static_cast<std::size_t>(out_len));

    platform::PageVector<std::uint8_t> out(kHeaderBytes + payload.size());
    std::uint8_t* p = out.data();
    std::memcpy(p, kMagic, sizeof(kMagic));
    p[4] = static_cast<std::uint8_t>(has_normals ? 1U : 0U);
    p[5] = static_cast<std::uint8_t>(has_confidence ? 1U : 0U);
    put_u16(p + 6, static_cast<std::uint16_t>(tw));
    put_u16(p + 8, static_cast<std::uint16_t>(th));
    put_u32(p + 10, static_cast<std::uint32_t>(tx));
    put_u32(p + 14, static_cast<std::uint32_t>(ty));
    p[18] = static_cast<std::uint8_t>(has_flags ? 1U : 0U);
    p[19] = 0;  // reserved
    if (!payload.empty()) {
        std::memcpy(p + kHeaderBytes, payload.data(), payload.size());
    }

    const fs::path path = tile_path(camera_id, tx, ty);
    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
    if (ec) {
        throw ProjectIOError("depth map store: cannot create " + path.parent_path().string());
    }
    // Written beside the tile and renamed into place, so an interrupted write
    // leaves no truncated tile that is_complete() would take for a finished one.
    const fs::path partial = path.string() + ".part";
    {
        std::ofstream f(partial, std::ios::binary | std::ios::trunc);
        if (!f) {
            throw ProjectIOError("depth map store: cannot write " + path.string());
        }
        f.write(reinterpret_cast<const char*>(out.data()),
                static_cast<std::streamsize>(out.size()));
        f.close();
        if (!f) {
            std::error_code remove_ec;
            fs::remove(partial, remove_ec);
            throw ProjectIOError("depth map store: failed writing " + path.string());
        }
    }
    fs::rename(partial, path, ec);
    if (ec) {
        std::error_code remove_ec;
        fs::remove(partial, remove_ec);
        throw ProjectIOError("depth map store: cannot move " + path.string() + " into place");
    }
    // A rewritten tile must not be answered from a stale decoded copy.
    {
        std::lock_guard<std::mutex> lock(cache_mutex_);
        const auto it = cache_.find(CacheKey{camera_id, tx, ty});
        if (it != cache_.end()) {
            cache_bytes_ -= std::min(cache_bytes_, it->second.bytes);
            lru_.erase(it->second.lru);
            cache_.erase(it);
        }
    }
}

std::shared_ptr<const DepthTile> DepthMapStore::load_tile(const DepthMapInfo& mi, int tx,
                                                          int ty) const {
    ensure_tile(mi.camera_id, tx, ty);
    const fs::path path = tile_path(mi.camera_id, tx, ty);
    std::error_code ec;
    if (!fs::exists(path, ec)) {
        return nullptr;
    }
    const std::vector<std::uint8_t> bytes = read_file_bytes(path);
    if (bytes.size() < kHeaderBytes) {
        throw ProjectIOError("depth map store: truncated tile " + path.string());
    }
    if (std::memcmp(bytes.data(), kMagic, sizeof(kMagic)) != 0) {
        throw ProjectIOError("depth map store: bad tile magic in " + path.string());
    }
    const bool has_normals = bytes[4] != 0;
    const bool has_confidence = bytes[5] != 0;
    const bool has_flags = bytes[18] != 0;
    const int tw = static_cast<int>(get_u16(bytes.data() + 6));
    const int th = static_cast<int>(get_u16(bytes.data() + 8));
    const int file_tx = get_i32(bytes.data() + 10);
    const int file_ty = get_i32(bytes.data() + 14);
    if (file_tx != tx || file_ty != ty) {
        throw ProjectIOError("depth map store: tile index mismatch in " + path.string());
    }
    if (tw != tile_width(mi, tx) || th != tile_height(mi, ty)) {
        throw ProjectIOError("depth map store: tile geometry mismatch in " + path.string());
    }
    // The channel bits must agree with the manifest: a tile written under a
    // different map layout is a corrupt store, not a tile to reinterpret.
    if (has_normals != mi.has_normals || has_confidence != mi.has_confidence ||
        has_flags != mi.has_flags) {
        throw ProjectIOError("depth map store: tile channel layout does not match the "
                             "manifest in " + path.string());
    }
    const std::size_t pixels = static_cast<std::size_t>(tw) * static_cast<std::size_t>(th);
    const std::size_t floats_per_pixel =
        1U + (has_normals ? 3U : 0U) + (has_confidence ? 1U : 0U);
    const std::size_t expected_floats = pixels * floats_per_pixel;
    const std::size_t sample_bytes = expected_floats * sizeof(float);
    const std::size_t flag_bytes = has_flags ? pixels : 0U;
    const std::size_t expected_bytes = sample_bytes + flag_bytes;

    // Decompress into a byte buffer: the float samples come first (naturally
    // aligned at the buffer start) and the flag bytes follow.
    platform::PageVector<std::uint8_t> raw(expected_bytes);
    uLongf out_len = static_cast<uLongf>(expected_bytes);
    const int rc = uncompress(raw.data(), &out_len,
                              bytes.data() + kHeaderBytes,
                              static_cast<uLong>(bytes.size() - kHeaderBytes));
    if (rc != Z_OK || static_cast<std::size_t>(out_len) != expected_bytes) {
        throw ProjectIOError("depth map store: corrupt tile payload in " + path.string());
    }

    auto tile = std::make_shared<DepthTile>();
    tile->width = tw;
    tile->height = th;
    tile->depth.resize(pixels);
    if (has_normals) {
        tile->normals.resize(pixels * 3U);
    }
    if (has_confidence) {
        tile->confidence.resize(pixels);
    }
    if (has_flags) {
        tile->flags.resize(pixels);
    }
    // Copy the float samples out of the byte buffer rather than aliasing it, so
    // the read is well-defined regardless of the buffer's alignment.
    platform::PageVector<float> samples(expected_floats);
    if (sample_bytes != 0U) {
        std::memcpy(samples.data(), raw.data(), sample_bytes);
    }
    const float* src = samples.data();
    for (std::size_t i = 0; i < pixels; ++i) {
        std::size_t k = i * floats_per_pixel;
        tile->depth[i] = src[k++];
        if (has_normals) {
            tile->normals[i * 3U + 0U] = src[k++];
            tile->normals[i * 3U + 1U] = src[k++];
            tile->normals[i * 3U + 2U] = src[k++];
        }
        if (has_confidence) {
            tile->confidence[i] = src[k++];
        }
    }
    if (has_flags) {
        std::memcpy(tile->flags.data(), raw.data() + sample_bytes, flag_bytes);
    }
    return tile;
}

bool DepthMapStore::read_tile(std::int32_t camera_id, int tx, int ty, DepthTile& out) const {
    const DepthMapInfo* mi = find_info(camera_id);
    if (mi == nullptr) {
        throw ValueError("depth map store: no map for camera " + std::to_string(camera_id));
    }
    if (tx < 0 || ty < 0 || tx >= mi->tile_cols || ty >= mi->tile_rows) {
        throw ValueError("depth map store: tile index out of range");
    }
    const std::shared_ptr<const DepthTile> tile = load_tile(*mi, tx, ty);
    if (tile == nullptr) {
        return false;
    }
    out = *tile;
    return true;
}

// -- cache -----------------------------------------------------------------

void DepthMapStore::evict_locked() const {
    while (cache_bytes_ > cache_cap_bytes_ && !lru_.empty()) {
        const CacheKey key = lru_.back();
        lru_.pop_back();
        const auto it = cache_.find(key);
        if (it != cache_.end()) {
            cache_bytes_ -= it->second.bytes;
            cache_.erase(it);
        }
    }
}

void DepthMapStore::set_cache_cap_bytes(std::uint64_t cap) {
    std::lock_guard<std::mutex> lock(cache_mutex_);
    cache_cap_bytes_ = cap;
    evict_locked();
}

std::uint64_t DepthMapStore::cache_bytes() const {
    std::lock_guard<std::mutex> lock(cache_mutex_);
    return cache_bytes_;
}

void DepthMapStore::set_band_resident_hook(std::function<void(int)> hook) {
    band_hook_ = std::move(hook);
}

// -- band iteration --------------------------------------------------------

void DepthMapStore::foreach_band(std::int32_t camera_id, int rows_of_tiles_resident,
                                 const BandVisitor& fn) const {
    const DepthMapInfo* mi = find_info(camera_id);
    if (mi == nullptr) {
        throw ValueError("depth map store: no map for camera " + std::to_string(camera_id));
    }
    if (rows_of_tiles_resident <= 0) {
        throw ValueError("depth map store: band size must be positive");
    }
    for (int ty0 = 0; ty0 < mi->tile_rows; ty0 += rows_of_tiles_resident) {
        const int ty1 = std::min(mi->tile_rows, ty0 + rows_of_tiles_resident);
        std::vector<DepthTile> band;
        band.reserve(static_cast<std::size_t>(ty1 - ty0) *
                     static_cast<std::size_t>(mi->tile_cols));
        for (int ty = ty0; ty < ty1; ++ty) {
            for (int tx = 0; tx < mi->tile_cols; ++tx) {
                DepthTile tile;
                if (!read_tile(camera_id, tx, ty, tile)) {
                    // A missing tile reads as an all-sentinel tile so the band
                    // geometry stays rectangular.
                    tile.width = tile_width(*mi, tx);
                    tile.height = tile_height(*mi, ty);
                    tile.depth.assign(static_cast<std::size_t>(tile.width) *
                                          static_cast<std::size_t>(tile.height),
                                      -1.0F);
                    if (mi->has_normals) {
                        tile.normals.assign(tile.depth.size() * 3U, 0.0F);
                    }
                    if (mi->has_confidence) {
                        tile.confidence.assign(tile.depth.size(), 0.0F);
                    }
                    if (mi->has_flags) {
                        tile.flags.assign(tile.depth.size(), 0U);
                    }
                }
                band.push_back(std::move(tile));
            }
        }
        if (band_hook_) {
            band_hook_(static_cast<int>(band.size()));
        }
        fn(ty0, band);
    }
}

// -- point query -----------------------------------------------------------

float DepthMapStore::depth_at(std::int32_t camera_id, int x, int y) const {
    const DepthMapInfo* mi = find_info(camera_id);
    if (mi == nullptr) {
        throw ValueError("depth map store: no map for camera " + std::to_string(camera_id));
    }
    if (x < 0 || y < 0 || x >= mi->width || y >= mi->height) {
        return -1.0F;
    }
    const int tx = x / mi->tile_size;
    const int ty = y / mi->tile_size;
    const CacheKey key{camera_id, tx, ty};

    std::shared_ptr<const DepthTile> tile;
    {
        std::lock_guard<std::mutex> lock(cache_mutex_);
        const auto it = cache_.find(key);
        if (it != cache_.end()) {
            lru_.splice(lru_.begin(), lru_, it->second.lru);
            tile = it->second.tile;
        }
    }
    if (tile == nullptr) {
        tile = load_tile(*mi, tx, ty);
        if (tile == nullptr) {
            return -1.0F;
        }
        const std::uint64_t bytes =
            static_cast<std::uint64_t>(tile->depth.size() + tile->normals.size() +
                                       tile->confidence.size()) *
                sizeof(float) +
            static_cast<std::uint64_t>(tile->flags.size());
        std::lock_guard<std::mutex> lock(cache_mutex_);
        const auto existing = cache_.find(key);
        if (existing != cache_.end()) {
            lru_.splice(lru_.begin(), lru_, existing->second.lru);
            tile = existing->second.tile;
        } else {
            lru_.push_front(key);
            cache_[key] = CacheEntry{tile, bytes, lru_.begin()};
            cache_bytes_ += bytes;
            evict_locked();
        }
    }
    const int lx = x - tx * mi->tile_size;
    const int ly = y - ty * mi->tile_size;
    const std::size_t index =
        static_cast<std::size_t>(ly) * static_cast<std::size_t>(tile->width) +
        static_cast<std::size_t>(lx);
    if (index >= tile->depth.size()) {
        return -1.0F;
    }
    return tile->depth[index];
}

// -- manifest --------------------------------------------------------------

void DepthMapStore::write_manifest() const {
    std::ostringstream ss;
    ss << "{\n";
    ss << "  \"format\": \"depth-map-store\",\n";
    ss << "  \"version\": \"" << kManifestVersion << "\",\n";
    ss << "  \"cameras\": \"" << json_escape(encode_cameras(infos_)) << "\"\n";
    ss << "}\n";
    const std::string text = ss.str();
    const fs::path path = root_ / kManifestName;
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        throw ProjectIOError("depth map store: cannot write " + path.string());
    }
    f.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!f) {
        throw ProjectIOError("depth map store: failed writing " + path.string());
    }
}

void DepthMapStore::flush() {
    {
        std::lock_guard<std::mutex> lock(cache_mutex_);
        cache_.clear();
        lru_.clear();
        cache_bytes_ = 0;
    }
    write_manifest();
}

}  // namespace alphashape
