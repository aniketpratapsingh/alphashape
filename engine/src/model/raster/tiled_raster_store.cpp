#include "model/raster/tiled_raster_store.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <utility>

#include "base/utils/error.hpp"

namespace alphashape {

namespace {

namespace fs = std::filesystem;

template <typename T>
bool nodata_is(T v, T nodata) {
    if constexpr (std::is_floating_point_v<T>) {
        return std::isnan(nodata) ? std::isnan(v) : v == nodata;
    } else {
        return v == nodata;
    }
}

template <typename T>
T nodata_default() {
    if constexpr (std::is_floating_point_v<T>) {
        return std::numeric_limits<T>::quiet_NaN();
    } else {
        return T{0};
    }
}

template <typename T>
TileDType dtype_for() {
    if constexpr (std::is_same_v<T, float>) {
        return TileDType::Float32;
    } else {
        return TileDType::UInt8;
    }
}

std::string escape_json(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (const char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out += c; break;
        }
    }
    return out;
}

/// A deliberately small reader for the flat JSON object the manifest is. It
/// accepts string, number and boolean values and ignores nesting, which is all
/// the manifest ever contains. Throws ProjectIOError on malformed input.
std::map<std::string, std::string> parse_flat_json(const std::string& s) {
    std::size_t i = 0;
    const auto skip = [&]() {
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i])) != 0) {
            ++i;
        }
    };
    const auto expect = [&](char c) {
        skip();
        if (i >= s.size() || s[i] != c) {
            throw ProjectIOError("tile store: malformed manifest");
        }
        ++i;
    };
    const auto parse_string = [&]() -> std::string {
        skip();
        if (i >= s.size() || s[i] != '"') {
            throw ProjectIOError("tile store: malformed manifest string");
        }
        ++i;
        std::string out;
        while (i < s.size() && s[i] != '"') {
            char c = s[i++];
            if (c == '\\') {
                if (i >= s.size()) {
                    throw ProjectIOError("tile store: truncated manifest escape");
                }
                const char e = s[i++];
                switch (e) {
                    case '"': out += '"'; break;
                    case '\\': out += '\\'; break;
                    case 'n': out += '\n'; break;
                    case 'r': out += '\r'; break;
                    case 't': out += '\t'; break;
                    default: out += e; break;
                }
            } else {
                out += c;
            }
        }
        if (i >= s.size()) {
            throw ProjectIOError("tile store: unterminated manifest string");
        }
        ++i;
        return out;
    };

    std::map<std::string, std::string> m;
    expect('{');
    skip();
    if (i < s.size() && s[i] == '}') {
        ++i;
        return m;
    }
    while (true) {
        const std::string key = parse_string();
        expect(':');
        skip();
        std::string val;
        if (i < s.size() && s[i] == '"') {
            val = parse_string();
        } else {
            const std::size_t start = i;
            while (i < s.size() && s[i] != ',' && s[i] != '}' &&
                   std::isspace(static_cast<unsigned char>(s[i])) == 0) {
                ++i;
            }
            val = s.substr(start, i - start);
        }
        m[key] = val;
        skip();
        if (i < s.size() && s[i] == ',') {
            ++i;
            continue;
        }
        if (i < s.size() && s[i] == '}') {
            ++i;
            break;
        }
        throw ProjectIOError("tile store: malformed manifest object");
    }
    return m;
}

std::string manifest_get(const std::map<std::string, std::string>& m,
                         const std::string& key) {
    const auto it = m.find(key);
    if (it == m.end()) {
        throw ProjectIOError("tile store: manifest missing key '" + key + "'");
    }
    return it->second;
}

long long manifest_int(const std::map<std::string, std::string>& m,
                       const std::string& key) {
    const std::string v = manifest_get(m, key);
    try {
        return std::stoll(v);
    } catch (const std::exception&) {
        throw ProjectIOError("tile store: manifest key '" + key + "' is not an integer");
    }
}

double manifest_double(const std::map<std::string, std::string>& m,
                       const std::string& key) {
    const std::string v = manifest_get(m, key);
    try {
        return std::stod(v);
    } catch (const std::exception&) {
        throw ProjectIOError("tile store: manifest key '" + key + "' is not a number");
    }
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
        throw ProjectIOError("tile store: cannot read " + p.string());
    }
    return b;
}

/// Write `b` to `p`, creating the parent directory first. When `dir_mutex` is
/// non-null the create_directories() call is made under it, so several threads
/// writing tiles into the same directory do not race on the mkdir; the file
/// write itself is never serialised.
void write_file_bytes(const fs::path& p, const std::vector<std::uint8_t>& b,
                      std::mutex* dir_mutex = nullptr) {
    std::error_code ec;
    if (dir_mutex != nullptr) {
        std::lock_guard<std::mutex> lock(*dir_mutex);
        fs::create_directories(p.parent_path(), ec);
    } else {
        fs::create_directories(p.parent_path(), ec);
    }
    if (ec) {
        throw ProjectIOError("tile store: cannot create " + p.parent_path().string());
    }
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) {
        throw ProjectIOError("tile store: cannot write " + p.string());
    }
    f.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
    if (!f) {
        throw ProjectIOError("tile store: short write to " + p.string());
    }
}

}  // namespace

template <typename T>
TiledRasterStore<T>::TiledRasterStore(TiledRasterStore&& other) noexcept
    : grid_(other.grid_),
      channels_(other.channels_),
      tile_size_(other.tile_size_),
      compression_(other.compression_),
      memory_cache_bytes_(other.memory_cache_bytes_),
      root_(std::move(other.root_)),
      source_(std::move(other.source_)),
      level_dims_(std::move(other.level_dims_)),
      gate_(std::move(other.gate_)),
      lru_(std::move(other.lru_)),
      cache_(std::move(other.cache_)),
      cache_bytes_(other.cache_bytes_) {
    other.cache_bytes_ = 0;
}

template <typename T>
TiledRasterStore<T>& TiledRasterStore<T>::operator=(TiledRasterStore&& other) noexcept {
    if (this != &other) {
        grid_ = other.grid_;
        channels_ = other.channels_;
        tile_size_ = other.tile_size_;
        compression_ = other.compression_;
        memory_cache_bytes_ = other.memory_cache_bytes_;
        root_ = std::move(other.root_);
        source_ = std::move(other.source_);
        level_dims_ = std::move(other.level_dims_);
        gate_ = std::move(other.gate_);
        lru_ = std::move(other.lru_);
        cache_ = std::move(other.cache_);
        cache_bytes_ = other.cache_bytes_;
        other.cache_bytes_ = 0;
    }
    return *this;
}

template <typename T>
std::size_t TiledRasterStore<T>::CacheKeyHash::operator()(const CacheKey& k) const noexcept {
    std::size_t h = std::hash<int>{}(k.level);
    h ^= std::hash<int>{}(k.tx) + static_cast<std::size_t>(0x9e3779b9U) + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(k.ty) + static_cast<std::size_t>(0x9e3779b9U) + (h << 6) + (h >> 2);
    return h;
}

template <typename T>
T TiledRasterStore<T>::default_nodata() {
    return nodata_default<T>();
}

template <typename T>
TiledRasterStore<T> TiledRasterStore<T>::create(const Options& options,
                                                std::shared_ptr<TileMemoryGate> gate) {
    if (options.tile_size < 16 || options.tile_size > 4096 ||
        options.tile_size % 16 != 0) {
        throw ValueError("tile store: tile_size must be a multiple of 16 in [16, 4096]");
    }
    if (options.channels < 1 || options.channels > 65535) {
        throw ValueError("tile store: channels must be in [1, 65535]");
    }
    if (options.grid.width <= 0 || options.grid.height <= 0) {
        throw ValueError("tile store: grid must be non-empty");
    }
    if (!(options.grid.pixel_size_x > 0.0) || !(options.grid.pixel_size_y > 0.0)) {
        throw ValueError("tile store: pixel sizes must be positive");
    }
    if (options.root.empty()) {
        throw ValueError("tile store: root path is empty");
    }

    TiledRasterStore store;
    store.grid_ = options.grid;
    store.channels_ = options.channels;
    store.tile_size_ = options.tile_size;
    store.compression_ = options.compression;
    store.memory_cache_bytes_ = options.memory_cache_bytes;
    store.root_ = options.root;
    store.source_ = options.source;
    store.gate_ = std::move(gate);
    store.level_dims_.push_back({options.grid.width, options.grid.height});

    std::error_code ec;
    fs::create_directories(store.root_, ec);
    if (ec) {
        throw ProjectIOError("tile store: cannot create " + store.root_.string());
    }
    store.write_manifest();
    return store;
}

template <typename T>
TiledRasterStore<T> TiledRasterStore<T>::open(const std::filesystem::path& root,
                                              std::shared_ptr<TileMemoryGate> gate) {
    const fs::path manifest = root / "tiles.json";
    std::ifstream f(manifest, std::ios::binary);
    if (!f) {
        throw ProjectIOError("tile store: no manifest at " + manifest.string());
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    const auto m = parse_flat_json(ss.str());

    if (manifest_get(m, "format") != "tiled-raster-store") {
        throw ProjectIOError("tile store: unrecognised manifest format");
    }
    if (manifest_int(m, "version") != 1) {
        throw ProjectIOError("tile store: unsupported manifest version");
    }
    const std::string dtype = manifest_get(m, "dtype");
    const std::string want = std::is_same_v<T, float> ? "float32" : "uint8";
    if (dtype != want) {
        throw ProjectIOError("tile store: manifest dtype '" + dtype +
                             "' does not match the requested sample type");
    }

    TiledRasterStore store;
    store.root_ = root;
    store.grid_.width = static_cast<int>(manifest_int(m, "width"));
    store.grid_.height = static_cast<int>(manifest_int(m, "height"));
    store.grid_.origin_x = manifest_double(m, "origin_x");
    store.grid_.origin_y = manifest_double(m, "origin_y");
    store.grid_.pixel_size_x = manifest_double(m, "pixel_size_x");
    store.grid_.pixel_size_y = manifest_double(m, "pixel_size_y");
    store.tile_size_ = static_cast<int>(manifest_int(m, "tile_size"));
    store.channels_ = static_cast<int>(manifest_int(m, "channels"));
    store.compression_ = 6;
    store.memory_cache_bytes_ = 256ULL * 1024ULL * 1024ULL;
    store.source_ = manifest_get(m, "source");
    store.gate_ = std::move(gate);

    const int levels = static_cast<int>(manifest_int(m, "levels"));
    if (levels < 1) {
        throw ProjectIOError("tile store: manifest has no levels");
    }
    int w = store.grid_.width;
    int h = store.grid_.height;
    for (int l = 0; l < levels; ++l) {
        store.level_dims_.push_back({w, h});
        w = (w + 1) / 2;
        h = (h + 1) / 2;
    }
    return store;
}

template <typename T>
int TiledRasterStore<T>::level_width(int level) const {
    return level_dims_[static_cast<std::size_t>(level)].first;
}

template <typename T>
int TiledRasterStore<T>::level_height(int level) const {
    return level_dims_[static_cast<std::size_t>(level)].second;
}

template <typename T>
int TiledRasterStore<T>::level_tile_cols(int level) const {
    return (level_width(level) + tile_size_ - 1) / tile_size_;
}

template <typename T>
int TiledRasterStore<T>::level_tile_rows(int level) const {
    return (level_height(level) + tile_size_ - 1) / tile_size_;
}

template <typename T>
int TiledRasterStore<T>::level_tile_width(int level, int tx) const {
    const int remaining = level_width(level) - tx * tile_size_;
    return std::min(tile_size_, remaining);
}

template <typename T>
int TiledRasterStore<T>::level_tile_height(int level, int ty) const {
    const int remaining = level_height(level) - ty * tile_size_;
    return std::min(tile_size_, remaining);
}

template <typename T>
int TiledRasterStore<T>::tile_cols() const {
    return level_tile_cols(0);
}

template <typename T>
int TiledRasterStore<T>::tile_rows() const {
    return level_tile_rows(0);
}

template <typename T>
int TiledRasterStore<T>::tile_width(int tx) const {
    return level_tile_width(0, tx);
}

template <typename T>
int TiledRasterStore<T>::tile_height(int ty) const {
    return level_tile_height(0, ty);
}

template <typename T>
std::filesystem::path TiledRasterStore<T>::tile_path(int level, int tx, int ty) const {
    return root_ / ("L" + std::to_string(level)) / std::to_string(ty) /
           (std::to_string(tx) + ".binz");
}

template <typename T>
std::shared_ptr<const std::vector<T>> TiledRasterStore<T>::load_tile(int level, int tx,
                                                                     int ty) const {
    const CacheKey key{level, tx, ty};
    {
        std::lock_guard<std::mutex> lock(cache_mutex_);
        const auto it = cache_.find(key);
        if (it != cache_.end()) {
            lru_.splice(lru_.begin(), lru_, it->second.lru);
            return it->second.data;
        }
    }

    const std::vector<std::uint8_t> bytes = read_file_bytes(tile_path(level, tx, ty));
    if (bytes.empty()) {
        return nullptr;
    }
    std::vector<std::uint8_t> samples;
    const TileHeader header = decode_tile(bytes.data(), bytes.size(), samples);
    const int w = level_tile_width(level, tx);
    const int h = level_tile_height(level, ty);
    if (header.width != w || header.height != h || header.channels != channels_ ||
        header.dtype != dtype_for<T>()) {
        throw ProjectIOError("tile store: tile header does not match the manifest");
    }
    if (samples.size() != static_cast<std::size_t>(w) * static_cast<std::size_t>(h) *
                              static_cast<std::size_t>(channels_) * sizeof(T)) {
        throw ProjectIOError("tile store: decoded tile has the wrong size");
    }

    std::vector<T> values(samples.size() / sizeof(T));
    if (!values.empty()) {
        std::memcpy(values.data(), samples.data(), samples.size());
    }
    const std::uint64_t bytes_held = static_cast<std::uint64_t>(values.size() * sizeof(T));
    std::shared_ptr<void> token;
    if (gate_) {
        token = gate_->acquire(bytes_held);
    }
    std::shared_ptr<std::vector<T>> data(
        new std::vector<T>(std::move(values)),
        [token](std::vector<T>* p) { delete p; });

    std::lock_guard<std::mutex> lock(cache_mutex_);
    const auto it = cache_.find(key);
    if (it != cache_.end()) {
        lru_.splice(lru_.begin(), lru_, it->second.lru);
        return it->second.data;
    }
    lru_.push_front(key);
    CacheEntry entry;
    entry.data = data;
    entry.bytes = bytes_held;
    entry.lru = lru_.begin();
    cache_.emplace(key, std::move(entry));
    cache_bytes_ += bytes_held;
    evict_locked();
    return data;
}

template <typename T>
void TiledRasterStore<T>::evict_locked() const {
    while (cache_bytes_ > memory_cache_bytes_ && cache_.size() > 1) {
        const CacheKey victim = lru_.back();
        lru_.pop_back();
        const auto it = cache_.find(victim);
        if (it != cache_.end()) {
            cache_bytes_ -= it->second.bytes;
            cache_.erase(it);
        }
    }
}

namespace {
std::atomic<std::uint64_t> g_tiles_written_float{0};
std::atomic<std::uint64_t> g_tiles_written_u8{0};

template <typename T>
std::atomic<std::uint64_t>& tiles_written_counter() {
    if constexpr (std::is_same_v<T, float>) {
        return g_tiles_written_float;
    } else {
        return g_tiles_written_u8;
    }
}
}  // namespace

template <typename T>
std::uint64_t TiledRasterStore<T>::tiles_written() {
    return tiles_written_counter<T>().load(std::memory_order_relaxed);
}

template <typename T>
void TiledRasterStore<T>::reset_tiles_written() {
    tiles_written_counter<T>().store(0, std::memory_order_relaxed);
}

template <typename T>
void TiledRasterStore<T>::write_tile_at(int level, int tx, int ty, const T* data) {
    tiles_written_counter<T>().fetch_add(1, std::memory_order_relaxed);
    const int w = level_tile_width(level, tx);
    const int h = level_tile_height(level, ty);
    TileHeader header;
    header.level = static_cast<std::uint8_t>(level);
    header.dtype = dtype_for<T>();
    header.channels = static_cast<std::uint16_t>(channels_);
    header.tx = tx;
    header.ty = ty;
    header.width = static_cast<std::uint16_t>(w);
    header.height = static_cast<std::uint16_t>(h);
    const std::size_t sample_bytes = static_cast<std::size_t>(w) *
                                     static_cast<std::size_t>(h) *
                                     static_cast<std::size_t>(channels_) * sizeof(T);
    const std::vector<std::uint8_t> encoded =
        encode_tile(header, data, sample_bytes, compression_);
    write_file_bytes(tile_path(level, tx, ty), encoded, &dir_mutex_);
    // Drop any cached copy of this tile: a read-modify-write (write_window) or a
    // rewrite of a tile that was already read must not serve the stale bytes.
    {
        std::lock_guard<std::mutex> lock(cache_mutex_);
        const CacheKey key{level, tx, ty};
        const auto it = cache_.find(key);
        if (it != cache_.end()) {
            cache_bytes_ -= it->second.bytes;
            lru_.erase(it->second.lru);
            cache_.erase(it);
        }
    }
}

template <typename T>
void TiledRasterStore<T>::write_tile(int tx, int ty, const T* data) {
    if (tx < 0 || ty < 0 || tx >= tile_cols() || ty >= tile_rows()) {
        throw ValueError("tile store: tile index out of range");
    }
    if (data == nullptr) {
        throw ValueError("tile store: null tile data");
    }
    write_tile_at(0, tx, ty, data);
}

template <typename T>
bool TiledRasterStore<T>::read_tile(int tx, int ty, T* out) const {
    if (tx < 0 || ty < 0 || tx >= tile_cols() || ty >= tile_rows()) {
        throw ValueError("tile store: tile index out of range");
    }
    if (out == nullptr) {
        throw ValueError("tile store: null output buffer");
    }
    const int w = tile_width(tx);
    const int h = tile_height(ty);
    const std::size_t count =
        static_cast<std::size_t>(w) * static_cast<std::size_t>(h) *
        static_cast<std::size_t>(channels_);
    const std::shared_ptr<const std::vector<T>> tile = load_tile(0, tx, ty);
    if (!tile) {
        std::fill(out, out + count, default_nodata());
        return false;
    }
    std::copy(tile->begin(), tile->end(), out);
    return true;
}

template <typename T>
void TiledRasterStore<T>::read_window(int x0, int y0, int w, int h, T nodata, T* out) const {
    if (w <= 0 || h <= 0) {
        throw ValueError("tile store: window must be positive");
    }
    if (out == nullptr) {
        throw ValueError("tile store: null window buffer");
    }
    const std::size_t ch = static_cast<std::size_t>(channels_);
    const std::size_t row_samples = static_cast<std::size_t>(w) * ch;
    // Fill the whole window with nodata first; pixels outside the grid or in an
    // unwritten tile keep it.
    std::fill(out, out + static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * ch, nodata);
    // Clip the window to the grid.
    const int gx0 = std::max(0, x0);
    const int gy0 = std::max(0, y0);
    const int gx1 = std::min(grid_.width, x0 + w);
    const int gy1 = std::min(grid_.height, y0 + h);
    if (gx0 >= gx1 || gy0 >= gy1) {
        return;
    }
    const int tx0 = gx0 / tile_size_;
    const int tx1 = (gx1 - 1) / tile_size_;
    const int ty0 = gy0 / tile_size_;
    const int ty1 = (gy1 - 1) / tile_size_;
    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            const std::shared_ptr<const std::vector<T>> tile = load_tile(0, tx, ty);
            if (!tile) {
                continue;
            }
            const int tw = tile_width(tx);
            const int tile_x0 = tx * tile_size_;
            const int tile_y0 = ty * tile_size_;
            const int cx0 = std::max(gx0, tile_x0);
            const int cx1 = std::min(gx1, tile_x0 + tw);
            const int cy0 = std::max(gy0, tile_y0);
            const int cy1 = std::min(gy1, tile_y0 + tile_height(ty));
            for (int y = cy0; y < cy1; ++y) {
                const int lx = cx0 - tile_x0;
                const int ly = y - tile_y0;
                const T* src = tile->data() +
                               (static_cast<std::size_t>(ly) * static_cast<std::size_t>(tw) +
                                static_cast<std::size_t>(lx)) *
                                   ch;
                T* dst = out + (static_cast<std::size_t>(y - y0) * row_samples +
                                static_cast<std::size_t>(cx0 - x0) * ch);
                std::copy(src, src + static_cast<std::size_t>(cx1 - cx0) * ch, dst);
            }
        }
    }
}

template <typename T>
void TiledRasterStore<T>::write_window(int x0, int y0, int w, int h, const T* in) {
    if (w <= 0 || h <= 0) {
        throw ValueError("tile store: window must be positive");
    }
    if (in == nullptr) {
        throw ValueError("tile store: null window buffer");
    }
    if (x0 < 0 || y0 < 0 || x0 + w > grid_.width || y0 + h > grid_.height) {
        throw ValueError("tile store: window lies outside the grid");
    }
    const std::size_t ch = static_cast<std::size_t>(channels_);
    const std::size_t row_samples = static_cast<std::size_t>(w) * ch;
    const int tx0 = x0 / tile_size_;
    const int tx1 = (x0 + w - 1) / tile_size_;
    const int ty0 = y0 / tile_size_;
    const int ty1 = (y0 + h - 1) / tile_size_;
    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            const int tw = tile_width(tx);
            const int th = tile_height(ty);
            const std::size_t tile_count =
                static_cast<std::size_t>(tw) * static_cast<std::size_t>(th) * ch;
            // Read-modify-write: start from the tile's current contents (or
            // nodata when it was never written) so a window smaller than a tile
            // keeps the rest of that tile.
            std::vector<T> tile(tile_count, default_nodata());
            const std::shared_ptr<const std::vector<T>> existing = load_tile(0, tx, ty);
            if (existing) {
                std::copy(existing->begin(), existing->end(), tile.begin());
            }
            const int tile_x0 = tx * tile_size_;
            const int tile_y0 = ty * tile_size_;
            const int cx0 = std::max(x0, tile_x0);
            const int cx1 = std::min(x0 + w, tile_x0 + tw);
            const int cy0 = std::max(y0, tile_y0);
            const int cy1 = std::min(y0 + h, tile_y0 + th);
            for (int y = cy0; y < cy1; ++y) {
                const int lx = cx0 - tile_x0;
                const int ly = y - tile_y0;
                const T* src = in + (static_cast<std::size_t>(y - y0) * row_samples +
                                     static_cast<std::size_t>(cx0 - x0) * ch);
                T* dst = tile.data() +
                         (static_cast<std::size_t>(ly) * static_cast<std::size_t>(tw) +
                          static_cast<std::size_t>(lx)) *
                             ch;
                std::copy(src, src + static_cast<std::size_t>(cx1 - cx0) * ch, dst);
            }
            write_tile_at(0, tx, ty, tile.data());
        }
    }
}

template <typename T>
bool TiledRasterStore<T>::level_pixel(int level, int c, int r, int ch, T nodata,
                                      T& out) const {
    if (c < 0 || r < 0 || c >= level_width(level) || r >= level_height(level)) {
        return false;
    }
    const int tx = c / tile_size_;
    const int ty = r / tile_size_;
    const std::shared_ptr<const std::vector<T>> tile = load_tile(level, tx, ty);
    if (!tile) {
        return false;
    }
    const int lx = c - tx * tile_size_;
    const int ly = r - ty * tile_size_;
    const int w = level_tile_width(level, tx);
    const std::size_t index =
        (static_cast<std::size_t>(ly) * static_cast<std::size_t>(w) +
         static_cast<std::size_t>(lx)) *
            static_cast<std::size_t>(channels_) +
        static_cast<std::size_t>(ch);
    const T value = (*tile)[index];
    if (nodata_is(value, nodata)) {
        return false;
    }
    out = value;
    return true;
}

template <typename T>
T TiledRasterStore<T>::sample(double x, double y, T nodata) const {
    const Eigen::Vector2d pf = grid_.to_pixel(x, y);
    const double u = pf.x() - 0.5;
    const double v = pf.y() - 0.5;
    if (!std::isfinite(u) || !std::isfinite(v)) {
        return nodata;
    }
    if (u < -1.0 || v < -1.0 || u > static_cast<double>(grid_.width) ||
        v > static_cast<double>(grid_.height)) {
        return nodata;
    }
    const int c0 = static_cast<int>(std::floor(u));
    const int r0 = static_cast<int>(std::floor(v));
    const double fx = u - static_cast<double>(c0);
    const double fy = v - static_cast<double>(r0);

    struct Neighbour {
        int c;
        int r;
        double w;
    };
    const Neighbour neighbours[4] = {
        {c0, r0, (1.0 - fx) * (1.0 - fy)},
        {c0 + 1, r0, fx * (1.0 - fy)},
        {c0, r0 + 1, (1.0 - fx) * fy},
        {c0 + 1, r0 + 1, fx * fy},
    };

    double weight_sum = 0.0;
    double acc = 0.0;
    for (const Neighbour& n : neighbours) {
        if (n.w == 0.0) {
            continue;
        }
        T value = T{};
        if (!level_pixel(0, n.c, n.r, 0, nodata, value)) {
            continue;
        }
        acc += n.w * static_cast<double>(value);
        weight_sum += n.w;
    }
    if (weight_sum <= 0.0) {
        return nodata;
    }
    return static_cast<T>(acc / weight_sum);
}

template <typename T>
void TiledRasterStore<T>::foreach_tile(int max_resident, const TileVisitor& fn) const {
    if (max_resident < 1) {
        max_resident = 1;
    }
    const int cols = tile_cols();
    const int rows = tile_rows();
    const int total = cols * rows;

    struct Pending {
        int tx = 0;
        int ty = 0;
        std::vector<std::uint8_t> bytes;
        std::shared_ptr<void> token;
    };

    const auto load = [&](int tx, int ty) {
        Pending p;
        p.tx = tx;
        p.ty = ty;
        p.bytes = read_file_bytes(tile_path(0, tx, ty));
        if (gate_ && !p.bytes.empty()) {
            p.token = gate_->acquire(static_cast<std::uint64_t>(p.bytes.size()));
        }
        return p;
    };

    std::deque<Pending> queue;
    int next = 0;
    while (next < total && static_cast<int>(queue.size()) < max_resident) {
        queue.push_back(load(next % cols, next / cols));
        ++next;
    }

    std::vector<T> scratch;
    while (!queue.empty()) {
        Pending p = std::move(queue.front());
        queue.pop_front();

        const int w = tile_width(p.tx);
        const int h = tile_height(p.ty);
        const std::size_t count =
            static_cast<std::size_t>(w) * static_cast<std::size_t>(h) *
            static_cast<std::size_t>(channels_);
        scratch.assign(count, default_nodata());
        if (!p.bytes.empty()) {
            std::vector<std::uint8_t> samples;
            const TileHeader header = decode_tile(p.bytes.data(), p.bytes.size(), samples);
            if (header.width != w || header.height != h || header.channels != channels_ ||
                header.dtype != dtype_for<T>()) {
                throw ProjectIOError("tile store: tile header does not match the manifest");
            }
            if (samples.size() == count * sizeof(T) && !samples.empty()) {
                std::memcpy(scratch.data(), samples.data(), samples.size());
            }
        }
        fn(p.tx, p.ty, scratch.data(), w, h);

        p.token.reset();
        p.bytes.clear();
        p.bytes.shrink_to_fit();

        if (next < total) {
            queue.push_back(load(next % cols, next / cols));
            ++next;
        }
    }
}

template <typename T>
void TiledRasterStore<T>::build_overviews(int levels) {
    if (levels <= 0) {
        throw ValueError("tile store: overview level count must be positive");
    }
    const T nodata = default_nodata();
    for (int i = 0; i < levels; ++i) {
        const int prev = static_cast<int>(level_dims_.size()) - 1;
        const int pw = level_width(prev);
        const int ph = level_height(prev);
        const int nw = (pw + 1) / 2;
        const int nh = (ph + 1) / 2;
        level_dims_.push_back({nw, nh});
        const int level = static_cast<int>(level_dims_.size()) - 1;

        const int tcols = level_tile_cols(level);
        const int trows = level_tile_rows(level);
        for (int ty = 0; ty < trows; ++ty) {
            for (int tx = 0; tx < tcols; ++tx) {
                const int w = level_tile_width(level, tx);
                const int h = level_tile_height(level, ty);
                std::vector<T> buf(
                    static_cast<std::size_t>(w) * static_cast<std::size_t>(h) *
                        static_cast<std::size_t>(channels_),
                    nodata);
                for (int ly = 0; ly < h; ++ly) {
                    for (int lx = 0; lx < w; ++lx) {
                        const int gx = tx * tile_size_ + lx;
                        const int gy = ty * tile_size_ + ly;
                        for (int ch = 0; ch < channels_; ++ch) {
                            double sum = 0.0;
                            int count = 0;
                            for (int dy = 0; dy < 2; ++dy) {
                                for (int dx = 0; dx < 2; ++dx) {
                                    T value = T{};
                                    if (level_pixel(prev, 2 * gx + dx, 2 * gy + dy, ch,
                                                    nodata, value)) {
                                        sum += static_cast<double>(value);
                                        ++count;
                                    }
                                }
                            }
                            const std::size_t index =
                                (static_cast<std::size_t>(ly) * static_cast<std::size_t>(w) +
                                 static_cast<std::size_t>(lx)) *
                                    static_cast<std::size_t>(channels_) +
                                static_cast<std::size_t>(ch);
                            if (count > 0) {
                                buf[index] = static_cast<T>(sum / static_cast<double>(count));
                            }
                        }
                    }
                }
                write_tile_at(level, tx, ty, buf.data());
            }
        }
    }
    write_manifest();
}

template <typename T>
int TiledRasterStore<T>::level_count() const {
    return static_cast<int>(level_dims_.size());
}

template <typename T>
void TiledRasterStore<T>::flush() {
    {
        std::lock_guard<std::mutex> lock(cache_mutex_);
        cache_.clear();
        lru_.clear();
        cache_bytes_ = 0;
    }
    write_manifest();
}

template <typename T>
void TiledRasterStore<T>::write_manifest() const {
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    const long long created =
        std::chrono::duration_cast<std::chrono::seconds>(now).count();

    std::ostringstream out;
    out.precision(17);
    out << "{\n";
    out << "  \"format\": \"tiled-raster-store\",\n";
    out << "  \"version\": 1,\n";
    out << "  \"width\": " << grid_.width << ",\n";
    out << "  \"height\": " << grid_.height << ",\n";
    out << "  \"origin_x\": " << grid_.origin_x << ",\n";
    out << "  \"origin_y\": " << grid_.origin_y << ",\n";
    out << "  \"pixel_size_x\": " << grid_.pixel_size_x << ",\n";
    out << "  \"pixel_size_y\": " << grid_.pixel_size_y << ",\n";
    out << "  \"tile_size\": " << tile_size_ << ",\n";
    out << "  \"channels\": " << channels_ << ",\n";
    out << "  \"dtype\": \"" << (std::is_same_v<T, float> ? "float32" : "uint8") << "\",\n";
    out << "  \"levels\": " << level_dims_.size() << ",\n";
    out << "  \"created\": " << created << ",\n";
    out << "  \"source\": \"" << escape_json(source_) << "\"\n";
    out << "}\n";

    const std::string text = out.str();
    std::vector<std::uint8_t> bytes(text.size());
    if (!text.empty()) {
        std::memcpy(bytes.data(), text.data(), text.size());
    }
    write_file_bytes(root_ / "tiles.json", bytes);
}

template class TiledRasterStore<float>;
template class TiledRasterStore<std::uint8_t>;

}  // namespace alphashape
