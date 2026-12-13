#include "common/algorithm/mesh/out_of_core_volume.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <limits>
#include <list>
#include <map>
#include <mutex>
#include <string>
#include <system_error>
#include <unordered_map>
#include <utility>

#include <zlib.h>

#include "base/utils/error.hpp"

namespace alphashape::meshing {

namespace {

namespace fs = std::filesystem;

static_assert(sizeof(float) == 4 && sizeof(std::uint32_t) == 4, "bricks hold 32-bit words");
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__)
static_assert(__BYTE_ORDER__ != __ORDER_BIG_ENDIAN__, "brick files assume a little-endian host");
#endif

constexpr char kMagic[4] = {'B', 'R', 'K', '1'};
constexpr std::uint32_t kBrickVersion = 1;
constexpr std::size_t kHeaderBytes = 40;
constexpr const char* kManifestName = "brick_index.json";
constexpr const char* kManifestFormat = "alphashape-brick-volume";
constexpr std::uint64_t kDefaultCacheBytes = std::uint64_t{256} * 1024U * 1024U;
constexpr int kMaxLevels = 8;

void put_u32(std::uint8_t* p, std::uint32_t v) { std::memcpy(p, &v, 4); }
void put_u64(std::uint8_t* p, std::uint64_t v) { std::memcpy(p, &v, 8); }
std::uint32_t get_u32(const std::uint8_t* p) {
    std::uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}
std::uint64_t get_u64(const std::uint8_t* p) {
    std::uint64_t v = 0;
    std::memcpy(&v, p, 8);
    return v;
}

std::uint64_t double_bits(double v) {
    std::uint64_t b = 0;
    std::memcpy(&b, &v, 8);
    return b;
}
double bits_double(std::uint64_t b) {
    double v = 0.0;
    std::memcpy(&v, &b, 8);
    return v;
}

bool is_power_of_two(int v) { return v >= 1 && (v & (v - 1)) == 0; }

int channels_of(BrickLayout layout) {
    switch (layout) {
        case BrickLayout::Histogram:
            return kHistogramChannels;
        case BrickLayout::HistogramTv:
            return kHistogramChannels + kSweepTvFields;
        case BrickLayout::HistogramTgv:
            return kHistogramChannels + kSweepTgvFields;
        case BrickLayout::Field:
            break;
    }
    return 1;
}

// -- manifest -----------------------------------------------------------------
// A flat JSON object of string values; doubles travel as their decimal bit
// patterns so no text round-trip can change them.

std::map<std::string, std::string> parse_flat_json(const std::string& s) {
    std::map<std::string, std::string> out;
    std::size_t i = 0;
    const auto skip = [&]() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) {
            ++i;
        }
    };
    const auto expect = [&](char c) {
        skip();
        if (i >= s.size() || s[i] != c) {
            throw ProjectIOError("brick volume: malformed index");
        }
        ++i;
    };
    const auto parse_string = [&]() -> std::string {
        skip();
        if (i >= s.size() || s[i] != '"') {
            throw ProjectIOError("brick volume: malformed index string");
        }
        ++i;
        std::string v;
        while (i < s.size() && s[i] != '"') {
            v.push_back(s[i++]);
        }
        if (i >= s.size()) {
            throw ProjectIOError("brick volume: unterminated index string");
        }
        ++i;
        return v;
    };
    expect('{');
    skip();
    if (i < s.size() && s[i] == '}') {
        return out;
    }
    while (true) {
        const std::string key = parse_string();
        expect(':');
        out[key] = parse_string();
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

std::uint64_t manifest_u64(const std::map<std::string, std::string>& m, const std::string& key) {
    const auto it = m.find(key);
    if (it == m.end()) {
        throw ProjectIOError("brick volume: index missing key '" + key + "'");
    }
    try {
        return std::stoull(it->second);
    } catch (const std::exception&) {
        throw ProjectIOError("brick volume: index key '" + key + "' is not a number");
    }
}

void write_file_atomic(const fs::path& path, const std::uint8_t* data, std::size_t size) {
    fs::path tmp = path;
    tmp += ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw ProjectIOError("brick volume: cannot write " + tmp.string());
        }
        out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
        out.flush();
        if (!out) {
            throw ProjectIOError("brick volume: short write to " + tmp.string());
        }
    }
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec) {
        throw ProjectIOError("brick volume: cannot rename " + tmp.string() + ": " + ec.message());
    }
}

std::vector<std::uint8_t> read_file(const fs::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        throw ProjectIOError("brick volume: cannot read " + path.string());
    }
    const std::streamsize size = in.tellg();
    in.seekg(0);
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
    if (size > 0) {
        in.read(reinterpret_cast<char*>(bytes.data()), size);
    }
    if (!in) {
        throw ProjectIOError("brick volume: short read of " + path.string());
    }
    return bytes;
}

int ceil_shift(int n, int level) {
    const int d = 1 << level;
    return std::max(1, (n + d - 1) >> level);
}

}  // namespace

struct OutOfCoreVolume::Impl {
    struct Level {
        VolumeDims lattice;
        VolumeDims bricks;
        std::vector<std::uint8_t> active;  // one byte per brick
        std::vector<float> smin;
        std::vector<float> smax;
    };
    struct Entry {
        std::vector<std::uint32_t> words;
        bool dirty = false;        // the compressed histogram file is out of date
        bool dirty_state = false;  // the raw solver-state file is out of date
        core::BudgetPermit permit;
        std::list<std::uint64_t>::iterator lru;
    };

    VolumeSpec spec;
    fs::path root;
    core::MemoryBudget* budget = nullptr;
    int edge = 32;
    int channels = 1;
    /// Words per voxel kept in the compressed .brk file: all of them, except in
    /// the sweep layouts, whose trailing solver-state words live raw in a .st file.
    int file_channels = 1;
    GridSpec base_grid;
    std::vector<Level> levels;
    std::uint64_t cap_bytes = kDefaultCacheBytes;
    std::uint64_t brick_bytes = 0;
    std::uint64_t resident_bytes = 0;

    mutable std::recursive_mutex mutex;
    mutable std::list<std::uint64_t> lru;
    mutable std::unordered_map<std::uint64_t, Entry> cache;

    // ---- setup -------------------------------------------------------------
    void init(const VolumeSpec& requested, const fs::path& root_dir, core::MemoryBudget& b) {
        spec = requested;
        if (spec.levels < 1 || spec.levels > kMaxLevels) {
            throw ValueError("OutOfCoreVolume: levels must be in [1, " +
                             std::to_string(kMaxLevels) + "]");
        }
        if (spec.level_resolution < 2) {
            throw ValueError("OutOfCoreVolume: level_resolution must be at least 2");
        }
        if (spec.brick == 32 && spec.level_resolution >= 1024) {
            spec.brick = 64;  // the edge rule: larger lattices use larger bricks
        }
        if (!is_power_of_two(spec.brick) || spec.brick < 8 || spec.brick > 128) {
            throw ValueError("OutOfCoreVolume: brick must be a power of two in [8, 128]");
        }
        if (spec.layout != BrickLayout::Field && spec.layout != BrickLayout::Histogram &&
            spec.layout != BrickLayout::HistogramTv && spec.layout != BrickLayout::HistogramTgv) {
            throw ValueError("OutOfCoreVolume: unknown brick layout");
        }
        root = root_dir;
        budget = &b;
        edge = spec.brick;
        channels = channels_of(spec.layout);
        file_channels = (spec.layout == BrickLayout::HistogramTv ||
                         spec.layout == BrickLayout::HistogramTgv)
                            ? kHistogramChannels
                            : channels;
        base_grid = make_grid(spec.bbox_min, spec.bbox_max, spec.level_resolution);
        levels.assign(static_cast<std::size_t>(spec.levels), Level{});
        for (int l = 0; l < spec.levels; ++l) {
            Level& level = levels[static_cast<std::size_t>(l)];
            level.lattice = {ceil_shift(base_grid.nx, l), ceil_shift(base_grid.ny, l),
                             ceil_shift(base_grid.nz, l)};
            level.bricks = {(level.lattice.x + edge - 1) / edge, (level.lattice.y + edge - 1) / edge,
                            (level.lattice.z + edge - 1) / edge};
            const std::size_t n = level.bricks.total();
            level.active.assign(n, 0U);
            level.smin.assign(n, std::numeric_limits<float>::infinity());
            level.smax.assign(n, -std::numeric_limits<float>::infinity());
        }
        brick_bytes = static_cast<std::uint64_t>(edge) * static_cast<std::uint64_t>(edge) *
                      static_cast<std::uint64_t>(edge) * static_cast<std::uint64_t>(channels) * 4U;
        const std::uint64_t limit = budget->limit();
        // A sweep layout re-reads and re-writes every brick of a slab, so it may use a
        // larger share of the budget: one brick layer then stays resident.
        const std::uint64_t share = file_channels != channels ? 3U : 4U;
        cap_bytes = limit > 0 ? std::min(kDefaultCacheBytes, limit / share) : kDefaultCacheBytes;
        cap_bytes = std::max(cap_bytes, 2U * brick_bytes);
    }

    Level& level_at(int l) {
        if (l < 0 || l >= spec.levels) {
            throw ValueError("OutOfCoreVolume: level " + std::to_string(l) + " is out of range");
        }
        return levels[static_cast<std::size_t>(l)];
    }
    const Level& level_at(int l) const { return const_cast<Impl*>(this)->level_at(l); }

    std::size_t linear(const Level& level, int bx, int by, int bz) const {
        if (bx < 0 || by < 0 || bz < 0 || bx >= level.bricks.x || by >= level.bricks.y ||
            bz >= level.bricks.z) {
            throw ValueError("OutOfCoreVolume: brick coordinate is outside the lattice");
        }
        return (static_cast<std::size_t>(bz) * static_cast<std::size_t>(level.bricks.y) +
                static_cast<std::size_t>(by)) *
                   static_cast<std::size_t>(level.bricks.x) +
               static_cast<std::size_t>(bx);
    }

    static std::uint64_t key_of(int l, std::size_t lin) {
        return (static_cast<std::uint64_t>(l) << 48U) | static_cast<std::uint64_t>(lin);
    }

    void coords_of(const Level& level, std::size_t lin, int& bx, int& by, int& bz) const {
        const std::size_t cx = static_cast<std::size_t>(level.bricks.x);
        const std::size_t cy = static_cast<std::size_t>(level.bricks.y);
        bx = static_cast<int>(lin % cx);
        by = static_cast<int>((lin / cx) % cy);
        bz = static_cast<int>(lin / (cx * cy));
    }

    fs::path brick_path(int l, int bx, int by, int bz) const {
        return root / ("L" + std::to_string(l)) /
               ("b_" + std::to_string(bx) + "_" + std::to_string(by) + "_" + std::to_string(bz) +
                ".brk");
    }

    fs::path state_path(int l, int bx, int by, int bz) const {
        fs::path path = brick_path(l, bx, by, bz);
        path.replace_extension(".st");
        return path;
    }

    std::uint64_t voxels_per_brick() const {
        return static_cast<std::uint64_t>(edge) * static_cast<std::uint64_t>(edge) *
               static_cast<std::uint64_t>(edge);
    }
    /// Bytes of the compressed file's payload before compression.
    std::uint64_t file_payload_bytes() const {
        return voxels_per_brick() * static_cast<std::uint64_t>(file_channels) * 4U;
    }
    std::uint64_t state_payload_bytes() const {
        return voxels_per_brick() * static_cast<std::uint64_t>(channels - file_channels) * 4U;
    }

    // ---- brick files ---------------------------------------------------------
    /// The solver-state words of a brick, raw (uncompressed): a 16-byte header,
    /// then edge^3 * (channels - file_channels) words per voxel.
    void write_state_file(int l, std::size_t lin, const std::vector<std::uint32_t>& words) const {
        const Level& level = level_at(l);
        int bx = 0;
        int by = 0;
        int bz = 0;
        coords_of(level, lin, bx, by, bz);
        const std::size_t state = static_cast<std::size_t>(channels - file_channels);
        const std::size_t voxels = static_cast<std::size_t>(voxels_per_brick());
        std::vector<std::uint8_t> file(16U + voxels * state * 4U);
        std::memcpy(file.data(), "BST1", 4);
        put_u32(file.data() + 4, static_cast<std::uint32_t>(spec.layout));
        put_u32(file.data() + 8, static_cast<std::uint32_t>(edge));
        put_u32(file.data() + 12, 0U);
        for (std::size_t v = 0; v < voxels; ++v) {
            std::memcpy(file.data() + 16U + v * state * 4U,
                        words.data() + v * static_cast<std::size_t>(channels) +
                            static_cast<std::size_t>(file_channels),
                        state * 4U);
        }
        const fs::path path = state_path(l, bx, by, bz);
        std::error_code ec;
        fs::create_directories(path.parent_path(), ec);
        write_file_atomic(path, file.data(), file.size());
    }

    void read_state_file(int l, std::size_t lin, std::vector<std::uint32_t>& words) const {
        const Level& level = level_at(l);
        int bx = 0;
        int by = 0;
        int bz = 0;
        coords_of(level, lin, bx, by, bz);
        const fs::path path = state_path(l, bx, by, bz);
        const std::vector<std::uint8_t> file = read_file(path);
        if (file.size() != 16U + state_payload_bytes() || std::memcmp(file.data(), "BST1", 4) != 0 ||
            get_u32(file.data() + 4) != static_cast<std::uint32_t>(spec.layout) ||
            get_u32(file.data() + 8) != static_cast<std::uint32_t>(edge)) {
            throw ProjectIOError("brick volume: bad solver-state file " + path.string());
        }
        const std::size_t state = static_cast<std::size_t>(channels - file_channels);
        const std::size_t voxels = static_cast<std::size_t>(voxels_per_brick());
        for (std::size_t v = 0; v < voxels; ++v) {
            std::memcpy(words.data() + v * static_cast<std::size_t>(channels) +
                            static_cast<std::size_t>(file_channels),
                        file.data() + 16U + v * state * 4U, state * 4U);
        }
    }

    void write_brick_file(int l, std::size_t lin, const std::vector<std::uint32_t>& words) const {
        const Level& level = level_at(l);
        int bx = 0;
        int by = 0;
        int bz = 0;
        coords_of(level, lin, bx, by, bz);
        std::vector<std::uint32_t> packed;
        if (file_channels != channels) {
            const std::size_t voxels = static_cast<std::size_t>(voxels_per_brick());
            packed.resize(voxels * static_cast<std::size_t>(file_channels));
            for (std::size_t v = 0; v < voxels; ++v) {
                std::memcpy(packed.data() + v * static_cast<std::size_t>(file_channels),
                            words.data() + v * static_cast<std::size_t>(channels),
                            static_cast<std::size_t>(file_channels) * 4U);
            }
        }
        const std::vector<std::uint32_t>& payload = file_channels != channels ? packed : words;
        const uLong raw_bytes = static_cast<uLong>(payload.size() * 4U);
        uLongf capacity = compressBound(raw_bytes);
        std::vector<std::uint8_t> file(kHeaderBytes + capacity);
        uLongf produced = capacity;
        const int status = compress2(file.data() + kHeaderBytes, &produced,
                                     reinterpret_cast<const Bytef*>(payload.data()), raw_bytes, 1);
        if (status != Z_OK) {
            throw ProjectIOError("brick volume: compression failed");
        }
        std::memcpy(file.data(), kMagic, 4);
        put_u32(file.data() + 4, kBrickVersion);
        put_u32(file.data() + 8, static_cast<std::uint32_t>(l));
        put_u32(file.data() + 12, static_cast<std::uint32_t>(bx));
        put_u32(file.data() + 16, static_cast<std::uint32_t>(by));
        put_u32(file.data() + 20, static_cast<std::uint32_t>(bz));
        put_u32(file.data() + 24, static_cast<std::uint32_t>(spec.layout));
        put_u32(file.data() + 28, static_cast<std::uint32_t>(edge));
        put_u64(file.data() + 32, static_cast<std::uint64_t>(raw_bytes));
        const fs::path path = brick_path(l, bx, by, bz);
        std::error_code ec;
        fs::create_directories(path.parent_path(), ec);
        write_file_atomic(path, file.data(), kHeaderBytes + static_cast<std::size_t>(produced));
    }

    void read_brick_file(int l, std::size_t lin, std::vector<std::uint32_t>& words) const {
        const Level& level = level_at(l);
        int bx = 0;
        int by = 0;
        int bz = 0;
        coords_of(level, lin, bx, by, bz);
        const fs::path path = brick_path(l, bx, by, bz);
        const std::vector<std::uint8_t> file = read_file(path);
        if (file.size() < kHeaderBytes || std::memcmp(file.data(), kMagic, 4) != 0) {
            throw ProjectIOError("brick volume: bad brick header in " + path.string());
        }
        if (get_u32(file.data() + 4) != kBrickVersion ||
            get_u32(file.data() + 8) != static_cast<std::uint32_t>(l) ||
            get_u32(file.data() + 12) != static_cast<std::uint32_t>(bx) ||
            get_u32(file.data() + 16) != static_cast<std::uint32_t>(by) ||
            get_u32(file.data() + 20) != static_cast<std::uint32_t>(bz) ||
            get_u32(file.data() + 24) != static_cast<std::uint32_t>(spec.layout) ||
            get_u32(file.data() + 28) != static_cast<std::uint32_t>(edge)) {
            throw ProjectIOError("brick volume: brick header does not match " + path.string());
        }
        const std::uint64_t raw_bytes = get_u64(file.data() + 32);
        if (raw_bytes != file_payload_bytes()) {
            throw ProjectIOError("brick volume: unexpected payload size in " + path.string());
        }
        words.assign(static_cast<std::size_t>(brick_bytes / 4U), 0U);
        std::vector<std::uint32_t> packed;
        std::uint32_t* target = words.data();
        if (file_channels != channels) {
            packed.assign(static_cast<std::size_t>(raw_bytes / 4U), 0U);
            target = packed.data();
        }
        uLongf out_size = static_cast<uLongf>(raw_bytes);
        const int status =
            uncompress(reinterpret_cast<Bytef*>(target), &out_size,
                       file.data() + kHeaderBytes, static_cast<uLong>(file.size() - kHeaderBytes));
        if (status != Z_OK || out_size != raw_bytes) {
            throw ProjectIOError("brick volume: corrupt payload in " + path.string());
        }
        if (file_channels != channels) {
            const std::size_t voxels = static_cast<std::size_t>(voxels_per_brick());
            for (std::size_t v = 0; v < voxels; ++v) {
                std::memcpy(words.data() + v * static_cast<std::size_t>(channels),
                            packed.data() + v * static_cast<std::size_t>(file_channels),
                            static_cast<std::size_t>(file_channels) * 4U);
            }
        }
    }

    // ---- cache ---------------------------------------------------------------
    void evict_one() const {
        const std::uint64_t key = lru.back();
        const auto it = cache.find(key);
        const int l = static_cast<int>(key >> 48U);
        const std::size_t lin = static_cast<std::size_t>(key & ((1ULL << 48U) - 1U));
        if (it->second.dirty) {
            write_brick_file(l, lin, it->second.words);
        }
        if (it->second.dirty_state) {
            write_state_file(l, lin, it->second.words);
        }
        lru.pop_back();
        cache.erase(it);
        const_cast<Impl*>(this)->resident_bytes -= brick_bytes;
    }

    /// The resident copy of an ACTIVE brick, loading it when needed.
    Entry& acquire(int l, std::size_t lin) const {
        const std::uint64_t key = key_of(l, lin);
        const auto found = cache.find(key);
        if (found != cache.end()) {
            lru.splice(lru.begin(), lru, found->second.lru);
            return found->second;
        }
        while (!lru.empty() && resident_bytes + brick_bytes > cap_bytes) {
            evict_one();
        }
        Entry entry;
        entry.permit = budget->reserve(brick_bytes, {}, std::chrono::seconds(30));
        const Level& level = level_at(l);
        int bx = 0;
        int by = 0;
        int bz = 0;
        coords_of(level, lin, bx, by, bz);
        std::error_code ec;
        if (fs::exists(brick_path(l, bx, by, bz), ec)) {
            read_brick_file(l, lin, entry.words);
        } else {
            entry.words.assign(static_cast<std::size_t>(brick_bytes / 4U), 0U);
        }
        if (file_channels != channels && fs::exists(state_path(l, bx, by, bz), ec)) {
            read_state_file(l, lin, entry.words);
        }
        lru.push_front(key);
        entry.lru = lru.begin();
        const_cast<Impl*>(this)->resident_bytes += brick_bytes;
        return cache.emplace(key, std::move(entry)).first->second;
    }

    void drop(int l, std::size_t lin) {
        const auto it = cache.find(key_of(l, lin));
        if (it == cache.end()) {
            return;
        }
        lru.erase(it->second.lru);
        cache.erase(it);
        resident_bytes -= brick_bytes;
    }

    // ---- block transfer --------------------------------------------------------
    void check_box(const Level& level, int x0, int y0, int z0, int nx, int ny, int nz) const {
        if (nx < 1 || ny < 1 || nz < 1 || x0 < 0 || y0 < 0 || z0 < 0 ||
            x0 + nx > level.lattice.x || y0 + ny > level.lattice.y || z0 + nz > level.lattice.z) {
            throw ValueError("OutOfCoreVolume: block lies outside the lattice");
        }
    }

    template <typename T>
    void transfer(int l, int x0, int y0, int z0, int nx, int ny, int nz, T* data, bool write,
                  int first = 0, int count = -1) {
        Level& level = level_at(l);
        check_box(level, x0, y0, z0, nx, ny, nz);
        const std::size_t ch = static_cast<std::size_t>(channels);
        const std::size_t span = count < 0 ? ch : static_cast<std::size_t>(count);
        const std::size_t offset = static_cast<std::size_t>(first);
        for (int bz = z0 / edge; bz <= (z0 + nz - 1) / edge; ++bz) {
            for (int by = y0 / edge; by <= (y0 + ny - 1) / edge; ++by) {
                for (int bx = x0 / edge; bx <= (x0 + nx - 1) / edge; ++bx) {
                    const std::size_t lin = linear(level, bx, by, bz);
                    const bool active = level.active[lin] != 0U;
                    if (!active && !write) {
                        continue;  // inactive bricks read as zeros; `data` starts zeroed
                    }
                    if (!active) {
                        level.active[lin] = 1U;
                    }
                    const int gx0 = std::max(x0, bx * edge);
                    const int gx1 = std::min(x0 + nx, (bx + 1) * edge);
                    const int gy0 = std::max(y0, by * edge);
                    const int gy1 = std::min(y0 + ny, (by + 1) * edge);
                    const int gz0 = std::max(z0, bz * edge);
                    const int gz1 = std::min(z0 + nz, (bz + 1) * edge);
                    Entry& entry = acquire(l, lin);
                    if (write) {
                        // Only the files whose channels the window touches go stale.
                        if (offset < static_cast<std::size_t>(file_channels)) {
                            entry.dirty = true;
                        }
                        if (offset + span > static_cast<std::size_t>(file_channels)) {
                            entry.dirty_state = true;
                        }
                        level.smin[lin] = std::numeric_limits<float>::infinity();
                        level.smax[lin] = -std::numeric_limits<float>::infinity();
                    }
                    const std::size_t voxels_in_run = static_cast<std::size_t>(gx1 - gx0);
                    for (int z = gz0; z < gz1; ++z) {
                        for (int y = gy0; y < gy1; ++y) {
                            const std::size_t brick_voxel =
                                (static_cast<std::size_t>(z - bz * edge) *
                                     static_cast<std::size_t>(edge) +
                                 static_cast<std::size_t>(y - by * edge)) *
                                    static_cast<std::size_t>(edge) +
                                static_cast<std::size_t>(gx0 - bx * edge);
                            const std::size_t block_voxel =
                                (static_cast<std::size_t>(z - z0) * static_cast<std::size_t>(ny) +
                                 static_cast<std::size_t>(y - y0)) *
                                    static_cast<std::size_t>(nx) +
                                static_cast<std::size_t>(gx0 - x0);
                            std::uint32_t* brick_ptr =
                                entry.words.data() + brick_voxel * ch + offset;
                            T* block_ptr = data + block_voxel * span;
                            if (span == ch) {
                                // Every channel: the run is contiguous on both sides.
                                const std::size_t run = voxels_in_run * ch;
                                if (write) {
                                    std::memcpy(brick_ptr, block_ptr, run * 4U);
                                } else {
                                    std::memcpy(block_ptr, brick_ptr, run * 4U);
                                }
                            } else {
                                for (std::size_t i = 0; i < voxels_in_run; ++i) {
                                    if (write) {
                                        std::memcpy(brick_ptr + i * ch, block_ptr + i * span,
                                                    span * 4U);
                                    } else {
                                        std::memcpy(block_ptr + i * span, brick_ptr + i * ch,
                                                    span * 4U);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // ---- persistence -----------------------------------------------------------
    void flush_all() {
        for (auto& pair : cache) {
            if (!pair.second.dirty) {
                continue;
            }
            const int l = static_cast<int>(pair.first >> 48U);
            const std::size_t lin = static_cast<std::size_t>(pair.first & ((1ULL << 48U) - 1U));
            write_brick_file(l, lin, pair.second.words);
            pair.second.dirty = false;
        }
        for (auto& pair : cache) {
            if (!pair.second.dirty_state) {
                continue;
            }
            const int l = static_cast<int>(pair.first >> 48U);
            const std::size_t lin = static_cast<std::size_t>(pair.first & ((1ULL << 48U) - 1U));
            write_state_file(l, lin, pair.second.words);
            pair.second.dirty_state = false;
        }
        std::error_code ec;
        fs::create_directories(root, ec);
        for (int l = 0; l < spec.levels; ++l) {
            const Level& level = levels[static_cast<std::size_t>(l)];
            std::vector<std::uint8_t> bits((level.active.size() + 7U) / 8U, 0U);
            for (std::size_t i = 0; i < level.active.size(); ++i) {
                if (level.active[i] != 0U) {
                    bits[i / 8U] = static_cast<std::uint8_t>(bits[i / 8U] | (1U << (i % 8U)));
                }
            }
            write_file_atomic(root / ("occupancy_L" + std::to_string(l) + ".bin"), bits.data(),
                              bits.size());
            std::vector<std::uint8_t> stats(level.active.size() * 8U, 0U);
            for (std::size_t i = 0; i < level.active.size(); ++i) {
                std::memcpy(stats.data() + i * 8U, &level.smin[i], 4);
                std::memcpy(stats.data() + i * 8U + 4U, &level.smax[i], 4);
            }
            write_file_atomic(root / ("stats_L" + std::to_string(l) + ".bin"), stats.data(),
                              stats.size());
        }
        const auto field = [](const std::string& k, const std::string& v) {
            return "  \"" + k + "\": \"" + v + "\"";
        };
        std::string json = "{\n";
        json += field("format", kManifestFormat) + ",\n";
        json += field("version", "1") + ",\n";
        for (int a = 0; a < 3; ++a) {
            json += field("bbox_min_" + std::to_string(a),
                          std::to_string(double_bits(spec.bbox_min[a]))) + ",\n";
            json += field("bbox_max_" + std::to_string(a),
                          std::to_string(double_bits(spec.bbox_max[a]))) + ",\n";
        }
        json += field("level_resolution", std::to_string(spec.level_resolution)) + ",\n";
        json += field("brick", std::to_string(spec.brick)) + ",\n";
        json += field("levels", std::to_string(spec.levels)) + ",\n";
        std::uint32_t iso_bits = 0;
        std::memcpy(&iso_bits, &spec.iso, 4);
        json += field("iso_bits", std::to_string(iso_bits)) + ",\n";
        json += field("layout", std::to_string(static_cast<std::uint32_t>(spec.layout))) + ",\n";
        for (int l = 0; l < spec.levels; ++l) {
            const Level& level = levels[static_cast<std::size_t>(l)];
            std::size_t count = 0;
            for (const std::uint8_t a : level.active) {
                count += a != 0U ? 1U : 0U;
            }
            json += field("level" + std::to_string(l) + "_lattice",
                          std::to_string(level.lattice.x) + "x" + std::to_string(level.lattice.y) +
                              "x" + std::to_string(level.lattice.z)) + ",\n";
            json += field("level" + std::to_string(l) + "_active", std::to_string(count)) +
                    (l + 1 < spec.levels ? ",\n" : "\n");
        }
        json += "}\n";
        write_file_atomic(root / kManifestName, reinterpret_cast<const std::uint8_t*>(json.data()),
                          json.size());
    }

    void load_state() {
        for (int l = 0; l < spec.levels; ++l) {
            Level& level = levels[static_cast<std::size_t>(l)];
            const std::vector<std::uint8_t> bits =
                read_file(root / ("occupancy_L" + std::to_string(l) + ".bin"));
            if (bits.size() != (level.active.size() + 7U) / 8U) {
                throw ProjectIOError("brick volume: occupancy bitmap has the wrong size");
            }
            for (std::size_t i = 0; i < level.active.size(); ++i) {
                level.active[i] = static_cast<std::uint8_t>((bits[i / 8U] >> (i % 8U)) & 1U);
            }
            const std::vector<std::uint8_t> stats =
                read_file(root / ("stats_L" + std::to_string(l) + ".bin"));
            if (stats.size() != level.active.size() * 8U) {
                throw ProjectIOError("brick volume: stats file has the wrong size");
            }
            for (std::size_t i = 0; i < level.active.size(); ++i) {
                std::memcpy(&level.smin[i], stats.data() + i * 8U, 4);
                std::memcpy(&level.smax[i], stats.data() + i * 8U + 4U, 4);
            }
        }
    }
};

OutOfCoreVolume::OutOfCoreVolume(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
OutOfCoreVolume::OutOfCoreVolume(OutOfCoreVolume&&) noexcept = default;

OutOfCoreVolume& OutOfCoreVolume::operator=(OutOfCoreVolume&& other) noexcept {
    if (this != &other) {
        if (impl_) {
            try {
                impl_->flush_all();
            } catch (...) {
            }
        }
        impl_ = std::move(other.impl_);
    }
    return *this;
}

OutOfCoreVolume::~OutOfCoreVolume() {
    if (!impl_) {
        return;
    }
    try {
        std::error_code ec;
        if (fs::exists(impl_->root, ec)) {
            impl_->flush_all();
        }
    } catch (...) {
        // A destructor must not throw; the scratch tree is usually going away too.
    }
}

OutOfCoreVolume OutOfCoreVolume::create(const VolumeSpec& requested, ScratchDir& scratch,
                                        core::MemoryBudget& budget) {
    auto impl = std::make_unique<Impl>();
    const fs::path directory =
        scratch.file("ooc_volume/" + std::string(kManifestName)).parent_path();
    impl->init(requested, directory, budget);
    // A new volume starts empty: drop brick files a previous volume left here.
    for (int l = 0; l < impl->spec.levels; ++l) {
        std::error_code ec;
        fs::remove_all(directory / ("L" + std::to_string(l)), ec);
    }
    impl->flush_all();
    return OutOfCoreVolume(std::move(impl));
}

OutOfCoreVolume OutOfCoreVolume::open(const fs::path& directory,
                                      core::MemoryBudget& budget) {
    const std::vector<std::uint8_t> raw = read_file(directory / kManifestName);
    const std::map<std::string, std::string> m =
        parse_flat_json(std::string(raw.begin(), raw.end()));
    const auto format = m.find("format");
    if (format == m.end() || format->second != kManifestFormat) {
        throw ProjectIOError("brick volume: not a brick volume index");
    }
    if (manifest_u64(m, "version") != 1U) {
        throw ProjectIOError("brick volume: unsupported index version");
    }
    VolumeSpec spec;
    for (int a = 0; a < 3; ++a) {
        spec.bbox_min[a] = bits_double(manifest_u64(m, "bbox_min_" + std::to_string(a)));
        spec.bbox_max[a] = bits_double(manifest_u64(m, "bbox_max_" + std::to_string(a)));
    }
    spec.level_resolution = static_cast<int>(manifest_u64(m, "level_resolution"));
    spec.brick = static_cast<int>(manifest_u64(m, "brick"));
    spec.levels = static_cast<int>(manifest_u64(m, "levels"));
    const std::uint32_t iso_bits = static_cast<std::uint32_t>(manifest_u64(m, "iso_bits"));
    std::memcpy(&spec.iso, &iso_bits, 4);
    spec.layout = static_cast<BrickLayout>(manifest_u64(m, "layout"));
    auto impl = std::make_unique<Impl>();
    try {
        impl->init(spec, directory, budget);
    } catch (const ValueError& e) {
        throw ProjectIOError(std::string("brick volume: invalid index: ") + e.what());
    }
    impl->load_state();
    return OutOfCoreVolume(std::move(impl));
}

const VolumeSpec& OutOfCoreVolume::spec() const { return impl_->spec; }
int OutOfCoreVolume::level_resolution() const { return impl_->spec.level_resolution; }
int OutOfCoreVolume::brick_edge() const { return impl_->edge; }
int OutOfCoreVolume::channels() const { return impl_->channels; }
const fs::path& OutOfCoreVolume::root() const { return impl_->root; }

GridSpec OutOfCoreVolume::grid(int level) const {
    const std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    const Impl::Level& lv = impl_->level_at(level);
    GridSpec g = impl_->base_grid;
    g.voxel = impl_->base_grid.voxel * static_cast<double>(1 << level);
    g.nx = lv.lattice.x;
    g.ny = lv.lattice.y;
    g.nz = lv.lattice.z;
    return g;
}

VolumeDims OutOfCoreVolume::brick_count(int level) const {
    return impl_->level_at(level).bricks;
}

std::size_t OutOfCoreVolume::brick_linear(int level, int bx, int by, int bz) const {
    const Impl::Level& lv = impl_->level_at(level);
    return impl_->linear(lv, bx, by, bz);
}

bool OutOfCoreVolume::brick_active(int level, int bx, int by, int bz) const {
    const std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    const Impl::Level& lv = impl_->level_at(level);
    return lv.active[impl_->linear(lv, bx, by, bz)] != 0U;
}

void OutOfCoreVolume::set_brick_active(int level, int bx, int by, int bz, bool active) {
    const std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    Impl::Level& lv = impl_->level_at(level);
    const std::size_t lin = impl_->linear(lv, bx, by, bz);
    if (active) {
        lv.active[lin] = 1U;
        return;
    }
    if (lv.active[lin] == 0U) {
        return;
    }
    lv.active[lin] = 0U;
    impl_->drop(level, lin);
    std::error_code ec;
    fs::remove(impl_->brick_path(level, bx, by, bz), ec);
    fs::remove(impl_->state_path(level, bx, by, bz), ec);
    lv.smin[lin] = std::numeric_limits<float>::infinity();
    lv.smax[lin] = -std::numeric_limits<float>::infinity();
}

std::size_t OutOfCoreVolume::active_brick_count(int level) const {
    const std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    std::size_t count = 0;
    for (const std::uint8_t a : impl_->level_at(level).active) {
        count += a != 0U ? 1U : 0U;
    }
    return count;
}

std::vector<float> OutOfCoreVolume::read_block(int level, int x0, int y0, int z0, int nx, int ny,
                                               int nz) const {
    if (impl_->spec.layout != BrickLayout::Field) {
        throw ValueError("OutOfCoreVolume::read_block: the volume holds histograms");
    }
    const std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    impl_->check_box(impl_->level_at(level), x0, y0, z0, nx, ny, nz);
    std::vector<float> out(static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) *
                               static_cast<std::size_t>(nz),
                           0.0F);
    impl_->transfer<float>(level, x0, y0, z0, nx, ny, nz, out.data(), false);
    return out;
}

void OutOfCoreVolume::write_block(int level, int x0, int y0, int z0, int nx, int ny, int nz,
                                  const std::vector<float>& values) {
    if (impl_->spec.layout != BrickLayout::Field) {
        throw ValueError("OutOfCoreVolume::write_block: the volume holds histograms");
    }
    const std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    impl_->check_box(impl_->level_at(level), x0, y0, z0, nx, ny, nz);
    if (values.size() != static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) *
                             static_cast<std::size_t>(nz)) {
        throw ValueError("OutOfCoreVolume::write_block: value count does not match the block");
    }
    std::vector<float> copy = values;
    impl_->transfer<float>(level, x0, y0, z0, nx, ny, nz, copy.data(), true);
}

std::vector<std::uint32_t> OutOfCoreVolume::read_counts(int level, int x0, int y0, int z0, int nx,
                                                        int ny, int nz) const {
    if (impl_->spec.layout == BrickLayout::Field) {
        throw ValueError("OutOfCoreVolume::read_counts: the volume holds a float field");
    }
    const std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    impl_->check_box(impl_->level_at(level), x0, y0, z0, nx, ny, nz);
    std::vector<std::uint32_t> out(static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) *
                                       static_cast<std::size_t>(nz) *
                                       static_cast<std::size_t>(impl_->channels),
                                   0U);
    impl_->transfer<std::uint32_t>(level, x0, y0, z0, nx, ny, nz, out.data(), false);
    return out;
}

void OutOfCoreVolume::write_counts(int level, int x0, int y0, int z0, int nx, int ny, int nz,
                                   const std::vector<std::uint32_t>& values) {
    if (impl_->spec.layout == BrickLayout::Field) {
        throw ValueError("OutOfCoreVolume::write_counts: the volume holds a float field");
    }
    const std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    impl_->check_box(impl_->level_at(level), x0, y0, z0, nx, ny, nz);
    if (values.size() != static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) *
                             static_cast<std::size_t>(nz) * static_cast<std::size_t>(impl_->channels)) {
        throw ValueError("OutOfCoreVolume::write_counts: value count does not match the block");
    }
    std::vector<std::uint32_t> copy = values;
    impl_->transfer<std::uint32_t>(level, x0, y0, z0, nx, ny, nz, copy.data(), true);
}

std::vector<std::uint32_t> OutOfCoreVolume::read_words(int level, int x0, int y0, int z0, int nx,
                                                       int ny, int nz, int first_channel,
                                                       int channel_count) const {
    if (impl_->spec.layout == BrickLayout::Field) {
        throw ValueError("OutOfCoreVolume::read_words: the volume holds a float field");
    }
    if (first_channel < 0 || channel_count < 1 ||
        first_channel + channel_count > impl_->channels) {
        throw ValueError("OutOfCoreVolume::read_words: channel window is outside the layout");
    }
    const std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    impl_->check_box(impl_->level_at(level), x0, y0, z0, nx, ny, nz);
    std::vector<std::uint32_t> out(static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) *
                                       static_cast<std::size_t>(nz) *
                                       static_cast<std::size_t>(channel_count),
                                   0U);
    impl_->transfer<std::uint32_t>(level, x0, y0, z0, nx, ny, nz, out.data(), false,
                                   first_channel, channel_count);
    return out;
}

void OutOfCoreVolume::write_words(int level, int x0, int y0, int z0, int nx, int ny, int nz,
                                  int first_channel, int channel_count,
                                  const std::vector<std::uint32_t>& values) {
    if (impl_->spec.layout == BrickLayout::Field) {
        throw ValueError("OutOfCoreVolume::write_words: the volume holds a float field");
    }
    if (first_channel < 0 || channel_count < 1 ||
        first_channel + channel_count > impl_->channels) {
        throw ValueError("OutOfCoreVolume::write_words: channel window is outside the layout");
    }
    const std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    impl_->check_box(impl_->level_at(level), x0, y0, z0, nx, ny, nz);
    if (values.size() != static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) *
                             static_cast<std::size_t>(nz) *
                             static_cast<std::size_t>(channel_count)) {
        throw ValueError("OutOfCoreVolume::write_words: value count does not match the block");
    }
    std::vector<std::uint32_t> copy = values;
    impl_->transfer<std::uint32_t>(level, x0, y0, z0, nx, ny, nz, copy.data(), true,
                                   first_channel, channel_count);
}

core::MemoryBudget& OutOfCoreVolume::memory_budget() const { return *impl_->budget; }

void OutOfCoreVolume::accumulate(int level, int bx, int by, int bz, const std::uint32_t* slots,
                                 std::size_t count) {
    if (impl_->spec.layout == BrickLayout::Field) {
        throw ValueError("OutOfCoreVolume::accumulate: the volume holds a float field");
    }
    const std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    Impl::Level& lv = impl_->level_at(level);
    const std::size_t lin = impl_->linear(lv, bx, by, bz);
    if (lv.active[lin] == 0U) {
        throw ValueError("OutOfCoreVolume::accumulate: the brick is not active");
    }
    Impl::Entry& entry = impl_->acquire(level, lin);
    for (std::size_t i = 0; i < count; ++i) {
        if (slots[i] >= entry.words.size()) {
            throw ValueError("OutOfCoreVolume::accumulate: slot is outside the brick");
        }
        std::uint32_t& word = entry.words[slots[i]];
        if (word != std::numeric_limits<std::uint32_t>::max()) {
            ++word;
        }
    }
    entry.dirty = true;
}

void OutOfCoreVolume::foreach_brick(int level, const BlockVisitor& fn) const {
    const std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    const Impl::Level& lv = impl_->level_at(level);
    const int e = impl_->edge;
    for (int bz = 0; bz < lv.bricks.z; ++bz) {
        for (int by = 0; by < lv.bricks.y; ++by) {
            for (int bx = 0; bx < lv.bricks.x; ++bx) {
                if (lv.active[impl_->linear(lv, bx, by, bz)] == 0U) {
                    continue;
                }
                BlockInfo info;
                info.bx = bx;
                info.by = by;
                info.bz = bz;
                info.x0 = bx * e;
                info.y0 = by * e;
                info.z0 = bz * e;
                info.nx = std::min(e, lv.lattice.x - info.x0);
                info.ny = std::min(e, lv.lattice.y - info.y0);
                info.nz = std::min(e, lv.lattice.z - info.z0);
                fn(info);
            }
        }
    }
}

void OutOfCoreVolume::foreach_block(int level, const BlockVisitor& fn) const {
    foreach_brick(level, fn);
}

void OutOfCoreVolume::compute_brick_stats(int level) {
    if (impl_->spec.layout != BrickLayout::Field) {
        throw ValueError("OutOfCoreVolume::compute_brick_stats: the volume holds histograms");
    }
    const std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    Impl::Level& lv = impl_->level_at(level);
    foreach_brick(level, [&](const BlockInfo& info) {
        const std::size_t lin = impl_->linear(lv, info.bx, info.by, info.bz);
        Impl::Entry& entry = impl_->acquire(level, lin);
        float lo = std::numeric_limits<float>::infinity();
        float hi = -std::numeric_limits<float>::infinity();
        const std::size_t e = static_cast<std::size_t>(impl_->edge);
        for (int z = 0; z < info.nz; ++z) {
            for (int y = 0; y < info.ny; ++y) {
                for (int x = 0; x < info.nx; ++x) {
                    const std::size_t idx = (static_cast<std::size_t>(z) * e +
                                             static_cast<std::size_t>(y)) *
                                                e +
                                            static_cast<std::size_t>(x);
                    float v = 0.0F;
                    std::memcpy(&v, &entry.words[idx], 4);
                    lo = std::min(lo, v);
                    hi = std::max(hi, v);
                }
            }
        }
        lv.smin[lin] = lo;
        lv.smax[lin] = hi;
    });
}

BrickStats OutOfCoreVolume::brick_stats(int level, int bx, int by, int bz) const {
    const std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    const Impl::Level& lv = impl_->level_at(level);
    const std::size_t lin = impl_->linear(lv, bx, by, bz);
    BrickStats stats;
    if (lv.active[lin] != 0U && lv.smin[lin] <= lv.smax[lin]) {
        stats.valid = true;
        stats.min = lv.smin[lin];
        stats.max = lv.smax[lin];
    }
    return stats;
}

void OutOfCoreVolume::flush() {
    const std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    impl_->flush_all();
}

std::uint64_t OutOfCoreVolume::disk_bytes() {
    const std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    impl_->flush_all();
    std::uint64_t total = 0;
    std::error_code ec;
    for (fs::recursive_directory_iterator it(impl_->root, ec), end; !ec && it != end;
         it.increment(ec)) {
        if (it->is_regular_file(ec) && (it->path().extension() == ".brk" || it->path().extension() == ".st")) {
            total += static_cast<std::uint64_t>(it->file_size(ec));
        }
    }
    return total;
}

}  // namespace alphashape::meshing
