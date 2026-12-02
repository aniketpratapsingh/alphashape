#pragma once

// Per-camera pixel masks (WP-11.1, M11 §4.6). A mask marks pixels that must be
// ignored by feature detection and dense matching — sky, moving objects,
// water, lens obstructions. Stored as a single-channel u8 raster of the same
// resolution as the camera image.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace alphashape {

/// How a mask came to be. Persisted by name (see `mask_kind_name`).
enum class MaskKind : std::uint8_t { Generated = 0, Imported = 1, Drawn = 2, Ai = 3 };

inline const char* mask_kind_name(MaskKind kind) {
    switch (kind) {
        case MaskKind::Imported: return "imported";
        case MaskKind::Drawn: return "drawn";
        case MaskKind::Ai: return "ai";
        case MaskKind::Generated: break;
    }
    return "generated";
}

/// Parses a name written by `mask_kind_name`; false when unknown.
inline bool parse_mask_kind(const std::string& text, MaskKind& kind) {
    if (text == "generated") { kind = MaskKind::Generated; return true; }
    if (text == "imported") { kind = MaskKind::Imported; return true; }
    if (text == "drawn") { kind = MaskKind::Drawn; return true; }
    if (text == "ai") { kind = MaskKind::Ai; return true; }
    return false;
}

/// A mask for one camera. `camera_id` names a camera in `Chunk::cameras()`.
/// When `invert` is false a non-zero mask byte means "use this pixel"; when
/// true the meaning flips (the mask marks the usable region instead).
///
/// The mask algebra (`mask::combine`, `dilate`, ...) and `coverage` treat a
/// byte >= 128 as "set" and work on the raw bytes; the `invert` flag only
/// matters to consumers and to `combine`, which aligns the source's polarity
/// to the destination's.
struct Mask {
    int camera_id = -1;
    int width = 0;
    int height = 0;
    bool invert = false;
    std::vector<std::uint8_t> data;
    /// Provenance (M15 §4.1). Defaults keep old projects loading unchanged.
    MaskKind kind = MaskKind::Generated;
    /// "alpha" | "file" | "background" | "model" | "ai:<model>" | "" (unknown).
    std::string source;
    /// Cached fraction of pixels with a byte >= 128; kept current by
    /// `Chunk::set_mask`.
    double coverage = 0.0;
    /// Bumped by `Chunk::set_mask` on every edit; consumers compare it.
    std::uint64_t revision = 0;

    /// True when the dimensions are positive and `data` holds exactly
    /// width * height bytes.
    bool is_valid() const {
        if (width <= 0 || height <= 0) {
            return false;
        }
        const std::size_t expected =
            static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
        return data.size() == expected;
    }

    bool empty() const { return data.empty(); }

    bool operator==(const Mask&) const = default;
};

/// Fraction of bytes >= 128 (0 for an empty mask). One pass.
inline double mask_set_fraction(const Mask& mask) {
    if (mask.data.empty()) {
        return 0.0;
    }
    std::size_t set = 0;
    for (const std::uint8_t byte : mask.data) {
        set += byte >= 128 ? 1U : 0U;
    }
    return static_cast<double>(set) / static_cast<double>(mask.data.size());
}

}  // namespace alphashape
