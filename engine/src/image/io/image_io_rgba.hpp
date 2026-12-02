#pragma once

// Alpha-preserving image decode (WP-15.4).
//
// read_image() drops alpha by contract. read_image_rgba() is the companion for
// the callers that need it (mask generation from a cut-out photo): it always
// returns four interleaved 8-bit channels, and says whether the file really
// carried an alpha channel.
//
//   * PNG (grey+alpha, RGBA, palette with tRNS) and TIFF (grey+alpha, RGBA)
//     keep their alpha, 16-bit values rounded to 8 like read_image().
//   * JPEG, PNM and any file without alpha decode to opaque (alpha 255) with
//     `has_alpha` false.
//   * Grey sources are replicated into R, G and B.

#include <cstdint>
#include <string>
#include <vector>

namespace alphashape {

struct RgbaImage {
    int width = 0;
    int height = 0;
    /// True when the file stores an alpha channel (it may still be all 255).
    bool has_alpha = false;
    /// width * height * 4 bytes, RGBA, row-major.
    std::vector<std::uint8_t> pixels;

    std::uint8_t alpha_at(int x, int y) const {
        return pixels[(static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                       static_cast<std::size_t>(x)) * 4U + 3U];
    }
};

/// Throws Error (a ProjectIOError subclass) for an unreadable or undecodable
/// file, exactly like read_image().
RgbaImage read_image_rgba(const std::string& path);

}  // namespace alphashape
