#include "common/algorithm/texture/multispectral.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"
#include "common/algorithm/elevation/palette.hpp"

namespace alphashape::texturing {
namespace {

/// The sub-mesh of one page: the faces whose page is `page`, sharing the vertex
/// array and the uv pool, with the view labels sliced to match. Mirrors the
/// default multi-page loop so a band's page covers the same faces.
Mesh page_submesh(const Mesh& mesh, const FaceViews& face_views, int page,
                  FaceViews& sub_views) {
    Mesh sub;
    sub.vertices = mesh.vertices;
    sub.uvs = mesh.uvs;
    for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
        if (mesh.uv_page[f] != page) continue;
        sub.faces.push_back(mesh.faces[f]);
        sub.uv_faces.push_back(mesh.uv_faces[f]);
        sub_views.best.push_back(face_views.best[f]);
        sub_views.visible.push_back(face_views.visible[f]);
    }
    return sub;
}

/// Bake one band's page group from its views. `band_views` is parallel to
/// `base_views`; the TexView image pointers borrow from it, so it must outlive
/// the call.
std::vector<Image> bake_band_pages(const Mesh& mesh, const std::vector<BandView>& band_views,
                                   const FaceViews& face_views, int page_count,
                                   int texture_size, const BakeOptions& options) {
    std::vector<TexView> views;
    views.reserve(band_views.size());
    for (const BandView& band_view : band_views) {
        TexView view;
        view.camera_id = band_view.camera_id;
        view.image = &band_view.image;
        view.calibration = band_view.calibration;
        view.R = band_view.R;
        view.t = band_view.t;
        views.push_back(std::move(view));
    }

    std::vector<Image> pages;
    if (page_count <= 1) {
        pages.push_back(bake_texture(mesh, views, face_views, texture_size, options));
        return pages;
    }
    for (int page = 0; page < page_count; ++page) {
        FaceViews sub_views;
        const Mesh sub = page_submesh(mesh, face_views, page, sub_views);
        pages.push_back(bake_texture(sub, views, sub_views, texture_size, options));
    }
    return pages;
}

}  // namespace

std::vector<BandPalette> resolve_band_palettes(const std::vector<std::string>& palette_names,
                                              int band_count) {
    if (band_count < 1 || band_count > kMaxTextureBands) {
        throw ValueError("resolve_band_palettes: band_count must be between 1 and " +
                         std::to_string(kMaxTextureBands));
    }
    std::vector<BandPalette> out(static_cast<std::size_t>(band_count));
    for (int b = 0; b < band_count; ++b) {
        const std::size_t index = static_cast<std::size_t>(b);
        if (index >= palette_names.size() || palette_names[index].empty()) {
            continue;  // grey
        }
        // Validate the name now, so a typo fails before any bake.
        elevation::palette_stops(palette_names[index]);
        out[index].name = palette_names[index];
    }
    return out;
}

Image colour_band_page(const Image& grey, const BandPalette& palette) {
    if (grey.empty()) {
        return Image();
    }
    if (palette.name.empty()) {
        // No palette: replicate the grey value to RGB, the same shape every
        // other texture page has.
        Image out(grey.width(), grey.height(), 3);
        for (int y = 0; y < grey.height(); ++y) {
            for (int x = 0; x < grey.width(); ++x) {
                const std::uint8_t v = grey.at(x, y, 0);
                out.at(x, y, 0) = v;
                out.at(x, y, 1) = v;
                out.at(x, y, 2) = v;
            }
        }
        return out;
    }
    const std::vector<elevation::RampStop> stops = elevation::palette_stops(palette.name);
    Image out(grey.width(), grey.height(), 3);
    for (int y = 0; y < grey.height(); ++y) {
        for (int x = 0; x < grey.width(); ++x) {
            double t = static_cast<double>(grey.at(x, y, 0)) / 255.0;
            if (palette.reverse) {
                t = 1.0 - t;
            }
            const elevation::Rgb rgb = elevation::ramp_colour(stops, t);
            out.at(x, y, 0) = rgb[0];
            out.at(x, y, 1) = rgb[1];
            out.at(x, y, 2) = rgb[2];
        }
    }
    return out;
}

std::vector<Image> bake_band_group(const Mesh& mesh, const std::vector<BandView>& band_views,
                                   const FaceViews& face_views, int page_count,
                                   int texture_size, const BakeOptions& options,
                                   const BandPalette& palette) {
    if (page_count < 1 || page_count > kMaxTexturePages) {
        throw ValueError("bake_band_group: page_count must be between 1 and " +
                         std::to_string(kMaxTexturePages));
    }
    if (mesh.uv_faces.empty()) {
        throw ValueError("bake_band_group: the model has no texture coordinates");
    }
    if (page_count > 1 && mesh.uv_page.size() != mesh.faces.size()) {
        throw ValueError("bake_band_group: the page table does not match the faces");
    }
    for (const BandView& view : band_views) {
        if (view.image.width() != view.calibration.width ||
            view.image.height() != view.calibration.height) {
            throw ValueError("bake_band_group: a view's image size does not match its "
                             "calibration");
        }
    }
    std::vector<Image> pages =
        bake_band_pages(mesh, band_views, face_views, page_count, texture_size, options);
    for (Image& page : pages) {
        page = colour_band_page(page, palette);
    }
    return pages;
}

std::vector<Image> bake_multispectral_pages(const Mesh& mesh,
                                           const std::vector<TexView>& base_views,
                                           const FaceViews& face_views,
                                           const std::vector<std::vector<BandView>>& band_views,
                                           const std::vector<BandPalette>& palettes,
                                           int page_count, int texture_size,
                                           const BakeOptions& options) {
    const int band_count = static_cast<int>(band_views.size());
    if (band_count < 1 || band_count > kMaxTextureBands) {
        throw ValueError("bake_multispectral_pages: band count must be between 1 and " +
                         std::to_string(kMaxTextureBands));
    }
    for (int b = 0; b < band_count; ++b) {
        if (band_views[static_cast<std::size_t>(b)].size() != base_views.size()) {
            throw ValueError("bake_multispectral_pages: band " + std::to_string(b) + " has " +
                             std::to_string(band_views[static_cast<std::size_t>(b)].size()) +
                             " views, expected " + std::to_string(base_views.size()));
        }
    }

    std::vector<Image> pages;
    pages.reserve(static_cast<std::size_t>(band_count) * static_cast<std::size_t>(page_count));
    for (int b = 0; b < band_count; ++b) {
        const BandPalette palette =
            static_cast<std::size_t>(b) < palettes.size() ? palettes[static_cast<std::size_t>(b)]
                                                         : BandPalette{};
        std::vector<Image> band_pages =
            bake_band_group(mesh, band_views[static_cast<std::size_t>(b)], face_views,
                            page_count, texture_size, options, palette);
        for (Image& page : band_pages) {
            pages.push_back(std::move(page));
        }
    }
    return pages;
}

std::uint64_t band_group_bytes(std::size_t view_count, std::uint64_t pixels) {
    // One 8-bit grey plane per view, plus a small per-view bookkeeping term.
    constexpr std::uint64_t kPerViewOverhead = 4096;
    // Decoding a band reads the whole multiband file into a raw buffer before
    // the channel is extracted (tiff_codec read_raw_pixels), so the largest
    // view's raw decode is transiently resident on top of the band planes. A
    // source is at most 4 samples of 2 bytes per pixel.
    constexpr std::uint64_t kMaxRawBytesPerPixel = 4 * 2;
    return static_cast<std::uint64_t>(view_count) * (pixels + kPerViewOverhead) +
           pixels * kMaxRawBytesPerPixel;
}

}  // namespace alphashape::texturing
