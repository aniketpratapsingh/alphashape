#pragma once

// Multispectral texture pages.
//
// A multispectral model carries one page group per spectral band. The UV layout
// and the per-face view selection are the ones the base (first) band already
// produced: every band's page p covers exactly the faces page p covers in the
// base band, so the bands line up texel for texel and a consumer can stack them
// into one multi-channel image.
//
// The sampling path is the ordinary baker (bake_texture) run over a band plane:
// each band's photograph is decoded as a single-channel grey image, so the
// existing texel walk, hole fill, dilation and blending all apply unchanged.
// Nothing here introduces new maths.
//
// Memory. A multispectral bake multiplies the resident photographs by the band
// count, so the bands are streamed one group at a time: a band's views are
// decoded, the band's pages are baked, and the views are released before the
// next band starts. Only the finished pages stay resident. The band count is
// capped at kMaxTextureBands (8) and the plan is checked against the machine's
// memory budget before any decode.

#include <cstdint>
#include <string>
#include <vector>

#include "common/algorithm/texture/bake.hpp"
#include "common/algorithm/texture/face_views.hpp"
#include "common/algorithm/texture/page_layout.hpp"
#include "image/image.hpp"
#include "model/mesh/mesh.hpp"

namespace alphashape::texturing {

/// One band's photograph for one view: a single-channel grey image plus the
/// camera geometry it was taken with. Parallel to the base band's views.
struct BandView {
    std::int32_t camera_id = -1;
    Image image;
    Calibration calibration;
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
};

/// The per-band palettes: a band's finished grey page is coloured through its
/// palette before it is stored, so a multispectral page is an ordinary RGB
/// image like every other texture page. An empty palette name leaves the band
/// grey (replicated to RGB).
struct BandPalette {
    /// Built-in ramp name (see elevation/palette.hpp), or empty for none.
    std::string name;
    bool reverse = false;
};

/// Resolve the palette list for `band_count` bands from the `band_palettes`
/// names. The list may be shorter than the band count; a missing entry means
/// "no palette" (grey). Throws ValueError for an unknown ramp name.
std::vector<BandPalette> resolve_band_palettes(const std::vector<std::string>& palette_names,
                                              int band_count);

/// Colour a single-channel grey page through `palette`. An empty palette name
/// returns the page replicated to three channels unchanged.
Image colour_band_page(const Image& grey, const BandPalette& palette);

/// Bake one band's page group. `band_views` is parallel to the base band's
/// views; `face_views` is the base band's view selection, reused unchanged.
/// Returns `page_count` pages, page order. This is the streaming entry point:
/// a caller decodes one band's views, calls this, and releases them before the
/// next band.
std::vector<Image> bake_band_group(const Mesh& mesh, const std::vector<BandView>& band_views,
                                   const FaceViews& face_views, int page_count,
                                   int texture_size, const BakeOptions& options,
                                   const BandPalette& palette);

/// Bake every band's page group from views the caller already holds. Returns
/// band_count * page_count pages, band-major (see multispectral_page_id). The
/// task streams instead (bake_band_group); this overload is for callers that
/// already have every band resident.
///
/// Throws ValueError when the band count is outside [1, kMaxTextureBands], when
/// a band's view count differs from the base's, or when a band view's image
/// size does not match its calibration.
std::vector<Image> bake_multispectral_pages(const Mesh& mesh,
                                           const std::vector<TexView>& base_views,
                                           const FaceViews& face_views,
                                           const std::vector<std::vector<BandView>>& band_views,
                                           const std::vector<BandPalette>& palettes,
                                           int page_count, int texture_size,
                                           const BakeOptions& options);

/// The estimated resident bytes of one band's decoded views, so a caller can
/// check the plan against the memory budget before decoding. `view_count` is the
/// number of enabled cameras and `pixels` the full-resolution pixel count of one
/// photograph. The estimate includes the transient raw multiband decode buffer
/// of the largest view (up to 4 samples of 2 bytes per pixel), which is resident
/// while a band plane is extracted, on top of the per-view band planes.
std::uint64_t band_group_bytes(std::size_t view_count, std::uint64_t pixels);

}  // namespace alphashape::texturing
