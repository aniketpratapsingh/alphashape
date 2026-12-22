#pragma once

// Texture baking: turn a mesh with texture coordinates plus a set of views into
// one RGB texture page.
//
// The input is the mesh's uv layout (uvs / uv_faces, produced by the atlas
// packer) and the per-face view assignment (from select_face_views). For every
// texel inside a chart the baker finds the covering face, interpolates the
// surface point, projects it into the chosen view, samples the photograph and
// writes the colour.
//
// This header declares the interface only. bake_texture() is a stub until the
// bake_texture() is a stub until the texturing implementation lands.

#include <array>
#include <string>
#include <vector>

#include "image/image.hpp"
#include "model/mesh/mesh.hpp"

#include "common/algorithm/texture/face_views.hpp"

namespace alphashape::texturing {

/// How colours from several views are combined on a texel.
enum class BlendingMode {
    /// Take the colour from each face's single best view; no cross-face
    /// blending, so chart seams can show. Fastest.
    Mosaic,
    /// Average the samples from every visible view, weighted by view angle.
    Average,
    /// Best view per face, exactly like Mosaic, but with colour correction
    /// forced OFF: the per-view gains stay at 1, so the page carries the raw
    /// photograph colour. On the same inputs the output is byte-identical to
    /// Mosaic with color_correction = false, and an explicit color_correction =
    /// true is ignored. Use it to exercise the atlas / sampling path without
    /// paying for the gain solve.
    /// (An earlier revision skipped every texel here and baked a flat black
    /// page; that was a bug -- see colour_texels() in bake.cpp.)
    Disabled,
    /// Multi-band blend of every visible view: each texel mixes the views'
    /// samples with weights  cos^2 * border taper, band by band over a Laplacian
    /// pyramid (Burt and Adelson), so low frequencies change over a long
    /// distance and fine detail over a short one. Hides exposure seams.
    Natural,
    /// Channel-wise minimum over the visible views' samples.
    Min,
    /// Channel-wise maximum over the visible views' samples.
    Max,
};

/// Parse a baking mode from its lower-case name: "mosaic", "average",
/// "disabled", "natural", "min" or "max". Throws ValueError on any other text. Throws
/// Error("parse_blending_mode: not implemented") until implemented.
BlendingMode parse_blending_mode(const std::string& text);

/// The lower-case name of `mode`, the inverse of parse_blending_mode.
/// Throws Error("to_string: not implemented") until implemented.
std::string to_string(BlendingMode mode);

/// Parameters for the baking pass.
struct BakeOptions {
    /// How multiple views combine on a texel.
    BlendingMode blending = BlendingMode::Mosaic;
    /// Fill texels that no view covers (self-occluded or seen by no camera)
    /// from the surrounding covered texels.
    bool fill_holes = true;
    /// Level each view's overall gain before mixing, so seams between views do
    /// not show as brightness steps.
    bool color_correction = true;
    /// Gutter width, in pixels, filled outward beyond each chart's border so
    /// bilinear filtering at the seam does not pull in an uncovered texel.
    int dilation_px = 4;
    /// Supersample each texel 2x2 (taps at 0.25 / 0.75 of the texel) when its
    /// footprint covers more than one source pixel. Off by default.
    bool anti_aliasing = false;
    /// Unsharp-mask strength in [0, 1] applied once to the finished page
    /// (sigma 1 px, amount = sharpening * 0.5). 0 = off.
    float sharpening = 0.0F;
    /// Estimate a per-view, per-channel gain AND offset by RANSAC over samples
    /// of the same surface points in neighbouring views (see radiometry.hpp),
    /// and use it instead of the gain-only solve. Needs color_correction on.
    /// Off by default; CPU path only.
    bool calibrate_colors = false;
    /// Inlier band of that estimate, as a fraction of the 0..255 range.
    float brightness_tolerance = 0.1F;
    /// Drop, at each texel, the views that disagree with the majority of the
    /// views seeing it (a moving object appears in one photograph only). See
    /// ghosting.hpp. Off by default; needs three or more views on a texel to act.
    bool remove_ghosts = false;
    /// Fused deviation (fraction of full scale) above which a view is a ghost.
    float ghost_threshold = 0.25F;
    /// Drop a view at texels where its photograph is out of focus (see
    /// focus_filter.hpp), as long as another view remains. Off by default.
    bool out_of_focus_filter = false;
};

/// One view's colour correction: corrected = gain * value + offset (0..255).
struct ViewLevel {
    std::array<double, 3> gain = {1.0, 1.0, 1.0};
    std::array<double, 3> offset = {0.0, 0.0, 0.0};
};

/// The per-view affine levels the calibrate_colors bake would use, one per entry
/// of `views`. Views that share no usable samples with another keep the identity.
std::vector<ViewLevel> estimate_view_levels(const Mesh& mesh, const std::vector<TexView>& views,
                                            const FaceViews& face_views, double tolerance);

/// Bake one RGB texture page of `texture_size` x `texture_size` pixels for a
/// mesh with uvs / uv_faces, sampling from `views` according to `face_views`.
/// Throws Error("bake_texture: not implemented") until implemented.
Image bake_texture(const Mesh& mesh, const std::vector<TexView>& views,
                   const FaceViews& face_views, int texture_size, const BakeOptions& options);

}  // namespace alphashape::texturing
