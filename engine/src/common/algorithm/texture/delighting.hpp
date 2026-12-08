#pragma once

// Texture delighting: separate smooth shading and hard cast shadows from the
// diffuse pages so the texture approximates albedo.
//
// The pipeline works on one page at a time:
//   1. Shading. Every covered texel has a world-space surface normal. A
//      second-order spherical-harmonic model (nine terms, the irradiance basis
//      of Ramamoorthi and Hanrahan 2001) of luminance as a function of that
//      normal is fitted by iteratively re-weighted least squares: texels far
//      from the fitted shading (hard shadows, albedo outliers) lose weight, so
//      the fit follows the lit majority.
//   2. Division. The fitted shading, normalised to mean one, is divided out of
//      every colour channel.
//   3. Shadow candidates. A texel much darker than the corrected lit level is a
//      shadow candidate. A connected group of candidates is kept only when its
//      boundary does not follow a normal discontinuity (those steps are already
//      explained by shading), it is darker than its surround by a similar
//      factor in every channel (a shadow keeps chromaticity, a painted patch
//      does not) and it is large enough.
//   4. Matting. The kept groups are widened by a penumbra band. Inside the band
//      the log-image gradients are dropped and the texels are re-solved with a
//      Poisson equation (Perez et al. 2003) whose Dirichlet boundary is the lit
//      ring around the group; the shadow interior keeps its own gradients, so
//      texture detail survives while the level is pulled up to the lit level.
//   5. Blend. The result is mixed with the input by `strength`.
//
// Texels are processed in raster order from compact byte masks; no full-page
// float copy is made besides one log-domain solution buffer for the matting.

#include <cstdint>
#include <string>
#include <vector>

#include "common/tasks/task.hpp"
#include "image/image.hpp"
#include "model/mesh/mesh.hpp"

namespace alphashape {
namespace texturing {

struct DelightOptions {
    double strength = 0.5;        ///< 0 = unchanged, 1 = fully corrected
    int iterations = 30;          ///< shading re-weighting rounds and matting sweeps
    int penumbra_px = 3;          ///< band added around a shadow before matting
    double shadow_ratio = 0.75;   ///< a texel below this fraction of the lit level is a candidate
    int min_shadow_texels = 24;   ///< smaller candidate groups are left alone
};

/// World-space smooth normals of one page, encoded n * 0.5 + 0.5 (3 channels,
/// `width` x `height`). `covered` receives 1 for every texel a face reaches and
/// for texels within `gutter_px` of one (which take the nearest normal).
Image bake_world_normal_page(const Mesh& mesh, int page, int width, int height, int gutter_px,
                             std::vector<std::uint8_t>& covered);

/// Delight one diffuse page. `normals` is a world-space page from
/// bake_world_normal_page of the same size and `covered` its coverage mask.
/// Returns the corrected page; texels outside `covered` are copied. Throws
/// ValueError on a size mismatch or an option out of range.
Image remove_lighting_page(const Image& texture, const Image& normals,
                           const std::vector<std::uint8_t>& covered, const DelightOptions& options);

}  // namespace texturing

/// Delight the active model's diffuse texture pages in place.
///
/// The model needs a UV layout and a baked texture. The shading is fitted
/// against world-space normals that the task derives from the mesh itself, so
/// no stored normal map is required (a stored map is tangent-space and cannot
/// give a world direction on its own). Pages are replaced only after every page
/// succeeded; strength 0 leaves them untouched.
class RemoveLightingTask : public AbstractTask {
public:
    std::string name() const override { return "RemoveLighting"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
