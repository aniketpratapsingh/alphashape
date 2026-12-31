#pragma once

// Difference-of-Gaussians scale-space keypoint detector.
//
// The classic scale-space detector: a Gaussian pyramid,
// DoG/LoG extremum localisation, and SIFT-style dominant orientation. This is
// our own implementation of the published method — Lowe, "Distinctive Image
// Features from Scale-Invariant Keypoints", IJCV 2004 — with the constants
// that paper recommends.

#include <vector>

#include "common/core/types.hpp"
#include "image/image.hpp"

namespace alphashape {

struct DogParams {
    int scales_per_octave = 3;           ///< Lowe 2004 §3.2: 3 gives the best repeatability
    float base_sigma = 1.6F;             ///< Lowe 2004 §3.3
    float assumed_blur = 0.5F;           ///< Lowe 2004 §3.3: blur already present in the input
    float contrast_threshold = 0.04F;    ///< on [0,1] intensities, divided by scales_per_octave
                                         ///< (Lowe's 0.03 for S=3, as in common implementations)
    float edge_ratio = 10.0F;            ///< Lowe 2004 §4.1: principal-curvature ratio r
    int max_octaves = 8;
    int border = 5;                      ///< pixels ignored at each octave's edge
    int refine_iterations = 5;           ///< Lowe 2004 §4: subpixel fit attempts
    int orientation_bins = 36;           ///< Lowe 2004 §5
    float orientation_peak_ratio = 0.8F; ///< Lowe 2004 §5: secondary peaks become keypoints
    /// Build the scale space on the GPU when one is usable. Off by default: the
    /// device result agrees with the CPU within float tolerance but is not
    /// bit-identical, so keypoints (and alignment) could differ between machines
    /// with and without a GPU. DetectFeatures turns it on with ALPHASHAPE_GPU_DOG=1.
    bool use_gpu = false;
};

/// The Gaussian and DoG pyramids. Built once per image and shared by the
/// detector and the descriptor, which samples the Gaussian levels.
struct ScaleSpace {
    int scales_per_octave = 3;
    float base_sigma = 1.6F;
    std::vector<std::vector<FloatImage>> gaussians;  ///< [octave][S + 3]
    std::vector<std::vector<FloatImage>> dogs;       ///< [octave][S + 2]

    int octaves() const { return static_cast<int>(gaussians.size()); }
};

/// One detection, with what the descriptor needs to find its patch again.
struct Detection {
    Keypoint keypoint;        ///< in input-image pixels; scale is sigma in input pixels
    float response = 0.0F;    ///< |DoG| at the refined extremum; used for ranking
    int octave = 0;
    int layer = 0;            ///< Gaussian level nearest the refined scale
    float octave_x = 0.0F;    ///< position in the octave's pixel grid
    float octave_y = 0.0F;
    float octave_sigma = 0.0F;
};

class DogDetector {
public:
    explicit DogDetector(DogParams params = {});

    const DogParams& params() const { return params_; }

    ScaleSpace build_scale_space(const FloatImage& luminance) const;

    /// Detections, unsorted. Deterministic for a given image.
    std::vector<Detection> detect(const ScaleSpace& scale_space) const;

private:
    /// The reference host build; also the device path's fallback.
    ScaleSpace build_scale_space_cpu(const FloatImage& luminance) const;

    DogParams params_;
};

/// Detections whose input-image position lies inside [x_min, x_max] x [y_min, y_max]
/// (the detector's keypoint convention), found without scanning the rest of the
/// image: each octave is cropped to the window plus a margin. The result is
/// expressed in full-image coordinates, so it can be described with `space`
/// directly. Orientation near the window edge can differ marginally from a
/// full-image detect().
std::vector<Detection> detect_in_window(const DogDetector& detector, const ScaleSpace& space,
                                        float x_min, float y_min, float x_max, float y_max);

/// Separable Gaussian blur with edge clamping. Exposed for tests and reuse.
/// Parallel over output rows; every pixel keeps its serial summation order, so
/// the result does not depend on the thread count.
FloatImage gaussian_blur(const FloatImage& image, float sigma);

/// Instruction-set tiers of the blur row kernels. Every tier returns the same
/// bits; the choice only changes speed.
enum class BlurIsa {
    Portable,  ///< plain loops, left to the compiler's vectoriser
    Avx2,      ///< x86-64 AVX2 (separate multiply and add, never fused)
};

/// Tiers this CPU can run, always starting with Portable.
std::vector<BlurIsa> gaussian_blur_available_isas();

/// The tier gaussian_blur() uses: the best available one unless capped.
BlurIsa gaussian_blur_active_isa();

/// Restrict dispatch to at most `isa`; returns the previous cap. Test hook,
/// not thread-safe against concurrent blurs.
BlurIsa gaussian_blur_set_isa_cap(BlurIsa isa);

/// gaussian_blur() on one specific tier (which must be available).
FloatImage gaussian_blur_isa(BlurIsa isa, const FloatImage& image, float sigma);

/// The normalised 1-D kernel gaussian_blur uses: 2 * radius + 1 weights with
/// radius = max(1, ceil(3 * sigma)). Shared with the device path so both sides
/// weight pixels with the very same floats.
std::vector<float> gaussian_kernel(float sigma);

/// Octaves the detector builds for an image of this size (0 when too small).
int dog_octave_count(int width, int height, const DogParams& params);

/// Blur applied to reach each Gaussian level of an octave: element 0 takes the
/// input (blur already present) to base_sigma, element i the incremental blur
/// from level i - 1 to level i. scales_per_octave + 3 entries.
std::vector<float> dog_level_sigmas(const DogParams& params);

/// Keeps every second pixel; how one octave's base is taken from the previous.
FloatImage dog_downsample_half(const FloatImage& image);

}  // namespace alphashape
