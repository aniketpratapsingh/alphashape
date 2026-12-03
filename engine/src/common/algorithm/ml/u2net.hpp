#pragma once

/// @file u2net.hpp
/// @brief U2-Net saliency: preprocessing, inference and post-processing (WP-15.8).
///
/// Qin et al., "U2-Net: Going Deeper with Nested U-Structure for Salient Object
/// Detection", Pattern Recognition 106 (2020). The network itself is an ONNX
/// model run through OnnxSession; this file is everything around it:
///
///   photo (8-bit RGB) -> float in [0,1] -> bilinear resize to the model input
///   (half-pixel centres) -> per-channel ImageNet mean/std -> NCHW tensor
///   model output [1,1,H,W] -> sigmoid if (and only if) a value lies outside
///   [0,1] -> bilinear resize back to the photo size -> saliency in [0,1].
///
/// The pure steps are exposed so they can be tested without a model.

#include <vector>

#include "common/algorithm/ml/onnx_session.hpp"
#include "image/image.hpp"

namespace alphashape::ml {

/// Input size used when the model declares a dynamic height or width.
constexpr int kU2NetDefaultSize = 320;

/// Bilinear resize of one row-major float plane with half-pixel centres
/// (destination pixel d samples source coordinate (d + 0.5) * src/dst - 0.5,
/// clamped to the plane). Throws ValueError for a non-positive size or a source
/// that does not hold sw * sh values.
std::vector<float> resize_plane_bilinear(const std::vector<float>& src, int src_width,
                                         int src_height, int dst_width, int dst_height);

/// The model input for `rgb` (1 or 3 channels; one channel is replicated): a
/// 3 * height * width float tensor in NCHW order, resized to width x height and
/// normalised with mean {0.485, 0.456, 0.406} and std {0.229, 0.224, 0.225}.
std::vector<float> u2net_preprocess(const Image& rgb, int width, int height);

/// Turns the model's saliency map (model_width x model_height) into a map of
/// width x height values in [0,1]. When any value lies outside [0,1] the map is
/// taken to be logits and a sigmoid is applied once to every value (reported
/// through `applied_sigmoid` when it is not null, and logged).
std::vector<float> u2net_postprocess(const std::vector<float>& raw, int model_width,
                                     int model_height, int width, int height,
                                     bool* applied_sigmoid = nullptr);

/// Saliency of `rgb` at its own resolution, row-major, width * height values in
/// [0,1]. The model's input size is read from the session (a dynamic dimension
/// becomes kU2NetDefaultSize); the first output is the saliency map. `threads`
/// is the intra-op thread count the session was created with (see
/// OnnxSession::create_from_memory) and is accepted for interface symmetry.
/// Throws ValueError for an empty image, an unsupported channel count, or a
/// model whose input or output does not have the expected layout.
std::vector<float> saliency(const Image& rgb, OnnxSession& session, int threads);

}  // namespace alphashape::ml
