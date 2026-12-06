#pragma once

/// @file smooth.hpp
/// @brief Implicit, cotangent-weighted mesh smoothing with an optional
/// feature-preserving (anisotropic) edge weighting.
///
/// One pass solves the implicit diffusion step of Desbrun, Meyer, Schroeder and
/// Barr, "Implicit fairing of irregular meshes using diffusion and curvature
/// flow" (SIGGRAPH 1999):
///
///     (D + mu * L) x_new = D x
///
/// where D is the diagonal of vertex areas (a third of each incident face),
/// L is the symmetric cotangent Laplacian (diag(sum of weights) - W) and
/// mu = strength * h^2 with h the mean edge length. The system is symmetric
/// positive definite, so the step is unconditionally stable for any strength,
/// and it is solved by Jacobi-preconditioned conjugate gradients. The weights
/// are rebuilt from the current positions before every pass.
///
/// Anisotropic mode scales each edge's weight by exp(-(theta / theta_c)^4),
/// where theta is the angle between the (lightly pre-filtered) normals at the
/// edge's endpoints: the turn of the surface across the edge, i.e. the normal
/// curvature integrated along it. Flat or gently curved regions and noise keep
/// full weight and are diffused; across a sharp crease the weight vanishes, so
/// creases and corners stay where they are (the idea of Hildebrandt and
/// Polthier, "Anisotropic filtering of non-linear surface features", 2004,
/// with the curvature tensor reduced to the edge-wise normal turn).
///
/// Boundary vertices (on an edge with one or three-plus faces) are held fixed.
/// A closed mesh has its enclosed volume restored after every pass (uniform
/// scale about the vertex centroid), which cancels the shrinkage inherent in
/// diffusion flows.

#include "model/mesh/mesh.hpp"

namespace alphashape {

struct SmoothOptions {
    /// Step size in units of h^2 per pass, 0 (no change) .. 1.
    double strength = 0.5;
    /// Number of implicit steps, 1 .. 20.
    int passes = 1;
    /// Weight edges by the normal turn across them so creases survive.
    bool anisotropic = true;
    /// Rescale a closed mesh back to its original volume after each pass.
    bool preserve_volume = true;
};

/// Normal-turn scale (radians) of the anisotropic weight exp(-(theta/c)^4).
inline constexpr double kSmoothFeatureAngle = 0.15;

/// Smooth `mesh` in place. Only vertex positions change: connectivity, uvs,
/// colours and confidence are untouched. Throws ValueError on an out-of-range
/// option or a face index outside the vertex array.
void smooth_mesh(Mesh& mesh, const SmoothOptions& options);

}  // namespace alphashape
