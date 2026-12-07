#include "common/algorithm/mesh/tgv_functional.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <Eigen/Core>

#include "base/utils/error.hpp"

namespace alphashape::meshing {

namespace {

/// Forward difference along one axis at flat index `index`, whose coordinate on
/// that axis is `c` (of `n`); zero on the last voxel.
inline double forward(const std::vector<float>& a, std::size_t index, int c, int n,
                      std::size_t stride) {
    return (c + 1 < n) ? static_cast<double>(a[index + stride]) - static_cast<double>(a[index])
                       : 0.0;
}

/// The exact adjoint of `forward` applied to the dual field `q`.
inline double adjoint(const std::vector<float>& q, std::size_t index, int c, int n,
                      std::size_t stride) {
    const double behind = (c > 0) ? static_cast<double>(q[index - stride]) : 0.0;
    const double here = (c + 1 < n) ? static_cast<double>(q[index]) : 0.0;
    return behind - here;
}

/// Indices into the six-component symmetric dual field of the symmetrised
/// gradient: xx, yy, zz, xy, xz, yz.
enum Sym { kXX = 0, kYY = 1, kZZ = 2, kXY = 3, kXZ = 4, kYZ = 5 };

struct Strides {
    std::size_t x = 1;
    std::size_t y = 0;
    std::size_t z = 0;
};

struct State {
    std::vector<float> u, ub;
    std::vector<float> v[3], vb[3];
    std::vector<float> p[3];
    std::vector<float> q[6];
};

/// Primal energy of the current iterate (serial, so the stopping decision and the
/// reported energy are independent of the thread count).
double energy_of(const GridSpec& grid, const Strides& s, const State& st,
                 const std::vector<float>& f, const std::vector<float>& w,
                 const FunctionalOptions& o) {
    const double alpha1 = o.lambda_tgv;
    const double alpha0 = o.lambda_tgv * o.alpha0_ratio;
    double data = 0.0;
    double reg = 0.0;
    for (int z = 0; z < grid.nz; ++z) {
        for (int y = 0; y < grid.ny; ++y) {
            for (int x = 0; x < grid.nx; ++x) {
                const std::size_t i = grid.index(x, y, z);
                const double d = static_cast<double>(st.u[i]) - static_cast<double>(f[i]);
                data += 0.5 * static_cast<double>(w[i]) * d * d;
                const double gx = forward(st.u, i, x, grid.nx, s.x);
                const double gy = forward(st.u, i, y, grid.ny, s.y);
                const double gz = forward(st.u, i, z, grid.nz, s.z);
                if (o.kind == FunctionalKind::Tikhonov) {
                    reg += 0.5 * o.lambda_tv * (gx * gx + gy * gy + gz * gz);
                } else if (o.kind == FunctionalKind::Tv) {
                    reg += o.lambda_tv * std::sqrt(gx * gx + gy * gy + gz * gz);
                } else {
                    const double rx = gx - static_cast<double>(st.v[0][i]);
                    const double ry = gy - static_cast<double>(st.v[1][i]);
                    const double rz = gz - static_cast<double>(st.v[2][i]);
                    reg += alpha1 * std::sqrt(rx * rx + ry * ry + rz * rz);
                    const double dxx = forward(st.v[0], i, x, grid.nx, s.x);
                    const double dyy = forward(st.v[1], i, y, grid.ny, s.y);
                    const double dzz = forward(st.v[2], i, z, grid.nz, s.z);
                    const double dxy = 0.5 * (forward(st.v[0], i, y, grid.ny, s.y) +
                                              forward(st.v[1], i, x, grid.nx, s.x));
                    const double dxz = 0.5 * (forward(st.v[0], i, z, grid.nz, s.z) +
                                              forward(st.v[2], i, x, grid.nx, s.x));
                    const double dyz = 0.5 * (forward(st.v[1], i, z, grid.nz, s.z) +
                                              forward(st.v[2], i, y, grid.ny, s.y));
                    reg += alpha0 * std::sqrt(dxx * dxx + dyy * dyy + dzz * dzz +
                                              2.0 * (dxy * dxy + dxz * dxz + dyz * dyz));
                }
            }
        }
    }
    return data + reg;
}

}  // namespace

FunctionalResult solve_functional(const GridSpec& grid, const std::vector<float>& f,
                                  const std::vector<float>& weights,
                                  const FunctionalOptions& options) {
    const std::size_t voxels = grid.size();
    if (voxels == 0 || f.size() != voxels) {
        throw ValueError("solve_functional: data must have one value per grid voxel");
    }
    if (!weights.empty() && weights.size() != voxels) {
        throw ValueError("solve_functional: weights must be empty or one per grid voxel");
    }
    if (!(options.lambda_data > 0.0) || !(options.lambda_tv > 0.0) ||
        !(options.lambda_tgv > 0.0) || !(options.alpha0_ratio > 0.0) ||
        !(options.sigma > 0.0) || !std::isfinite(options.lambda_data) ||
        !std::isfinite(options.lambda_tv) || !std::isfinite(options.lambda_tgv) ||
        !std::isfinite(options.alpha0_ratio) || !std::isfinite(options.sigma)) {
        throw ValueError("solve_functional: the functional weights must be positive and finite");
    }
    if (options.max_iterations < 0) {
        throw ValueError("solve_functional: max_iterations must be non-negative");
    }

    const bool tgv = options.kind == FunctionalKind::Tgv;
    const bool tikhonov = options.kind == FunctionalKind::Tikhonov;
    const double alpha1 = options.lambda_tgv;
    const double alpha0 = options.lambda_tgv * options.alpha0_ratio;
    const double alpha_tv = options.lambda_tv;

    // Data weights: lambda / sigma^2 per voxel, scaled by the caller's weights.
    std::vector<float> w(voxels);
    const double base_weight = options.lambda_data / (options.sigma * options.sigma);
    for (std::size_t i = 0; i < voxels; ++i) {
        const double scale = weights.empty() ? 1.0 : static_cast<double>(weights[i]);
        w[i] = static_cast<float>(base_weight * scale);
    }

    // Diagonal preconditioning (Pock & Chambolle 2011, alpha = 1): every step is
    // the reciprocal of the matching row / column sum of |K|.
    const double sigma_p = tgv ? 1.0 / 3.0 : 0.5;
    const double sigma_q = 0.5;
    const double tau_u = 1.0 / 6.0;
    const double tau_v = 1.0 / 7.0;

    Strides s;
    s.x = 1;
    s.y = static_cast<std::size_t>(grid.nx);
    s.z = s.y * static_cast<std::size_t>(grid.ny);

    State st;
    st.u = f;
    st.ub = f;
    for (auto& a : st.p) {
        a.assign(voxels, 0.0F);
    }
    if (tgv) {
        for (int k = 0; k < 3; ++k) {
            st.v[k].assign(voxels, 0.0F);
            st.vb[k].assign(voxels, 0.0F);
        }
        for (auto& a : st.q) {
            a.assign(voxels, 0.0F);
        }
    }

    FunctionalResult result;
    double previous_energy = energy_of(grid, s, st, f, w, options);
    double energy = previous_energy;

    for (int iteration = 0; iteration < options.max_iterations; ++iteration) {
        // (1) dual ascent on p (and q for Tgv) at the extrapolated primal point.
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (int z = 0; z < grid.nz; ++z) {
            for (int y = 0; y < grid.ny; ++y) {
                for (int x = 0; x < grid.nx; ++x) {
                    const std::size_t i = grid.index(x, y, z);
                    const double g[3] = {forward(st.ub, i, x, grid.nx, s.x),
                                         forward(st.ub, i, y, grid.ny, s.y),
                                         forward(st.ub, i, z, grid.nz, s.z)};
                    if (tikhonov) {
                        const double scale = 1.0 / (1.0 + sigma_p / alpha_tv);
                        for (int k = 0; k < 3; ++k) {
                            st.p[k][i] = static_cast<float>(
                                (static_cast<double>(st.p[k][i]) + sigma_p * g[k]) * scale);
                        }
                        continue;
                    }
                    double a[3];
                    for (int k = 0; k < 3; ++k) {
                        double residual = g[k];
                        if (tgv) {
                            residual -= static_cast<double>(st.vb[k][i]);
                        }
                        a[k] = static_cast<double>(st.p[k][i]) + sigma_p * residual;
                    }
                    const double radius = tgv ? alpha1 : alpha_tv;
                    const double norm = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
                    const double k_scale = norm > radius ? radius / norm : 1.0;
                    for (int k = 0; k < 3; ++k) {
                        st.p[k][i] = static_cast<float>(a[k] * k_scale);
                    }

                    if (tgv) {
                        const double e[6] = {
                            forward(st.vb[0], i, x, grid.nx, s.x),
                            forward(st.vb[1], i, y, grid.ny, s.y),
                            forward(st.vb[2], i, z, grid.nz, s.z),
                            0.5 * (forward(st.vb[0], i, y, grid.ny, s.y) +
                                   forward(st.vb[1], i, x, grid.nx, s.x)),
                            0.5 * (forward(st.vb[0], i, z, grid.nz, s.z) +
                                   forward(st.vb[2], i, x, grid.nx, s.x)),
                            0.5 * (forward(st.vb[1], i, z, grid.nz, s.z) +
                                   forward(st.vb[2], i, y, grid.ny, s.y))};
                        double qv[6];
                        for (int c = 0; c < 6; ++c) {
                            qv[c] = static_cast<double>(st.q[c][i]) + sigma_q * e[c];
                        }
                        const double qn =
                            std::sqrt(qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2] +
                                      2.0 * (qv[3] * qv[3] + qv[4] * qv[4] + qv[5] * qv[5]));
                        const double q_scale = qn > alpha0 ? alpha0 / qn : 1.0;
                        for (int c = 0; c < 6; ++c) {
                            st.q[c][i] = static_cast<float>(qv[c] * q_scale);
                        }
                    }
                }
            }
        }

        // (2) primal descent with the data prox, then extrapolation.
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (int z = 0; z < grid.nz; ++z) {
            for (int y = 0; y < grid.ny; ++y) {
                for (int x = 0; x < grid.nx; ++x) {
                    const std::size_t i = grid.index(x, y, z);
                    const double dt = adjoint(st.p[0], i, x, grid.nx, s.x) +
                                      adjoint(st.p[1], i, y, grid.ny, s.y) +
                                      adjoint(st.p[2], i, z, grid.nz, s.z);
                    const double tw = tau_u * static_cast<double>(w[i]);
                    const double old_u = static_cast<double>(st.u[i]);
                    const double updated =
                        ((old_u - tau_u * dt) + tw * static_cast<double>(f[i])) / (1.0 + tw);
                    st.ub[i] = static_cast<float>(2.0 * updated - old_u);
                    st.u[i] = static_cast<float>(updated);

                    if (tgv) {
                        const double adj[3] = {
                            adjoint(st.q[kXX], i, x, grid.nx, s.x) +
                                adjoint(st.q[kXY], i, y, grid.ny, s.y) +
                                adjoint(st.q[kXZ], i, z, grid.nz, s.z),
                            adjoint(st.q[kXY], i, x, grid.nx, s.x) +
                                adjoint(st.q[kYY], i, y, grid.ny, s.y) +
                                adjoint(st.q[kYZ], i, z, grid.nz, s.z),
                            adjoint(st.q[kXZ], i, x, grid.nx, s.x) +
                                adjoint(st.q[kYZ], i, y, grid.ny, s.y) +
                                adjoint(st.q[kZZ], i, z, grid.nz, s.z)};
                        for (int k = 0; k < 3; ++k) {
                            const double old_v = static_cast<double>(st.v[k][i]);
                            const double nv =
                                old_v + tau_v * (static_cast<double>(st.p[k][i]) - adj[k]);
                            st.vb[k][i] = static_cast<float>(2.0 * nv - old_v);
                            st.v[k][i] = static_cast<float>(nv);
                        }
                    }
                }
            }
        }

        result.iterations = iteration + 1;
        if ((iteration + 1) % 5 == 0) {
            energy = energy_of(grid, s, st, f, w, options);
            const double change = std::abs(previous_energy - energy);
            previous_energy = energy;
            if (change < options.tolerance * std::max(energy, 1e-12)) {
                break;
            }
        }
    }

    result.energy = energy_of(grid, s, st, f, w, options);
    result.field = std::move(st.u);
    return result;
}

VolumeResult functional_fusion(const std::vector<FusionView>& views,
                               const Eigen::Vector3d& bbox_min, const Eigen::Vector3d& bbox_max,
                               const TvFusionOptions& fusion, const FunctionalOptions& options) {
    detail::TvFusionSetup setup = detail::tv_l1_fusion_setup(views, bbox_min, bbox_max, fusion);

    // Observed voxels carry the median measurement at full weight; the
    // nearest-neighbour extension elsewhere keeps a small weight (ours) so the
    // regulariser smooths it without pulling the level set across the volume.
    std::vector<float> weights(setup.initial_field.size());
    for (std::size_t i = 0; i < weights.size(); ++i) {
        weights[i] = setup.observed[i] != 0U ? 1.0F : 0.05F;
    }
    const FunctionalResult solved =
        solve_functional(setup.grid, setup.initial_field, weights, options);

    VolumeResult result;
    result.field = VoxelGrid<float>(setup.grid, 0.0F);
    result.field.data = solved.field;
    result.iso = 0.0F;
    result.observed = std::move(setup.observed);
    return result;
}

}  // namespace alphashape::meshing
