#include "common/algorithm/mesh/volume_sweep.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"
#include "common/algorithm/mesh/histogram_ray.hpp"
#include "common/algorithm/mesh/tv_fusion.hpp"
#include "common/algorithm/mesh/volume_halo_cache.hpp"

namespace alphashape::meshing {
namespace {

// Field slots inside the state words that follow the histogram.
constexpr int kU = 0;
constexpr int kUbar = 1;
constexpr int kP = 2;      // 3 components
constexpr int kW = 5;      // 3 components (TGV)
constexpr int kWbar = 8;   // 3 components (TGV)
constexpr int kQ = 11;     // 6 components (TGV): q00 q11 q22 q01 q02 q12

// Halo plane components: p (0..2), then q (3..8).
constexpr int kHaloP = 0;
constexpr int kHaloQ = 3;

std::size_t sz(int v) { return static_cast<std::size_t>(v); }

float word_to_float(std::uint32_t w) {
    float f = 0.0F;
    std::memcpy(&f, &w, 4);
    return f;
}

std::uint32_t float_to_word(float f) {
    std::uint32_t w = 0;
    std::memcpy(&w, &f, 4);
    return w;
}

BrickLayout layout_of(SweepFunctional functional) {
    return functional == SweepFunctional::TGV ? BrickLayout::HistogramTgv
                                              : BrickLayout::HistogramTv;
}

int fields_of(SweepFunctional functional) {
    return functional == SweepFunctional::TGV ? kSweepTgvFields : kSweepTvFields;
}

std::vector<double> bin_centres() {
    std::vector<double> centres(sz(kHistogramBins));
    for (int k = 0; k < kHistogramBins; ++k) {
        centres[sz(k)] = detail::histogram_bin_centre(k, kHistogramBins);
    }
    return centres;
}

/// The normalised histogram of one voxel: weights[k] = count_k / total, the same
/// double arithmetic as tv_l1_fusion_setup. Returns false (weights zero) for an
/// unmeasured voxel.
bool normalised_histogram(const std::uint32_t* counts, double* weights) {
    std::uint64_t total = 0U;
    for (int k = 0; k < kHistogramBins; ++k) {
        total += static_cast<std::uint64_t>(counts[k]);
    }
    if (total == 0U) {
        for (int k = 0; k < kHistogramBins; ++k) {
            weights[k] = 0.0;
        }
        return false;
    }
    const double inverse = 1.0 / static_cast<double>(total);
    for (int k = 0; k < kHistogramBins; ++k) {
        weights[k] = static_cast<double>(counts[k]) * inverse;
    }
    return true;
}

/// The occupancy of one level as a flat byte per brick, z-major.
std::vector<std::uint8_t> brick_flags(const OutOfCoreVolume& volume, int level) {
    const VolumeDims bc = volume.brick_count(level);
    std::vector<std::uint8_t> flags(bc.total(), 0U);
    for (int bz = 0; bz < bc.z; ++bz) {
        for (int by = 0; by < bc.y; ++by) {
            for (int bx = 0; bx < bc.x; ++bx) {
                flags[volume.brick_linear(level, bx, by, bz)] =
                    volume.brick_active(level, bx, by, bz) ? 1U : 0U;
            }
        }
    }
    return flags;
}

int log2_of(int edge) {
    int shift = 0;
    while ((1 << shift) < edge) {
        ++shift;
    }
    return shift;
}

}  // namespace

double standard_sweep_step(SweepFunctional functional) {
    // Chambolle-Pock converges when tau * sigma * |K|^2 < 1. For TV, K is the 3D
    // forward-difference gradient, |K|^2 <= 12, so 1/sqrt(12) is the boundary.
    // For TGV-2, K(u, w) = (grad u - w, E w): |grad|^2 <= 12, |E|^2 <= 12 (each
    // entry of E is a combination of forward differences, each of norm <= 2),
    // and the -I coupling adds at most 1 to the norm, so |K| <= sqrt(12) + 1 and
    // |K|^2 < 19.93. At the Nyquist frequency the stacked operator reaches 16,
    // above 12: tau = sigma = 1/sqrt(12) would break the condition, so TGV uses
    // 1/sqrt(20).
    return functional == SweepFunctional::TGV ? 1.0 / std::sqrt(20.0) : 1.0 / std::sqrt(12.0);
}

OutOfCoreVolume make_sweep_volume(const OutOfCoreVolume& histogram, int level,
                                  SweepFunctional functional, ScratchDir& scratch,
                                  core::MemoryBudget& budget, float unmeasured) {
    if (histogram.spec().layout != BrickLayout::Histogram) {
        throw ValueError("make_sweep_volume: the source must be a Histogram volume");
    }
    VolumeSpec spec = histogram.spec();
    spec.layout = layout_of(functional);
    OutOfCoreVolume target = OutOfCoreVolume::create(spec, scratch, budget);
    const int channels = target.channels();
    const std::vector<double> centres = bin_centres();
    histogram.foreach_brick(level, [&](const BlockInfo& info) {
        const std::vector<std::uint32_t> counts = histogram.read_counts(
            level, info.x0, info.y0, info.z0, info.nx, info.ny, info.nz);
        const std::size_t voxels = sz(info.nx) * sz(info.ny) * sz(info.nz);
        std::vector<std::uint32_t> words(voxels * sz(channels), 0U);
        for (std::size_t v = 0; v < voxels; ++v) {
            const std::uint32_t* c = &counts[v * sz(kHistogramChannels)];
            std::uint32_t* out = &words[v * sz(channels)];
            std::memcpy(out, c, sz(kHistogramChannels) * 4U);
            std::uint64_t total = 0U;
            for (int k = 0; k < kHistogramBins; ++k) {
                total += static_cast<std::uint64_t>(c[k]);
            }
            float u = unmeasured;
            if (total != 0U) {
                // The weighted median bin centre: the first bin whose running
                // count reaches half the total.
                std::uint64_t cumulative = 0U;
                for (int k = 0; k < kHistogramBins; ++k) {
                    cumulative += static_cast<std::uint64_t>(c[k]);
                    if (cumulative * 2U >= total) {
                        u = static_cast<float>(centres[sz(k)]);
                        break;
                    }
                }
            }
            out[kHistogramChannels + kU] = float_to_word(u);
            out[kHistogramChannels + kUbar] = float_to_word(u);
        }
        target.write_words(level, info.x0, info.y0, info.z0, info.nx, info.ny, info.nz, 0,
                           channels, words);
    });
    return target;
}

void run_sweeps(OutOfCoreVolume& volume, int level, SweepFunctional functional, int iterations,
                double lambda, const SweepOptions& options, const Progress& progress) {
    if (iterations < 0) {
        throw ValueError("run_sweeps: iterations must be non-negative");
    }
    const double step = standard_sweep_step(functional);
    for (int i = 0; i < iterations; ++i) {
        if (progress.is_cancelled()) {
            throw CancelledError("run_sweeps: cancelled");
        }
        volume.sweep(level, functional, lambda, step, step, 1.0, options);
        progress.update("volume sweeps", static_cast<double>(i + 1) / std::max(1, iterations));
    }
}

std::vector<float> read_sweep_field(const OutOfCoreVolume& volume, int level) {
    if (volume.spec().layout != BrickLayout::HistogramTv &&
        volume.spec().layout != BrickLayout::HistogramTgv) {
        throw ValueError("read_sweep_field: the volume holds no solver state");
    }
    const GridSpec grid = volume.grid(level);
    std::vector<float> field(grid.size(), 0.0F);
    volume.foreach_brick(level, [&](const BlockInfo& info) {
        const std::vector<std::uint32_t> words = volume.read_words(
            level, info.x0, info.y0, info.z0, info.nx, info.ny, info.nz,
            kHistogramChannels + kU, 1);
        for (int z = 0; z < info.nz; ++z) {
            for (int y = 0; y < info.ny; ++y) {
                for (int x = 0; x < info.nx; ++x) {
                    field[grid.index(info.x0 + x, info.y0 + y, info.z0 + z)] = word_to_float(
                        words[(sz(z) * sz(info.ny) + sz(y)) * sz(info.nx) + sz(x)]);
                }
            }
        }
    });
    return field;
}

double sweep_tv_energy(const OutOfCoreVolume& volume, int level, double lambda) {
    const std::vector<float> field = read_sweep_field(volume, level);
    const GridSpec grid = volume.grid(level);
    const std::vector<std::uint8_t> flags = brick_flags(volume, level);
    const VolumeDims bc = volume.brick_count(level);
    const int shift = log2_of(volume.brick_edge());
    const auto active = [&](int x, int y, int z) {
        return flags[(sz(z >> shift) * sz(bc.y) + sz(y >> shift)) * sz(bc.x) + sz(x >> shift)] !=
               0U;
    };
    const std::vector<double> centres = bin_centres();
    double variation = 0.0;
    double data = 0.0;
    volume.foreach_brick(level, [&](const BlockInfo& info) {
        const std::vector<std::uint32_t> counts = volume.read_words(
            level, info.x0, info.y0, info.z0, info.nx, info.ny, info.nz, 0, kHistogramChannels);
        for (int z = 0; z < info.nz; ++z) {
            for (int y = 0; y < info.ny; ++y) {
                for (int x = 0; x < info.nx; ++x) {
                    const int gx = info.x0 + x;
                    const int gy = info.y0 + y;
                    const int gz = info.z0 + z;
                    const std::size_t index = grid.index(gx, gy, gz);
                    const double here = static_cast<double>(field[index]);
                    const double dx = (gx + 1 < grid.nx && active(gx + 1, gy, gz))
                                          ? static_cast<double>(field[index + 1U]) - here
                                          : 0.0;
                    const double dy = (gy + 1 < grid.ny && active(gx, gy + 1, gz))
                                          ? static_cast<double>(field[index + sz(grid.nx)]) - here
                                          : 0.0;
                    const double dz = (gz + 1 < grid.nz && active(gx, gy, gz + 1))
                                          ? static_cast<double>(field[index + sz(grid.nx) *
                                                                                   sz(grid.ny)]) -
                                                here
                                          : 0.0;
                    variation += std::sqrt(dx * dx + dy * dy + dz * dz);
                    double weights[kHistogramBins];
                    const std::size_t voxel = (sz(z) * sz(info.ny) + sz(y)) * sz(info.nx) + sz(x);
                    if (normalised_histogram(&counts[voxel * sz(kHistogramChannels)], weights)) {
                        for (int k = 0; k < kHistogramBins; ++k) {
                            data += weights[k] * std::abs(here - centres[sz(k)]);
                        }
                    }
                }
            }
        }
    });
    return variation + lambda * data;
}

void OutOfCoreVolume::sweep(int level, SweepFunctional functional, double lambda, double tau,
                            double sigma, double theta, const SweepOptions& options) {
    const bool second = functional == SweepFunctional::TGV;
    if (spec().layout != layout_of(functional)) {
        throw ValueError(second ? "OutOfCoreVolume::sweep: TGV needs the HistogramTgv layout"
                                : "OutOfCoreVolume::sweep: TV needs the HistogramTv layout");
    }
    if (!(lambda > 0.0) || !(tau > 0.0) || !(sigma > 0.0) || !(theta >= 0.0)) {
        throw ValueError("OutOfCoreVolume::sweep: lambda, tau and sigma must be positive and "
                         "theta non-negative");
    }
    if (options.bands < 1 || !(options.alpha1 > 0.0) || !(options.alpha0 > 0.0)) {
        throw ValueError("OutOfCoreVolume::sweep: bands and the TGV radii must be positive");
    }

    const GridSpec lattice = this->grid(level);
    const int nx = lattice.nx;
    const int ny = lattice.ny;
    const int nz = lattice.nz;
    const std::size_t nxy = sz(nx) * sz(ny);
    const int edge = brick_edge();
    const int shift = log2_of(edge);
    const VolumeDims bc = brick_count(level);
    const int fields = fields_of(functional);
    const int hist = kHistogramChannels;
    const int words_per_voxel = channels();
    const std::vector<std::uint8_t> flags = brick_flags(*this, level);
    const auto active = [&](int x, int y, int z) {
        return flags[(sz(z >> shift) * sz(bc.y) + sz(y >> shift)) * sz(bc.x) + sz(x >> shift)] !=
               0U;
    };
    const std::vector<double> centres = bin_centres();

    // Slab height. One slab holds `fields + histogram` words per voxel for its
    // planes plus one read-ahead plane; keep that below a third of the budget.
    core::MemoryBudget& budget = memory_budget();
    const std::uint64_t plane_bytes = static_cast<std::uint64_t>(nxy) *
                                      static_cast<std::uint64_t>(fields + hist) * 4U;
    int bands = options.bands;
    if (budget.limit() > 0) {
        const std::uint64_t planes = (budget.limit() / 3U) / std::max<std::uint64_t>(1U, plane_bytes);
        const int fit = planes > 1U ? static_cast<int>((planes - 1U) / static_cast<std::uint64_t>(edge))
                                    : 0;
        bands = std::max(1, std::min(bands, fit));
    }

    const float sigma_f = static_cast<float>(sigma);
    const float tau_f = static_cast<float>(tau);
    const float alpha1_f = second ? static_cast<float>(options.alpha1) : 1.0F;
    const float alpha0_f = static_cast<float>(options.alpha0);
    const double data_weight = tau * lambda;
    const int halo_components = second ? 9 : 3;
    VolumeHaloCache halo(nx, ny, halo_components);
    VolumeHaloCache next_halo(nx, ny, halo_components);

    for (int bz0 = 0; bz0 < bc.z; bz0 += bands) {
        const int bz1 = std::min(bz0 + bands, bc.z);
        bool any = false;
        for (int bz = bz0; bz < bz1 && !any; ++bz) {
            for (int by = 0; by < bc.y && !any; ++by) {
                for (int bx = 0; bx < bc.x; ++bx) {
                    if (flags[(sz(bz) * sz(bc.y) + sz(by)) * sz(bc.x) + sz(bx)] != 0U) {
                        any = true;
                        break;
                    }
                }
            }
        }
        if (!any) {
            halo.clear();
            continue;
        }
        const int za = bz0 * edge;
        const int zb = std::min(bz1 * edge, nz);
        const int slab = zb - za;
        const bool has_upper = zb < nz;
        const int planes = slab + (has_upper ? 1 : 0);
        const std::size_t field_stride = sz(planes) * nxy;

        const std::uint64_t workspace_bytes =
            static_cast<std::uint64_t>(sz(planes) * nxy) * static_cast<std::uint64_t>(fields) * 4U +
            static_cast<std::uint64_t>(sz(slab) * nxy) * static_cast<std::uint64_t>(hist) * 4U;
        core::BudgetPermit permit = budget.reserve(workspace_bytes, {}, std::chrono::seconds(30));
        std::vector<float> ws(field_stride * sz(fields), 0.0F);
        std::vector<std::uint32_t> counts(sz(slab) * nxy * sz(hist), 0U);
        const auto field = [&](int f) { return ws.data() + sz(f) * field_stride; };

        // ---- load the slab (and the read-ahead plane) --------------------------
        for (int bz = bz0; bz < bz1; ++bz) {
            for (int by = 0; by < bc.y; ++by) {
                for (int bx = 0; bx < bc.x; ++bx) {
                    if (flags[(sz(bz) * sz(bc.y) + sz(by)) * sz(bc.x) + sz(bx)] == 0U) {
                        continue;
                    }
                    const int x0 = bx * edge;
                    const int y0 = by * edge;
                    const int z0 = bz * edge;
                    const int bnx = std::min(edge, nx - x0);
                    const int bny = std::min(edge, ny - y0);
                    const int bnz = std::min(edge, nz - z0);
                    const std::vector<std::uint32_t> words =
                        read_words(level, x0, y0, z0, bnx, bny, bnz, 0, words_per_voxel);
                    for (int z = 0; z < bnz; ++z) {
                        for (int y = 0; y < bny; ++y) {
                            for (int x = 0; x < bnx; ++x) {
                                const std::uint32_t* w =
                                    &words[((sz(z) * sz(bny) + sz(y)) * sz(bnx) + sz(x)) *
                                           sz(words_per_voxel)];
                                const std::size_t at = (sz(z0 + z - za) * sz(ny) + sz(y0 + y)) *
                                                           sz(nx) +
                                                       sz(x0 + x);
                                std::memcpy(&counts[at * sz(hist)], w, sz(hist) * 4U);
                                for (int f = 0; f < fields; ++f) {
                                    ws[sz(f) * field_stride + at] = word_to_float(w[hist + f]);
                                }
                            }
                        }
                    }
                }
            }
        }
        if (has_upper) {
            for (int by = 0; by < bc.y; ++by) {
                for (int bx = 0; bx < bc.x; ++bx) {
                    if (flags[(sz(bz1) * sz(bc.y) + sz(by)) * sz(bc.x) + sz(bx)] == 0U) {
                        continue;
                    }
                    const int x0 = bx * edge;
                    const int y0 = by * edge;
                    const int bnx = std::min(edge, nx - x0);
                    const int bny = std::min(edge, ny - y0);
                    const std::vector<std::uint32_t> words =
                        read_words(level, x0, y0, zb, bnx, bny, 1, hist, fields);
                    for (int y = 0; y < bny; ++y) {
                        for (int x = 0; x < bnx; ++x) {
                            const std::uint32_t* w = &words[(sz(y) * sz(bnx) + sz(x)) * sz(fields)];
                            const std::size_t at = sz(slab) * nxy + sz(y0 + y) * sz(nx) + sz(x0 + x);
                            for (int f = 0; f < fields; ++f) {
                                ws[sz(f) * field_stride + at] = word_to_float(w[f]);
                            }
                        }
                    }
                }
            }
        }

        float* const u = field(kU);
        float* const ubar = field(kUbar);
        float* const px = field(kP);
        float* const py = field(kP + 1);
        float* const pz = field(kP + 2);

        // ---- dual step: p <- P(p + sigma * (grad ubar - wbar)), q <- P(q + sigma * E wbar)
        for (int zl = 0; zl < slab; ++zl) {
            const int z = za + zl;
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (int y = 0; y < ny; ++y) {
                for (int x = 0; x < nx; ++x) {
                    if (!active(x, y, z)) {
                        continue;
                    }
                    const std::size_t index = sz(zl) * nxy + sz(y) * sz(nx) + sz(x);
                    const bool fx = x + 1 < nx && active(x + 1, y, z);
                    const bool fy = y + 1 < ny && active(x, y + 1, z);
                    const bool fz = z + 1 < nz && active(x, y, z + 1);
                    const float here = ubar[index];
                    const float gx = fx ? ubar[index + 1U] - here : 0.0F;
                    const float gy = fy ? ubar[index + sz(nx)] - here : 0.0F;
                    const float gz = fz ? ubar[index + nxy] - here : 0.0F;
                    float ax = 0.0F;
                    float ay = 0.0F;
                    float az = 0.0F;
                    if (second) {
                        const float* wb0 = field(kWbar);
                        const float* wb1 = field(kWbar + 1);
                        const float* wb2 = field(kWbar + 2);
                        ax = px[index] + sigma_f * (gx - wb0[index]);
                        ay = py[index] + sigma_f * (gy - wb1[index]);
                        az = pz[index] + sigma_f * (gz - wb2[index]);
                    } else {
                        ax = px[index] + sigma_f * gx;
                        ay = py[index] + sigma_f * gy;
                        az = pz[index] + sigma_f * gz;
                    }
                    const float norm = std::sqrt(ax * ax + ay * ay + az * az);
                    if (norm > alpha1_f) {
                        const float inverse = alpha1_f / norm;
                        ax *= inverse;
                        ay *= inverse;
                        az *= inverse;
                    }
                    px[index] = ax;
                    py[index] = ay;
                    pz[index] = az;

                    if (second) {
                        // E(wbar): diagonal D_i w_i, off-diagonal (D_i w_j + D_j w_i) / 2.
                        const auto dx = [&](int f) {
                            return fx ? field(f)[index + 1U] - field(f)[index] : 0.0F;
                        };
                        const auto dy = [&](int f) {
                            return fy ? field(f)[index + sz(nx)] - field(f)[index] : 0.0F;
                        };
                        const auto dz = [&](int f) {
                            return fz ? field(f)[index + nxy] - field(f)[index] : 0.0F;
                        };
                        const float e[6] = {dx(kWbar),
                                            dy(kWbar + 1),
                                            dz(kWbar + 2),
                                            0.5F * (dy(kWbar) + dx(kWbar + 1)),
                                            0.5F * (dz(kWbar) + dx(kWbar + 2)),
                                            0.5F * (dz(kWbar + 1) + dy(kWbar + 2))};
                        float q[6];
                        for (int k = 0; k < 6; ++k) {
                            q[k] = field(kQ + k)[index] + sigma_f * e[k];
                        }
                        const float qnorm =
                            std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] +
                                      2.0F * (q[3] * q[3] + q[4] * q[4] + q[5] * q[5]));
                        if (qnorm > alpha0_f) {
                            const float scale = alpha0_f / qnorm;
                            for (float& value : q) {
                                value *= scale;
                            }
                        }
                        for (int k = 0; k < 6; ++k) {
                            field(kQ + k)[index] = q[k];
                        }
                    }
                }
            }
        }

        // Keep the new dual planes of the slab's last layer for the next slab.
        next_halo.clear();
        for (int c = 0; c < 3; ++c) {
            std::memcpy(next_halo.plane(kHaloP + c), field(kP + c) + sz(slab - 1) * nxy,
                        nxy * sizeof(float));
        }
        if (second) {
            for (int c = 0; c < 6; ++c) {
                std::memcpy(next_halo.plane(kHaloQ + c), field(kQ + c) + sz(slab - 1) * nxy,
                            nxy * sizeof(float));
            }
        }
        next_halo.mark_valid();

        // ---- primal step -------------------------------------------------------
        for (int zl = 0; zl < slab; ++zl) {
            const int z = za + zl;
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (int y = 0; y < ny; ++y) {
                for (int x = 0; x < nx; ++x) {
                    if (!active(x, y, z)) {
                        continue;
                    }
                    const std::size_t plane_at = sz(y) * sz(nx) + sz(x);
                    const std::size_t index = sz(zl) * nxy + plane_at;
                    // The value of a dual component one plane below, from this
                    // slab or from the halo of the previous one.
                    const auto below = [&](int f, int halo_component) {
                        if (zl > 0) {
                            return field(f)[index - nxy];
                        }
                        return halo.valid() ? halo.plane(halo_component)[plane_at] : 0.0F;
                    };
                    double divergence = static_cast<double>(px[index]) -
                                        (x > 0 ? static_cast<double>(px[index - 1U]) : 0.0);
                    divergence += static_cast<double>(py[index]) -
                                  (y > 0 ? static_cast<double>(py[index - sz(nx)]) : 0.0);
                    divergence += static_cast<double>(pz[index]) -
                                  static_cast<double>(below(kP + 2, kHaloP + 2));

                    const float u_old = u[index];
                    const double base = static_cast<double>(u_old) + tau * divergence;
                    double weights[kHistogramBins];
                    normalised_histogram(&counts[(sz(zl) * nxy + plane_at) * sz(hist)], weights);
                    const float updated =
                        static_cast<float>(detail::tv_l1_prox(base, data_weight, weights, centres));
                    if (theta == 1.0) {
                        ubar[index] = static_cast<float>(2.0) * updated - u_old;
                    } else {
                        ubar[index] = static_cast<float>(1.0 + theta) * updated -
                                      static_cast<float>(theta) * u_old;
                    }
                    u[index] = updated;

                    if (second) {
                        const bool fx = x + 1 < nx && active(x + 1, y, z);
                        const bool fy = y + 1 < ny && active(x, y + 1, z);
                        const bool fz = z + 1 < nz && active(x, y, z + 1);
                        // Transpose of the forward difference along each axis:
                        // the value behind minus the value here, where the
                        // forward row exists.
                        const auto adj_x = [&](int f) {
                            return (x > 0 ? field(f)[index - 1U] : 0.0F) -
                                   (fx ? field(f)[index] : 0.0F);
                        };
                        const auto adj_y = [&](int f) {
                            return (y > 0 ? field(f)[index - sz(nx)] : 0.0F) -
                                   (fy ? field(f)[index] : 0.0F);
                        };
                        const auto adj_z = [&](int f, int halo_component) {
                            return below(f, halo_component) - (fz ? field(f)[index] : 0.0F);
                        };
                        const auto hq = [](int k) { return kHaloQ + k; };
                        // E^T q, component by component (q: 00 11 22 01 02 12).
                        const float t0 = adj_x(kQ) + adj_y(kQ + 3) + adj_z(kQ + 4, hq(4));
                        const float t1 = adj_y(kQ + 1) + adj_x(kQ + 3) + adj_z(kQ + 5, hq(5));
                        const float t2 = adj_z(kQ + 2, hq(2)) + adj_x(kQ + 4) + adj_y(kQ + 5);
                        const float t[3] = {t0, t1, t2};
                        for (int c = 0; c < 3; ++c) {
                            const float w_old = field(kW + c)[index];
                            const float w_new = w_old + tau_f * (field(kP + c)[index] - t[c]);
                            field(kWbar + c)[index] = static_cast<float>(1.0 + theta) * w_new -
                                                      static_cast<float>(theta) * w_old;
                            field(kW + c)[index] = w_new;
                        }
                    }
                }
            }
        }

        // ---- write the state back ----------------------------------------------
        for (int bz = bz0; bz < bz1; ++bz) {
            for (int by = 0; by < bc.y; ++by) {
                for (int bx = 0; bx < bc.x; ++bx) {
                    if (flags[(sz(bz) * sz(bc.y) + sz(by)) * sz(bc.x) + sz(bx)] == 0U) {
                        continue;
                    }
                    const int x0 = bx * edge;
                    const int y0 = by * edge;
                    const int z0 = bz * edge;
                    const int bnx = std::min(edge, nx - x0);
                    const int bny = std::min(edge, ny - y0);
                    const int bnz = std::min(edge, nz - z0);
                    std::vector<std::uint32_t> words(sz(bnx) * sz(bny) * sz(bnz) * sz(fields));
                    for (int z = 0; z < bnz; ++z) {
                        for (int y = 0; y < bny; ++y) {
                            for (int x = 0; x < bnx; ++x) {
                                std::uint32_t* w =
                                    &words[((sz(z) * sz(bny) + sz(y)) * sz(bnx) + sz(x)) *
                                           sz(fields)];
                                const std::size_t at = (sz(z0 + z - za) * sz(ny) + sz(y0 + y)) *
                                                           sz(nx) +
                                                       sz(x0 + x);
                                for (int f = 0; f < fields; ++f) {
                                    w[f] = float_to_word(ws[sz(f) * field_stride + at]);
                                }
                            }
                        }
                    }
                    write_words(level, x0, y0, z0, bnx, bny, bnz, hist, fields, words);
                }
            }
        }
        std::swap(halo, next_halo);
    }
}

}  // namespace alphashape::meshing
