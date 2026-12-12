#include "common/algorithm/mesh/brick_histogram.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <string>

#include "base/utils/error.hpp"
#include "common/algorithm/mesh/histogram_ray.hpp"

#if defined(ALPHASHAPE_HAVE_OPENMP)
#include <omp.h>
#endif

namespace alphashape::meshing {
namespace {

using detail::HistogramRaySample;

int thread_count() {
#if defined(ALPHASHAPE_HAVE_OPENMP)
    return std::max(1, omp_get_max_threads());
#else
    return 1;
#endif
}

int thread_index() {
#if defined(ALPHASHAPE_HAVE_OPENMP)
    return omp_get_thread_num();
#else
    return 0;
#endif
}

void check_map(const DepthMap& map, const BrickCamera& camera) {
    const std::size_t expected =
        static_cast<std::size_t>(map.width) * static_cast<std::size_t>(map.height);
    if (map.depths.size() != expected) {
        throw ValueError("brick histogram: depth map size does not match width * height");
    }
    if (camera.calibration.width != map.width || camera.calibration.height != map.height) {
        throw ValueError("brick histogram: calibration size does not match the depth map");
    }
}

/// Visit every valid pixel of rows [row0, row1) in parallel; `fn(samples)` gets
/// the ray samples of one pixel together with the thread that produced them.
template <typename Fn>
void march_rows(const DepthMap& map, const BrickCamera& camera, const GridSpec& grid,
                const BrickHistogramOptions& options, int row0, int row1, Fn&& fn) {
    const Eigen::Vector3d centre = -camera.R.transpose() * camera.t;
    const Eigen::Matrix3d world_from_camera = camera.R.transpose();
    const double truncation = options.truncation_voxels * grid.voxel;
    const double band = options.front_band * truncation;
    const double step = 0.5 * grid.voxel;
    const int stride = options.pixel_step;
    const int width = map.width;
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel
#endif
    {
        std::vector<HistogramRaySample> samples;
        const int tid = thread_index();
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp for schedule(dynamic, 8)
#endif
        for (int j = row0; j < row1; j += stride) {
            for (int i = 0; i < width; i += stride) {
                const double depth = static_cast<double>(
                    map.depths[static_cast<std::size_t>(j) * static_cast<std::size_t>(width) +
                               static_cast<std::size_t>(i)]);
                if (!(depth > 0.0)) {
                    continue;
                }
                const Eigen::Vector2d pixel(static_cast<double>(i) + 0.5,
                                            static_cast<double>(j) + 0.5);
                const Eigen::Vector3d direction =
                    world_from_camera * camera.calibration.unproject(pixel);
                detail::histogram_ray_samples(grid, centre, direction, depth, band,
                                              truncation, step, kHistogramBins, samples);
                fn(tid, samples);
            }
        }
    }
}

}  // namespace

BrickHistogramResult accumulate_brick_histograms(OutOfCoreVolume& volume,
                                                 const DepthMapReader& reader,
                                                 const std::vector<BrickCamera>& cameras_in,
                                                 const BrickHistogramOptions& options,
                                                 const Progress& progress) {
    if (volume.spec().layout != BrickLayout::Histogram) {
        throw ValueError("brick histogram: the volume must use the Histogram layout");
    }
    if (volume.active_brick_count(0) != 0U) {
        throw ValueError("brick histogram: the volume already has active bricks");
    }
    if (!(options.truncation_voxels > 0.0)) {
        throw ValueError("brick histogram: truncation_voxels must be positive");
    }
    if (!(options.front_band >= 0.0)) {
        throw ValueError("brick histogram: front_band must be non-negative");
    }
    if (options.pixel_step < 1) {
        throw ValueError("brick histogram: pixel_step must be at least 1");
    }
    if (cameras_in.empty()) {
        throw ValueError("brick histogram: at least one camera is required");
    }
    std::vector<BrickCamera> cameras = cameras_in;
    std::stable_sort(cameras.begin(), cameras.end(),
                     [](const BrickCamera& a, const BrickCamera& b) {
                         return a.camera_id < b.camera_id;
                     });

    const GridSpec grid = volume.grid(0);
    const int edge = volume.brick_edge();
    const VolumeDims bricks = volume.brick_count(0);
    const std::size_t brick_total = bricks.total();
    if (brick_total >= (std::size_t{1} << 32U)) {
        throw ValueError("brick histogram: too many bricks");
    }
    const auto brick_of = [&](int x, int y, int z) {
        return (static_cast<std::size_t>(z / edge) * static_cast<std::size_t>(bricks.y) +
                static_cast<std::size_t>(y / edge)) *
                   static_cast<std::size_t>(bricks.x) +
               static_cast<std::size_t>(x / edge);
    };
    const double camera_count = static_cast<double>(cameras.size());

    // ---- Pass 1: which bricks receive samples ---------------------------------
    std::vector<std::uint8_t> occupied(brick_total, 0U);
    for (std::size_t c = 0; c < cameras.size(); ++c) {
        if (progress.is_cancelled()) {
            throw CancelledError("brick histogram: cancelled");
        }
        const BrickCamera& camera = cameras[c];
        const MapView view(reader, camera.camera_id);
        check_map(*view, camera);
        march_rows(*view, camera, grid, options, 0, view->height, [&](int, const auto& samples) {
            for (const HistogramRaySample& s : samples) {
                std::atomic_ref<std::uint8_t> flag(occupied[brick_of(s.x, s.y, s.z)]);
                flag.store(1U, std::memory_order_relaxed);
            }
        });
        progress.update("histogram activity", 0.5 * static_cast<double>(c + 1) / camera_count);
    }

    BrickHistogramResult result;
    const auto at = [&](const std::vector<std::uint8_t>& v, int bx, int by, int bz) {
        return v[(static_cast<std::size_t>(bz) * static_cast<std::size_t>(bricks.y) +
                  static_cast<std::size_t>(by)) *
                     static_cast<std::size_t>(bricks.x) +
                 static_cast<std::size_t>(bx)];
    };
    std::vector<std::uint8_t> supported(brick_total, 0U);
    std::vector<std::uint8_t> active(brick_total, 0U);
    for (const std::uint8_t o : occupied) {
        result.occupied_bricks += o != 0U ? 1U : 0U;
    }
    // Neighbourhood rule: keep an occupied brick when another brick of its
    // 3x3x3 neighbourhood is occupied too.
    const auto neighbours_with = [&](const std::vector<std::uint8_t>& v, int bx, int by, int bz,
                                     bool include_self) {
        for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (!include_self && dx == 0 && dy == 0 && dz == 0) {
                        continue;
                    }
                    const int x = bx + dx;
                    const int y = by + dy;
                    const int z = bz + dz;
                    if (x < 0 || y < 0 || z < 0 || x >= bricks.x || y >= bricks.y ||
                        z >= bricks.z) {
                        continue;
                    }
                    if (at(v, x, y, z) != 0U) {
                        return true;
                    }
                }
            }
        }
        return false;
    };
    for (int bz = 0; bz < bricks.z; ++bz) {
        for (int by = 0; by < bricks.y; ++by) {
            for (int bx = 0; bx < bricks.x; ++bx) {
                if (at(occupied, bx, by, bz) == 0U) {
                    continue;
                }
                if (brick_total == 1U || neighbours_with(occupied, bx, by, bz, false)) {
                    supported[brick_of(bx * edge, by * edge, bz * edge)] = 1U;
                }
            }
        }
    }
    // Dilation: one brick around every kept brick.
    for (int bz = 0; bz < bricks.z; ++bz) {
        for (int by = 0; by < bricks.y; ++by) {
            for (int bx = 0; bx < bricks.x; ++bx) {
                if (neighbours_with(supported, bx, by, bz, true)) {
                    active[brick_of(bx * edge, by * edge, bz * edge)] = 1U;
                    volume.set_brick_active(0, bx, by, bz, true);
                    ++result.active_bricks;
                }
            }
        }
    }

    // ---- Pass 2: scatter the samples into active bricks -----------------------
    const std::size_t per_ray = static_cast<std::size_t>(std::ceil(
                                    (options.front_band + 1.0) * options.truncation_voxels / 0.5)) +
                                2U;
    std::vector<std::vector<std::uint64_t>> buffers(static_cast<std::size_t>(thread_count()));
    std::vector<std::uint64_t> merged;
    std::vector<std::uint32_t> slots;
    const std::size_t e = static_cast<std::size_t>(edge);

    const auto flush_band = [&]() {
        merged.clear();
        for (std::vector<std::uint64_t>& buffer : buffers) {
            merged.insert(merged.end(), buffer.begin(), buffer.end());
            buffer.clear();
        }
        std::sort(merged.begin(), merged.end());
        std::size_t i = 0;
        while (i < merged.size()) {
            const std::uint64_t lin = merged[i] >> 32U;
            slots.clear();
            while (i < merged.size() && (merged[i] >> 32U) == lin) {
                slots.push_back(static_cast<std::uint32_t>(merged[i] & 0xFFFFFFFFULL));
                ++i;
            }
            const int bx = static_cast<int>(lin % static_cast<std::uint64_t>(bricks.x));
            const int by = static_cast<int>((lin / static_cast<std::uint64_t>(bricks.x)) %
                                            static_cast<std::uint64_t>(bricks.y));
            const int bz = static_cast<int>(lin / (static_cast<std::uint64_t>(bricks.x) *
                                                   static_cast<std::uint64_t>(bricks.y)));
            volume.accumulate(0, bx, by, bz, slots.data(), slots.size());
            result.samples += slots.size();
        }
    };

    for (std::size_t c = 0; c < cameras.size(); ++c) {
        const BrickCamera& camera = cameras[c];
        const MapView view(reader, camera.camera_id);
        check_map(*view, camera);
        const std::size_t columns = static_cast<std::size_t>(
            (view->width + options.pixel_step - 1) / options.pixel_step);
        const std::size_t row_iterations =
            std::max<std::size_t>(1, options.band_samples / (2U * per_ray * std::max<std::size_t>(columns, 1)));
        const int band_rows = static_cast<int>(
            std::min<std::size_t>(row_iterations, static_cast<std::size_t>(view->height)) *
            static_cast<std::size_t>(options.pixel_step));
        for (int row0 = 0; row0 < view->height; row0 += band_rows) {
            if (progress.is_cancelled()) {
                throw CancelledError("brick histogram: cancelled");
            }
            const int row1 = std::min(view->height, row0 + band_rows);
            march_rows(*view, camera, grid, options, row0, row1,
                       [&](int tid, const auto& samples) {
                           std::vector<std::uint64_t>& out = buffers[static_cast<std::size_t>(tid)];
                           for (const HistogramRaySample& s : samples) {
                               const std::size_t lin = brick_of(s.x, s.y, s.z);
                               if (active[lin] == 0U) {
                                   continue;
                               }
                               const std::size_t voxel =
                                   (static_cast<std::size_t>(s.z % edge) * e +
                                    static_cast<std::size_t>(s.y % edge)) *
                                       e +
                                   static_cast<std::size_t>(s.x % edge);
                               const std::uint64_t base = static_cast<std::uint64_t>(lin) << 32U;
                               const std::size_t word = voxel * kHistogramChannels;
                               out.push_back(base | (word + static_cast<std::size_t>(s.bin)));
                               if (s.side > 0) {
                                   out.push_back(base | (word + kHistogramBins));
                               } else if (s.side < 0) {
                                   out.push_back(base | (word + kHistogramBins + 1));
                               }
                           }
                       });
            flush_band();
        }
        progress.update("histogram accumulation",
                        0.5 + 0.5 * static_cast<double>(c + 1) / camera_count);
    }
    volume.flush();
    return result;
}

}  // namespace alphashape::meshing
