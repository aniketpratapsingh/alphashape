// test_seam_shapes.cpp -- seamlines as shapes, shapes as seam constraints, roof
// edges.
//
// Everything here is synthetic: label fields, flat-colour tiles and a small DEM,
// the smallest scene that shows each property. The integration with the
// BuildOrthomosaic / BuildSeamlines tasks is in test_build_orthomosaic.cpp.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "common/algorithm/ortho/orthorectify.hpp"
#include "common/algorithm/ortho/roof_edges.hpp"
#include "common/algorithm/ortho/seam_shapes.hpp"
#include "common/algorithm/ortho/seamlines.hpp"
#include "model/raster/geo_raster.hpp"

namespace alphashape {
namespace {

using ortho::OrthoTile;
using ortho::SeamChain;
using ortho::SeamConstraint;
using ortho::SeamOptions;
using ortho::SeamPoint;

std::size_t at(int width, int col, int row) {
    return static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
           static_cast<std::size_t>(col);
}

/// Three regions: camera 3 left of a slanted boundary, camera 7 right of it and
/// above row 28, camera 9 right of it and below. One junction, one slanted seam,
/// one straight seam.
std::vector<std::int32_t> three_regions(int width, int height) {
    std::vector<std::int32_t> labels(static_cast<std::size_t>(width) *
                                     static_cast<std::size_t>(height));
    for (int row = 0; row < height; ++row) {
        const int boundary = 18 + row / 4;
        for (int col = 0; col < width; ++col) {
            std::int32_t label = 3;
            if (col >= boundary) {
                label = row < 28 ? 7 : 9;
            }
            labels[at(width, col, row)] = label;
        }
    }
    return labels;
}

double distance_to_polyline(const SeamPoint& p, const std::vector<SeamPoint>& line, bool closed) {
    double best = 1e300;
    const std::size_t segments = closed ? line.size() : line.size() - 1;
    for (std::size_t i = 0; i < segments; ++i) {
        const SeamPoint& a = line[i];
        const SeamPoint& b = line[(i + 1) % line.size()];
        const double dx = b.x - a.x;
        const double dy = b.y - a.y;
        const double length_sq = dx * dx + dy * dy;
        double t = 0.0;
        if (length_sq > 0.0) {
            t = std::clamp(((p.x - a.x) * dx + (p.y - a.y) * dy) / length_sq, 0.0, 1.0);
        }
        best = std::min(best, std::hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy)));
    }
    return best;
}

/// A full-coverage flat-colour tile with one score everywhere.
OrthoTile flat_tile(int w, int h, float score, std::uint8_t grey = 180) {
    OrthoTile tile;
    tile.width = w;
    tile.height = h;
    tile.rgb.assign(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3U, grey);
    tile.valid.assign(static_cast<std::size_t>(w) * static_cast<std::size_t>(h), 1);
    tile.score.assign(static_cast<std::size_t>(w) * static_cast<std::size_t>(h), score);
    return tile;
}

}  // namespace

TEST(Seamlines, ShapeOutputQuality) {
    const int w = 60;
    const int h = 44;
    const std::vector<std::int32_t> labels = three_regions(w, h);

    // tolerance 0 keeps every corner of the lattice boundary (only exactly
    // collinear points are dropped); tolerance 0.5 is the contract.
    const std::vector<SeamChain> exact = ortho::extract_seam_chains(w, h, labels, 0.0);
    const std::vector<SeamChain> chains = ortho::extract_seam_chains(w, h, labels, 0.5);
    ASSERT_FALSE(chains.empty());
    ASSERT_EQ(chains.size(), exact.size());

    std::size_t exact_points = 0;
    std::size_t simplified_points = 0;
    std::set<std::pair<std::int32_t, std::int32_t>> pairs;
    for (std::size_t i = 0; i < chains.size(); ++i) {
        const SeamChain& chain = chains[i];
        EXPECT_GE(chain.left, 0);
        EXPECT_GE(chain.right, 0);
        EXPECT_NE(chain.left, chain.right);
        EXPECT_GE(chain.points.size(), 2U);
        pairs.insert({std::min(chain.left, chain.right), std::max(chain.left, chain.right)});
        exact_points += exact[i].points.size();
        simplified_points += chain.points.size();
        // Every corner of the exact boundary lies within half a cell of the
        // simplified polyline, and every simplified vertex is a boundary corner.
        for (const SeamPoint& p : exact[i].points) {
            EXPECT_LE(distance_to_polyline(p, chain.points, chain.closed), 0.5 + 1e-9)
                << "chain " << i;
        }
        for (const SeamPoint& p : chain.points) {
            EXPECT_LE(distance_to_polyline(p, exact[i].points, exact[i].closed), 1e-9);
        }
    }
    // The three regions share three boundaries (3|7, 3|9 and 7|9).
    EXPECT_EQ(pairs.size(), 3U);
    // The simplification is real: collinear runs collapse and the staircase loses
    // vertices (a 1:4 staircase deviates by ~0.97 cell from any chord, so most of
    // its corners must stay at a half-cell tolerance).
    EXPECT_LT(simplified_points, exact_points);
}

TEST(Seamlines, AGentleSlopeCollapsesToItsEndpoints) {
    // One cell of drift per 16 rows: every staircase corner is within half a cell
    // of the chord through the two ends, so Douglas-Peucker keeps only the ends.
    const int w = 40;
    const int h = 32;
    std::vector<std::int32_t> labels(static_cast<std::size_t>(w) * static_cast<std::size_t>(h));
    for (int row = 0; row < h; ++row) {
        for (int col = 0; col < w; ++col) {
            labels[at(w, col, row)] = col < 10 + row / 16 ? 1 : 2;
        }
    }
    const std::vector<SeamChain> exact = ortho::extract_seam_chains(w, h, labels, 0.0);
    const std::vector<SeamChain> chains = ortho::extract_seam_chains(w, h, labels, 0.5);
    ASSERT_EQ(chains.size(), 1U);
    EXPECT_GT(exact[0].points.size(), 3U);
    EXPECT_EQ(chains[0].points.size(), 2U);
}

TEST(Seamlines, ChainOrientationPutsTheFirstLabelOnTheLeft) {
    // A vertical boundary at x = 20: camera 3 on the west, camera 7 on the east.
    // Travelling north (decreasing row) keeps the west on the left.
    const int w = 40;
    const int h = 16;
    std::vector<std::int32_t> labels(static_cast<std::size_t>(w) * static_cast<std::size_t>(h));
    for (int row = 0; row < h; ++row) {
        for (int col = 0; col < w; ++col) {
            labels[at(w, col, row)] = col < 20 ? 3 : 7;
        }
    }
    const std::vector<SeamChain> chains = ortho::extract_seam_chains(w, h, labels, 0.5);
    ASSERT_EQ(chains.size(), 1U);
    EXPECT_EQ(chains[0].left, 3);
    EXPECT_EQ(chains[0].right, 7);
    ASSERT_EQ(chains[0].points.size(), 2U);
    EXPECT_DOUBLE_EQ(chains[0].points.front().x, 20.0);
    EXPECT_DOUBLE_EQ(chains[0].points.back().x, 20.0);
    EXPECT_GT(chains[0].points.front().y, chains[0].points.back().y);  // heading north
}

TEST(Seamlines, ClosedRegionGivesARing) {
    // An island of camera 5 inside camera 2: one closed ring, island on the left
    // or right consistently.
    const int w = 30;
    const int h = 30;
    std::vector<std::int32_t> labels(static_cast<std::size_t>(w) * static_cast<std::size_t>(h), 2);
    for (int row = 10; row < 20; ++row) {
        for (int col = 10; col < 20; ++col) {
            labels[at(w, col, row)] = 5;
        }
    }
    const std::vector<SeamChain> chains = ortho::extract_seam_chains(w, h, labels, 0.5);
    ASSERT_EQ(chains.size(), 1U);
    EXPECT_TRUE(chains[0].closed);
    EXPECT_EQ(chains[0].points.size(), 4U);  // the square's four corners
    // The ring is walked with the island on one fixed side.
    EXPECT_TRUE((chains[0].left == 5 && chains[0].right == 2) ||
                (chains[0].left == 2 && chains[0].right == 5));
}

TEST(Seamlines, UncoveredCellsAreNotSeams) {
    const int w = 20;
    const int h = 10;
    std::vector<std::int32_t> labels(static_cast<std::size_t>(w) * static_cast<std::size_t>(h), 4);
    for (int row = 0; row < h; ++row) {
        for (int col = 10; col < w; ++col) {
            labels[at(w, col, row)] = -1;
        }
    }
    EXPECT_TRUE(ortho::extract_seam_chains(w, h, labels, 0.5).empty());
}

TEST(Seamlines, DownscaledExtractionKeepsTheGeometryOnTheFullGrid) {
    const int w = 64;
    const int h = 32;
    std::vector<std::int32_t> labels(static_cast<std::size_t>(w) * static_cast<std::size_t>(h));
    for (int row = 0; row < h; ++row) {
        for (int col = 0; col < w; ++col) {
            labels[at(w, col, row)] = col < 32 ? 1 : 2;
        }
    }
    const std::vector<SeamChain> chains = ortho::extract_seam_chains(w, h, labels, 0.5, 2);
    ASSERT_EQ(chains.size(), 1U);
    for (const SeamPoint& p : chains[0].points) {
        EXPECT_NEAR(p.x, 32.0, 4.0);
        EXPECT_GE(p.y, 0.0);
        EXPECT_LE(p.y, 32.0);
    }
}

TEST(Seamlines, RoundTripToLabels) {
    const int w = 60;
    const int h = 44;
    const std::vector<std::int32_t> labels = three_regions(w, h);
    const std::vector<SeamChain> chains = ortho::extract_seam_chains(w, h, labels, 0.5);
    const std::vector<std::int32_t> rebuilt = ortho::labels_from_seam_chains(w, h, chains);
    ASSERT_EQ(rebuilt.size(), labels.size());

    // shapes -> labels -> shapes: a rebuilt cell may differ from the original
    // only where the original boundary is within one cell of it.
    std::size_t mismatches = 0;
    for (int row = 0; row < h; ++row) {
        for (int col = 0; col < w; ++col) {
            const std::int32_t original = labels[at(w, col, row)];
            if (rebuilt[at(w, col, row)] == original) {
                continue;
            }
            ++mismatches;
            bool near_boundary = false;
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    const int nc = col + dc;
                    const int nr = row + dr;
                    if (nc >= 0 && nr >= 0 && nc < w && nr < h &&
                        labels[at(w, nc, nr)] != original) {
                        near_boundary = true;
                    }
                }
            }
            EXPECT_TRUE(near_boundary) << "cell " << col << "," << row << " is not within one "
                                       << "cell of a seam";
        }
    }
    EXPECT_LT(mismatches, labels.size() / 12);  // a thin fringe, not a region

    // And the rebuilt field's seams land on the original ones, within a cell.
    const std::vector<SeamChain> again = ortho::extract_seam_chains(w, h, rebuilt, 0.5);
    ASSERT_FALSE(again.empty());
    const std::vector<SeamChain> exact = ortho::extract_seam_chains(w, h, labels, 0.0);
    for (const SeamChain& chain : again) {
        for (const SeamPoint& p : chain.points) {
            double best = 1e300;
            for (const SeamChain& original : exact) {
                best = std::min(best, distance_to_polyline(p, original.points, original.closed));
            }
            EXPECT_LE(best, 1.5);  // the half-cell simplification plus the cell grid
        }
    }
}

TEST(Seamlines, EditedSeamsHonoured) {
    const int w = 64;
    const int h = 48;
    // Camera 0 scores higher everywhere: left alone the labelling is all 0.
    std::vector<OrthoTile> tiles;
    tiles.push_back(flat_tile(w, h, 0.9F));
    tiles.push_back(flat_tile(w, h, 0.5F));
    SeamOptions options;

    // (1) A polygon forces its interior to camera 1.
    SeamConstraint polygon;
    polygon.kind = SeamConstraint::Kind::Polygon;
    polygon.camera = 1;
    polygon.points = {{20.0, 10.0}, {40.0, 10.0}, {40.0, 30.0}, {20.0, 30.0}};
    // (2) A seam polyline along x = 52, heading north: camera 0 on its left (west),
    // camera 1 on its right (east).
    SeamConstraint seam;
    seam.kind = SeamConstraint::Kind::Seam;
    seam.left = 0;
    seam.right = 1;
    seam.points = {{52.0, 48.0}, {52.0, 0.0}};

    std::vector<std::int32_t> forced;
    std::vector<std::uint8_t> pinned;
    const ortho::ConstraintStats stats =
        ortho::rasterize_seam_constraints({polygon, seam}, w, h, 0, 0, forced, pinned);
    EXPECT_EQ(stats.conflicts, 0U);
    EXPECT_GT(stats.forced, 0U);

    const std::vector<std::int32_t> labels =
        ortho::assign_seams(w, h, tiles, options, &forced, &pinned);
    ASSERT_EQ(labels.size(), static_cast<std::size_t>(w) * static_cast<std::size_t>(h));
    // Every cell whose centre is inside the polygon comes from camera 1.
    for (int row = 10; row < 30; ++row) {
        for (int col = 20; col < 40; ++col) {
            EXPECT_EQ(labels[at(w, col, row)], 1) << col << "," << row;
        }
    }
    // The drawn seam: the column just west of it is camera 0, just east camera 1.
    for (int row = 0; row < h; ++row) {
        EXPECT_EQ(labels[at(w, 51, row)], 0) << "row " << row;
        EXPECT_EQ(labels[at(w, 52, row)], 1) << "row " << row;
    }
    // Far from every constraint the optimiser's own answer stands.
    EXPECT_EQ(labels[at(w, 2, 2)], 0);
    EXPECT_EQ(labels[at(w, 10, 40)], 0);
}

TEST(Seamlines, ConflictingConstraintsTheLastShapeWins) {
    const int w = 40;
    const int h = 40;
    SeamConstraint first;
    first.kind = SeamConstraint::Kind::Polygon;
    first.camera = 2;
    first.points = {{5.0, 5.0}, {25.0, 5.0}, {25.0, 25.0}, {5.0, 25.0}};
    SeamConstraint second = first;
    second.camera = 4;
    second.points = {{15.0, 15.0}, {35.0, 15.0}, {35.0, 35.0}, {15.0, 35.0}};

    std::vector<std::int32_t> forced;
    std::vector<std::uint8_t> pinned;
    const ortho::ConstraintStats stats =
        ortho::rasterize_seam_constraints({first, second}, w, h, 0, 0, forced, pinned);
    // The overlap is the 10 x 10 square [15, 25).
    EXPECT_EQ(stats.conflicts, 100U);
    EXPECT_EQ(forced[at(w, 20, 20)], 4);   // overlap: the later shape
    EXPECT_EQ(forced[at(w, 8, 8)], 2);     // only the first
    EXPECT_EQ(forced[at(w, 30, 30)], 4);   // only the second
    EXPECT_EQ(pinned[at(w, 1, 1)], 0);     // outside both
}

TEST(Seamlines, ConstraintWindowMatchesTheFullGrid) {
    // Rasterising a window must give the same cells as cropping the full grid.
    const int w = 50;
    const int h = 50;
    SeamConstraint polygon;
    polygon.kind = SeamConstraint::Kind::Polygon;
    polygon.camera = 6;
    polygon.points = {{12.5, 8.5}, {41.0, 14.0}, {30.0, 44.0}};
    SeamConstraint seam;
    seam.kind = SeamConstraint::Kind::Seam;
    seam.left = 1;
    seam.right = 2;
    seam.points = {{3.0, 40.0}, {25.0, 20.0}, {47.0, 22.0}};

    std::vector<std::int32_t> full_labels;
    std::vector<std::uint8_t> full_pinned;
    ortho::rasterize_seam_constraints({polygon, seam}, w, h, 0, 0, full_labels, full_pinned);
    std::vector<std::int32_t> win_labels;
    std::vector<std::uint8_t> win_pinned;
    const int ox = 17;
    const int oy = 9;
    const int ww = 23;
    const int wh = 31;
    ortho::rasterize_seam_constraints({polygon, seam}, ww, wh, ox, oy, win_labels, win_pinned);
    for (int row = 0; row < wh; ++row) {
        for (int col = 0; col < ww; ++col) {
            EXPECT_EQ(win_pinned[at(ww, col, row)], full_pinned[at(w, col + ox, row + oy)]);
            if (win_pinned[at(ww, col, row)] != 0) {
                EXPECT_EQ(win_labels[at(ww, col, row)], full_labels[at(w, col + ox, row + oy)]);
            }
        }
    }
}

namespace {

/// A DEM with a building: ground 0 m, a block at cols [40, 80) x rows [10, 70)
/// whose roof is 10 m high and tilted 4 degrees along x.
GeoRaster<float> building_dem(int w, int h) {
    GeoRaster<float> dem;
    dem.grid.width = w;
    dem.grid.height = h;
    dem.grid.origin_x = 0.0;
    dem.grid.origin_y = static_cast<double>(h);
    dem.grid.pixel_size_x = 1.0;
    dem.grid.pixel_size_y = 1.0;
    dem.channels = 1;
    dem.data.assign(static_cast<std::size_t>(w) * static_cast<std::size_t>(h), 0.0F);
    const double slope = std::tan(4.0 * 3.14159265358979323846 / 180.0);
    for (int row = 10; row < 70; ++row) {
        for (int col = 40; col < w; ++col) {
            dem.data[at(w, col, row)] = static_cast<float>(10.0 + slope * (col - 40));
        }
    }
    return dem;
}

}  // namespace

TEST(Seamlines, RoofEdgeMaskFlagsWallsButNotATiltedRoof) {
    const int w = 80;
    const int h = 80;
    const GeoRaster<float> dem = building_dem(w, h);
    const std::vector<std::uint8_t> mask =
        ortho::roof_edge_mask(dem, -9999.0F, ortho::RoofEdgeOptions{});
    ASSERT_EQ(mask.size(), dem.data.size());
    // The wall: the cells either side of the step.
    EXPECT_EQ(mask[at(w, 39, 40)], 1);
    EXPECT_EQ(mask[at(w, 40, 40)], 1);
    // Flat ground and the 4-degree roof (gradient 0.07) are not edges.
    EXPECT_EQ(mask[at(w, 10, 40)], 0);
    EXPECT_EQ(mask[at(w, 60, 40)], 0);
    EXPECT_EQ(mask[at(w, 70, 30)], 0);
}

TEST(Seamlines, RoofEdgeSnap) {
    const int w = 80;
    const int h = 80;
    const GeoRaster<float> dem = building_dem(w, h);
    const std::vector<std::uint8_t> mask =
        ortho::roof_edge_mask(dem, -9999.0F, ortho::RoofEdgeOptions{});

    // Two cameras that look exactly alike, so nothing but the roof-edge term can
    // prefer one seam position over another. The seam starts four cells too far
    // west of the building's wall.
    std::vector<OrthoTile> tiles;
    tiles.push_back(flat_tile(w, h, 0.8F));
    tiles.push_back(flat_tile(w, h, 0.8F));
    std::vector<std::int32_t> initial(static_cast<std::size_t>(w) * static_cast<std::size_t>(h));
    for (int row = 0; row < h; ++row) {
        for (int col = 0; col < w; ++col) {
            initial[at(w, col, row)] = col < 36 ? 0 : 1;
        }
    }

    // The two outer strips are fixed to their cameras (otherwise "no seam at all"
    // is the free optimum of two identical views), so a seam must exist and the
    // only question is where it runs.
    std::vector<std::uint8_t> pinned(initial.size(), 0);
    for (int row = 0; row < h; ++row) {
        for (int col = 0; col < w; ++col) {
            pinned[at(w, col, row)] = (col < 8 || col >= 72) ? 1 : 0;
        }
    }

    // Without the mask the straight seam has no reason to move.
    const SeamOptions plain;
    const std::vector<std::int32_t> unmoved =
        ortho::refine_seams(w, h, tiles, initial, plain, &initial, &pinned);
    EXPECT_EQ(unmoved, initial);

    SeamOptions snapping;
    snapping.roof_edges = &mask;
    const std::vector<std::int32_t> snapped =
        ortho::refine_seams(w, h, tiles, initial, snapping, &initial, &pinned);
    // Inside the rows the building spans, the seam follows the wall within 2 cells.
    for (int row = 12; row < 68; ++row) {
        int seam_col = -1;
        for (int col = 0; col < w; ++col) {
            if (snapped[at(w, col, row)] == 1) {
                seam_col = col;
                break;
            }
        }
        ASSERT_GE(seam_col, 0) << "row " << row;
        EXPECT_LE(std::abs(seam_col - 40), 2) << "row " << row;
    }
    EXPECT_LT(ortho::energy(w, h, tiles, snapped, snapping),
              ortho::energy(w, h, tiles, initial, snapping));
}

TEST(Seamlines, RefinementReducesEnergy) {
    // Content refinement: start from the per-cell argmax (no smoothing), where
    // two near-equal scores make a ragged seam, and polish at full resolution.
    const int w = 48;
    const int h = 48;
    OrthoTile a = flat_tile(w, h, 0.7F, 120);
    OrthoTile b = flat_tile(w, h, 0.7F, 135);
    // A pseudo-random speckle in the scores so the argmax flips back and forth.
    std::uint32_t state = 12345U;
    for (std::size_t i = 0; i < a.score.size(); ++i) {
        state = state * 1664525U + 1013904223U;
        const float jitter = static_cast<float>((state >> 16) & 0xFFU) / 2550.0F;
        a.score[i] = 0.7F + jitter;
        state = state * 1664525U + 1013904223U;
        const float jitter_b = static_cast<float>((state >> 16) & 0xFFU) / 2550.0F;
        b.score[i] = 0.7F + jitter_b;
    }
    const std::vector<OrthoTile> tiles = {a, b};
    SeamOptions argmax;
    argmax.iterations = 0;
    const std::vector<std::int32_t> initial = ortho::assign_seams(w, h, tiles, argmax);
    const SeamOptions options;
    const std::vector<std::int32_t> refined = ortho::refine_seams(w, h, tiles, initial, options);
    EXPECT_LT(ortho::energy(w, h, tiles, refined, options),
              ortho::energy(w, h, tiles, initial, options));
}

TEST(Seamlines, DefaultSeamOptionsLeaveTheLabellingUnchanged) {
    // roof_edges unset is the old objective: a mask of the wrong size is ignored.
    const int w = 24;
    const int h = 24;
    std::vector<OrthoTile> tiles;
    tiles.push_back(flat_tile(w, h, 0.9F, 100));
    tiles.push_back(flat_tile(w, h, 0.6F, 160));
    const SeamOptions plain;
    const std::vector<std::int32_t> baseline = ortho::assign_seams(w, h, tiles, plain);
    const std::vector<std::uint8_t> wrong_size(5, 1);
    SeamOptions ignored;
    ignored.roof_edges = &wrong_size;
    EXPECT_EQ(ortho::assign_seams(w, h, tiles, ignored), baseline);
}

TEST(RoofEdges, InterpolationSnapsTheShoulderOntoTheRoofPlaneAndCutsTheWall) {
    const int w = 80;
    const int h = 80;
    GeoRaster<float> dem = building_dem(w, h);
    const float roof_at_edge = dem.data[at(w, 40, 40)];
    // The rounded shoulder at the roof border (0.2 m low) and a half-height wall
    // cell beside it.
    for (int row = 12; row < 68; ++row) {
        dem.data[at(w, 40, row)] = roof_at_edge - 0.2F;
        dem.data[at(w, 39, row)] = 5.0F;
    }
    const GeoRaster<float> before = dem;
    const ortho::RoofEdgeReport report =
        ortho::interpolate_dem_roof_edges(dem, -9999.0F, ortho::RoofEdgeOptions{});
    EXPECT_GE(report.components, 2);  // the roof and the ground
    EXPECT_GT(report.snapped, 0U);
    // The shoulder reaches the roof plane; the wall is cut, not smoothed.
    EXPECT_NEAR(static_cast<double>(dem.data[at(w, 40, 40)]), static_cast<double>(roof_at_edge),
                0.03);
    EXPECT_FLOAT_EQ(dem.data[at(w, 39, 40)], 5.0F);
    // Flat cells are never modified.
    EXPECT_FLOAT_EQ(dem.data[at(w, 60, 40)], before.data[at(w, 60, 40)]);
    EXPECT_FLOAT_EQ(dem.data[at(w, 10, 40)], before.data[at(w, 10, 40)]);
    // Deterministic: the same input gives the same output.
    GeoRaster<float> again = before;
    ortho::interpolate_dem_roof_edges(again, -9999.0F, ortho::RoofEdgeOptions{});
    EXPECT_EQ(again.data, dem.data);
}

}  // namespace alphashape
