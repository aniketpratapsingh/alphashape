// WP-15.1: mask algebra, morphology, the chunk mask helpers, the InvertMasks /
// ResetMasks tasks and the persisted kind / source / coverage / revision.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "base/io/zip.hpp"
#include "base/utils/error.hpp"
#include "common/algorithm/mask/mask_ops.hpp"
#include "common/algorithm/mask/mask_ops_task.hpp"
#include "common/commands/command.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/io/doc_xml.hpp"
#include "model/camera/calibration.hpp"
#include "perf_gate.hpp"

namespace alphashape {
namespace {

Mask make_mask(int camera_id, int width, int height, std::uint8_t fill = 0) {
    Mask mask;
    mask.camera_id = camera_id;
    mask.width = width;
    mask.height = height;
    mask.data.assign(static_cast<std::size_t>(width) * static_cast<std::size_t>(height), fill);
    return mask;
}

std::uint8_t& px(Mask& mask, int x, int y) {
    return mask.data[static_cast<std::size_t>(y) * static_cast<std::size_t>(mask.width) +
                     static_cast<std::size_t>(x)];
}

/// Naive reference: window extremum over a (2r+1)^2 square, with the
/// documented border convention (outside = unset for dilate, set for erode).
Mask brute_morph(const Mask& in, int r, bool dilate) {
    Mask out = in;
    for (int y = 0; y < in.height; ++y) {
        for (int x = 0; x < in.width; ++x) {
            bool result = !dilate;
            for (int dy = -r; dy <= r; ++dy) {
                for (int dx = -r; dx <= r; ++dx) {
                    const int sx = x + dx;
                    const int sy = y + dy;
                    bool value = !dilate;
                    if (sx >= 0 && sy >= 0 && sx < in.width && sy < in.height) {
                        value = in.data[static_cast<std::size_t>(sy) *
                                            static_cast<std::size_t>(in.width) +
                                        static_cast<std::size_t>(sx)] >= 128;
                    }
                    if (dilate) {
                        result = result || value;
                    } else {
                        result = result && value;
                    }
                }
            }
            out.data[static_cast<std::size_t>(y) * static_cast<std::size_t>(in.width) +
                     static_cast<std::size_t>(x)] = result ? 255 : 0;
        }
    }
    return out;
}

/// A chunk with `count` cameras (ids 0..count-1, labels "cam<i>").
void add_cameras(Chunk& chunk, int count) {
    Sensor sensor;
    sensor.label = "sensor";
    sensor.width = 16;
    sensor.height = 16;
    sensor.focal_length_mm = 35.0;
    sensor.calibration = Calibration::initial(CameraType::Frame, 16, 16, 20.0);
    chunk.sensors().push_back(sensor);
    for (int c = 0; c < count; ++c) {
        Camera camera;
        camera.id = c;
        camera.sensor_id = 0;
        camera.label = "cam" + std::to_string(c);
        camera.enabled = true;
        camera.pose = Transform::Identity();
        chunk.cameras().push_back(camera);
        auto frame = std::make_shared<Frame>("img" + std::to_string(c) + ".pgm", 16, 16);
        frame->set_id(c);
        frame->set_camera_id(c);
        chunk.frames().push_back(std::move(frame));
    }
}

}  // namespace

// Replace / Union / Intersection / Difference on 16x16 masks whose halves are
// known: A = left half set, B = top half set.
TEST(MaskOps, CombineAlgebra) {
    Mask a = make_mask(0, 16, 16);
    Mask b = make_mask(0, 16, 16);
    for (int y = 0; y < 16; ++y) {
        for (int x = 0; x < 16; ++x) {
            px(a, x, y) = x < 8 ? 255 : 0;
            px(b, x, y) = y < 8 ? 255 : 0;
        }
    }
    const auto expect_quadrants = [&](const Mask& m, bool tl, bool tr, bool bl, bool br) {
        for (int y = 0; y < 16; ++y) {
            for (int x = 0; x < 16; ++x) {
                const bool top = y < 8;
                const bool left = x < 8;
                const bool want = top ? (left ? tl : tr) : (left ? bl : br);
                ASSERT_EQ(m.data[static_cast<std::size_t>(y) * 16 + static_cast<std::size_t>(x)],
                          want ? 255 : 0)
                    << x << "," << y;
            }
        }
    };
    Mask d = a;
    mask::combine(d, b, mask::Op::Replace);
    expect_quadrants(d, true, true, false, false);
    d = a;
    mask::combine(d, b, mask::Op::Union);
    expect_quadrants(d, true, true, true, false);
    d = a;
    mask::combine(d, b, mask::Op::Intersection);
    expect_quadrants(d, true, false, false, false);
    d = a;
    mask::combine(d, b, mask::Op::Difference);
    expect_quadrants(d, false, false, true, false);

    // A source with the opposite polarity is read in the destination's.
    Mask flipped = b;
    flipped.invert = true;
    d = a;
    mask::combine(d, flipped, mask::Op::Intersection);
    expect_quadrants(d, false, false, true, false);

    Mask small = make_mask(0, 8, 8);
    EXPECT_THROW(mask::combine(d, small, mask::Op::Union), ValueError);
}

TEST(MaskOps, MorphologyMatchesBruteForce) {
    std::mt19937 rng(12345);
    Mask in = make_mask(3, 64, 64);
    for (std::uint8_t& byte : in.data) {
        // Sparse random speckle plus some mid-grey values to exercise the
        // >= 128 threshold.
        const auto u = rng() % 100U;
        byte = static_cast<std::uint8_t>(u < 20 ? 255 : (u < 25 ? 100 : (u < 30 ? 128 : 0)));
    }
    for (int r = 1; r <= 8; ++r) {
        EXPECT_EQ(mask::dilate(in, r).data, brute_morph(in, r, true).data) << "dilate " << r;
        EXPECT_EQ(mask::erode(in, r).data, brute_morph(in, r, false).data) << "erode " << r;
    }
    // Non-square sizes and a window wider than the image.
    Mask thin = make_mask(0, 5, 3);
    px(thin, 2, 1) = 255;
    EXPECT_EQ(mask::dilate(thin, 6).data, brute_morph(thin, 6, true).data);
    EXPECT_EQ(mask::erode(thin, 6).data, brute_morph(thin, 6, false).data);
    EXPECT_THROW(mask::dilate(in, -1), ValueError);
}

TEST(MaskOps, InvertIsInvolution) {
    Mask in = make_mask(1, 16, 16);
    for (std::size_t i = 0; i < in.data.size(); ++i) {
        in.data[i] = static_cast<std::uint8_t>(i * 7);
    }
    const Mask once = mask::invert(in);
    EXPECT_NE(once.data, in.data);
    EXPECT_EQ(mask::invert(once), in);
    EXPECT_DOUBLE_EQ(mask::coverage(mask::invert(make_mask(0, 4, 4, 0))), 1.0);
}

TEST(MaskOps, BlurPointAndCoverage) {
    Mask in = make_mask(0, 9, 9);
    px(in, 4, 4) = 255;
    // A single pixel blurred by a 3x3 box carries 255 / 9 in its neighbourhood.
    const Mask blurred = mask::blur(in, 1);
    EXPECT_EQ(blurred.data[4 * 9 + 4], 28);
    EXPECT_EQ(blurred.data[3 * 9 + 3], 28);
    EXPECT_EQ(blurred.data[0], 0);
    EXPECT_DOUBLE_EQ(mask::coverage(in), 1.0 / 81.0);

    // point_is_masked honours polarity; outside the bitmap is never masked.
    Mask m = make_mask(0, 4, 4);
    px(m, 1, 1) = 255;
    EXPECT_FALSE(mask::point_is_masked(m, 1.5, 1.5));
    EXPECT_TRUE(mask::point_is_masked(m, 0.5, 0.5));
    m.invert = true;
    EXPECT_TRUE(mask::point_is_masked(m, 1.5, 1.5));
    EXPECT_FALSE(mask::point_is_masked(m, 0.5, 0.5));
    EXPECT_FALSE(mask::point_is_masked(m, -1.0, 2.0));
    EXPECT_FALSE(mask::point_is_masked(m, 2.0, 4.0));
}

// One definition of "set": a grey-level 64 is NOT set anywhere.
TEST(MaskOps, GreyLevelIsNotSetEverywhere) {
    Mask m = make_mask(0, 4, 4);
    px(m, 0, 0) = 64;   // not set
    px(m, 1, 0) = 128;  // set
    px(m, 2, 0) = 127;  // not set
    px(m, 3, 0) = 255;  // set
    EXPECT_DOUBLE_EQ(mask::coverage(m), 2.0 / 16.0);
    EXPECT_DOUBLE_EQ(m.coverage, 0.0);  // cached value only changes via set_mask
    EXPECT_TRUE(mask::point_is_masked(m, 0.5, 0.5));
    EXPECT_FALSE(mask::point_is_masked(m, 1.5, 0.5));
    EXPECT_TRUE(mask::point_is_masked(m, 2.5, 0.5));
    // uses_pixel (what DetectMarkers' filter_mask calls) agrees, both polarities.
    for (int x = 0; x < 4; ++x) {
        EXPECT_EQ(m.uses_pixel(x, 0), !mask::point_is_masked(m, x + 0.5, 0.5)) << x;
    }
    EXPECT_TRUE(m.uses_pixel(-1, 0));  // outside is never masked
    Mask inv = m;
    inv.invert = true;
    for (int x = 0; x < 4; ++x) {
        EXPECT_EQ(inv.uses_pixel(x, 0), !m.uses_pixel(x, 0)) << x;
        EXPECT_EQ(inv.uses_pixel(x, 0), !mask::point_is_masked(inv, x + 0.5, 0.5)) << x;
    }
    // Algebra and morphology binarise with the same rule.
    EXPECT_EQ(mask::dilate(m, 0).data[0], 0);
    EXPECT_EQ(mask::dilate(m, 0).data[1], 255);
    Mask all = make_mask(0, 4, 4, 255);
    mask::combine(all, m, mask::Op::Intersection);
    EXPECT_EQ(all.data[0], 0);
    EXPECT_EQ(all.data[3], 255);
    Document document;
    Chunk& chunk = document.workspace().add_chunk("c");
    add_cameras(chunk, 1);
    chunk.set_mask(m);
    EXPECT_DOUBLE_EQ(chunk.find_mask(0)->coverage, 2.0 / 16.0);
}

namespace {
/// A square ring (thickness 3) centred in a 128x128 mask, with `gap` pixels
/// removed from the middle of its top edge.
Mask ring_with_gap(int gap) {
    Mask m = make_mask(0, 128, 128);
    const int lo = 24;
    const int hi = 104;
    for (int y = lo; y <= hi; ++y) {
        for (int x = lo; x <= hi; ++x) {
            const bool border = x < lo + 3 || x > hi - 3 || y < lo + 3 || y > hi - 3;
            if (border) {
                px(m, x, y) = 255;
            }
        }
    }
    const int mid = (lo + hi) / 2;
    for (int y = lo; y < lo + 3; ++y) {
        for (int x = mid - gap / 2; x < mid - gap / 2 + gap; ++x) {
            px(m, x, y) = 0;
        }
    }
    return m;
}
}  // namespace

TEST(MaskOps, RelaxClosesHoles) {
    const int mid = (24 + 104) / 2;
    const Mask small_gap = ring_with_gap(5);
    ASSERT_EQ(small_gap.data[25 * 128 + mid], 0);
    const Mask closed = mask::relax_coverage(small_gap, 4);
    EXPECT_EQ(closed.data[25 * 128 + mid], 255);
    // Closing never removes a set pixel, and the ring's interior stays open.
    for (std::size_t i = 0; i < small_gap.data.size(); ++i) {
        if (small_gap.data[i] >= 128) {
            ASSERT_EQ(closed.data[i], 255);
        }
    }
    EXPECT_EQ(closed.data[64 * 128 + 64], 0);

    const Mask big_gap = ring_with_gap(20);
    const Mask still_open = mask::relax_coverage(big_gap, 4);
    EXPECT_EQ(still_open.data[25 * 128 + mid], 0);
    EXPECT_THROW(mask::relax_coverage(big_gap, -2), ValueError);
}

TEST(MaskOps, RelaxCoverageDoesNotFloodToTheBorder) {
    // A blob in a bitmap smaller than the closing radius: the dilation covers
    // everything, and only the padded outside erodes it back.
    Mask small = make_mask(0, 40, 30);
    for (int y = 10; y < 20; ++y) {
        for (int x = 5; x < 15; ++x) {
            small.data[static_cast<std::size_t>(y) * 40U + static_cast<std::size_t>(x)] = 255;
        }
    }
    const Mask relaxed_small = mask::relax_coverage(small);
    // A convex blob closes onto itself (give or take chamfer corner pixels);
    // nothing away from it is filled.
    std::size_t set_count = 0;
    for (const std::uint8_t b : relaxed_small.data) set_count += b >= 128 ? 1U : 0U;
    EXPECT_LE(set_count, 100U + 8U);
    EXPECT_EQ(relaxed_small.data[0], 0);
    EXPECT_EQ(relaxed_small.data[29U * 40U + 39U], 0);
    EXPECT_EQ(relaxed_small.data[25U * 40U + 30U], 0);
    // A full bitmap with a pinhole is closed: the padding lets the dilation
    // reach past the border instead of eroding the interior.
    Mask holed = make_mask(0, 16, 16, 255);
    holed.data[7U * 16U + 7U] = 0;
    EXPECT_EQ(mask::relax_coverage(holed, 4).data[7U * 16U + 7U], 255);
    // A blob near one edge of a large bitmap is not joined to that edge.
    Mask edge = make_mask(0, 200, 200);
    for (int y = 90; y < 110; ++y) {
        for (int x = 20; x < 40; ++x) {
            edge.data[static_cast<std::size_t>(y) * 200U + static_cast<std::size_t>(x)] = 255;
        }
    }
    const Mask closed = mask::relax_coverage(edge, 16);
    for (std::size_t x = 0; x < 20; ++x) {
        EXPECT_EQ(closed.data[100U * 200U + x], 0) << "x " << x;
    }
}

TEST(MaskOps, PerfTwentyMegapixel) {
    if (!test::perf_asserts_enabled()) {
        GTEST_SKIP() << "ALPHASHAPE_PERF_ASSERTS=0";
    }
    Mask big = make_mask(0, 5472, 3648);
    for (std::size_t i = 0; i < big.data.size(); i += 3) {
        big.data[i] = 255;
    }
    const auto start = std::chrono::steady_clock::now();
    const Mask out = mask::dilate(big, 8);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - start)
                          .count();
    EXPECT_EQ(out.data.size(), big.data.size());
    // Generous floor (plan: 150 ms on 4 cores); the van Herk passes are
    // radius-independent, so this only catches an accidental quadratic.
    EXPECT_LT(ms, 3000.0);
}

TEST(Masks, RevisionBumpsOnEdit) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("c");
    add_cameras(chunk, 3);

    Mask m = make_mask(2, 16, 16);
    for (std::size_t i = 0; i < 64; ++i) {
        m.data[i] = 255;
    }
    chunk.set_mask(m);
    ASSERT_NE(chunk.find_mask(2), nullptr);
    EXPECT_EQ(chunk.find_mask(2)->revision, 1U);
    EXPECT_DOUBLE_EQ(chunk.find_mask(2)->coverage, 64.0 / 256.0);

    chunk.set_mask(mask::invert(*chunk.find_mask(2)));
    EXPECT_EQ(chunk.find_mask(2)->revision, 2U);
    EXPECT_DOUBLE_EQ(chunk.find_mask(2)->coverage, 192.0 / 256.0);

    // Masks stay sorted by camera id whatever the insertion order.
    chunk.set_mask(make_mask(0, 16, 16));
    chunk.set_mask(make_mask(1, 16, 16));
    ASSERT_EQ(chunk.masks().size(), 3U);
    EXPECT_EQ(chunk.masks()[0].camera_id, 0);
    EXPECT_EQ(chunk.masks()[1].camera_id, 1);
    EXPECT_EQ(chunk.masks()[2].camera_id, 2);

    EXPECT_THROW(chunk.set_mask(Mask{}), ValueError);
    EXPECT_TRUE(chunk.remove_mask(1));
    EXPECT_FALSE(chunk.remove_mask(1));
    EXPECT_EQ(chunk.find_mask(1), nullptr);
}

TEST(Masks, InvertAndResetTasksAreUndoable) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("c");
    add_cameras(chunk, 3);
    document.set_active_chunk_id(chunk.id());
    for (int c = 0; c < 2; ++c) {
        Mask m = make_mask(c, 16, 16);
        m.data[0] = 255;
        chunk.set_mask(m);
    }
    const std::vector<Mask> before = chunk.masks();

    // Camera 2 has no mask: skipped. Unknown cameras are an error.
    auto invert = plan_invert_masks(document, chunk.id(), {"cam0", "2"});
    ASSERT_NE(invert, nullptr);
    invert->apply(document);
    EXPECT_EQ(chunk.find_mask(0)->data[0], 0);
    EXPECT_EQ(chunk.find_mask(0)->data[1], 255);
    EXPECT_EQ(chunk.find_mask(0)->revision, before[0].revision + 1);
    EXPECT_EQ(chunk.masks()[1], before[1]);
    invert->revert(document);
    EXPECT_EQ(chunk.masks(), before);
    EXPECT_THROW(plan_invert_masks(document, chunk.id(), {"nope"}), ValueError);

    auto reset = plan_reset_masks(document, chunk.id(), {});
    ASSERT_NE(reset, nullptr);
    reset->apply(document);
    EXPECT_TRUE(chunk.masks().empty());
    EXPECT_EQ(plan_reset_masks(document, chunk.id(), {}), nullptr);
    reset->revert(document);
    EXPECT_EQ(chunk.masks(), before);
}

TEST(Masks, RoundTrip) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("c");
    add_cameras(chunk, 2);
    document.set_active_chunk_id(chunk.id());
    Mask m = make_mask(0, 16, 16);
    for (std::size_t i = 0; i < 100; ++i) {
        m.data[i] = 255;
    }
    m.kind = MaskKind::Imported;
    m.source = "file";
    chunk.set_mask(m);
    chunk.set_mask(*chunk.find_mask(0));  // revision 2
    Mask plain = make_mask(1, 16, 16, 255);
    chunk.set_mask(plain);

    ZipArchive archive;
    write_document(document, archive);
    const std::shared_ptr<Document> loaded = read_document(archive);
    const Chunk& got = *loaded->workspace().chunks().front();
    ASSERT_EQ(got.masks().size(), 2U);
    EXPECT_EQ(got.masks()[0].kind, MaskKind::Imported);
    EXPECT_EQ(got.masks()[0].source, "file");
    EXPECT_EQ(got.masks()[0].revision, 2U);
    EXPECT_DOUBLE_EQ(got.masks()[0].coverage, 100.0 / 256.0);
    EXPECT_EQ(got.masks(), chunk.masks());

    // A project written before the fields existed loads with the defaults and
    // no warning; the cached coverage is recomputed from the pixels.
    std::string xml = archive.get_text("doc.xml");
    // Strip the M15 attributes from every <mask .../> element.
    const auto strip_attr = [](std::string& tag, const std::string& name) {
        const std::size_t at = tag.find(" " + name + "=\"");
        if (at == std::string::npos) {
            return;
        }
        const std::size_t end = tag.find('"', at + name.size() + 3);
        tag.erase(at, end + 1 - at);
    };
    for (std::size_t at = xml.find("<mask "); at != std::string::npos;
         at = xml.find("<mask ", at + 1)) {
        const std::size_t end = xml.find('>', at);
        std::string tag = xml.substr(at, end - at);
        for (const char* name : {"kind", "source", "coverage", "revision"}) {
            strip_attr(tag, name);
        }
        xml.replace(at, end - at, tag);
    }
    ASSERT_EQ(xml.find(" kind=\""), std::string::npos);
    archive.add("doc.xml", xml);
    ReadReport report;
    const std::shared_ptr<Document> old = read_document(archive, &report);
    EXPECT_TRUE(report.warnings.empty());
    const Chunk& old_chunk = *old->workspace().chunks().front();
    ASSERT_EQ(old_chunk.masks().size(), 2U);
    EXPECT_EQ(old_chunk.masks()[0].kind, MaskKind::Generated);
    EXPECT_EQ(old_chunk.masks()[0].source, "");
    EXPECT_EQ(old_chunk.masks()[0].revision, 0U);
    EXPECT_DOUBLE_EQ(old_chunk.masks()[0].coverage, 100.0 / 256.0);
    EXPECT_DOUBLE_EQ(old_chunk.masks()[1].coverage, 1.0);
}

}  // namespace alphashape
