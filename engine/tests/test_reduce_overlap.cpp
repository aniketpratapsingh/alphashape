// ReduceOverlap: greedy disabling of redundant cameras, as one undoable command.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "base/utils/error.hpp"
#include "common/algorithm/photos/reduce_overlap_task.hpp"
#include "common/commands/command.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"

namespace alphashape {
namespace {

constexpr int kCameras = 20;
constexpr int kWindow = 6;  // every track is seen by six neighbouring cameras

/// A strip of cameras with heavy overlap: track p is seen by the cameras
/// p .. p + kWindow - 1, two tracks per start position.
struct Strip {
    Document document;
    Chunk* chunk = nullptr;

    Strip() {
        chunk = &document.workspace().add_chunk("Chunk 1");
        document.set_active_chunk_id(chunk->id());
        for (int i = 0; i < kCameras; ++i) {
            Camera camera;
            camera.id = chunk->allocate_id();
            camera.label = "cam" + std::to_string(i);
            camera.enabled = true;
            chunk->cameras().push_back(camera);
        }
        for (int start = 0; start + kWindow <= kCameras; ++start) {
            for (int copy = 0; copy < 2; ++copy) {
                Track track;
                for (int k = 0; k < kWindow; ++k) {
                    Observation observation;
                    observation.camera_id = chunk->cameras()[static_cast<std::size_t>(start + k)].id;
                    observation.keypoint_index = static_cast<std::uint32_t>(copy);
                    track.observations.push_back(observation);
                }
                chunk->tie_points().tracks.push_back(track);
            }
        }
    }

    std::vector<std::int32_t> disabled() const {
        std::vector<std::int32_t> ids;
        for (const Camera& camera : chunk->cameras()) {
            if (!camera.enabled) {
                ids.push_back(camera.id);
            }
        }
        return ids;
    }

    /// Smallest number of enabled cameras seeing any track.
    std::size_t min_live_views() const {
        std::size_t smallest = static_cast<std::size_t>(-1);
        for (const Track& track : chunk->tie_points().tracks) {
            std::size_t live = 0;
            for (const Observation& observation : track.observations) {
                for (const Camera& camera : chunk->cameras()) {
                    if (camera.id == observation.camera_id && camera.enabled) {
                        ++live;
                    }
                }
            }
            smallest = std::min(smallest, live);
        }
        return smallest;
    }
};

}  // namespace

TEST(ReduceOverlap, KeepsCoverage) {
    Strip strip;
    ASSERT_GE(strip.min_live_views(), 3U);

    const ReduceOverlapOptions options;  // min_views 3, coverage 0.5, limit 0.4
    std::unique_ptr<AbstractCommand> command =
        plan_reduce_overlap(strip.document, strip.chunk->id(), options);
    ASSERT_NE(command, nullptr);
    command->apply(strip.document);

    const std::vector<std::int32_t> gone = strip.disabled();
    EXPECT_FALSE(gone.empty());
    EXPECT_LE(static_cast<double>(gone.size()), 0.4 * kCameras);
    EXPECT_GE(strip.min_live_views(), 3U);
}

TEST(ReduceOverlap, BudgetAndMinViewsAreHonoured) {
    Strip strip;
    ReduceOverlapOptions options;
    options.max_disable_ratio = 0.1;  // at most two of twenty
    std::unique_ptr<AbstractCommand> command =
        plan_reduce_overlap(strip.document, strip.chunk->id(), options);
    ASSERT_NE(command, nullptr);
    command->apply(strip.document);
    EXPECT_LE(strip.disabled().size(), 2U);

    // Demanding every one of the six views leaves nothing to disable.
    Strip tight;
    ReduceOverlapOptions all;
    all.min_views = kWindow;
    EXPECT_EQ(plan_reduce_overlap(tight.document, tight.chunk->id(), all), nullptr);
}

TEST(ReduceOverlap, Undoable) {
    Strip strip;
    UndoStack stack(&strip.document);
    ASSERT_TRUE(stack.undo_label().empty());

    stack.execute(plan_reduce_overlap(strip.document, strip.chunk->id(), ReduceOverlapOptions{}));
    ASSERT_EQ(stack.size(), 1U);  // the whole run is one command
    const std::vector<std::int32_t> after = strip.disabled();
    ASSERT_FALSE(after.empty());

    stack.undo();
    EXPECT_TRUE(strip.disabled().empty());
    stack.redo();
    EXPECT_EQ(strip.disabled(), after);
}

TEST(ReduceOverlap, UndoRestoresCamerasThatWereAlreadyDisabled) {
    Strip strip;
    strip.chunk->cameras().front().enabled = false;
    UndoStack stack(&strip.document);
    stack.execute(plan_reduce_overlap(strip.document, strip.chunk->id(), ReduceOverlapOptions{}));
    stack.undo();
    EXPECT_EQ(strip.disabled(), (std::vector<std::int32_t>{strip.chunk->cameras().front().id}));
}

TEST(ReduceOverlap, OnlySelectedCamerasWhenAsked) {
    Strip strip;
    // Select the two middle cameras; nothing else may be disabled.
    std::vector<std::int32_t> selected;
    for (std::size_t i = 9; i < 11; ++i) {
        strip.chunk->cameras()[i].selected = true;
        selected.push_back(strip.chunk->cameras()[i].id);
    }
    std::unique_ptr<AbstractCommand> command = plan_reduce_overlap(
        strip.document, strip.chunk->id(), ReduceOverlapOptions{}, /*use_selection=*/true);
    ASSERT_NE(command, nullptr);
    command->apply(strip.document);
    for (const std::int32_t id : strip.disabled()) {
        EXPECT_NE(std::find(selected.begin(), selected.end(), id), selected.end());
    }
    EXPECT_FALSE(strip.disabled().empty());
}

TEST(ReduceOverlap, TaskMatchesPlanAndRefusesWithoutTracks) {
    Strip strip;
    Params params = make_params(builtin_registry().require("ReduceOverlap"));
    run_task(builtin_registry(), strip.document, "ReduceOverlap", params);
    const std::vector<std::int32_t> by_task = strip.disabled();

    Strip planned;
    plan_reduce_overlap(planned.document, planned.chunk->id(), ReduceOverlapOptions{})
        ->apply(planned.document);
    EXPECT_EQ(by_task, planned.disabled());
    EXPECT_FALSE(by_task.empty());

    Strip empty;
    empty.chunk->tie_points().tracks.clear();
    EXPECT_THROW(plan_reduce_overlap(empty.document, empty.chunk->id(), ReduceOverlapOptions{}),
                 ValueError);
}

}  // namespace alphashape
