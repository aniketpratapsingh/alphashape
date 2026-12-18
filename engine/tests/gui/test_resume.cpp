// Resume.*: the Queue dock's Resume action. A cancelled job whose task can continue where it
// stopped (it declares a `resume` parameter) offers Resume, which queues it again with resume on
// and every other setting unchanged; a failed job and a task without the parameter do not.
// Offscreen, on the same harness as the other GUI tests, with private test tasks.

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <QPushButton>

#include "apps/gui/docks/queue_pane.hpp"
#include "apps/gui/job_manager.hpp"
#include "base/io/scratch_dir.hpp"
#include "base/utils/error.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/tasks/checkpoint.hpp"
#include "common/tasks/registry.hpp"
#include "harness.hpp"
#include "hold_task.hpp"

using namespace alphashape;
using namespace alphashape::gui;
using alphashape::gui::testing::Gate;
using alphashape::gui::testing::GuiTest;
using alphashape::gui::testing::pump_until;

namespace {

constexpr int kWaitMs = 60000;

/// What the tasks below report back to the test.
struct Seen {
    std::atomic<bool> started{false};
    std::atomic<int> runs{0};
    std::atomic<bool> resume_seen{false};
    std::atomic<std::int64_t> marker{0};
};

/// Holds until released, throws CancelledError when asked to stop. `with_resume` decides whether
/// the task declares the `resume` parameter; `fail` makes it throw a plain Error instead.
class HoldingTask : public AbstractTask {
public:
    HoldingTask(std::string name, bool with_resume, bool fail, std::shared_ptr<Gate> release,
                std::shared_ptr<Seen> seen)
        : name_(std::move(name)),
          with_resume_(with_resume),
          fail_(fail),
          release_(std::move(release)),
          seen_(std::move(seen)) {}
    std::string name() const override { return name_; }
    void declare_params(Params& params) const override {
        params.declare({"marker", ParamType::Int, std::int64_t{0}, "A setting to carry over."});
        if (with_resume_) {
            params.declare({"resume", ParamType::Bool, false, "Continue an interrupted run."});
        }
    }
    TargetType target_type() const override { return TargetType::Chunk; }
    void apply(Document&, Params& params, const Progress& progress) override {
        seen_->runs.fetch_add(1);
        seen_->marker.store(params.get_int("marker"));
        seen_->resume_seen.store(with_resume_ && params.get_bool("resume"));
        seen_->started.store(true);
        if (fail_) {
            throw Error("the task broke");
        }
        while (!release_->wait(std::chrono::milliseconds(20))) {
            if (progress.is_cancelled()) {
                throw CancelledError("cancelled");
            }
        }
    }

private:
    std::string name_;
    bool with_resume_;
    bool fail_;
    std::shared_ptr<Gate> release_;
    std::shared_ptr<Seen> seen_;
};

class Resume : public GuiTest {
protected:
    void SetUp() override {
        GuiTest::SetUp();
        release_ = std::make_shared<Gate>();
        seen_ = std::make_shared<Seen>();
        registry_.register_task(
            std::make_shared<HoldingTask>("ResumableHold", true, false, release_, seen_));
        registry_.register_task(
            std::make_shared<HoldingTask>("PlainHold", false, false, release_, seen_));
        registry_.register_task(
            std::make_shared<HoldingTask>("ResumableFail", true, true, release_, seen_));
        Chunk& added = app().document().workspace().add_chunk("Chunk 1");
        app().document().set_active_chunk_id(added.id());
        window().set_error_handler([](const QString&, const QString&) {});
        app().jobs().set_registry(&registry_);
    }
    void TearDown() override {
        release_->open();
        GuiTest::TearDown();
    }

    Params params_for(const char* task) { return make_params(registry_.require(task)); }
    void wait_idle() {
        ASSERT_TRUE(pump_until([&] { return !app().jobs().busy(); }, kWaitMs));
    }
    /// Create the checkpoint folder a finished run of `task` with `params` would have
    /// left behind (a cancelled resumable task keeps one), so the queue offers Resume.
    ScratchDir make_checkpoint_folder(const char* task, const Params& params) {
        const std::int32_t chunk_id = app().document().active_chunk()->id();
        ScratchDir dir = open_resume_scratch(app().document().path(), task,
                                             params_fingerprint(params), chunk_id);
        std::ofstream(dir.path() / "progress.json", std::ios::binary | std::ios::trunc)
            << "{\"version\":1}\n";
        return dir;
    }
    /// Start `task`, wait until it runs, cancel it and wait until it ended Cancelled.
    quint64 run_and_cancel(const char* task, Params params) {
        seen_->started.store(false);
        const quint64 id = app().jobs().submit(task, std::move(params));
        EXPECT_TRUE(pump_until([&] { return seen_->started.load(); }, kWaitMs));
        app().jobs().cancel(id);
        EXPECT_TRUE(pump_until(
            [&] { return app().jobs().state(id) == JobManager::State::Cancelled; }, kWaitMs));
        return id;
    }

    std::shared_ptr<Gate> release_;
    std::shared_ptr<Seen> seen_;
    TaskRegistry registry_;
};

}  // namespace

TEST_F(Resume, QueueAction) {
    QueuePane* pane = window().queue_pane();
    ASSERT_NE(pane, nullptr);
    ASSERT_NE(pane->resume_button(), nullptr);

    Params params = params_for("ResumableHold");
    params.set("marker", ParamValue{std::int64_t{42}});
    const quint64 id = run_and_cancel("ResumableHold", params);
    wait_idle();
    ScratchDir checkpoint = make_checkpoint_folder("ResumableHold", params);

    // A cancelled job of a resumable task offers Resume, not Retry.
    ASSERT_TRUE(pane->select_job(id));
    EXPECT_TRUE(app().jobs().can_resume(id));
    EXPECT_TRUE(pane->resume_button()->isEnabled());
    EXPECT_FALSE(pane->retry_button()->isEnabled());
    EXPECT_FALSE(pane->cancel_button()->isEnabled());

    // Clicking it queues the same task again, with resume on and the other settings as they were.
    seen_->started.store(false);
    const int runs_before = seen_->runs.load();
    pane->resume_button()->click();
    ASSERT_TRUE(pump_until([&] { return seen_->started.load(); }, kWaitMs));
    EXPECT_EQ(seen_->runs.load(), runs_before + 1);
    EXPECT_TRUE(seen_->resume_seen.load()) << "the re-queued run must have resume on";
    EXPECT_EQ(seen_->marker.load(), 42) << "the other settings must carry over";

    const std::optional<JobManager::Job> original = app().jobs().job(id);
    ASSERT_TRUE(original.has_value());
    EXPECT_FALSE(original->params.get_bool("resume")) << "the cancelled job's record is unchanged";
    const std::vector<JobManager::Job> all = app().jobs().jobs();
    ASSERT_EQ(all.size(), 2U);
    EXPECT_EQ(all.back().task, QStringLiteral("ResumableHold"));
    EXPECT_TRUE(all.back().params.get_bool("resume"));

    release_->open();
    wait_idle();
    EXPECT_EQ(app().jobs().state(all.back().id), JobManager::State::Succeeded);

    // The method behind the button answers 0 for a job that cannot be resumed.
    EXPECT_EQ(app().jobs().resume(all.back().id), 0U) << "a finished job is not resumable";
    checkpoint.discard();
}

TEST_F(Resume, NotOfferedWhenItDoesNotApply) {
    QueuePane* pane = window().queue_pane();
    ASSERT_NE(pane, nullptr);

    // A cancelled job of a task that has no resume parameter.
    const quint64 plain = run_and_cancel("PlainHold", params_for("PlainHold"));
    ASSERT_TRUE(pane->select_job(plain));
    EXPECT_FALSE(app().jobs().can_resume(plain));
    EXPECT_FALSE(pane->resume_button()->isEnabled());
    EXPECT_EQ(app().jobs().resume(plain), 0U);
    EXPECT_EQ(pane->resume_selected(), 0U);

    // A job that failed, whatever its task declares, keeps Retry rather than Resume.
    seen_->started.store(false);
    const quint64 failed = app().jobs().submit("ResumableFail", params_for("ResumableFail"));
    wait_idle();
    EXPECT_EQ(app().jobs().state(failed), JobManager::State::Failed);
    ASSERT_TRUE(pane->select_job(failed));
    EXPECT_FALSE(app().jobs().can_resume(failed));
    EXPECT_FALSE(pane->resume_button()->isEnabled());

    // A cancelled resumable job that left no checkpoint folder (an in-memory run that
    // would start over) does not offer Resume either.
    const Params resumable = params_for("ResumableHold");
    const quint64 no_folder = run_and_cancel("ResumableHold", resumable);
    wait_idle();
    ASSERT_TRUE(pane->select_job(no_folder));
    EXPECT_FALSE(app().jobs().can_resume(no_folder));
    EXPECT_FALSE(pane->resume_button()->isEnabled());
    EXPECT_EQ(app().jobs().resume(no_folder), 0U);

    // The same cancelled job is offered once its checkpoint folder exists.
    ScratchDir checkpoint = make_checkpoint_folder("ResumableHold", resumable);
    ASSERT_TRUE(pane->select_job(failed));
    ASSERT_TRUE(pane->select_job(no_folder));
    EXPECT_TRUE(app().jobs().can_resume(no_folder));
    EXPECT_TRUE(pane->resume_button()->isEnabled());
    checkpoint.discard();

    // Nothing selected: nothing to resume.
    EXPECT_EQ(app().jobs().resume(999999), 0U);
}
