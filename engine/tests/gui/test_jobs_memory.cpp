// JobsMemory.*, ScratchSettings.*, MemorySettings.*: the memory and scratch columns of the job
// queue, the budget-failure status and its retry action, and the memory / scratch preferences.
// Offscreen, on the same harness as the other GUI tests. The memory-hungry tasks here are test
// tasks in a private registry; nothing depends on how fast a machine is.

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <variant>
#include <vector>

#include <QLabel>
#include <QPushButton>
#include <QSpinBox>
#include <QSettings>
#include <QTableView>
#include <QtGlobal>

#include "apps/gui/docks/queue_pane.hpp"
#include "apps/gui/jobs/estimate.hpp"
#include "apps/gui/jobs/memory_settings.hpp"
#include "apps/gui/jobs/queue_model.hpp"
#include "apps/gui/jobs/scratch_usage.hpp"
#include "apps/gui/preferences.hpp"
#include "apps/gui/preferences_dialog.hpp"
#include "base/io/scratch_dir.hpp"
#include "base/platform/memory.hpp"
#include "base/platform/process.hpp"
#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "common/core/memory_budget.hpp"
#include "common/tasks/registry.hpp"
#include "harness.hpp"
#include "hold_task.hpp"

using namespace alphashape;
using namespace alphashape::gui;
using alphashape::gui::testing::Gate;
using alphashape::gui::testing::GuiTest;
using alphashape::gui::testing::pump_until;

namespace fs = std::filesystem;

namespace {

constexpr int kWaitMs = 60000;
constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
constexpr std::uint64_t kGiB = 1024ULL * kMiB;

/// Touches `megabytes` of memory, then holds until released: the running job's resident set
/// visibly grows while the test looks at the queue.
class HungryTask : public AbstractTask {
public:
    HungryTask(std::shared_ptr<Gate> release, std::shared_ptr<std::atomic<bool>> started)
        : release_(std::move(release)), started_(std::move(started)) {}
    std::string name() const override { return "HungryTask"; }
    void declare_params(Params& params) const override {
        params.declare({"megabytes", ParamType::Int, std::int64_t{160}, "Memory to touch."});
    }
    TargetType target_type() const override { return TargetType::Chunk; }
    void apply(Document&, Params& params, const Progress& progress) override {
        const std::size_t bytes =
            static_cast<std::size_t>(params.get_int("megabytes")) * 1024U * 1024U;
        std::vector<char> block(bytes, 1);  // touched, so it is resident
        started_->store(true);
        while (!release_->wait(std::chrono::milliseconds(20))) {
            if (progress.is_cancelled()) {
                throw CancelledError("cancelled");
            }
        }
        // Keep the block alive to here.
        if (block.empty()) {
            throw Error("empty block");
        }
    }

private:
    std::shared_ptr<Gate> release_;
    std::shared_ptr<std::atomic<bool>> started_;
};

/// Asks the global budget for more than it has, the way a task with a reservation would.
class BudgetHogTask : public AbstractTask {
public:
    std::string name() const override { return "BudgetHogTask"; }
    void declare_params(Params& params) const override {
        params.declare({"bytes", ParamType::Int, std::int64_t{3} * 1024 * 1024 * 1024,
                        "Bytes to reserve."});
    }
    TargetType target_type() const override { return TargetType::Chunk; }
    void apply(Document&, Params& params, const Progress& progress) override {
        core::MemoryBudget* budget = core::current_budget();
        if (budget == nullptr) {
            throw Error("no budget published");
        }
        const core::BudgetPermit permit = budget->reserve(
            static_cast<std::uint64_t>(params.get_int("bytes")), progress,
            std::chrono::milliseconds(50));
    }
};

/// Keeps the environment and the process-wide limits out of other tests.
class MemoryGuiTest : public GuiTest {
protected:
    void SetUp() override {
        if (qEnvironmentVariableIsSet("ALPHASHAPE_MEMORY_LIMIT_MB")) {
            saved_env_ = qgetenv("ALPHASHAPE_MEMORY_LIMIT_MB");
            had_env_ = true;
            qunsetenv("ALPHASHAPE_MEMORY_LIMIT_MB");
        }
        GuiTest::SetUp();
        release_ = std::make_shared<Gate>();
        started_ = std::make_shared<std::atomic<bool>>(false);
        registry_.register_task(std::make_shared<HungryTask>(release_, started_));
        registry_.register_task(std::make_shared<BudgetHogTask>());
        Chunk& added = app().document().workspace().add_chunk("Chunk 1");
        app().document().set_active_chunk_id(added.id());
    }
    void TearDown() override {
        release_->open();
        GuiTest::TearDown();
        qunsetenv("ALPHASHAPE_MEMORY_LIMIT_MB");
        apply_memory_settings(0, 0);  // back to the platform default
        if (had_env_) {
            qputenv("ALPHASHAPE_MEMORY_LIMIT_MB", saved_env_);
        }
    }

    Params params_for(const char* task) { return make_params(registry_.require(task)); }
    void wait_idle() {
        ASSERT_TRUE(pump_until([&] { return !app().jobs().busy(); }, kWaitMs));
    }

    std::shared_ptr<Gate> release_;
    std::shared_ptr<std::atomic<bool>> started_;
    TaskRegistry registry_;
    QByteArray saved_env_;
    bool had_env_ = false;
};

class JobsMemory : public MemoryGuiTest {};
class ScratchSettings : public MemoryGuiTest {};
class MemorySettings : public MemoryGuiTest {};

QString cell(const JobQueueModel& model, int row, int column) {
    return model.data(model.index(row, column), Qt::DisplayRole).toString();
}

}  // namespace

// --- JobsMemory ------------------------------------------------------------------------------

TEST_F(JobsMemory, RssColumnUpdates) {
    app().jobs().set_registry(&registry_);
    JobQueueModel model(app());
    model.set_scratch_async(false);
    model.set_sample_interval_ms(20);  // the timer, not a direct call, drives the column

    const quint64 id = app().jobs().submit("HungryTask", params_for("HungryTask"));
    ASSERT_TRUE(pump_until([&] { return started_->load(); }, kWaitMs));
    const int row = model.row_of(id);
    ASSERT_GE(row, 0);

    const auto growth = [&]() {
        return model.data(model.index(row, JobQueueModel::RamColumn),
                          JobQueueModel::RamGrowthRole)
            .toULongLong();
    };
    // 160 MB were touched on the worker; allow for allocator slack and a busy machine.
    ASSERT_TRUE(pump_until([&] { return growth() >= 100 * kMiB; }, kWaitMs))
        << "growth " << growth();
    EXPECT_FALSE(cell(model, row, JobQueueModel::RamColumn).isEmpty());
    EXPECT_EQ(cell(model, row, JobQueueModel::StateColumn), QStringLiteral("running"));
    // The estimate shows next to the live figure, with how it was made.
    const std::optional<JobManager::Job> job = app().jobs().job(id);
    ASSERT_TRUE(job.has_value());
    ASSERT_TRUE(job->has_estimate);
    if (job->estimate.peak_ram_bytes > 0) {
        const QString text = cell(model, row, JobQueueModel::RamColumn);
        EXPECT_TRUE(text.contains(QStringLiteral("est.")));
        EXPECT_TRUE(text.contains(QStringLiteral("cold model")) ||
                    text.contains(QStringLiteral("measured")));
    }

    release_->open();
    wait_idle();
    // A finished job keeps the peak it reached.
    EXPECT_GE(growth(), 100 * kMiB);
    EXPECT_TRUE(cell(model, row, JobQueueModel::RamColumn).startsWith(QStringLiteral("peak")));
}

TEST_F(JobsMemory, BudgetErrorSurfaced) {
    app().jobs().set_registry(&registry_);
    std::fprintf(stderr, "[budget-test] step1\n");
    // A tiny budget, through the preference the user would set.
    Preferences prefs = app().preferences();
    prefs.memory_limit_mb = 64;
    app().apply_preferences(prefs);
    ASSERT_EQ(core::MemoryBudget::global().limit(), 64 * kMiB);
    std::fprintf(stderr, "[budget-test] step2\n");

    QueuePane* pane = window().queue_pane();
    ASSERT_NE(pane, nullptr);
    JobQueueModel* model = pane->model();

    Params params = params_for("BudgetHogTask");
    std::fprintf(stderr, "[budget-test] before submit\n");
    const quint64 id = app().jobs().submit("BudgetHogTask", params);
    std::fprintf(stderr, "[budget-test] submitted %llu\n", static_cast<unsigned long long>(id));
    for (int i = 0; i < 200 && app().jobs().busy(); ++i) {
        alphashape::gui::testing::pump(100);
        if (i % 20 == 0) {
            const auto state = app().jobs().state(id);
            std::fprintf(stderr, "[budget-test] waiting, state %d\n", static_cast<int>(state));
        }
    }
    wait_idle();
    std::fprintf(stderr, "[budget-test] step3\n");

    const int row = model->row_of(id);
    ASSERT_GE(row, 0);
    const std::optional<JobManager::Job> job = app().jobs().job(id);
    ASSERT_TRUE(job.has_value());
    EXPECT_EQ(job->state, JobManager::State::Failed);
    // The figures come from the structured error, not from the message text.
    EXPECT_TRUE(job->budget_exceeded);
    EXPECT_EQ(job->budget_need_bytes, 3 * kGiB);
    EXPECT_EQ(job->budget_limit_bytes, 64 * kMiB);

    const QString expected =
        QStringLiteral("memory budget exceeded: need %1, budget %2")
            .arg(QString::fromStdString(platform::format_gb(static_cast<double>(3 * kGiB))),
                 QString::fromStdString(platform::format_gb(static_cast<double>(64 * kMiB))));
    EXPECT_EQ(cell(*model, row, JobQueueModel::StatusColumn), expected);
    EXPECT_TRUE(model->data(model->index(row, 0), JobQueueModel::BudgetExceededRole).toBool());
    std::fprintf(stderr, "[budget-test] step4\n");

    // The retry action is offered for this job, and announces it.
    std::vector<quint64> retried;
    QObject::connect(pane, &QueuePane::retry_requested, pane,
                     [&retried](quint64 requested) { retried.push_back(requested); });
    EXPECT_FALSE(pane->retry_button()->isEnabled());
    ASSERT_TRUE(pane->select_job(id));
    std::fprintf(stderr, "[budget-test] step5\n");
    EXPECT_TRUE(pane->retry_button()->isEnabled());
    pane->retry_button()->click();
    ASSERT_EQ(retried.size(), 1U);
    std::fprintf(stderr, "[budget-test] step6\n");
    EXPECT_EQ(retried.front(), id);
}

TEST_F(JobsMemory, EstimateShowsOutOfCore) {
    // The plan applies each task's own rule to the sizes the estimator derives.
    ChunkFacts facts;
    facts.dem_cells = 20ULL * 1000ULL * 1000ULL;
    facts.depth_map_pixels = 800.0e6;
    facts.depth_map_count = 100.0;
    ChunkFacts::CameraFacts camera;
    camera.enabled = true;
    camera.has_frame = true;
    camera.pixels = 24.0e6;
    facts.cameras.assign(40, camera);

    const Params dem = make_params(builtin_registry().require("BuildDem"));
    const MemoryPlan small_budget = plan_memory("BuildDem", dem, facts, 256 * kMiB);
    ASSERT_TRUE(small_budget.known);
    EXPECT_TRUE(small_budget.out_of_core);
    EXPECT_EQ(small_budget.mode, "auto");
    EXPECT_GT(small_budget.working_set_bytes, 256 * kMiB / 4);
    EXPECT_FALSE(plan_memory("BuildDem", dem, facts, 1024 * kGiB).out_of_core);
    // No limit means no enforcement: never out of core by itself.
    EXPECT_FALSE(plan_memory("BuildDem", dem, facts, 0).out_of_core);

    Params forced_off = dem;
    forced_off.set("out_of_core", ParamValue{std::string("off")});
    EXPECT_FALSE(plan_memory("BuildDem", forced_off, facts, 256 * kMiB).out_of_core);
    Params forced_on = dem;
    forced_on.set("out_of_core", ParamValue{std::string("on")});
    EXPECT_TRUE(plan_memory("BuildDem", forced_on, facts, 1024 * kGiB).out_of_core);
    // refine_edges needs the whole grid: auto steps aside for it, as the task does.
    Params refine = dem;
    refine.set("refine_edges", ParamValue{true});
    EXPECT_FALSE(plan_memory("BuildDem", refine, facts, 256 * kMiB).out_of_core);

    const Params cloud = make_params(builtin_registry().require("BuildPointCloud"));
    EXPECT_TRUE(plan_memory("BuildPointCloud", cloud, facts, 4 * kGiB).out_of_core);
    EXPECT_FALSE(plan_memory("BuildPointCloud", cloud, facts, 4096 * kGiB).out_of_core);
    const Params depth = make_params(builtin_registry().require("BuildDepthMaps"));
    EXPECT_TRUE(plan_memory("BuildDepthMaps", depth, facts, 2 * kGiB).out_of_core);
    Params memory_storage = depth;
    memory_storage.set("depth_storage", ParamValue{std::string("memory")});
    EXPECT_FALSE(plan_memory("BuildDepthMaps", memory_storage, facts, 2 * kGiB).out_of_core);
    const Params ortho = make_params(builtin_registry().require("BuildOrthomosaic"));
    EXPECT_TRUE(plan_memory("BuildOrthomosaic", ortho, facts, 256 * kMiB).out_of_core);
    // A task with no out-of-core path has no plan.
    EXPECT_FALSE(plan_memory("AlignCameras", dem, facts, 2 * kGiB).known);

    // And the queue says so: an out-of-core run's RAM cell carries the note.
    JobQueueModel model(app());
    Params on = dem;
    on.set("out_of_core", ParamValue{std::string("on")});
    const quint64 id = app().jobs().submit("BuildDem", on);
    wait_idle();  // the task has nothing to build from and fails; the plan was made at its start
    const int row = model.row_of(id);
    ASSERT_GE(row, 0);
    EXPECT_TRUE(model.data(model.index(row, 0), JobQueueModel::OutOfCoreRole).toBool());
    EXPECT_TRUE(cell(model, row, JobQueueModel::RamColumn).contains(QStringLiteral("out-of-core")));
}

TEST_F(JobsMemory, RetryPresetsTurnOutOfCoreOn) {
    Params dem = make_params(builtin_registry().require("BuildDem"));
    dem.set("out_of_core", ParamValue{std::string("off")});
    dem.set("out_of_core_tile", ParamValue{std::int64_t{256}});
    std::string out_of_core;
    std::int64_t tile = 0;
    for (const auto& [name, value] : lower_memory_presets("BuildDem", dem)) {
        if (name == "out_of_core") {
            out_of_core = std::get<std::string>(value);
        } else if (name == "out_of_core_tile") {
            tile = std::get<std::int64_t>(value);
        }
    }
    EXPECT_EQ(out_of_core, "on");
    EXPECT_EQ(tile, 256);  // the rest of the job's settings carry over

    const Params depth = make_params(builtin_registry().require("BuildDepthMaps"));
    std::string storage;
    for (const auto& [name, value] : lower_memory_presets("BuildDepthMaps", depth)) {
        if (name == "depth_storage") {
            storage = std::get<std::string>(value);
        }
    }
    EXPECT_EQ(storage, "disk");
}

// --- ScratchSettings -------------------------------------------------------------------------

namespace {

void make_scratch_tree(const fs::path& dir, long long pid, bool with_pid_file,
                       std::chrono::hours age) {
    fs::create_directories(dir);
    std::ofstream(dir / "data.bin") << "scratch";
    if (with_pid_file) {
        std::ofstream(dir / "pid") << pid << '\n';
    }
    fs::last_write_time(dir, fs::file_time_type::clock::now() - age);
}

}  // namespace

TEST_F(ScratchSettings, ClearRemovesStaleOnly) {
    const fs::path parent = fs::path(scratch(QStringLiteral("scratch-parent")).toStdString());
    fs::create_directories(parent);
    constexpr long long kDeadPid = 2000000000LL;
    ASSERT_FALSE(platform::process_is_alive(kDeadPid));
    const long long live_pid = platform::process_id();
    make_scratch_tree(parent / "stale-2000000000", kDeadPid, true, std::chrono::hours(48));
    make_scratch_tree(parent / "stale-nopid-1", 0, false, std::chrono::hours(48));
    make_scratch_tree(parent / "live-job", live_pid, true, std::chrono::hours(48));
    make_scratch_tree(parent / "fresh-job", kDeadPid, true, std::chrono::hours(0));
    std::ofstream(parent / "note.txt") << "not a directory";

    PreferencesDialog dialog(window().update_checker(), app().settings());
    dialog.set_scratch_parents_provider([parent]() { return std::vector<fs::path>{parent}; });

    // Declining the confirmation removes nothing.
    dialog.set_confirm_handler([](const QString&, const QString&) { return false; });
    dialog.clear_scratch_button()->click();
    EXPECT_TRUE(fs::exists(parent / "stale-2000000000"));

    dialog.set_confirm_handler([](const QString&, const QString&) { return true; });
    dialog.clear_scratch_button()->click();
    EXPECT_FALSE(fs::exists(parent / "stale-2000000000"));
    EXPECT_FALSE(fs::exists(parent / "stale-nopid-1"));
    // A running process's folder survives whatever its age; so does a recent one and a plain file.
    EXPECT_TRUE(fs::exists(parent / "live-job"));
    EXPECT_TRUE(fs::exists(parent / "fresh-job"));
    EXPECT_TRUE(fs::exists(parent / "note.txt"));
    EXPECT_FALSE(dialog.scratch_status()->text().isEmpty());
}

TEST_F(ScratchSettings, UsageCountsOnlyNewTreesOfThisProcess) {
    const fs::path parent = fs::path(scratch(QStringLiteral("usage-parent")).toStdString());
    fs::create_directories(parent / "old-77");
    std::ofstream(parent / "old-77" / "a.bin") << std::string(1000, 'a');
    const std::set<std::string> before = list_scratch_names(parent);
    EXPECT_EQ(before.size(), 1U);

    fs::create_directories(parent / "job-77" / "sub");
    std::ofstream(parent / "job-77" / "sub" / "b.bin") << std::string(500, 'b');
    fs::create_directories(parent / "other-88");
    std::ofstream(parent / "other-88" / "c.bin") << std::string(700, 'c');

    const ScratchUsage usage = measure_scratch(parent, before, 77);
    EXPECT_EQ(usage.bytes, 500U);  // not the pre-existing tree, not another process's
    EXPECT_FALSE(usage.truncated);
    // The entry cap bounds the walk.
    EXPECT_TRUE(measure_scratch(parent, before, 77, 1).truncated);
}

// --- MemorySettings --------------------------------------------------------------------------

TEST_F(MemorySettings, LimitPersistsAndApplies) {
    {
        PreferencesDialog dialog(window().update_checker(), app().settings());
        QObject::connect(&dialog, &PreferencesDialog::preferences_changed,
                         [this](const Preferences& prefs) { app().apply_preferences(prefs); });
        EXPECT_EQ(dialog.memory_limit()->value(), 0);  // automatic
        EXPECT_EQ(dialog.scratch_soft_limit()->value(), kDefaultScratchSoftLimitMb);
        dialog.memory_limit()->setValue(512);
        dialog.scratch_soft_limit()->setValue(2048);
    }
    // Stored, and in effect for new jobs.
    EXPECT_EQ(app().preferences().memory_limit_mb, 512);
    EXPECT_EQ(core::MemoryBudget::global().limit(), 512 * kMiB);
    EXPECT_EQ(ScratchDir::default_soft_limit(), 2048 * kMiB);

    // A restart reads it back and applies it before any job runs.
    core::MemoryBudget::set_global_limit(1 * kGiB);
    rebuild(/*reset_settings=*/false);
    EXPECT_EQ(app().preferences().memory_limit_mb, 512);
    EXPECT_EQ(app().preferences().scratch_soft_limit_mb, 2048);
    EXPECT_EQ(core::MemoryBudget::global().limit(), 512 * kMiB);

    // The environment variable wins, and the dialog says so.
    qputenv("ALPHASHAPE_MEMORY_LIMIT_MB", "300");
    Preferences prefs = app().preferences();
    app().apply_preferences(prefs);
    EXPECT_EQ(core::MemoryBudget::global().limit(), 300 * kMiB);
    PreferencesDialog overridden(window().update_checker(), app().settings());
    EXPECT_TRUE(overridden.memory_note()->text().contains(
        QStringLiteral("ALPHASHAPE_MEMORY_LIMIT_MB")));
    qunsetenv("ALPHASHAPE_MEMORY_LIMIT_MB");

    // Back to automatic: the platform default again.
    prefs.memory_limit_mb = 0;
    app().apply_preferences(prefs);
    // (The platform default follows free memory, so only "not the explicit values" is stable.)
    EXPECT_GT(core::MemoryBudget::global().limit(), 0U);
    EXPECT_NE(core::MemoryBudget::global().limit(), 300 * kMiB);
    EXPECT_NE(core::MemoryBudget::global().limit(), 512 * kMiB);
}

TEST_F(MemorySettings, LimitBelongsToTheNextJob) {
    app().jobs().set_registry(&registry_);
    Preferences prefs = app().preferences();
    prefs.memory_limit_mb = 4096;
    app().apply_preferences(prefs);
    ASSERT_EQ(core::MemoryBudget::global().limit(), 4096 * kMiB);

    app().jobs().submit("HungryTask", params_for("HungryTask"));
    ASSERT_TRUE(pump_until([&] { return started_->load(); }, kWaitMs));
    // Changed while a job runs: stored, but not applied until the next job starts.
    prefs.memory_limit_mb = 8192;
    app().apply_preferences(prefs);
    EXPECT_EQ(core::MemoryBudget::global().limit(), 4096 * kMiB);
    release_->open();
    wait_idle();
    app().jobs().submit("BudgetHogTask", params_for("BudgetHogTask"));
    wait_idle();
    EXPECT_EQ(core::MemoryBudget::global().limit(), 8192 * kMiB);
}
