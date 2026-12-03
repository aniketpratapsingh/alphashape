#pragma once

// GuiApp: the state that outlives any window. It owns the settings store, the engine
// Document that the windows edit, the UndoStack bound to that document, and the Theme.
// The JobManager runs engine tasks on a worker thread; while it is busy, everything that would
// replace, save or edit the document throws (the window disables those actions up front).
// The PythonHost (the console's embedded interpreter) is created with the app but starts its
// interpreter only on first use. (The action host arrives with the WP that needs it.)
//
// A QApplication must exist before a GuiApp is constructed.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <QFont>
#include <QObject>
#include <QSettings>
#include <QStringList>

#include "apps/gui/command_line.hpp"
#include "apps/gui/job_manager.hpp"
#include "apps/gui/preferences.hpp"
#include "apps/gui/python_host.hpp"
#include "apps/gui/theme/theme.hpp"
#include "base/utils/log.hpp"
#include "common/commands/command.hpp"
#include "common/core/document.hpp"
#include "common/core/document_lock.hpp"
#include "common/io/lock_file.hpp"

namespace alphashape::gui {

/// Window/tree title fragment for `document` ("Untitled" when it has no path). Pure: it reads
/// the document it is given and takes no lock, so it is safe to call from inside read_document().
QString document_title_of(const Document& document);

class GuiApp : public QObject {
    Q_OBJECT

public:
    /// Applies --reset-settings, loads the bundled fonts, resolves and applies the theme
    /// (--theme, else the stored choice, else dark) and opens or creates the project the
    /// command line asks for. Throws alphashape::Error if --open cannot be read.
    explicit GuiApp(const Options& options, QObject* parent = nullptr);
    ~GuiApp() override;

    QSettings& settings() { return *settings_; }
    Theme& theme() { return theme_; }
    Document& document() { return *document_; }
    UndoStack& undo_stack() { return undo_stack_; }
    JobManager& jobs() { return jobs_; }
    PythonHost& python_host() { return *python_host_; }

    /// Held exclusively by a running task; readers that run alongside jobs take it shared.
    /// Rule for GUI panes: refresh from the document only when no job is active, i.e. on
    /// JobManager::job_finished / busy_changed(false); never read it while busy().
    DocumentLock& document_lock() { return document_lock_; }

    /// Run `fn(const Document&)` under the shared document lock and return its result. Use this
    /// for GUI-thread reads (title, path, ...) so they never overlap a running task's writes.
    template <typename Fn>
    auto read_document(Fn&& fn) const {
        const auto lock = document_lock_.read();
        return std::forward<Fn>(fn)(std::as_const(*document_));
    }
    /// The same document, shared with the job worker so it outlives a swap.
    std::shared_ptr<Document> shared_document() { return document_; }

    /// Called by the job manager after a task ended (also Failed / Cancelled once it had started,
    /// since tasks mutate in place and may leave partial changes). Tasks are not reversible through the
    /// command layer (there is no reversal command for them yet), so the undo history, whose
    /// entries assume the pre-task state, is cleared and the document is marked dirty.
    void task_changed_document();

    /// Switch theme at runtime and remember the choice for the next start.
    void set_theme(ThemeMode mode);

    /// Replace the document with an empty one (to be saved at `path`, if non-empty). Clears
    /// the undo history.
    void new_document(const std::string& path);

    /// Replace the document with the project at `path`. A container that cannot be locked
    /// because it is read-only is still opened, without a lock and with a logged warning
    /// (see opened_read_only()). Any other failure leaves the current document untouched
    /// and propagates alphashape::Error.
    void open_document(const std::string& path);

    /// Write the document to its own path. Throws alphashape::Error on I/O failure, or when
    /// the document has no path yet (use save_document_as()). Marks the document clean.
    void save_document();

    /// Write the document to `path` and make that its path. On failure the path is unchanged
    /// and alphashape::Error propagates. Marks the document clean and records `path` as recent.
    void save_document_as(const std::string& path);

    /// True when the command line asked for a project at startup (--open / --new). The window
    /// uses it to tell "the user asked for an empty project" from "no project is open yet" and
    /// so whether the start screen belongs on screen.
    bool project_requested() const { return project_requested_; }

    /// True when the project currently open could not be locked because the
    /// container is read-only (permissions or a read-only filesystem). The GUI
    /// then opens it without a writer lock and reports a warning.
    bool opened_read_only() const { return opened_read_only_; }

    /// Window title fragment for the current document ("Untitled" when it has no path).
    /// Takes the shared lock itself: call it from the GUI thread outside read_document(),
    /// use document_title_of() for a document you already hold under the lock.
    QString document_title() const;

    /// True when the document differs from what was last loaded or saved. Edits made through
    /// execute()/undo()/redo() maintain it; mark_dirty() covers changes made another way.
    bool dirty() const;
    void mark_dirty();

    /// Run a command through the undo stack, or step the stack. The GUI goes through these (not
    /// through undo_stack() directly) so the dirty flag and undo_changed() stay accurate.
    void execute(std::unique_ptr<AbstractCommand> command);
    void undo();
    void redo();

    /// Group the commands executed until end_macro() into one history entry called `name`
    /// ("Disable 3 photos"), so a multi-item action is one undo step. Groups nest; an unclosed
    /// group is closed when the app goes away. The GUI uses this from a widget that already
    /// checked it is not busy.
    void begin_macro(const std::string& name);
    void end_macro();

    /// Most recently used project paths, newest first (at most kMaxRecentFiles).
    static constexpr int kMaxRecentFiles = 10;
    QStringList recent_files() const;
    void add_recent_file(const QString& path);
    void remove_recent_file(const QString& path);
    void clear_recent_files();

    // --- Preferences (WP-14.20) ---

    /// What the user has chosen, as last loaded or applied.
    const Preferences& preferences() const { return preferences_; }
    /// Store `prefs` and put into effect everything that acts on the process: undo depth, the
    /// recent-files limit, the GPU device mask, the Vulkan validation switch, the log level,
    /// the undo spill directory and the font scale. Emits preferences_changed(). The language
    /// is applied by install_language() (new windows only; an open one keeps its text).
    void apply_preferences(const Preferences& prefs);
    /// Install the interface language the preferences name (or the system one).
    void install_language();
    /// Where the undo history spills large entries: the cache directory preference when it
    /// names a folder, else the open project's own cache.
    std::string undo_cache_dir() const;

Q_SIGNALS:
    /// Emitted by apply_preferences() after the new values are in effect.
    void preferences_changed();
    /// One line for the Log pane: engine log lines, and job start / stage / end notes. Always
    /// emitted on the GUI thread.
    void log_message(alphashape::LogLevel level, const QString& text);
    /// Emitted after new_document() / open_document() swapped the document.
    void document_replaced();
    /// Emitted when the document keeps its content but gets a new file path (Save As).
    void path_changed();
    /// Emitted when the dirty flag may have changed (always after a change, never spuriously
    /// for a no-op).
    void dirty_changed(bool dirty);
    /// Emitted after execute()/undo()/redo(), and after the document was replaced.
    void undo_changed();
    /// Emitted when the document's active chunk changes (the workspace tree or a
    /// job switching its target). Panes that cache the active chunk rebuild.
    void active_chunk_changed(qint32 chunk_id);
    void recent_files_changed();

private:
    std::unique_ptr<QSettings> settings_;
    std::shared_ptr<Document> document_;
    UndoStack undo_stack_;
    /// On-disk writer lock for the open project (WP-11.9); released on replace.
    ProjectLock project_lock_;
    /// Cache directories pinned by Save As so undo spill files in the previous
    /// project cache stay readable until the history that names them is cleared.
    std::vector<std::shared_ptr<void>> pinned_caches_;
    bool opened_read_only_ = false;
    Theme theme_;
    mutable DocumentLock document_lock_;
    JobManager jobs_;
    /// Undo position at the last load/save; npos when that state is no longer reachable
    /// (a new edit overwrote the redo branch that led back to it).
    std::size_t clean_position_ = 0;
    bool force_dirty_ = false;
    bool last_dirty_ = false;
    std::unique_ptr<PythonHost> python_host_;

    QStringList recent_;  ///< authoritative copy of the persisted recent-files list
    Preferences preferences_;
    /// --log-level was given on the command line, which then outranks the preference.
    bool log_level_from_command_line_ = false;
    /// The application font before any font-scale preference touched it.
    QFont base_font_;
    bool base_font_captured_ = false;
    /// The command line named a project (--open, or --new with or without a path).
    bool project_requested_ = false;
    void store_recent_files();
    void put_preferences_in_effect(const Preferences& prefs);
    void require_idle(const char* what) const;
    void reset_dirty_tracking();
    void publish_dirty();
};

}  // namespace alphashape::gui

Q_DECLARE_METATYPE(alphashape::LogLevel)
