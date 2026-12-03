#pragma once

// ModelManagerPage: the "Models" page of Preferences (WP-15.15, M15 section 4.10).
//
// Lists every model of the model manager's index (grouped by task: the machine-learning models
// are downloaded on first use, not shipped) with its status, size and licence, and offers
// Download, Remove and Verify for the selected one, with a progress bar while a transfer or a
// check runs.
//
// The page is self-contained: it is given a ModelManager and touches nothing else, so the
// Preferences dialog only has to host it. Downloads and verifications (which hash a file of
// hundreds of megabytes) run on one worker thread; the GUI thread never blocks and the page
// refuses a second operation while one runs.
//
// Status shown per row:
//   Not downloaded   no file in the store
//   Installed        a file is there; it has not been checked in this session (checking hashes
//                    the file, so opening Preferences does not do it for every model)
//   Downloading      a transfer or a check is running for this model
//   Ready            size and SHA-256 match the pinned values
//   Corrupt          a file is there but does not match (Remove, then Download again)
//   Failed           the last operation ended with an error (the status line says which)
//
// A download first asks for the licence to be accepted (the manager refuses to fetch a model
// whose licence is not accepted). The question, like the confirmation before Remove, goes
// through a replaceable hook so a test can answer it.

#include <atomic>
#include <functional>
#include <memory>
#include <thread>

#include <QString>
#include <QWidget>

#include "common/algorithm/ml/model_manager.hpp"

class QLabel;
class QProgressBar;
class QPushButton;
class QTableWidget;

namespace alphashape::gui {

class ModelManagerPage : public QWidget {
    Q_OBJECT

public:
    explicit ModelManagerPage(std::shared_ptr<ml::ModelManager> manager,
                              QWidget* parent = nullptr);
    ~ModelManagerPage() override;

    /// A page over the default manager (the bundled index, the user's model directory). When
    /// the platform names no model directory the page is a label saying so.
    static QWidget* create_default(QWidget* parent);

    /// Rows of the table (one per model of the index).
    int row_count() const;
    /// The model name shown in `row`, or an empty string.
    QString model_name(int row) const;
    /// The row of `name`, or -1.
    int row_of(const QString& name) const;
    /// The status column of `row` (see the list above).
    QString status_text(int row) const;
    void select_row(int row);
    /// True while a download or a verification runs.
    bool busy() const { return busy_; }
    /// The status line under the table (progress stage, or the last error).
    QString message() const;

    QTableWidget* table() const { return table_; }
    QPushButton* download_button() const { return download_; }
    QPushButton* remove_button() const { return remove_; }
    QPushButton* verify_button() const { return verify_; }
    QProgressBar* progress_bar() const { return progress_; }

    /// Asked before a download: show the model's licence; true = accepted. Default: a question
    /// box naming the licence and the source page.
    using LicenceHandler = std::function<bool(const ml::ModelEntry&)>;
    void set_licence_handler(LicenceHandler handler);
    /// Asked before Remove; true = go ahead. Default: a question box.
    using ConfirmHandler = std::function<bool(const ml::ModelEntry&)>;
    void set_remove_handler(ConfirmHandler handler);

    /// The three buttons' actions; they are no-ops without a selection or while busy.
    void download_selected();
    void remove_selected();
    void verify_selected();

Q_SIGNALS:
    /// A download or verification ended. `error` is empty on success.
    void operation_finished(const QString& model, const QString& error);

private:
    enum class Operation { Download, Verify };
    enum class State { NotDownloaded, Installed, Downloading, Ready, Corrupt, Failed };

    /// The entry of the selected row, or nullptr.
    const ml::ModelEntry* selected_entry() const;
    void populate();
    void set_state(int row, State state);
    void update_buttons();
    void start(Operation operation, const ml::ModelEntry& entry);
    void finish(const QString& model, int status, const QString& error);

    std::shared_ptr<ml::ModelManager> manager_;
    QTableWidget* table_ = nullptr;
    QPushButton* download_ = nullptr;
    QPushButton* remove_ = nullptr;
    QPushButton* verify_ = nullptr;
    QProgressBar* progress_ = nullptr;
    QLabel* message_ = nullptr;
    LicenceHandler licence_handler_;
    ConfirmHandler remove_handler_;
    std::thread worker_;
    std::atomic<bool> cancel_{false};
    bool busy_ = false;
};

}  // namespace alphashape::gui
