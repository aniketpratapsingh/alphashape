#pragma once

// SampleDialog: "Try the sample project".
//
// A first-time user without photographs of their own gets 18 real drone photographs in one
// click. The dialog explains what will happen (size, source, licence), lets the user choose the
// folder, and downloads nothing until Download is pressed. The transfer runs on a worker thread
// through the Qt-free sample::fetch_sample (HTTPS from this repository: the running
// version's own release first, else the newest one, verified against the SHA256SUMS of the
// release that served it), with a progress bar and a working Cancel.
//
// On success the dialog is accepted and photos() lists the unpacked photographs; MainWindow
// then starts a project from them. A failure (offline, no such release yet, checksum mismatch)
// is shown in the dialog in plain words and the user can try again or close it.
//
// The transfer is a seam (set_fetcher), so tests run the whole dialog against a fake and never
// open a socket.

#include <atomic>
#include <filesystem>
#include <functional>
#include <memory>

#include <QDialog>
#include <QObject>
#include <QString>
#include <QStringList>

#include "common/sample/sample_project.hpp"

class QCloseEvent;
class QLabel;
class QLineEdit;
class QProgressBar;
class QPushButton;

namespace alphashape::gui {

/// How the worker thread reaches the dialog: signals on an object that outlives both (deleted
/// through the event loop). The dialog connects to it; when the dialog is gone the connections
/// are too, so a late signal is dropped.
class SampleRelay : public QObject {
    Q_OBJECT

Q_SIGNALS:
    void progress(int generation, qint64 received, qint64 total);
    void finished(int generation, bool ok, const QStringList& photos, const QString& root,
                  bool cancelled, const QString& error);
};

class SampleDialog : public QDialog {
    Q_OBJECT

public:
    /// The transfer. Runs on a worker thread; it must poll FetchOptions::cancelled and throw
    /// CancelledError (as sample::fetch_sample does).
    using Fetcher = std::function<sample::Extracted(const std::filesystem::path& folder,
                                                    const sample::FetchOptions& options)>;
    /// Asked for a folder when Browse is pressed (empty = cancelled). Default: a folder dialog.
    using BrowseHandler = std::function<QString(const QString& current)>;

    explicit SampleDialog(const QString& initial_folder, QWidget* parent = nullptr);
    ~SampleDialog() override;

    /// The per-user folder the sample is unpacked into unless the user picks another.
    static QString default_folder();

    void set_fetcher(Fetcher fetcher);
    void set_browse_handler(BrowseHandler handler);

    /// Begin the download (what the Download button does). No-op while one is running.
    void start();
    /// True between start() and the transfer's end.
    bool running() const { return running_; }

    /// The unpacked photographs after a successful transfer, as native absolute paths.
    QStringList photos() const { return photos_; }
    /// The folder the sample was unpacked into (its top-level folder), after a success.
    QString sample_root() const { return root_; }
    QString folder() const;

    QLabel* status_label() const { return status_; }
    QLineEdit* folder_edit() const { return folder_edit_; }
    QPushButton* download_button() const { return download_; }
    QPushButton* cancel_button() const { return cancel_; }
    QPushButton* browse_button() const { return browse_; }
    QProgressBar* progress() const { return progress_; }

protected:
    /// Closing while a transfer runs cancels it; the worker ends on its own.
    void reject() override;
    void closeEvent(QCloseEvent* event) override;

private:
    void build_ui();
    void set_running(bool running);
    void on_progress(qint64 received, qint64 total);
    void on_finished(bool ok, const QStringList& unpacked, const QString& root, bool cancelled,
                     const QString& error);
    void on_browse();
    void request_cancel();

    Fetcher fetcher_;
    BrowseHandler browse_handler_;
    std::shared_ptr<SampleRelay> relay_;
    std::shared_ptr<std::atomic<bool>> cancel_flag_;
    QStringList photos_;
    QString root_;
    bool running_ = false;
    /// Incremented per transfer; a finished signal of an older one is ignored.
    int generation_ = 0;

    QLabel* status_ = nullptr;
    QLineEdit* folder_edit_ = nullptr;
    QPushButton* browse_ = nullptr;
    QProgressBar* progress_ = nullptr;
    QPushButton* download_ = nullptr;
    QPushButton* cancel_ = nullptr;
};

}  // namespace alphashape::gui
