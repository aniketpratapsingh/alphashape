#pragma once

// PhotosModel: the cameras of the active chunk as a flat icon list for the Photos dock.
//
// One row per camera: the label, the thumbnail, and the badges the user needs to judge a
// photo's state at a glance ("not aligned", "disabled"). The model never holds pointers into
// the document: a row is a small value copy, so the document may be edited or replaced
// underneath it and the model is simply rebuilt.
//
// Thumbnails are decoded off the GUI thread by ThumbnailCache (at most 8 concurrent decodes).
// A row shows a placeholder until its thumbnail is ready; results for a document that has been
// replaced are ignored.
//
// Concurrency rule (see GuiApp): the document is never read while a job is active. refresh()
// then only marks the model stale; the rebuild happens when the job finishes.

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include <QAbstractListModel>
#include <QHash>
#include <QImage>
#include <QObject>
#include <QPixmap>
#include <QString>
#include <QStringList>

namespace alphashape::gui {

class GuiApp;
struct ThumbnailPool;
struct ThumbnailJob;

/// Decodes and scales photo thumbnails on a bounded thread pool, and keeps them in memory by
/// path, revalidating the file's modification time on every lookup.
///
/// Decoding uses the engine's image IO, so every format the project can reference (JPEG, PNG,
/// TIFF) thumbnails the same way. Only QImage crosses the thread boundary; the QPixmap is made
/// on the GUI thread.
class ThumbnailCache : public QObject {
    Q_OBJECT

public:
    /// Longest thumbnail edge; a photo is scaled to fit inside kMaxWidth x kMaxHeight.
    static constexpr int kMaxWidth = 160;
    static constexpr int kMaxHeight = 120;
    /// Decodes allowed to run at once.
    static constexpr int kMaxConcurrent = 8;
    /// Entries kept; the least recently requested beyond this are dropped.
    static constexpr int kMaxEntries = 512;

    explicit ThumbnailCache(QObject* parent = nullptr);
    ~ThumbnailCache() override;

    /// The thumbnail for `path` if it is in memory, else a null pixmap. Queues a decode the
    /// first time a path is asked for, and again after the file changed. Never blocks.
    QPixmap pixmap(const QString& path);

    /// The thumbnail in memory only: no lookup on disk, no decode queued. What a model's
    /// data() returns.
    QPixmap lookup(const QString& path) const;

    /// True when `path` has been decoded and has no thumbnail and never will (missing file,
    /// undecodable). Lets the view say "no preview" instead of "loading".
    bool unavailable(const QString& path) const;

    /// Forget every entry and ignore results still in flight (the document was replaced).
    void clear();

    /// True when a decode has run on a thread other than the GUI thread. Diagnostic, used by
    /// the tests to prove the work really happens off the GUI thread.
    bool decoded_off_gui_thread() const { return off_thread_.load(); }

Q_SIGNALS:
    /// The thumbnail for `path` reached a final state (emitted on the GUI thread).
    void ready(const QString& path);

private:
    friend struct ThumbnailJob;

    struct Entry {
        qint64 mtime = 0;
        QPixmap pixmap;
        bool attempted = false;  ///< a decode finished (successfully or not)
        bool pending = false;    ///< a decode is queued or running
    };

    /// Ask for a decode of `path` as of `mtime` unless one is already on the way.
    void request(const QString& path, qint64 mtime);
    /// A decode finished. `generation` is the cache generation it was started in.
    void deliver(const QString& path, qint64 mtime, quint64 generation, const QImage& image);
    void touch(const QString& path);
    void evict();

    std::unique_ptr<ThumbnailPool> pool_;
    QHash<QString, Entry> entries_;
    QStringList order_;  ///< least recently requested first
    quint64 generation_ = 0;
    std::atomic<bool> off_thread_{false};
};

class PhotosModel : public QAbstractListModel {
    Q_OBJECT

public:
    /// The state badges a row can carry. The model publishes them as roles so a view can pick a
    /// colour from the kind instead of comparing translated text.
    enum Badge {
        NotAlignedBadge = 0,  ///< the camera has no pose yet (amber)
        DisabledBadge,        ///< the user disabled the photo (red)
        LowQualityBadge,      ///< AnalyzeImages ranked it below the 25th percentile (amber)
    };
    Q_ENUM(Badge)

    enum Role {
        CameraIdRole = Qt::UserRole + 1,  ///< int: the camera's id inside the chunk
        ChunkIdRole,                      ///< int: the camera's chunk id
        AlignedRole,                      ///< bool
        EnabledRole,                      ///< bool
        BadgesRole,                       ///< QStringList: the badge texts, in BadgeKindsRole order
        BadgeKindsRole,                   ///< QVariantList of int(Badge)
        ThumbnailStateRole,               ///< int(ThumbnailState)
        QualityRole,                      ///< double 0..1 (AnalyzeImages rank), invalid when not analysed
        CoverageRole,                     ///< double 0..1 (fraction of the mask that is set), invalid without a mask
        CoverageTextRole,                 ///< QString: the coverage badge ("37%"), "no mask" without one
        MaskPreviewRole,                  ///< QImage: the masked region as a hatched overlay at thumbnail size
    };

    /// The order of the list. Default is the camera order of the chunk; the others put the
    /// lowest value first (the photos that need attention) and photos without a value last.
    enum class SortKey { Default, Coverage, Quality };
    Q_ENUM(SortKey)

    /// What the thumbnail for a row is doing.
    enum class ThumbnailState { Pending, Ready, Missing };
    Q_ENUM(ThumbnailState)

    explicit PhotosModel(GuiApp& app, QObject* parent = nullptr);

    int rowCount(const QModelIndex& parent = {}) const override;
    QVariant data(const QModelIndex& index, int role = Qt::DisplayRole) const override;
    Qt::ItemFlags flags(const QModelIndex& index) const override;

    /// Rows before the filter: every camera of the chunk.
    int total_count() const { return static_cast<int>(rows_.size()); }

    /// The active chunk the rows describe, or -1 when the document has no chunks.
    std::int32_t chunk_id() const { return chunk_id_; }
    /// Camera id of `row`, or -1.
    std::int32_t camera_id_at(int row) const;
    /// Row showing `camera_id` under the current filter, or -1.
    int row_for_camera(std::int32_t camera_id) const;
    /// Camera ids in row order (filtered).
    std::vector<std::int32_t> camera_ids() const;
    /// Display label of `row`, or an empty string.
    QString label_at(int row) const;

    /// Case-insensitive substring match on the label. An empty string shows every camera.
    void set_filter(const QString& text);
    QString filter() const { return filter_; }

    void set_sort(SortKey key);
    // Not sort(): that would hide QAbstractItemModel::sort(int, Qt::SortOrder).
    SortKey sort_key() const { return sort_; }
    /// Keep only the photos AnalyzeImages ranked below the 25th percentile of the analysed set.
    void set_low_quality_only(bool enabled);
    bool low_quality_only() const { return low_quality_only_; }
    /// The quality below which a photo counts as low, or a negative value when no photo has
    /// been analysed.
    double low_quality_threshold() const { return quality_threshold_; }

    /// Restrict the list to the cameras that see `marker_id` (a placed projection, or a
    /// prediction from the marker's position or surveyed reference), nearest to the image
    /// centre first. `label` is the marker's label, shown by the pane's filter chip. Passing
    /// nullopt clears the restriction. The set is recomputed on every rebuild, so a finished
    /// georeferencing job or an undo updates it.
    void set_marker_filter(std::optional<std::int32_t> marker_id, const QString& label);
    std::optional<std::int32_t> marker_filter() const { return marker_filter_; }
    QString marker_filter_label() const { return marker_filter_label_; }

    /// Re-read the document. Only marks the model stale while a job is active.
    void refresh();
    bool stale() const { return stale_; }

    /// True from beginResetModel() to endResetModel(). A reset clears the view's selection
    /// (QAbstractItemView::reset -> QItemSelectionModel::reset), and a selection model that does
    /// report it -- a proxy, or a Qt that stops blocking signals there -- would emit
    /// selectionChanged mid-rebuild. A pane that mirrors the selection into shared state must
    /// ignore those clears: the model is being rebuilt, the user did not deselect.
    bool resetting() const { return resetting_; }

    ThumbnailCache& thumbnails() { return *thumbnails_; }

Q_SIGNALS:
    /// A structural rebuild finished and the model is consistent again. Every reset (a finished
    /// job, an undo that changed the camera set, a filter change, a replaced document) ends with
    /// this. The reset dropped the view's row selection while the shared selection still names
    /// the cameras, so a pane re-applies the shared selection here.
    void reset_completed();

private:
    struct Row {
        std::int32_t camera_id = -1;
        QString label;
        QString path;
        bool aligned = false;
        bool enabled = false;
        double quality = -1.0;  ///< camera meta analyze/quality; negative when absent
        double coverage = -1.0;  ///< the camera's mask coverage; negative without a mask
        std::uint64_t mask_revision = 0;

        bool operator==(const Row&) const = default;
    };

    void refresh_after_job();
    void rebuild();
    void rebuild_visible();
    /// The camera ids that see the marker filter, nearest to the image centre first, or an
    /// empty vector when no marker filter is set. Read from the document under the shared lock.
    std::vector<std::int32_t> cameras_for_marker_filter() const;
    void request_thumbnails();
    /// Emit dataChanged for every visible row that shows `path`.
    void thumbnails_changed(const QString& path);
    const Row* row_at(int visible_row) const;
    QString absolute_path(const QString& document_path, const QString& frame_path) const;
    /// beginResetModel()/endResetModel() with resetting_ held across both ends.
    void begin_reset();
    void end_reset();

    /// The hatched mask overlay of one camera, rebuilt when the mask's revision changes.
    struct MaskPreview {
        std::uint64_t revision = 0;
        int width = 0;
        int height = 0;
        QImage image;
    };

    GuiApp& app_;
    ThumbnailCache* thumbnails_ = nullptr;
    QHash<qint32, MaskPreview> previews_;
    SortKey sort_ = SortKey::Default;
    bool low_quality_only_ = false;
    double quality_threshold_ = -1.0;
    std::vector<Row> rows_;
    std::vector<int> visible_;  ///< indices into rows_ after the filter
    QString filter_;
    /// When set, only the cameras that see this marker are visible, in the order
    /// `cameras_seeing_marker` returns them (nearest to the image centre first).
    std::optional<std::int32_t> marker_filter_;
    QString marker_filter_label_;
    std::int32_t chunk_id_ = -1;
    QString document_path_;
    bool stale_ = false;
    bool resetting_ = false;
};

}  // namespace alphashape::gui
