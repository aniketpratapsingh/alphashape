// TileCache -- see tile_cache.hpp.

#include "apps/gui/views2d/tile_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>

#include <QCoreApplication>
#include <QElapsedTimer>
#include <QEventLoop>
#include <QMetaObject>
#include <QPointer>
#include <QRunnable>
#include <QThreadPool>

namespace alphashape::gui {

namespace {

/// Worker threads decoding tiles. Decodes are short and independent.
constexpr int kDecodeThreads = 2;

/// The bytes a decoded tile holds. QImage keeps 4 bytes per pixel for the formats the views
/// produce (ARGB32 / RGB32 / Grayscale8 is 1, but the views convert to 32-bit).
std::size_t image_bytes(const QImage& image) {
    if (image.isNull()) {
        return 0;
    }
    return static_cast<std::size_t>(image.sizeInBytes());
}

}  // namespace

struct TileCache::Pool {
    QThreadPool pool;
    int outstanding = 0;

    Pool() {
        pool.setMaxThreadCount(kDecodeThreads);
        pool.setExpiryTimeout(30000);
    }
};

std::size_t TileCache::KeyHash::operator()(const Key& key) const {
    // A cheap mix; the keys are small and the map is bounded by the budget.
    std::size_t h = static_cast<std::size_t>(key.level) * 73856093U;
    h ^= static_cast<std::size_t>(key.tx) * 19349663U;
    h ^= static_cast<std::size_t>(key.ty) * 83492791U;
    return h;
}

/// One decode. Runs on the pool thread and posts the result back to the cache.
class TileDecodeJob : public QRunnable {
public:
    TileDecodeJob(TileCache* owner, TileCache::Reader reader, TileCache::Key key, int generation)
        : owner_(owner), reader_(std::move(reader)), key_(key), generation_(generation) {}

    void run() override;

    /// The cache's apply() is private; this job is its friend.
    static void deliver(TileCache* owner, const TileCache::Result& result);

private:
    QPointer<TileCache> owner_;
    TileCache::Reader reader_;
    TileCache::Key key_;
    int generation_;
};

TileCache::TileCache(QObject* parent) : QObject(parent), pool_(std::make_unique<Pool>()) {}

TileCache::~TileCache() {
    pool_->pool.clear();
    pool_->pool.waitForDone();
}

void TileCache::set_source(Spec spec, Reader reader, QImage overview) {
    ++generation_;
    spec_ = std::move(spec);
    reader_ = std::move(reader);
    overview_ = std::move(overview);
    tiles_.clear();
    pending_.clear();
    lru_.clear();
    bytes_ = 0;
    decoded_tiles_ = 0;
}

void TileCache::clear() {
    set_source(Spec{}, Reader{}, QImage());
}

int TileCache::level_count() const {
    if (spec_.empty()) {
        return 0;
    }
    int levels = 1;
    int w = spec_.grid.width;
    int h = spec_.grid.height;
    while (w > 1 || h > 1) {
        w = std::max(1, w / 2);
        h = std::max(1, h / 2);
        ++levels;
    }
    return levels;
}

int TileCache::factor(int level) const {
    if (level <= 0) {
        return 1;
    }
    // 2^level, clamped so a huge level cannot overflow the shift.
    const int shift = std::min(level, 30);
    return 1 << shift;
}

QSize TileCache::level_size(int level) const {
    if (spec_.empty() || level < 0 || level >= level_count()) {
        return QSize(0, 0);
    }
    const int f = factor(level);
    return QSize(std::max(1, spec_.grid.width / f), std::max(1, spec_.grid.height / f));
}

QSize TileCache::tile_grid(int level) const {
    const QSize size = level_size(level);
    if (size.isEmpty()) {
        return QSize(0, 0);
    }
    return QSize((size.width() + kTileSize - 1) / kTileSize,
                 (size.height() + kTileSize - 1) / kTileSize);
}

bool TileCache::in_range(int level, int tx, int ty) const {
    const QSize grid = tile_grid(level);
    return tx >= 0 && ty >= 0 && tx < grid.width() && ty < grid.height();
}

TileState TileCache::state(int level, int tx, int ty) const {
    if (!in_range(level, tx, ty)) {
        return TileState::Empty;
    }
    const Key key{level, tx, ty};
    if (tiles_.find(key) != tiles_.end()) {
        return TileState::Ready;
    }
    if (pending_.find(key) != pending_.end()) {
        return TileState::Pending;
    }
    return TileState::Empty;
}

QImage TileCache::tile(int level, int tx, int ty) {
    if (!in_range(level, tx, ty)) {
        return QImage();
    }
    const Key key{level, tx, ty};
    const auto it = tiles_.find(key);
    if (it == tiles_.end()) {
        request(level, tx, ty);
        return QImage();
    }
    touch(key);
    return it->second.image;
}

void TileCache::request(int level, int tx, int ty) {
    if (spec_.empty() || !reader_ || !in_range(level, tx, ty)) {
        return;
    }
    const Key key{level, tx, ty};
    if (tiles_.find(key) != tiles_.end() || pending_.find(key) != pending_.end()) {
        return;
    }
    pending_.insert(key);
    ++pool_->outstanding;
    pool_->pool.start(new TileDecodeJob(this, reader_, key, generation_));
}

void TileCache::request_all(int level) {
    const QSize grid = tile_grid(level);
    for (int ty = 0; ty < grid.height(); ++ty) {
        for (int tx = 0; tx < grid.width(); ++tx) {
            request(level, tx, ty);
        }
    }
}

bool TileCache::is_idle() const { return pool_->outstanding == 0; }

bool TileCache::wait_until_idle(int timeout_ms) {
    QElapsedTimer timer;
    timer.start();
    while (!is_idle()) {
        if (timer.elapsed() > timeout_ms) {
            return false;
        }
        QCoreApplication::processEvents(QEventLoop::AllEvents, 20);
    }
    QCoreApplication::processEvents(QEventLoop::AllEvents, 20);
    return is_idle();
}

void TileCache::set_budget(std::size_t bytes) {
    budget_ = bytes;
    evict();
}

void TileCache::touch(const Key& key) {
    const auto it = tiles_.find(key);
    if (it == tiles_.end()) {
        return;
    }
    lru_.erase(it->second.lru);
    lru_.push_front(key);
    it->second.lru = lru_.begin();
}

void TileCache::evict() {
    while (bytes_ > budget_ && !lru_.empty()) {
        const Key key = lru_.back();
        lru_.pop_back();
        const auto it = tiles_.find(key);
        if (it == tiles_.end()) {
            continue;
        }
        bytes_ -= image_bytes(it->second.image);
        tiles_.erase(it);
    }
}

void TileCache::apply(const Result& result) {
    if (pool_->outstanding > 0) {
        --pool_->outstanding;
    }
    if (result.generation != generation_) {
        return;  // the source changed under the decode
    }
    pending_.erase(result.key);
    if (!result.ok || result.image.isNull()) {
        return;
    }
    const auto existing = tiles_.find(result.key);
    if (existing != tiles_.end()) {
        bytes_ -= image_bytes(existing->second.image);
        lru_.erase(existing->second.lru);
        tiles_.erase(existing);
    }
    lru_.push_front(result.key);
    Entry entry;
    entry.image = result.image;
    entry.lru = lru_.begin();
    bytes_ += image_bytes(entry.image);
    tiles_.emplace(result.key, std::move(entry));
    ++decoded_tiles_;
    evict();
    Q_EMIT tile_ready();
}

void TileDecodeJob::deliver(TileCache* owner, const TileCache::Result& result) {
    owner->apply(result);
}

void TileDecodeJob::run() {
    TileCache::Result result;
    result.key = key_;
    result.generation = generation_;
    try {
        result.image = reader_(key_.level, key_.tx, key_.ty);
        result.ok = !result.image.isNull();
    } catch (...) {
        result.ok = false;
    }
    TileCache* owner = owner_.data();
    if (owner == nullptr) {
        return;
    }
    QMetaObject::invokeMethod(
        owner, [owner, result]() { TileDecodeJob::deliver(owner, result); },
        Qt::QueuedConnection);
}

}  // namespace alphashape::gui
