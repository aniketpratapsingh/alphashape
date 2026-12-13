#pragma once

// One texture page held on disk as a tiled raster.
//
// A baked page of 8192 x 8192 texels is 200 MB of RGB; a model with several such
// pages does not fit beside the photographs it was baked from. TexturePageStore
// keeps a page as a TiledRasterStore<uint8_t> under a scratch tree, so the baker
// writes it one tile at a time and a consumer reads it back tile by tile. The
// store owns (shares) the scratch tree, so the files live exactly as long as the
// last holder of the page.
//
// Tile geometry. The store's tile size is the baker's tile size, so tile (tx, ty)
// of the store is the atlas rectangle the baker produced in one step. Edge tiles
// are smaller (the last column and row of tiles).
//
// compose() is for consumers that need the whole page as one Image. It allocates
// the full page and logs a warning with its size.

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "base/io/scratch_dir.hpp"
#include "common/core/assets.hpp"
#include "image/image.hpp"
#include "model/raster/tiled_raster_store.hpp"

namespace alphashape::texturing {

class TexturePageStore : public TexturePageSource {
public:
    /// Create an empty page of `width` x `height` pixels with `channels` (1, 3
    /// or 4) 8-bit channels under `<scratch>/<name>`. `tile_size` is a multiple of
    /// 16 in [16, 4096]. Throws ValueError for invalid arguments and
    /// ProjectIOError when the directory cannot be created.
    static std::shared_ptr<TexturePageStore> create(std::shared_ptr<ScratchDir> scratch,
                                                    const std::string& name, int width,
                                                    int height, int channels, int tile_size);

    /// Open a page store written earlier under `root`; `scratch` (may be null)
    /// is kept alive for as long as the page is.
    static std::shared_ptr<TexturePageStore> open(const std::filesystem::path& root,
                                                  std::shared_ptr<ScratchDir> scratch = nullptr);

    int width() const override { return store_.grid().width; }
    int height() const override { return store_.grid().height; }
    int channels() const override { return store_.channels(); }
    int tile_size() const { return store_.tile_size(); }
    int tile_cols() const { return store_.tile_cols(); }
    int tile_rows() const { return store_.tile_rows(); }
    /// Pixel size of tile (tx, ty) (edge tiles are smaller).
    int tile_width(int tx) const { return store_.tile_width(tx); }
    int tile_height(int ty) const { return store_.tile_height(ty); }
    const std::filesystem::path& root() const { return store_.root(); }

    /// Write tile (tx, ty): tile_width(tx) * tile_height(ty) * channels bytes,
    /// row-major and channel-interleaved.
    void write_tile(int tx, int ty, const std::uint8_t* data);

    /// Tile (tx, ty), in the layout write_tile takes. A tile never written reads
    /// as zeros.
    std::vector<std::uint8_t> tile(int tx, int ty) const;

    /// Copy the page rectangle [x0, x0 + w) x [y0, y0 + h) into `out`
    /// (w * h * channels bytes). The rectangle must lie inside the page.
    void read_window(int x0, int y0, int w, int h, std::uint8_t* out) const;

    /// Drop cached tiles and refresh the manifest.
    void flush() { store_.flush(); }

    Image compose() const override;

private:
    TexturePageStore(TiledRasterStore<std::uint8_t> store, std::shared_ptr<ScratchDir> scratch)
        : store_(std::move(store)), scratch_(std::move(scratch)) {}

    mutable TiledRasterStore<std::uint8_t> store_;
    std::shared_ptr<ScratchDir> scratch_;
};

}  // namespace alphashape::texturing
