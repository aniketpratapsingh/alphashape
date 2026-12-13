#include "common/algorithm/texture/page_store.hpp"

#include <algorithm>
#include <cstddef>
#include <utility>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"

namespace alphashape::texturing {

std::shared_ptr<TexturePageStore> TexturePageStore::create(std::shared_ptr<ScratchDir> scratch,
                                                           const std::string& name, int width,
                                                           int height, int channels,
                                                           int tile_size) {
    if (!scratch) {
        throw ValueError("TexturePageStore: a scratch directory is required");
    }
    if (width < 1 || height < 1) {
        throw ValueError("TexturePageStore: the page must be at least 1 x 1");
    }
    if (channels != 1 && channels != 3 && channels != 4) {
        throw ValueError("TexturePageStore: channels must be 1, 3 or 4");
    }
    TiledRasterOptions<std::uint8_t> options;
    options.tile_size = tile_size;
    options.channels = channels;
    options.grid.width = width;
    options.grid.height = height;
    options.grid.origin_x = 0.0;
    options.grid.origin_y = static_cast<double>(height);
    options.grid.pixel_size_x = 1.0;
    options.grid.pixel_size_y = 1.0;
    options.root = scratch->file(name + "/page");
    options.compression = 1;
    options.memory_cache_bytes = 32ULL * 1024ULL * 1024ULL;
    options.source = "texture page";
    return std::shared_ptr<TexturePageStore>(new TexturePageStore(
        TiledRasterStore<std::uint8_t>::create(options), std::move(scratch)));
}

std::shared_ptr<TexturePageStore> TexturePageStore::open(const std::filesystem::path& root,
                                                         std::shared_ptr<ScratchDir> scratch) {
    return std::shared_ptr<TexturePageStore>(new TexturePageStore(
        TiledRasterStore<std::uint8_t>::open(root), std::move(scratch)));
}

void TexturePageStore::write_tile(int tx, int ty, const std::uint8_t* data) {
    store_.write_tile(tx, ty, data);
}

std::vector<std::uint8_t> TexturePageStore::tile(int tx, int ty) const {
    std::vector<std::uint8_t> out(static_cast<std::size_t>(store_.tile_width(tx)) *
                                  static_cast<std::size_t>(store_.tile_height(ty)) *
                                  static_cast<std::size_t>(store_.channels()));
    if (!store_.read_tile(tx, ty, out.data())) {
        std::fill(out.begin(), out.end(), std::uint8_t{0});
    }
    return out;
}

void TexturePageStore::read_window(int x0, int y0, int w, int h, std::uint8_t* out) const {
    if (x0 < 0 || y0 < 0 || w < 1 || h < 1 || x0 + w > width() || y0 + h > height() ||
        out == nullptr) {
        throw ValueError("TexturePageStore: window outside the page");
    }
    store_.read_window(x0, y0, w, h, std::uint8_t{0}, out);
}

Image TexturePageStore::compose() const {
    if (channels() == 4) {
        throw ValueError("TexturePageStore: a 4-channel page cannot be composed into an Image");
    }
    const std::uint64_t bytes = static_cast<std::uint64_t>(width()) *
                                static_cast<std::uint64_t>(height()) *
                                static_cast<std::uint64_t>(channels());
    if (Log::enabled(LogLevel::Warn)) {
        log(LogLevel::Warn) << "TexturePageStore: composing a " << width() << " x " << height()
                            << " page (" << (bytes >> 20U)
                            << " MiB) into memory; this defeats the out-of-core saving while "
                               "the image lives";
    }
    Image image(width(), height(), channels());
    // Rows of tiles keep the working buffer to one tile row's worth of reads.
    const int ts = tile_size();
    for (int y0 = 0; y0 < height(); y0 += ts) {
        const int h = std::min(ts, height() - y0);
        store_.read_window(0, y0, width(), h, std::uint8_t{0},
                           image.data() + static_cast<std::size_t>(y0) *
                                              static_cast<std::size_t>(width()) *
                                              static_cast<std::size_t>(channels()));
    }
    return image;
}

}  // namespace alphashape::texturing
