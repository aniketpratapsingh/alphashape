#include "image/io/image_io_rgba.hpp"

#include <cstddef>

#include "base/utils/error.hpp"
#include "image/io/codec.hpp"
#include "image/io/image_io.hpp"

namespace alphashape {

RgbaImage read_image_rgba(const std::string& path) {
    const ImageFormat format = detect_image_format(path);
    Image image;
    std::vector<std::uint8_t> alpha;
    if (format == ImageFormat::Png) {
        const std::vector<std::uint8_t> bytes = image_detail::read_file_bytes(path);
        image = image_detail::png_decode_with_alpha(bytes.data(), bytes.size(), alpha);
    } else if (format == ImageFormat::Tiff) {
        image = image_detail::tiff_decode_with_alpha(path, alpha);
    } else {
        image = read_image(path);  // JPEG / PNM: no alpha, throws on a bad file
    }

    RgbaImage out;
    out.width = image.width();
    out.height = image.height();
    out.has_alpha = !alpha.empty();
    const std::size_t pixel_count =
        static_cast<std::size_t>(out.width) * static_cast<std::size_t>(out.height);
    out.pixels.resize(pixel_count * 4U);
    const int channels = image.channels();
    for (int y = 0; y < out.height; ++y) {
        for (int x = 0; x < out.width; ++x) {
            const std::size_t index =
                static_cast<std::size_t>(y) * static_cast<std::size_t>(out.width) +
                static_cast<std::size_t>(x);
            std::uint8_t* px = &out.pixels[index * 4U];
            if (channels >= 3) {
                px[0] = image.at(x, y, 0);
                px[1] = image.at(x, y, 1);
                px[2] = image.at(x, y, 2);
            } else {
                px[0] = px[1] = px[2] = image.at(x, y, 0);
            }
            px[3] = out.has_alpha ? alpha[index] : static_cast<std::uint8_t>(255);
        }
    }
    return out;
}

}  // namespace alphashape
