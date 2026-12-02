#include "common/algorithm/photos/convert_images_task.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"
#include "common/algorithm/photos/reflectance.hpp"
#include "common/algorithm/photos/undistort_map.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/io/camera_image.hpp"
#include "image/image.hpp"
#include "image/io/write_formats.hpp"
#include "model/camera/vignetting.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

/// Bilinear sample of one channel at continuous coordinates where (0, 0) is the
/// top-left corner of the image (so pixel centres are at +0.5). The caller
/// guarantees the point lies in [0, width] x [0, height].
double sample_channel(const Image& image, double u, double v, int channel) {
    const double x = std::clamp(u - 0.5, 0.0, static_cast<double>(image.width() - 1));
    const double y = std::clamp(v - 0.5, 0.0, static_cast<double>(image.height() - 1));
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = std::min(x0 + 1, image.width() - 1);
    const int y1 = std::min(y0 + 1, image.height() - 1);
    const double fx = x - static_cast<double>(x0);
    const double fy = y - static_cast<double>(y0);
    const double top = static_cast<double>(image.at(x0, y0, channel)) * (1.0 - fx) +
                       static_cast<double>(image.at(x1, y0, channel)) * fx;
    const double bottom = static_cast<double>(image.at(x0, y1, channel)) * (1.0 - fx) +
                          static_cast<double>(image.at(x1, y1, channel)) * fx;
    return top * (1.0 - fy) + bottom * fy;
}

/// The camera's mask as one byte per pixel (255 = use) at `width` x `height`,
/// nearest-neighbour resampled when the mask raster differs. Empty when the
/// camera has no mask.
std::vector<std::uint8_t> mask_alpha(const Chunk& chunk, const Camera& camera, int width,
                                     int height) {
    const Mask* mask = chunk.find_mask(camera.id);
    if (mask == nullptr || !mask->is_valid()) {
        return {};
    }
    std::vector<std::uint8_t> out(static_cast<std::size_t>(width) *
                                  static_cast<std::size_t>(height));
    for (int y = 0; y < height; ++y) {
        const int my = std::min(mask->height - 1,
                                static_cast<int>(static_cast<std::int64_t>(y) * mask->height / height));
        for (int x = 0; x < width; ++x) {
            const int mx = std::min(mask->width - 1,
                                    static_cast<int>(static_cast<std::int64_t>(x) * mask->width / width));
            out[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                static_cast<std::size_t>(x)] = mask->uses_pixel(mx, my) ? 255 : 0;
        }
    }
    return out;
}

std::string csv_field(const std::string& text) {
    if (text.find_first_of(",\"\n") == std::string::npos) {
        return text;
    }
    std::string quoted = "\"";
    for (char c : text) {
        if (c == '"') quoted += '"';
        quoted += c;
    }
    return quoted + "\"";
}

}  // namespace

void ConvertImagesTask::declare_params(Params& params) const {
    params.declare({"cameras", ParamType::StringList, std::vector<std::string>{},
                    "Labels of the photos to convert; empty selects every camera with a "
                    "linked image."});
    params.declare({"path", ParamType::String, std::string{},
                    "Destination directory; created when missing. Required."});
    params.declare({"image_format", ParamType::String, std::string("tif"),
                    "Output format: tif, png, jpg, bmp or tga (exr needs an OpenEXR build)."});
    params.declare({"image_compression", ParamType::String, std::string("LZW"),
                    "TIFF compression: None, LZW or Deflate. Ignored by other formats."});
    ParamSpec quality{"jpeg_quality", ParamType::Int, std::int64_t{90},
                      "JPEG quality, 1 to 100. Ignored by other formats."};
    quality.minimum = std::int64_t{1};
    quality.maximum = std::int64_t{100};
    params.declare(quality);
    params.declare({"undistort", ParamType::Bool, true,
                    "Resample through the sensor's calibration so the copy has no lens "
                    "distortion."});
    params.declare({"calibrate_colors", ParamType::Bool, false,
                    "Apply the sensor's vignetting gain and the camera's reflectance gain (when "
                    "CalibrateReflectance set one) to the pixel values."});
    params.declare({"save_alpha", ParamType::Bool, false,
                    "Store the camera mask as the alpha channel (not available for jpg)."});
    ParamSpec resolution{"resolution", ParamType::Float, 0.0,
                         "Output size relative to the source image; 0 keeps the source size."};
    resolution.minimum = 0.0;
    params.declare(resolution);
}

std::vector<Stage> ConvertImagesTask::stages() const {
    return {Stage{"convert", 0}};
}

void ConvertImagesTask::apply(Document& document, Params& params, const Progress& progress) {
    const std::string destination = params.get_string("path");
    if (destination.empty()) {
        throw ValueError("ConvertImages: path is required");
    }
    const std::string format_text = params.get_string("image_format");
    OutputFormat format = OutputFormat::Tiff;
    if (!parse_output_format(format_text, format)) {
        throw ValueError("ConvertImages: " + output_format_error(format_text));
    }
    const bool undistort = params.get_bool("undistort");
    const bool calibrate_colors = params.get_bool("calibrate_colors");
    const bool save_alpha = params.get_bool("save_alpha");
    const double resolution = params.get_float("resolution");
    if (!(resolution >= 0.0) || !std::isfinite(resolution)) {
        throw ValueError("ConvertImages: resolution must be 0 or positive");
    }
    if (save_alpha && format == OutputFormat::Jpeg) {
        throw ValueError("ConvertImages: save_alpha is not available for jpg; use png, tif, bmp or tga");
    }
    WriteOptions options;
    options.jpeg_quality = static_cast<int>(params.get_int("jpeg_quality"));
    options.tiff_compression = params.get_string("image_compression");
    const std::vector<std::string> labels = params.get_string_list("cameras");

    const Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("ConvertImages needs an active chunk");
    }
    for (const std::string& label : labels) {
        const bool found = std::any_of(chunk->cameras().begin(), chunk->cameras().end(),
                                       [&](const Camera& c) { return c.label == label; });
        if (!found) {
            throw ValueError("ConvertImages: no camera with label '" + label + "'");
        }
    }

    std::vector<const Camera*> selected;
    for (const Camera& camera : chunk->cameras()) {
        if (!labels.empty() &&
            std::find(labels.begin(), labels.end(), camera.label) == labels.end()) {
            continue;
        }
        const Frame* frame = nullptr;
        for (const auto& candidate : chunk->frames()) {
            if (candidate != nullptr && candidate->camera_id() == camera.id) {
                frame = candidate.get();
                break;
            }
        }
        if (frame != nullptr) {
            selected.push_back(&camera);
        }
    }
    if (selected.empty()) {
        throw ValueError("ConvertImages: no cameras with a linked image were selected");
    }

    std::error_code ec;
    fs::create_directories(fs::path(destination), ec);
    if (ec) {
        throw ProjectIOError("ConvertImages: cannot create '" + destination + "': " + ec.message());
    }

    std::set<std::string> used_stems;
    std::vector<std::pair<std::string, std::string>> log_rows;
    std::size_t done = 0;
    progress.update("convert", 0.0);
    for (const Camera* camera : selected) {
        if (progress.is_cancelled()) {
            throw Error("ConvertImages: cancelled");
        }
        const Frame* frame = nullptr;
        for (const auto& candidate : chunk->frames()) {
            if (candidate != nullptr && candidate->camera_id() == camera->id) {
                frame = candidate.get();
                break;
            }
        }
        const Sensor* sensor = find_effective_sensor(*chunk, *camera);
        Image image = load_camera_image(document, *chunk, *camera);

        Calibration calibration;
        const bool have_calibration = sensor != nullptr;
        if (have_calibration) {
            calibration = sensor_pipeline_calibration(*sensor);
        }
        if (calibrate_colors && sensor != nullptr && !sensor->vignetting.empty()) {
            apply_vignetting(image, sensor->vignetting, calibration);
        }
        if (calibrate_colors) {
            // Per-channel reflectance gain from CalibrateReflectance (WP-15.13).
            const std::string* gain_text = camera->meta.find(kMetaReflectanceGain);
            if (gain_text != nullptr) {
                const std::vector<double> gains = parse_channel_values(*gain_text);
                if (!gains.empty()) {
                    const std::string* black_text = camera->meta.find(kMetaReflectanceBlack);
                    const std::vector<double> black =
                        black_text != nullptr ? parse_channel_values(*black_text)
                                              : std::vector<double>{};
                    apply_reflectance_gains(image, gains, black.empty() ? 0.0 : black.front());
                }
            }
        }

        std::vector<std::uint8_t> alpha = mask_alpha(*chunk, *camera, image.width(), image.height());
        const std::vector<std::uint8_t>* alpha_out = nullptr;
        Image output = image;

        const int out_width =
            resolution > 0.0 ? std::max(1, static_cast<int>(std::lround(image.width() * resolution)))
                             : image.width();
        const int out_height =
            resolution > 0.0 ? std::max(1, static_cast<int>(std::lround(image.height() * resolution)))
                             : image.height();

        if (undistort) {
            if (!have_calibration) {
                throw ValueError("ConvertImages: camera '" + camera->label +
                                 "' has no sensor calibration to undistort with");
            }
            // The calibration lives at the sensor's size; an image of another
            // size is addressed through the ratio.
            const UndistortMap map = undistort_map(calibration, out_width, out_height);
            const double kx = static_cast<double>(image.width()) / static_cast<double>(calibration.width);
            const double ky = static_cast<double>(image.height()) / static_cast<double>(calibration.height);
            output = Image(out_width, out_height, image.channels());
            std::vector<std::uint8_t> out_alpha(static_cast<std::size_t>(out_width) *
                                                static_cast<std::size_t>(out_height), 0);
            for (int y = 0; y < out_height; ++y) {
                for (int x = 0; x < out_width; ++x) {
                    const std::size_t index = static_cast<std::size_t>(y) * static_cast<std::size_t>(out_width) +
                                              static_cast<std::size_t>(x);
                    const double u = static_cast<double>(map.source[index].x()) * kx;
                    const double v = static_cast<double>(map.source[index].y()) * ky;
                    if (!std::isfinite(u) || !std::isfinite(v) || u < 0.0 || v < 0.0 ||
                        u > static_cast<double>(image.width()) ||
                        v > static_cast<double>(image.height())) {
                        continue;  // a hole: black, alpha 0
                    }
                    for (int c = 0; c < image.channels(); ++c) {
                        output.at(x, y, c) = static_cast<std::uint8_t>(
                            std::clamp(std::lround(sample_channel(image, u, v, c)), 0L, 255L));
                    }
                    std::uint8_t a = 255;
                    if (!alpha.empty()) {
                        const int sx = std::min(image.width() - 1, static_cast<int>(u));
                        const int sy = std::min(image.height() - 1, static_cast<int>(v));
                        a = alpha[static_cast<std::size_t>(sy) * static_cast<std::size_t>(image.width()) +
                                  static_cast<std::size_t>(sx)];
                    }
                    out_alpha[index] = a;
                }
            }
            alpha = std::move(out_alpha);
        } else if (out_width != image.width() || out_height != image.height()) {
            // Plain rescale without undistortion: bilinear on the pixel grid.
            output = Image(out_width, out_height, image.channels());
            std::vector<std::uint8_t> out_alpha(static_cast<std::size_t>(out_width) *
                                                static_cast<std::size_t>(out_height), 255);
            for (int y = 0; y < out_height; ++y) {
                const double v = (static_cast<double>(y) + 0.5) * image.height() / out_height;
                for (int x = 0; x < out_width; ++x) {
                    const double u = (static_cast<double>(x) + 0.5) * image.width() / out_width;
                    for (int c = 0; c < image.channels(); ++c) {
                        output.at(x, y, c) = static_cast<std::uint8_t>(
                            std::clamp(std::lround(sample_channel(image, u, v, c)), 0L, 255L));
                    }
                    if (!alpha.empty()) {
                        const int sx = std::min(image.width() - 1, static_cast<int>(u));
                        const int sy = std::min(image.height() - 1, static_cast<int>(v));
                        out_alpha[static_cast<std::size_t>(y) * static_cast<std::size_t>(out_width) +
                                  static_cast<std::size_t>(x)] =
                            alpha[static_cast<std::size_t>(sy) * static_cast<std::size_t>(image.width()) +
                                  static_cast<std::size_t>(sx)];
                    }
                }
            }
            alpha = std::move(out_alpha);
        } else if (alpha.empty()) {
            alpha.assign(static_cast<std::size_t>(out_width) * static_cast<std::size_t>(out_height), 255);
        }
        if (save_alpha) {
            if (alpha.empty()) {
                alpha.assign(static_cast<std::size_t>(out_width) * static_cast<std::size_t>(out_height), 255);
            }
            alpha_out = &alpha;
        }

        std::string stem = fs::path(frame->path()).stem().string();
        if (stem.empty()) {
            stem = camera->label;
        }
        std::string unique = stem;
        for (int n = 2; !used_stems.insert(unique).second; ++n) {
            unique = stem + "_" + std::to_string(n);
        }
        const std::string file_name = unique + "." + output_format_extension(format);
        const fs::path target = fs::path(destination) / file_name;
        try {
            write_image_file(target.string(), output, alpha_out, format, options);
        } catch (...) {
            std::error_code ignore;
            fs::remove(target, ignore);
            throw;
        }
        log_rows.emplace_back(camera->label, file_name);
        ++done;
        progress.update("convert", static_cast<double>(done) / static_cast<double>(selected.size()));
    }

    std::ofstream log((fs::path(destination) / "convert.log").string(), std::ios::trunc);
    if (!log) {
        throw ProjectIOError("ConvertImages: cannot write convert.log in '" + destination + "'");
    }
    log << "camera,output\n";
    for (const auto& [label, file] : log_rows) {
        log << csv_field(label) << ',' << csv_field(file) << '\n';
    }
}

}  // namespace alphashape
