#include "common/algorithm/mask/generate_masks_task.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"
#include "common/algorithm/feature/detect_features_task.hpp"
#include "common/algorithm/mask/guided_filter.hpp"
#include "common/algorithm/mask/mask_ops.hpp"
#include "common/algorithm/photos/defocus.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/io/camera_image.hpp"
#include "image/io/image_io.hpp"
#include "model/mesh/render_depth.hpp"

#if defined(ALPHASHAPE_HAVE_ML)
#include "common/algorithm/ml/model_manager.hpp"
#include "common/algorithm/ml/onnx_loader.hpp"
#include "common/algorithm/ml/onnx_session.hpp"
#include "common/algorithm/ml/u2net.hpp"
#endif

namespace alphashape {

namespace fs = std::filesystem;

namespace mask {
namespace {

Mask blank_mask(int width, int height, std::uint8_t fill) {
    Mask out;
    out.width = width;
    out.height = height;
    out.data.assign(static_cast<std::size_t>(width) * static_cast<std::size_t>(height), fill);
    return out;
}

}  // namespace

Mask mask_from_alpha(const RgbaImage& image) {
    Mask out = blank_mask(image.width, image.height, 255);
    if (!image.has_alpha) {
        return out;
    }
    for (std::size_t i = 0; i < out.data.size(); ++i) {
        out.data[i] = mask_byte_set(image.pixels[i * 4U + 3U]) ? 255 : 0;
    }
    return out;
}

bool parse_background_colour(const std::string& text, std::uint8_t rgb[3]) {
    if (text.size() == 7 && text[0] == '#') {
        for (std::size_t i = 1; i < 7; ++i) {
            if (std::isxdigit(static_cast<unsigned char>(text[i])) == 0) {
                return false;
            }
        }
        for (std::size_t c = 0; c < 3; ++c) {
            rgb[c] = static_cast<std::uint8_t>(std::stoi(text.substr(1 + c * 2, 2), nullptr, 16));
        }
        return true;
    }
    int values[3] = {0, 0, 0};
    std::size_t pos = 0;
    for (int c = 0; c < 3; ++c) {
        const std::size_t end = text.find(',', pos);
        const std::string part =
            text.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
        if (part.empty() || (c < 2) != (end != std::string::npos)) {
            return false;
        }
        std::size_t used = 0;
        long value = 0;
        try {
            value = std::stol(part, &used);
        } catch (const std::exception&) {
            return false;
        }
        if (used != part.size() || value < 0 || value > 255) {
            return false;
        }
        values[c] = static_cast<int>(value);
        pos = end == std::string::npos ? text.size() : end + 1;
    }
    for (int c = 0; c < 3; ++c) {
        rgb[c] = static_cast<std::uint8_t>(values[c]);
    }
    return true;
}

void estimate_background_colour(const Image& image, std::uint8_t rgb[3]) {
    if (image.empty()) {
        throw ValueError("cannot estimate the background of an empty image");
    }
    const int w = image.width();
    const int h = image.height();
    const int side = std::min({8, w, h});
    std::vector<std::uint8_t> samples[3];
    const int xs[2] = {0, w - side};
    const int ys[2] = {0, h - side};
    for (const int y0 : ys) {
        for (const int x0 : xs) {
            for (int y = y0; y < y0 + side; ++y) {
                for (int x = x0; x < x0 + side; ++x) {
                    for (int c = 0; c < 3; ++c) {
                        samples[c].push_back(image.at(x, y, image.channels() >= 3 ? c : 0));
                    }
                }
            }
        }
    }
    for (int c = 0; c < 3; ++c) {
        auto& s = samples[c];
        std::nth_element(s.begin(), s.begin() + static_cast<std::ptrdiff_t>(s.size() / 2),
                         s.end());
        rgb[c] = s[s.size() / 2];
    }
}

Mask mask_from_background(const Image& image, const std::uint8_t rgb[3], int tolerance) {
    if (tolerance < 0) {
        throw ValueError("tolerance must be >= 0");
    }
    Mask out = blank_mask(image.width(), image.height(), 255);
    const long limit = static_cast<long>(tolerance) * static_cast<long>(tolerance);
    for (int y = 0; y < image.height(); ++y) {
        for (int x = 0; x < image.width(); ++x) {
            long distance = 0;
            for (int c = 0; c < 3; ++c) {
                const long d = static_cast<long>(image.at(x, y, image.channels() >= 3 ? c : 0)) -
                               static_cast<long>(rgb[c]);
                distance += d * d;
            }
            if (distance <= limit) {
                out.data[static_cast<std::size_t>(y) * static_cast<std::size_t>(image.width()) +
                         static_cast<std::size_t>(x)] = 0;
            }
        }
    }
    return out;
}

std::string resolve_mask_template(const std::string& tmpl, const std::string& filename,
                                  const std::string& camera_label, int index) {
    std::string out;
    for (std::size_t i = 0; i < tmpl.size(); ++i) {
        const char ch = tmpl[i];
        if (ch == '}') {
            throw ValueError("filename_template '" + tmpl + "': unbalanced '}'");
        }
        if (ch != '{') {
            out.push_back(ch);
            continue;
        }
        const std::size_t close = tmpl.find('}', i);
        if (close == std::string::npos) {
            throw ValueError("filename_template '" + tmpl + "': unbalanced '{'");
        }
        const std::string key = tmpl.substr(i + 1, close - i - 1);
        if (key == "filename") {
            out += filename;
        } else if (key == "camera_label") {
            out += camera_label;
        } else if (key == "index") {
            out += std::to_string(index);
        } else {
            throw ValueError("filename_template '" + tmpl + "': unknown placeholder {" + key +
                             "}");
        }
        i = close;
    }
    return out;
}

Mask mask_from_file(const std::string& path, int width, int height) {
    if (width <= 0 || height <= 0) {
        throw ValueError("mask_from_file: the target size must be positive");
    }
    const Image source = read_image(path);
    const FloatImage luminance = source.to_luminance();
    Mask out = blank_mask(width, height, 0);
    const double scale_x = static_cast<double>(source.width()) / static_cast<double>(width);
    const double scale_y = static_cast<double>(source.height()) / static_cast<double>(height);
    for (int y = 0; y < height; ++y) {
        const double sy = (static_cast<double>(y) + 0.5) * scale_y - 0.5;
        for (int x = 0; x < width; ++x) {
            const double sx = (static_cast<double>(x) + 0.5) * scale_x - 0.5;
            const double value =
                static_cast<double>(luminance.sample(static_cast<float>(sx),
                                                     static_cast<float>(sy))) * 255.0;
            out.data[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                     static_cast<std::size_t>(x)] = value >= 127.5 ? 255 : 0;
        }
    }
    return out;
}

Mask mask_from_model(const Mesh& mesh, const Calibration& calibration, const Eigen::Matrix3d& R,
                     const Eigen::Vector3d& t, int width, int height, double max_z_m) {
    const GeoRaster<float> depth = render_depth(mesh, calibration, R, t, width, height);
    Mask kept = blank_mask(width, height, 0);
    for (std::size_t i = 0; i < depth.data.size(); ++i) {
        const double z = static_cast<double>(depth.data[i]);
        const bool covered = z > 0.0;
        kept.data[i] = (covered && (max_z_m <= 0.0 || z <= max_z_m)) ? 255 : 0;
    }
    return dilate(kept, 2);
}

}  // namespace mask

namespace {

enum class Mode { Alpha, File, Background, Model, Ai, Defocus };

/// The ONNX session shared by every camera of an ai run (empty otherwise).
struct AiRuntime {
#if defined(ALPHASHAPE_HAVE_ML)
    std::unique_ptr<ml::OnnxSession> session;
#endif
    int threads = 1;
};

/// Opens the saliency model, or throws an Error that says what to do about it.
AiRuntime open_ai_runtime(const std::string& model_name) {
    const std::string prefix = "GenerateMasks: masking_mode 'ai' is unavailable: ";
    AiRuntime runtime;
#if defined(ALPHASHAPE_HAVE_ML)
    const std::shared_ptr<ml::OnnxLoader> loader = ml::OnnxLoader::shared();
    if (!loader->available()) {
        throw Error(prefix + "ONNX Runtime could not be loaded (" + loader->unavailable_reason() +
                    "). Install the ONNX Runtime shared library or point the engine at it.");
    }
    std::string path;
    try {
        ml::ModelManager manager;
        path = manager.ensure(model_name);
    } catch (const std::exception& e) {
        throw Error(prefix + e.what() +
                    ". The model must be downloaded with its licence accepted (DownloadModels), "
                    "or a verified model file placed in ALPHASHAPE_MODEL_DIR.");
    }
    std::ifstream in(path, std::ios::binary);
    const std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                          std::istreambuf_iterator<char>());
    if (bytes.empty()) {
        throw Error(prefix + "the model file '" + path + "' could not be read");
    }
    runtime.threads = static_cast<int>(std::min(4U, std::max(1U, std::thread::hardware_concurrency())));
    try {
        runtime.session = std::make_unique<ml::OnnxSession>(
            ml::OnnxSession::create_from_memory(bytes, runtime.threads, loader));
    } catch (const std::exception& e) {
        throw Error(prefix + e.what());
    }
#else
    (void)model_name;
    throw Error(prefix + "this build was made without ONNX Runtime support "
                         "(ALPHASHAPE_BUILD_ML=OFF)");
#endif
    return runtime;
}

struct Job {
    std::size_t camera_index = 0;
    const Frame* frame = nullptr;
};

const Frame* frame_of(const Chunk& chunk, const Camera& camera) {
    for (const auto& candidate : chunk.frames()) {
        if (candidate->camera_id() == camera.id) {
            return candidate.get();
        }
    }
    return nullptr;
}

Mode parse_mode(const std::string& text) {
    if (text == "alpha") return Mode::Alpha;
    if (text == "file") return Mode::File;
    if (text == "background") return Mode::Background;
    if (text == "model") return Mode::Model;
    if (text == "ai") return Mode::Ai;
    if (text == "defocus") return Mode::Defocus;
    throw ValueError("GenerateMasks: unknown masking_mode '" + text +
                     "' (alpha, file, background, model, ai, defocus)");
}

mask::Op parse_operation(const std::string& text) {
    if (text == "replace") return mask::Op::Replace;
    if (text == "union") return mask::Op::Union;
    if (text == "intersection") return mask::Op::Intersection;
    if (text == "difference") return mask::Op::Difference;
    throw ValueError("GenerateMasks: unknown operation '" + text +
                     "' (replace, union, intersection, difference)");
}

}  // namespace

void GenerateMasksTask::declare_params(Params& params) const {
    ParamSpec mode("masking_mode", ParamType::String, std::string("background"),
                   "How to build the masks: alpha (the photo's alpha channel), file (a mask "
                   "image per photo), background (the corner colour, within tolerance) or "
                   "model (the silhouette of a model), ai (U2-Net saliency; needs ONNX Runtime and "
                   "the downloaded model) or defocus (masks the out-of-focus regions).");
    mode.choices = {"alpha", "file", "background", "model", "ai", "defocus"};
    params.declare(mode);
    ParamSpec operation("operation", ParamType::String, std::string("replace"),
                        "How the result meets an existing mask: replace, union, intersection "
                        "or difference (existing minus new).");
    operation.choices = {"replace", "union", "intersection", "difference"};
    params.declare(operation);
    params.declare({"cameras", ParamType::StringList, std::vector<std::string>{},
                    "Camera labels to process. Empty means the cameras chosen by apply_to."});
    params.declare({"filename_template", ParamType::String, std::string("{filename}_mask.png"),
                    "File mode: the mask file name. {filename} is the photo's name without "
                    "extension, {camera_label} the camera label, {index} the camera id."});
    params.declare({"path", ParamType::String, std::string(),
                    "File mode: directory of the mask files. Empty means the photo's own "
                    "directory."});
    ParamSpec tolerance("tolerance", ParamType::Int, std::int64_t{10},
                        "Background mode: Euclidean RGB distance (0-255 scale) from the "
                        "background colour that still counts as background.");
    tolerance.minimum = std::int64_t{0};
    tolerance.maximum = std::int64_t{442};
    params.declare(tolerance);
    params.declare({"background_colour", ParamType::String, std::string("auto"),
                    "Background mode: 'auto' samples the four corners (median); otherwise "
                    "'r,g,b' or '#rrggbb'."});
    params.declare({"model_asset_id", ParamType::Int, std::int64_t{-1},
                    "Model mode: the id of the model to render. -1 uses the active model."});
    ParamSpec max_z("max_z_m", ParamType::Float, 0.0,
                    "Model mode: mask surface deeper than this from the camera (camera Z, in "
                    "model units). 0 means no limit.");
    max_z.minimum = 0.0;
    params.declare(max_z);
    params.declare({"ai_model", ParamType::String, std::string("u2net"),
                    "AI mode: the name of the saliency model in the model manager."});
    ParamSpec ai_threshold("ai_threshold", ParamType::Float, 0.5,
                           "AI mode: saliency at or above this is kept (0.1-0.9). Lower keeps "
                           "more, higher masks more.");
    ai_threshold.minimum = 0.1;
    ai_threshold.maximum = 0.9;
    params.declare(ai_threshold);
    ParamSpec blur_threshold("blur_threshold", ParamType::Float, 0.35,
                             "Defocus mode: a pixel whose sharpness is below this fraction of "
                             "the photo's median sharpness is masked.");
    blur_threshold.minimum = 0.0;
    blur_threshold.maximum = 1.0;
    params.declare(blur_threshold);
    params.declare({"fix_coverage", ParamType::Bool, true,
                    "Close small holes in the final mask (relax_coverage)."});
    ParamSpec apply_to("apply_to", ParamType::String, std::string("all"),
                       "Which cameras when 'cameras' is empty: all, selection (selected "
                       "cameras) or enabled (aligned cameras).");
    apply_to.choices = {"all", "selection", "enabled"};
    params.declare(apply_to);
}

std::vector<Stage> GenerateMasksTask::stages() const {
    return {Stage{"generate", 1}, Stage{"commit", 0}};
}

void GenerateMasksTask::apply(Document& document, Params& params, const Progress& progress) {
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("GenerateMasks needs an active chunk");
    }
    const Mode mode = parse_mode(params.get_string("masking_mode"));
    const std::string mode_name = params.get_string("masking_mode");
    const mask::Op operation = parse_operation(params.get_string("operation"));
    const std::string apply_to = params.get_string("apply_to");
    if (apply_to != "all" && apply_to != "selection" && apply_to != "enabled") {
        throw ValueError("GenerateMasks: unknown apply_to '" + apply_to + "'");
    }
    const std::int64_t tolerance = params.get_int("tolerance");
    if (tolerance < 0) {
        throw ValueError("GenerateMasks: tolerance must be >= 0");
    }
    const double max_z = params.get_float("max_z_m");
    const bool fix_coverage = params.get_bool("fix_coverage");
    const std::string ai_model = params.get_string("ai_model");
    [[maybe_unused]] const double ai_threshold = params.get_float("ai_threshold");
    const double blur_threshold = params.get_float("blur_threshold");
    const std::string tmpl = params.get_string("filename_template");
    const std::string directory = params.get_string("path");
    const std::vector<std::string> wanted = params.get_string_list("cameras");

    std::uint8_t fixed_colour[3] = {0, 0, 0};
    const std::string colour_text = params.get_string("background_colour");
    const bool auto_colour = colour_text == "auto";
    if (mode == Mode::Background && !auto_colour &&
        !mask::parse_background_colour(colour_text, fixed_colour)) {
        throw ValueError("GenerateMasks: background_colour '" + colour_text +
                         "' is neither 'auto', 'r,g,b' nor '#rrggbb'");
    }
    if (mode == Mode::File) {
        // Reject a bad template before any work.
        (void)mask::resolve_mask_template(tmpl, "x", "x", 0);
    }

    // AI mode needs ONNX Runtime and the verified model; fail before any work.
    AiRuntime ai;
    if (mode == Mode::Ai) {
        ai = open_ai_runtime(ai_model);
    }

    const Mesh* mesh = nullptr;
    if (mode == Mode::Model) {
        const std::int64_t id = params.get_int("model_asset_id");
        if (id < 0) {
            mesh = &static_cast<const Chunk*>(chunk)->model();
        } else {
            const ModelAsset* slot = find_asset(chunk->models(), static_cast<std::int32_t>(id));
            if (slot == nullptr || !slot->data) {
                throw ValueError("GenerateMasks: no model with id " + std::to_string(id));
            }
            mesh = slot->data.get();
        }
        if (mesh->empty()) {
            throw Error("GenerateMasks: the model has no faces to render");
        }
    }

    // Camera selection.
    for (const std::string& label : wanted) {
        const bool known = std::any_of(chunk->cameras().begin(), chunk->cameras().end(),
                                       [&](const Camera& c) { return c.label == label; });
        if (!known) {
            throw ValueError("GenerateMasks: no camera with label '" + label + "'");
        }
    }
    std::vector<Job> jobs;
    for (std::size_t i = 0; i < chunk->cameras().size(); ++i) {
        const Camera& camera = chunk->cameras()[i];
        const bool named = !wanted.empty();
        if (named) {
            if (std::find(wanted.begin(), wanted.end(), camera.label) == wanted.end()) {
                continue;
            }
        } else if ((apply_to == "selection" && !camera.selected) ||
                   (apply_to == "enabled" && !camera.enabled)) {
            continue;
        }
        const Frame* frame = frame_of(*chunk, camera);
        const bool usable = mode == Mode::Model ? camera.enabled : frame != nullptr;
        if (!usable) {
            if (named) {
                throw Error("GenerateMasks: camera '" + camera.label +
                            (mode == Mode::Model ? "' is not aligned" : "' has no linked image"));
            }
            continue;
        }
        jobs.push_back({i, frame});
    }
    if (jobs.empty()) {
        progress.update("commit", 1.0);
        return;
    }

    std::vector<const Frame*> frame_list;
    for (const Job& job : jobs) {
        if (job.frame != nullptr) frame_list.push_back(job.frame);
    }
    // The AI session threads internally, so cameras run one after another.
    const int concurrency =
        (frame_list.empty() || mode == Mode::Ai) ? 1 : detection_concurrency_for(frame_list);

    const auto total = static_cast<std::ptrdiff_t>(jobs.size());
    std::vector<Mask> generated(jobs.size());
    std::vector<std::string> errors(jobs.size());
    std::vector<std::string> warnings(jobs.size());
    const Chunk& cchunk = *chunk;

    progress.update("generate", 0.0);
    std::ptrdiff_t processed = 0;
    while (processed < total) {
        const std::ptrdiff_t batch_end = std::min<std::ptrdiff_t>(total, processed + concurrency);
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(dynamic, 1) num_threads(concurrency)
#endif
        for (std::ptrdiff_t k = processed; k < batch_end; ++k) {
            const auto idx = static_cast<std::size_t>(k);
            const Camera& camera = cchunk.cameras()[jobs[idx].camera_index];
            try {
                Mask result;
                switch (mode) {
                    case Mode::Alpha: {
                        const RgbaImage image = read_image_rgba(
                            resolve_frame_path(document, jobs[idx].frame->path()).string());
                        if (!image.has_alpha) {
                            warnings[idx] = "camera '" + camera.label +
                                            "': the image has no alpha channel; nothing masked";
                        }
                        result = mask::mask_from_alpha(image);
                        break;
                    }
                    case Mode::File: {
                        const fs::path photo =
                            resolve_frame_path(document, jobs[idx].frame->path());
                        const fs::path dir =
                            directory.empty() ? photo.parent_path()
                                              : resolve_frame_path(document, directory);
                        const std::string name = mask::resolve_mask_template(
                            tmpl, photo.stem().string(), camera.label, camera.id);
                        int width = jobs[idx].frame->width();
                        int height = jobs[idx].frame->height();
                        if (const Sensor* sensor = find_effective_sensor(cchunk, camera)) {
                            const auto size = sensor_pipeline_size(*sensor);
                            width = size.first;
                            height = size.second;
                        }
                        if (width <= 0 || height <= 0) {
                            const ImageInfo info = read_image_info(photo.string());
                            width = info.width;
                            height = info.height;
                        }
                        result = mask::mask_from_file((dir / name).string(), width, height);
                        break;
                    }
                    case Mode::Background: {
                        const Image image = load_camera_image(document, cchunk, camera);
                        std::uint8_t colour[3] = {fixed_colour[0], fixed_colour[1],
                                                  fixed_colour[2]};
                        if (auto_colour) {
                            mask::estimate_background_colour(image, colour);
                        }
                        result = mask::mask_from_background(image, colour,
                                                            static_cast<int>(tolerance));
                        break;
                    }
                    case Mode::Ai: {
#if defined(ALPHASHAPE_HAVE_ML)
                        const Image image = load_camera_image(document, cchunk, camera);
                        const std::vector<float> saliency_map =
                            ml::saliency(image, *ai.session, ai.threads);
                        const auto cutoff = static_cast<float>(ai_threshold);
                        Mask subject = mask::blank_mask(image.width(), image.height(), 0);
                        for (std::size_t i = 0; i < saliency_map.size(); ++i) {
                            subject.data[i] = saliency_map[i] >= cutoff ? 255 : 0;
                        }
                        result = mask::refine_edges(subject, image.to_luminance(), 2, 1e-2);
#else
                        throw Error("GenerateMasks: masking_mode 'ai' needs ONNX Runtime support");
#endif
                        break;
                    }
                    case Mode::Defocus: {
                        const Image image = load_camera_image(document, cchunk, camera);
                        DefocusOptions options;
                        options.relative_threshold = blur_threshold;
                        result = detect_defocus(image.to_luminance(), options);
                        break;
                    }
                    case Mode::Model: {
                        const Sensor& sensor = effective_sensor(cchunk, camera);
                        const Calibration calibration = sensor_pipeline_calibration(sensor);
                        const Eigen::Matrix3d R = camera.pose.block<3, 3>(0, 0);
                        const Eigen::Vector3d t = camera.pose.block<3, 1>(0, 3);
                        result = mask::mask_from_model(*mesh, calibration, R, t,
                                                       calibration.width, calibration.height,
                                                       max_z);
                        break;
                    }
                }
                result.camera_id = camera.id;
                generated[idx] = std::move(result);
            } catch (const std::exception& e) {
                errors[idx] = "camera '" + camera.label + "': " + e.what();
            }
        }
        processed = batch_end;
        progress.update("generate", static_cast<double>(processed) / static_cast<double>(total));
        if (progress.is_cancelled()) {
            throw CancelledError("GenerateMasks was cancelled");
        }
    }
    for (const std::string& error : errors) {
        if (!error.empty()) throw Error(error);
    }
    for (const std::string& warning : warnings) {
        if (!warning.empty()) std::fprintf(stderr, "GenerateMasks: %s\n", warning.c_str());
    }

    // Combine with the existing masks, then commit everything at once.
    for (std::size_t k = 0; k < jobs.size(); ++k) {
        Mask result = std::move(generated[k]);
        result.kind = mode == Mode::Ai ? MaskKind::Ai : MaskKind::Generated;
        result.source = mode == Mode::Ai ? "ai:" + ai_model : mode_name;
        const Mask* existing = chunk->find_mask(result.camera_id);
        if (operation != mask::Op::Replace && existing != nullptr && existing->width == result.width &&
            existing->height == result.height) {
            Mask combined = *existing;
            mask::combine(combined, result, operation);
            combined.kind = result.kind;
            combined.source = result.source;
            result = std::move(combined);
        }
        if (fix_coverage) {
            Mask relaxed = mask::relax_coverage(result);
            result.data = std::move(relaxed.data);
        }
        generated[k] = std::move(result);
    }
    for (Mask& result : generated) {
        chunk->set_mask(std::move(result));
    }
    progress.update("commit", 1.0);
}

}  // namespace alphashape
