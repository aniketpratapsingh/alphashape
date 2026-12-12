#include "common/io/camera_image.hpp"

#include <cstddef>
#include <cstdlib>
#include <memory>
#include <string>

#include "base/utils/error.hpp"
#include "common/algorithm/photos/add_photos_task.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "image/io/image_io.hpp"
#include "image/operators/downsample.hpp"
#include "model/camera/film_geometry.hpp"

namespace alphashape {
namespace {

std::string camera_name(const Camera& camera) {
    if (!camera.label.empty()) {
        return "camera '" + camera.label + "'";
    }
    return "camera #" + std::to_string(camera.id);
}

/// The stored sample the camera's frames should be decoded from, or -1 for the
/// historical whole-image decode. Only a camera imported with a non-zero
/// `primary_channel` carries the key, so an ordinary import is unchanged.
int primary_channel_of(const Camera& camera) {
    const std::string* value = camera.meta.find(kMetaPrimaryChannel);
    if (value == nullptr || value->empty()) {
        return -1;
    }
    const int channel = std::atoi(value->c_str());
    return channel > 0 ? channel : -1;
}

}  // namespace

std::filesystem::path resolve_frame_path(const Document& document,
                                         const std::string& path) {
    const std::filesystem::path recorded(path);
    if (recorded.is_absolute() || document.path().empty()) {
        return recorded;
    }
    return std::filesystem::path(document.path()).parent_path() / recorded;
}

const Sensor* find_effective_sensor(const Chunk& chunk, const Camera& camera) {
    if (camera.sensor_id < 0 ||
        static_cast<std::size_t>(camera.sensor_id) >= chunk.sensors().size()) {
        return nullptr;
    }
    const Sensor& sensor =
        chunk.sensors()[static_cast<std::size_t>(camera.sensor_id)];
    if (sensor.master_sensor_id < 0) {
        return &sensor;
    }
    if (static_cast<std::size_t>(sensor.master_sensor_id) >=
        chunk.sensors().size()) {
        throw ValueError(camera_name(camera) +
                         " names an out-of-range master sensor");
    }
    return &chunk.sensors()[static_cast<std::size_t>(sensor.master_sensor_id)];
}

const Sensor& effective_sensor(const Chunk& chunk, const Camera& camera) {
    const Sensor* sensor = find_effective_sensor(chunk, camera);
    if (sensor == nullptr) {
        throw ValueError(camera_name(camera) + " has no valid sensor");
    }
    return *sensor;
}

// With the film-normalised invariant enforced on the sensor itself
// (normalise_sensor_film), the pipeline frame IS the stored sensor frame.
std::pair<int, int> sensor_pipeline_size(const Sensor& sensor) {
    return {sensor.width, sensor.height};
}

Calibration sensor_pipeline_calibration(const Sensor& sensor) {
    return sensor.calibration;
}

namespace {

/// The frame path linked to `camera`, resolved against the document directory.
std::string linked_frame_path(const Document& document, const Chunk& chunk,
                              const Camera& camera) {
    for (const std::shared_ptr<Frame>& frame : chunk.frames()) {
        if (frame != nullptr && frame->camera_id() == camera.id) {
            return resolve_frame_path(document, frame->path()).string();
        }
    }
    throw Error(camera_name(camera) + " has no linked frame");
}

/// Bring a decoded frame into the pipeline pixel frame: a film camera's scan is
/// resampled into the film-normalised frame, every other camera's frame stands.
/// Shared by the whole-image and the single-channel loaders so both apply the
/// same film geometry.
Image normalise_camera_frame(const Chunk& chunk, const Camera& camera, Image scan) {
    // A digital camera with no sensor (or a chunk built without sensors, as
    // some digital-only tests do) has no film geometry, so the raw frame
    // stands. A FILM camera without a usable sensor link must never fall back
    // to the raw scan: its keypoints would be in the wrong pixel space.
    const Sensor* sensor = find_effective_sensor(chunk, camera);
    if (sensor == nullptr) {
        bool film_camera = camera.film_transform.has_value() ||
                           !camera.fiducial_pixels.empty();
        for (const Sensor& candidate : chunk.sensors()) {
            film_camera = film_camera || candidate.film.enabled;
        }
        if (film_camera) {
            throw Error(camera_name(camera) +
                        " is a film camera but its sensor link is missing");
        }
        return scan;
    }
    if (!sensor->film.enabled) {
        return scan;
    }
    if (!camera.film_transform.has_value()) {
        throw Error(camera_name(camera) +
                    " is a film camera without a film transform; run "
                    "DetectFiducials first");
    }
    if (!film_geometry_complete(sensor->film)) {
        throw Error(camera_name(camera) +
                    " has no film-normalised geometry; run CalibrateFiducials "
                    "with a resolution first");
    }
    return resample_film_image(scan, *camera.film_transform, sensor->film);
}

}  // namespace

Image load_camera_image(const Document& document, const Chunk& chunk,
                        const Camera& camera) {
    const std::string frame_path = linked_frame_path(document, chunk, camera);
    const int channel = primary_channel_of(camera);
    const Image scan = channel >= 0 ? read_image_channel(frame_path, channel)
                                    : read_image(frame_path);
    return normalise_camera_frame(chunk, camera, scan);
}

FloatImage load_camera_luminance_downscaled(const Document& document, const Chunk& chunk,
                                            const Camera& camera, int factor) {
    if (factor < 1) {
        throw ValueError("load_camera_luminance_downscaled: factor must be >= 1");
    }
    // The shortcut applies when the pipeline frame IS the decoded frame: no
    // stored-channel selection and no film resampling. Anything else keeps the
    // full path, whose resampling the reduced decode cannot reproduce.
    const Sensor* sensor = find_effective_sensor(chunk, camera);
    const bool film = camera.film_transform.has_value() || !camera.fiducial_pixels.empty() ||
                      (sensor != nullptr && sensor->film.enabled);
    if (!film && primary_channel_of(camera) < 0) {
        return read_luminance_downscaled(linked_frame_path(document, chunk, camera), factor);
    }
    return downsample_box(load_camera_image(document, chunk, camera).to_luminance(), factor);
}

Image load_camera_channel(const Document& document, const Chunk& chunk,
                          const Camera& camera, int channel) {
    if (channel < 0) {
        throw ValueError("load_camera_channel: channel must be >= 0");
    }
    const std::string frame_path = linked_frame_path(document, chunk, camera);
    return normalise_camera_frame(chunk, camera, read_image_channel(frame_path, channel));
}

}  // namespace alphashape
