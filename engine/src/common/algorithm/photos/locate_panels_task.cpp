#include "common/algorithm/photos/locate_panels_task.hpp"

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/markers/tag_families.hpp"
#include "common/algorithm/photos/reflectance.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/io/camera_image.hpp"
#include "image/image.hpp"

namespace alphashape {

void LocateReflectancePanelsTask::declare_params(Params& params) const {
    params.declare({"cameras", ParamType::StringList, std::vector<std::string>{},
                    "Labels of the photos to search; empty selects every camera with a "
                    "linked image."});
    params.declare({"panel_name", ParamType::String, std::string{},
                    "Name the located sheets are filed under (must match a panel given to "
                    "CalibrateReflectance); empty uses tag<id>."});
    params.declare({"tag_family", ParamType::String, std::string("tag36h11"),
                    "AprilTag family printed on the sheet."});
    ParamSpec inset{"inset", ParamType::Float, 30.0,
                    "Pixels the measured area keeps inside the panel border."};
    inset.minimum = 0.0;
    params.declare(inset);
}

std::vector<Stage> LocateReflectancePanelsTask::stages() const {
    return {Stage{"locate", 0}};
}

void LocateReflectancePanelsTask::apply(Document& document, Params& params,
                                        const Progress& progress) {
    const std::vector<std::string> labels = params.get_string_list("cameras");
    const std::string panel_name = params.get_string("panel_name");
    const std::string family_text = params.get_string("tag_family");
    const auto family = parse_tag_family(family_text);
    if (!family) {
        throw ValueError("LocateReflectancePanels: unknown tag family '" + family_text + "'");
    }
    const double inset = params.get_float("inset");

    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("LocateReflectancePanels needs an active chunk");
    }
    for (const std::string& label : labels) {
        const bool found = std::any_of(chunk->cameras().begin(), chunk->cameras().end(),
                                       [&](const Camera& c) { return c.label == label; });
        if (!found) {
            throw ValueError("LocateReflectancePanels: no camera with label '" + label + "'");
        }
    }

    std::vector<std::size_t> selected;
    for (std::size_t i = 0; i < chunk->cameras().size(); ++i) {
        const Camera& camera = chunk->cameras()[i];
        if (!labels.empty() &&
            std::find(labels.begin(), labels.end(), camera.label) == labels.end()) {
            continue;
        }
        const bool has_frame = std::any_of(
            chunk->frames().begin(), chunk->frames().end(),
            [&](const auto& f) { return f != nullptr && f->camera_id() == camera.id; });
        if (has_frame) {
            selected.push_back(i);
        }
    }
    if (selected.empty()) {
        throw ValueError("LocateReflectancePanels: no cameras with a linked image were selected");
    }

    progress.update("locate", 0.0);
    std::size_t done = 0;
    for (std::size_t index : selected) {
        if (progress.is_cancelled()) {
            throw Error("LocateReflectancePanels: cancelled");
        }
        const Image image = load_camera_image(document, *chunk, chunk->cameras()[index]);
        const auto found = locate_reflectance_panel(image, *family, inset);
        Camera& camera = chunk->cameras()[index];
        if (found) {
            camera.meta.set(kMetaReflectancePanel,
                            panel_name.empty() ? "tag" + std::to_string(found->tag_id) : panel_name);
            camera.meta.set(kMetaReflectancePanelId, std::to_string(found->tag_id));
            camera.meta.set(kMetaReflectancePanelDn, format_channel_values(found->median_dn));
        } else if (Log::enabled(LogLevel::Info)) {
            log(LogLevel::Info) << "LocateReflectancePanels: no panel in '" << camera.label << "'";
        }
        ++done;
        progress.update("locate", static_cast<double>(done) / static_cast<double>(selected.size()));
    }
}

}  // namespace alphashape
