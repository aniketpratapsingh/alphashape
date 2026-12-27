#include "common/algorithm/photos/calibrate_reflectance_task.hpp"

#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "base/utils/error.hpp"
#include "common/algorithm/photos/reflectance.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/reflectance_panel.hpp"

namespace alphashape {

void CalibrateReflectanceTask::declare_params(Params& params) const {
    params.declare({"panels", ParamType::StringList, std::vector<std::string>{},
                    "Panels to calibrate with: names stored in the chunk or paths of panel "
                    "CSV files. Required."});
    params.declare({"sun_sensor", ParamType::Bool, false,
                    "Compensate with sun-sensor irradiance (not available yet)."});
    params.declare({"black_level", ParamType::Float, 0.0,
                    "Sensor black level in DN, subtracted before the gain."});
}

std::vector<Stage> CalibrateReflectanceTask::stages() const {
    return {Stage{"calibrate", 0}};
}

void CalibrateReflectanceTask::apply(Document& document, Params& params,
                                     const Progress& progress) {
    if (params.get_bool("sun_sensor")) {
        throw ValueError("sun sensor compensation is not available yet");
    }
    const std::vector<std::string> entries = params.get_string_list("panels");
    if (entries.empty()) {
        throw ValueError("CalibrateReflectance: panels is required");
    }
    const double black = params.get_float("black_level");
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("CalibrateReflectance needs an active chunk");
    }

    std::map<std::string, ReflectancePanel> panels;
    for (const std::string& entry : entries) {
        const std::string key = std::string(kMetaReflectancePanelPrefix) + entry;
        if (const std::string* stored = chunk->meta().find(key)) {
            panels[entry] = deserialize_reflectance_panel(entry, *stored);
            continue;
        }
        if (!std::filesystem::exists(std::filesystem::path(entry))) {
            throw ValueError("CalibrateReflectance: '" + entry +
                             "' is neither a stored panel nor a panel CSV file");
        }
        ReflectancePanel panel = loadReflectancePanelCalibration(entry);
        chunk->meta().set(std::string(kMetaReflectancePanelPrefix) + panel.name,
                          serialize_reflectance_panel(panel));
        panels[panel.name] = panel;
    }

    progress.update("calibrate", 0.0);
    std::size_t calibrated = 0;
    for (Camera& camera : chunk->cameras()) {
        const std::string* name = camera.meta.find(kMetaReflectancePanel);
        const std::string* dn_text = camera.meta.find(kMetaReflectancePanelDn);
        if (name == nullptr || dn_text == nullptr) {
            continue;
        }
        const auto panel = panels.find(*name);
        if (panel == panels.end()) {
            continue;
        }
        const std::vector<double> dn = parse_channel_values(*dn_text);
        if (dn.empty()) {
            throw ValueError("CalibrateReflectance: camera '" + camera.label +
                             "' has a malformed panel measurement");
        }
        const std::vector<double> gains = reflectance_gains(panel->second, dn, black);
        camera.meta.set(kMetaReflectanceGain, format_channel_values(gains));
        char buffer[40];
        std::snprintf(buffer, sizeof(buffer), "%.17g", black);
        camera.meta.set(kMetaReflectanceBlack, buffer);
        ++calibrated;
    }
    if (calibrated == 0) {
        throw ValueError(
            "CalibrateReflectance: no photo was filed under the given panels; run "
            "LocateReflectancePanels with a matching panel_name first");
    }
    progress.update("calibrate", 1.0);
}

}  // namespace alphashape
