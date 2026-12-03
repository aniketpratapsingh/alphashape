#include "common/algorithm/ml/download_models_task.hpp"

#include <cstddef>
#include <string>
#include <vector>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/ml/model_manager.hpp"

namespace alphashape {

void DownloadModelsTask::declare_params(Params& params) const {
    params.declare({"models", ParamType::StringList, std::vector<std::string>{},
                    "Names of the models to download and verify (for example \"u2net\"); "
                    "empty downloads nothing."});
    params.declare({"accept_licence", ParamType::Bool, false,
                    "Record the licences of the listed models as accepted. Set it only after "
                    "the licence has been shown to the user."});
    params.declare({"model_dir", ParamType::String, std::string(),
                    "Model store directory; empty uses ALPHASHAPE_MODEL_DIR or the per-user "
                    "settings directory."});
    params.declare({"url_base", ParamType::String, std::string(),
                    "Fetch <url_base>/<file name> instead of each model's index URL (a mirror "
                    "or a local directory as file:///...); empty uses the index."});
}

std::vector<Stage> DownloadModelsTask::stages() const {
    return {Stage{"download", 0}, Stage{"verify", 0}};
}

void DownloadModelsTask::apply(Document& /*document*/, Params& params, const Progress& progress) {
    const std::vector<std::string> names = params.get_string_list("models");
    const bool accept = params.get_bool("accept_licence");

    if (names.empty()) {
        progress.update("download", 1.0);
        return;
    }

    ml::ModelManagerOptions options;
    options.model_dir = params.get_string("model_dir");
    options.url_base = params.get_string("url_base");
    ml::ModelManager manager(options);

    // Reject unknown names before touching the network or the disk.
    for (const std::string& name : names) {
        (void)manager.entry(name);
    }
    const double count = static_cast<double>(names.size());
    for (std::size_t i = 0; i < names.size(); ++i) {
        if (progress.is_cancelled()) {
            throw CancelledError("DownloadModels was cancelled");
        }
        const std::string& name = names[i];
        if (accept) {
            manager.accept_licence(name);
        }
        const double base = static_cast<double>(i);
        Progress inner;
        inner.cancelled = progress.cancelled;
        inner.report = [&progress, base, count](const std::string& stage, double fraction) {
            progress.update(stage, (base + fraction) / count);
        };
        const std::string path = manager.ensure(name, inner);
        log(LogLevel::Info) << "DownloadModels: " << name << " is ready at " << path;
    }
}

}  // namespace alphashape
