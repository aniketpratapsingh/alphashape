#include "apps/gui/jobs/scratch_usage.hpp"

#include <system_error>

namespace alphashape::gui {

namespace fs = std::filesystem;

std::set<std::string> list_scratch_names(const fs::path& parent) {
    std::set<std::string> names;
    std::error_code ec;
    for (fs::directory_iterator it(parent, ec), end; !ec && it != end; it.increment(ec)) {
        names.insert(it->path().filename().string());
    }
    return names;
}

ScratchUsage measure_scratch(const fs::path& parent, const std::set<std::string>& ignore,
                             long long pid, std::size_t max_entries) {
    ScratchUsage usage;
    const std::string suffix = "-" + std::to_string(pid);
    std::size_t visited = 0;
    std::error_code ec;
    for (fs::directory_iterator top(parent, ec), end; !ec && top != end; top.increment(ec)) {
        const std::string name = top->path().filename().string();
        if (name.size() <= suffix.size() ||
            name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0 ||
            ignore.count(name) != 0) {
            continue;
        }
        std::error_code entry_ec;
        if (top->symlink_status(entry_ec).type() != fs::file_type::directory) {
            continue;
        }
        fs::recursive_directory_iterator walk(top->path(), entry_ec);
        for (; !entry_ec && walk != fs::recursive_directory_iterator(); walk.increment(entry_ec)) {
            if (++visited > max_entries) {
                usage.truncated = true;
                return usage;
            }
            std::error_code file_ec;
            if (walk->symlink_status(file_ec).type() == fs::file_type::regular) {
                const std::uintmax_t size = walk->file_size(file_ec);
                if (!file_ec) {
                    usage.bytes += static_cast<std::uint64_t>(size);
                }
            }
        }
    }
    return usage;
}

}  // namespace alphashape::gui
