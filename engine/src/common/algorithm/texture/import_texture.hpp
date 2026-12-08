#pragma once

// ImportTexture: replace the active model's texture pages with image files.
//
// `path` is a file or a glob ('*' and '?' in the file name part). Matches are
// sorted by name, so UDIM-numbered files and "_<page>" files come out in page
// order. With `page` -1 the match count must equal the model's page count; with
// `page` >= 0 exactly one file replaces that page.

#include <string>
#include <vector>

#include "common/tasks/task.hpp"

namespace alphashape {
namespace texturing {

/// Files matching `pattern`, sorted by name. A pattern without wildcards names
/// one file and is returned as is. `extensions` (lower case, no dot) filters the
/// matches when non-empty.
std::vector<std::string> expand_texture_glob(const std::string& pattern,
                                             const std::vector<std::string>& extensions);

}  // namespace texturing

class ImportTextureTask : public AbstractTask {
public:
    std::string name() const override { return "ImportTexture"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
