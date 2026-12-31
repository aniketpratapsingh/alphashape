#pragma once

// ExportTexture: write the active model's texture pages as image files.
//
// Naming. A single selected page is written to `path` exactly (an extension is
// appended when `path` has none). Several pages without UDIM go to
// "<stem>_<page>.<ext>". With `save_udim` every selected page goes to
// "<stem>.<tile>.<ext>" (tile 1001 for page 0), also for a single page.

#include <string>
#include <utility>
#include <vector>

#include "common/tasks/task.hpp"
#include "image/io/write_formats.hpp"

namespace alphashape {
namespace texturing {

/// The (page, file path) pairs ExportTexture writes. `page` -1 selects every
/// page of `page_count`. Pure naming logic, no file access.
std::vector<std::pair<int, std::string>> texture_export_paths(const std::string& path,
                                                              OutputFormat format, int page,
                                                              int page_count, bool save_udim);

/// The (page, file path) pairs for a multispectral layout: `band_count` page
/// groups of `page_count` pages each, band-major. A single selected page is
/// written to `path` exactly; several pages go to "<stem>_b<band>_<page>.<ext>"
/// so a band's pages sort together, or to "<stem>.<tile>.<ext>" with save_udim.
/// `page` -1 selects every page. Pure naming logic, no file access.
std::vector<std::pair<int, std::string>> multispectral_export_paths(
    const std::string& path, OutputFormat format, int page, int band_count, int page_count,
    bool save_udim);

}  // namespace texturing

class ExportTextureTask : public AbstractTask {
public:
    std::string name() const override { return "ExportTexture"; }
    bool read_only() const override { return true; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
