#pragma once

// DEM editing tasks: DemFill, DemErase, DemClipToPolygon, DemUpdate, DemMerge.
//
// Fill, erase, clip and update edit an elevation asset IN PLACE as one undoable
// command (dem_commands.hpp); a host that wants an undo entry builds the
// command with the make_dem_*_command factories (dem_edit.hpp) and executes it
// on its UndoStack. DemMerge creates a NEW elevation asset. None of them runs
// unless asked, and none touches BuildDem.
//
// Polygons come from the `polygon` parameter (plane coordinates of the DEM's
// grid, text form see parse_polygons) and/or the polygons of a shape layer
// (chunk coordinates, mapped into the DEM's plane frame). With neither given a
// task has nothing to edit and does nothing.

#include <string>
#include <vector>

#include "common/algorithm/elevation/dem_sources.hpp"
#include "common/tasks/task.hpp"

namespace alphashape {

/// Parses "x,y;x,y;x,y|x,y;..." into rings: ';' (or whitespace) separates
/// vertices, ',' separates x from y, '|' separates polygons. Empty text yields
/// no ring. Throws ValueError for a malformed number, a vertex without two
/// coordinates or a polygon with fewer than three vertices.
std::vector<elevation::Ring> parse_polygons(const std::string& text);

class DemFillTask : public AbstractTask {
public:
    std::string name() const override { return "DemFill"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

class DemEraseTask : public AbstractTask {
public:
    std::string name() const override { return "DemErase"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

class DemClipToPolygonTask : public AbstractTask {
public:
    std::string name() const override { return "DemClipToPolygon"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

class DemUpdateTask : public AbstractTask {
public:
    std::string name() const override { return "DemUpdate"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

class DemMergeTask : public AbstractTask {
public:
    std::string name() const override { return "DemMerge"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
