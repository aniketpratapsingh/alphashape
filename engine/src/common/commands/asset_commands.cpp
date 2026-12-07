#include "common/commands/asset_commands.hpp"

#include <algorithm>
#include <cctype>
#include <memory>

#include "base/utils/error.hpp"
#include "common/core/chunk.hpp"

namespace alphashape {
namespace {

Chunk& require_chunk(Document& document, std::int32_t chunk_id) {
    for (const std::shared_ptr<Workspace>& workspace : document.workspaces()) {
        if (Chunk* chunk = workspace->find_chunk(chunk_id)) {
            return *chunk;
        }
    }
    throw ValueError("no chunk with id " + std::to_string(chunk_id));
}

std::string lower_case(const std::string& text) {
    std::string out;
    for (const char c : text) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
}

/// What a duplicate takes from the original besides its payload.
struct SlotFields {
    std::string label;
    std::int32_t group_id = -1;
    bool enabled = true;
    Meta meta;
};

template <class Slot>
const Slot& require_slot(const std::vector<Slot>& slots, std::int32_t asset_id) {
    const Slot* slot = find_asset(slots, asset_id);
    if (slot == nullptr || !slot->data) {
        throw ValueError("duplicate asset: no asset with id " + std::to_string(asset_id));
    }
    return *slot;
}

template <class Slot>
SlotFields fields_of(const Slot& slot) {
    SlotFields fields;
    fields.label = slot.label;
    fields.group_id = slot.group_id;
    fields.enabled = slot.enabled;
    fields.meta = slot.meta;
    return fields;
}

template <class Slot>
void apply_fields(std::vector<Slot>& slots, std::int32_t new_id, const SlotFields& fields) {
    Slot* slot = find_asset(slots, new_id);
    if (slot == nullptr) {
        return;
    }
    slot->group_id = fields.group_id;
    slot->enabled = fields.enabled;
    slot->meta = fields.meta;
}

class DuplicateAssetCommand : public AbstractCommand {
public:
    DuplicateAssetCommand(AssetKind kind, std::int32_t chunk_id, std::int32_t asset_id,
                          std::string label)
        : kind_(kind), chunk_id_(chunk_id), asset_id_(asset_id), label_(std::move(label)) {}

    std::string name() const override { return "Duplicate Asset"; }

    void on_prepare(const UndoContext& context) override { context_ = context; }

    void apply(Document& document) override {
        Chunk& chunk = require_chunk(document, chunk_id_);
        SlotFields fields;
        std::unique_ptr<AbstractCommand> add = build_add(chunk, fields);
        const std::int32_t new_id = chunk.next_id();
        add->on_prepare(context_);
        add->apply(document);
        add_ = std::move(add);
        apply_copied_fields(chunk, new_id, fields);
        new_id_ = new_id;
    }

    void revert(Document& document) override {
        if (add_) {
            add_->revert(document);
            add_.reset();
        }
        new_id_ = -1;
    }

    bool is_memory_bounded() const override { return !add_ || add_->is_memory_bounded(); }
    std::size_t retained_bytes() const override { return add_ ? add_->retained_bytes() : 0; }

    /// Id of the copy the last apply created (-1 before apply / after revert).
    std::int32_t new_id() const { return new_id_; }

private:
    std::string label_for(const SlotFields& fields) const {
        return label_.empty() ? fields.label + " copy" : label_;
    }

    /// The typed add command carrying a deep copy of the original's payload.
    std::unique_ptr<AbstractCommand> build_add(Chunk& chunk, SlotFields& fields) const {
        switch (kind_) {
            case AssetKind::PointCloud: {
                const PointCloudAsset& slot = require_slot(chunk.point_clouds(), asset_id_);
                fields = fields_of(slot);
                return make_add_asset_command(chunk_id_, PointCloud(*slot.data),
                                              label_for(fields));
            }
            case AssetKind::Model: {
                const ModelAsset& slot = require_slot(chunk.models(), asset_id_);
                fields = fields_of(slot);
                ModelAsset copy = slot;
                copy.data = std::make_shared<Mesh>(*slot.data);
                return make_add_asset_command(chunk_id_, std::move(copy), label_for(fields));
            }
            case AssetKind::DepthMaps: {
                const DepthMapsAsset& slot = require_slot(chunk.depth_map_sets(), asset_id_);
                fields = fields_of(slot);
                return make_add_asset_command(chunk_id_, std::vector<DepthMap>(*slot.data),
                                              label_for(fields));
            }
            case AssetKind::Elevation: {
                const ElevationAsset& slot = require_slot(chunk.elevations(), asset_id_);
                fields = fields_of(slot);
                return make_add_asset_command(chunk_id_, Elevation(*slot.data),
                                              label_for(fields));
            }
            case AssetKind::Orthomosaic: {
                const OrthomosaicAsset& slot = require_slot(chunk.orthomosaics(), asset_id_);
                fields = fields_of(slot);
                return make_add_asset_command(chunk_id_, Orthomosaic(*slot.data),
                                              label_for(fields));
            }
            case AssetKind::TiledModel: {
                const TiledModelAsset& slot = require_slot(chunk.tiled_models(), asset_id_);
                fields = fields_of(slot);
                return make_add_asset_command(chunk_id_, TiledModel(*slot.data),
                                              label_for(fields));
            }
            case AssetKind::Panorama:
                break;
        }
        throw ValueError("duplicate asset: a panorama cannot be duplicated (a chunk holds one)");
    }

    void apply_copied_fields(Chunk& chunk, std::int32_t new_id, const SlotFields& fields) const {
        switch (kind_) {
            case AssetKind::PointCloud:
                apply_fields(chunk.point_clouds(), new_id, fields);
                break;
            case AssetKind::Model:
                apply_fields(chunk.models(), new_id, fields);
                break;
            case AssetKind::DepthMaps:
                apply_fields(chunk.depth_map_sets(), new_id, fields);
                break;
            case AssetKind::Elevation:
                apply_fields(chunk.elevations(), new_id, fields);
                break;
            case AssetKind::Orthomosaic:
                apply_fields(chunk.orthomosaics(), new_id, fields);
                break;
            case AssetKind::TiledModel:
                apply_fields(chunk.tiled_models(), new_id, fields);
                break;
            case AssetKind::Panorama:
                break;
        }
    }

    AssetKind kind_;
    std::int32_t chunk_id_;
    std::int32_t asset_id_;
    std::string label_;
    UndoContext context_;
    std::unique_ptr<AbstractCommand> add_;
    std::int32_t new_id_ = -1;
};

}  // namespace

std::optional<AssetKind> parse_asset_kind(const std::string& name) {
    const std::string key = lower_case(name);
    if (key == "point_cloud") {
        return AssetKind::PointCloud;
    }
    if (key == "model") {
        return AssetKind::Model;
    }
    if (key == "depth_maps") {
        return AssetKind::DepthMaps;
    }
    if (key == "elevation") {
        return AssetKind::Elevation;
    }
    if (key == "orthomosaic") {
        return AssetKind::Orthomosaic;
    }
    if (key == "tiled_model") {
        return AssetKind::TiledModel;
    }
    return std::nullopt;
}

std::int32_t active_asset_id(const Chunk& chunk, AssetKind kind) {
    switch (kind) {
        case AssetKind::PointCloud:
            return chunk.active_point_cloud_id();
        case AssetKind::Model:
            return chunk.active_model_id();
        case AssetKind::DepthMaps:
            return chunk.active_depth_maps_id();
        case AssetKind::Elevation:
            return chunk.active_elevation_id();
        case AssetKind::Orthomosaic:
            return chunk.active_orthomosaic_id();
        case AssetKind::TiledModel:
            return chunk.active_tiled_model_id();
        case AssetKind::Panorama:
            break;
    }
    return -1;
}

std::unique_ptr<AbstractCommand> make_duplicate_asset_command(AssetKind kind,
                                                              std::int32_t chunk_id,
                                                              std::int32_t asset_id,
                                                              std::string label) {
    return std::make_unique<DuplicateAssetCommand>(kind, chunk_id, asset_id, std::move(label));
}

std::unique_ptr<AbstractCommand> make_add_point_clouds_command(
    std::int32_t chunk_id, std::vector<LabelledCloud> clouds, std::string name) {
    if (clouds.empty()) {
        throw ValueError("add point clouds: nothing to add");
    }
    auto transaction = std::make_unique<CommandTransaction>(std::move(name));
    for (LabelledCloud& item : clouds) {
        transaction->add(
            make_add_asset_command(chunk_id, std::move(item.cloud), std::move(item.label)));
    }
    return transaction;
}

}  // namespace alphashape
