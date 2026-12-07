#include "common/commands/model_group_commands.hpp"

#include <algorithm>
#include <string>
#include <utility>

#include "base/utils/error.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"

namespace alphashape {
namespace {

Chunk& require_chunk(Document& document, std::int32_t chunk_id) {
    for (auto& workspace : document.workspaces()) {
        if (Chunk* chunk = workspace->find_chunk(chunk_id)) {
            return *chunk;
        }
    }
    throw ValueError("no chunk with id " + std::to_string(chunk_id));
}

ModelGroup* find_group(Chunk& chunk, std::int32_t id) {
    for (ModelGroup& group : chunk.model_groups()) {
        if (group.id == id) {
            return &group;
        }
    }
    return nullptr;
}

ModelAsset* find_model(Chunk& chunk, std::int32_t id) {
    for (ModelAsset& model : chunk.models()) {
        if (model.id == id) {
            return &model;
        }
    }
    return nullptr;
}

void drop_member(std::vector<std::int32_t>& members, std::int32_t id) {
    members.erase(std::remove(members.begin(), members.end(), id), members.end());
}

/// Shared staging: the group list, every model's group back-reference and the
/// id counter are all a model-group command can change.
class ModelGroupCommand : public StagedMutation {
protected:
    explicit ModelGroupCommand(std::int32_t chunk_id) : chunk_id_(chunk_id) {}

    Chunk& target(Document& document) const { return require_chunk(document, chunk_id_); }

    void stage(Document& document) override {
        Chunk& chunk = target(document);
        groups_ = chunk.model_groups();
        next_id_ = chunk.next_id();
        back_refs_.clear();
        for (const ModelAsset& model : chunk.models()) {
            back_refs_.emplace_back(model.id, model.group_id);
        }
    }

    void restore(Document& document) override {
        Chunk& chunk = target(document);
        chunk.model_groups() = groups_;
        chunk.set_next_id(next_id_);
        for (const auto& [id, group] : back_refs_) {
            if (ModelAsset* model = find_model(chunk, id)) {
                model->group_id = group;
            }
        }
    }

private:
    std::int32_t chunk_id_;
    std::vector<ModelGroup> groups_;
    std::int32_t next_id_ = 0;
    std::vector<std::pair<std::int32_t, std::int32_t>> back_refs_;
};

class AddModelGroupCommand final : public ModelGroupCommand {
public:
    AddModelGroupCommand(std::int32_t chunk_id, std::string label)
        : ModelGroupCommand(chunk_id), label_(std::move(label)) {}
    std::string name() const override { return "Add Model Group"; }

protected:
    void validate(Document& document) override { (void)target(document); }
    void commit(Document& document) override {
        Chunk& chunk = target(document);
        ModelGroup group;
        group.id = chunk.allocate_id();
        group.label = label_.empty() ? "Model Group" : label_;
        chunk.model_groups().push_back(std::move(group));  // ids only grow: stays sorted
    }

private:
    std::string label_;
};

class RemoveModelGroupCommand final : public ModelGroupCommand {
public:
    RemoveModelGroupCommand(std::int32_t chunk_id, std::int32_t group_id)
        : ModelGroupCommand(chunk_id), group_id_(group_id) {}
    std::string name() const override { return "Remove Model Group"; }

protected:
    void validate(Document& document) override {
        if (find_group(target(document), group_id_) == nullptr) {
            throw ValueError("no model group with id " + std::to_string(group_id_));
        }
    }
    void commit(Document& document) override {
        Chunk& chunk = target(document);
        auto& groups = chunk.model_groups();
        groups.erase(std::remove_if(groups.begin(), groups.end(),
                                    [&](const ModelGroup& g) { return g.id == group_id_; }),
                     groups.end());
        for (ModelAsset& model : chunk.models()) {
            if (model.group_id == group_id_) {
                model.group_id = -1;
            }
        }
    }

private:
    std::int32_t group_id_;
};

class MoveModelsToGroupCommand final : public ModelGroupCommand {
public:
    MoveModelsToGroupCommand(std::int32_t chunk_id, std::vector<std::int32_t> ids,
                             std::int32_t group_id)
        : ModelGroupCommand(chunk_id), ids_(std::move(ids)), group_id_(group_id) {}
    std::string name() const override { return "Move Models To Group"; }

protected:
    void validate(Document& document) override {
        Chunk& chunk = target(document);
        if (group_id_ >= 0 && find_group(chunk, group_id_) == nullptr) {
            throw ValueError("no model group with id " + std::to_string(group_id_));
        }
        for (const std::int32_t id : ids_) {
            if (find_model(chunk, id) == nullptr) {
                throw ValueError("move to group: no model with id " + std::to_string(id));
            }
        }
    }
    void commit(Document& document) override {
        Chunk& chunk = target(document);
        for (ModelGroup& group : chunk.model_groups()) {
            for (const std::int32_t id : ids_) {
                drop_member(group.members, id);
            }
        }
        ModelGroup* destination = group_id_ >= 0 ? find_group(chunk, group_id_) : nullptr;
        for (const std::int32_t id : ids_) {
            ModelAsset* model = find_model(chunk, id);
            if (model == nullptr) {
                throw ValueError("move to group: no model with id " + std::to_string(id));
            }
            model->group_id = destination != nullptr ? destination->id : -1;
            if (destination != nullptr) {
                auto it = std::lower_bound(destination->members.begin(),
                                           destination->members.end(), id);
                if (it == destination->members.end() || *it != id) {
                    destination->members.insert(it, id);
                }
            }
        }
    }

private:
    std::vector<std::int32_t> ids_;
    std::int32_t group_id_;
};

}  // namespace

std::unique_ptr<AbstractCommand> make_add_model_group_command(std::int32_t chunk_id,
                                                              std::string label) {
    return std::make_unique<AddModelGroupCommand>(chunk_id, std::move(label));
}

std::unique_ptr<AbstractCommand> make_remove_model_group_command(std::int32_t chunk_id,
                                                                 std::int32_t group_id) {
    return std::make_unique<RemoveModelGroupCommand>(chunk_id, group_id);
}

std::unique_ptr<AbstractCommand> make_move_models_to_group_command(
    std::int32_t chunk_id, std::vector<std::int32_t> model_ids, std::int32_t group_id) {
    return std::make_unique<MoveModelsToGroupCommand>(chunk_id, std::move(model_ids),
                                                      group_id);
}

}  // namespace alphashape
