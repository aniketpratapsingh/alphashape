#include "common/algorithm/ml/model_manager.hpp"

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <system_error>
#include <utility>

#include "base/platform/env.hpp"
#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/ml/sha256.hpp"

namespace alphashape::ml {

// Defined in the file CMake generates from model_index.json.
const char* bundled_model_index_data();

namespace {

namespace fs = std::filesystem;

// ---- a small JSON reader, enough for the index ----

struct JsonValue {
    enum class Kind { Null, Bool, Number, String, Array, Object };
    Kind kind = Kind::Null;
    bool boolean = false;
    std::string text;  // the string, or the number's literal
    std::vector<JsonValue> items;
    std::vector<std::pair<std::string, JsonValue>> members;

    const JsonValue* find(const std::string& key) const {
        for (const auto& member : members) {
            if (member.first == key) {
                return &member.second;
            }
        }
        return nullptr;
    }
};

class JsonReader {
public:
    explicit JsonReader(const std::string& text) : text_(text) {}

    JsonValue parse_document() {
        JsonValue value = parse_value(0);
        skip_space();
        if (pos_ != text_.size()) {
            fail("trailing characters after the document");
        }
        return value;
    }

private:
    [[noreturn]] void fail(const std::string& what) const {
        throw ValueError("model index: invalid JSON at offset " + std::to_string(pos_) + ": " + what);
    }

    void skip_space() {
        while (pos_ < text_.size() &&
               (text_[pos_] == ' ' || text_[pos_] == '\t' || text_[pos_] == '\n' || text_[pos_] == '\r')) {
            ++pos_;
        }
    }

    bool consume(char c) {
        skip_space();
        if (pos_ < text_.size() && text_[pos_] == c) {
            ++pos_;
            return true;
        }
        return false;
    }

    void expect(char c) {
        if (!consume(c)) {
            fail(std::string("expected '") + c + "'");
        }
    }

    bool consume_word(const char* word) {
        const std::size_t length = std::char_traits<char>::length(word);
        if (text_.compare(pos_, length, word) == 0) {
            pos_ += length;
            return true;
        }
        return false;
    }

    JsonValue parse_value(int depth) {
        if (depth > 32) {
            fail("nesting too deep");
        }
        skip_space();
        if (pos_ >= text_.size()) {
            fail("unexpected end");
        }
        JsonValue value;
        const char c = text_[pos_];
        if (c == '{') {
            ++pos_;
            value.kind = JsonValue::Kind::Object;
            if (!consume('}')) {
                do {
                    skip_space();
                    std::string key = parse_string();
                    expect(':');
                    JsonValue member = parse_value(depth + 1);
                    value.members.emplace_back(std::move(key), std::move(member));
                } while (consume(','));
                expect('}');
            }
        } else if (c == '[') {
            ++pos_;
            value.kind = JsonValue::Kind::Array;
            if (!consume(']')) {
                do {
                    value.items.push_back(parse_value(depth + 1));
                } while (consume(','));
                expect(']');
            }
        } else if (c == '"') {
            value.kind = JsonValue::Kind::String;
            value.text = parse_string();
        } else if (c == 't' && consume_word("true")) {
            value.kind = JsonValue::Kind::Bool;
            value.boolean = true;
        } else if (c == 'f' && consume_word("false")) {
            value.kind = JsonValue::Kind::Bool;
        } else if (c == 'n' && consume_word("null")) {
            value.kind = JsonValue::Kind::Null;
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            value.kind = JsonValue::Kind::Number;
            const std::size_t begin = pos_;
            while (pos_ < text_.size() &&
                   (text_[pos_] == '-' || text_[pos_] == '+' || text_[pos_] == '.' || text_[pos_] == 'e' ||
                    text_[pos_] == 'E' || (text_[pos_] >= '0' && text_[pos_] <= '9'))) {
                ++pos_;
            }
            value.text = text_.substr(begin, pos_ - begin);
        } else {
            fail("unexpected character");
        }
        return value;
    }

    static void append_utf8(std::string& out, std::uint32_t code) {
        if (code < 0x80U) {
            out.push_back(static_cast<char>(code));
        } else if (code < 0x800U) {
            out.push_back(static_cast<char>(0xC0U | (code >> 6U)));
            out.push_back(static_cast<char>(0x80U | (code & 0x3FU)));
        } else if (code < 0x10000U) {
            out.push_back(static_cast<char>(0xE0U | (code >> 12U)));
            out.push_back(static_cast<char>(0x80U | ((code >> 6U) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | (code & 0x3FU)));
        } else {
            out.push_back(static_cast<char>(0xF0U | (code >> 18U)));
            out.push_back(static_cast<char>(0x80U | ((code >> 12U) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | ((code >> 6U) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | (code & 0x3FU)));
        }
    }

    std::uint32_t parse_hex4() {
        if (pos_ + 4 > text_.size()) {
            fail("short \\u escape");
        }
        std::uint32_t code = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = text_[pos_++];
            code <<= 4U;
            if (c >= '0' && c <= '9') {
                code |= static_cast<std::uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                code |= static_cast<std::uint32_t>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                code |= static_cast<std::uint32_t>(c - 'A' + 10);
            } else {
                fail("bad \\u escape");
            }
        }
        return code;
    }

    std::string parse_string() {
        if (pos_ >= text_.size() || text_[pos_] != '"') {
            fail("expected a string");
        }
        ++pos_;
        std::string out;
        while (pos_ < text_.size()) {
            const char c = text_[pos_++];
            if (c == '"') {
                return out;
            }
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (pos_ >= text_.size()) {
                break;
            }
            const char escape = text_[pos_++];
            switch (escape) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    std::uint32_t code = parse_hex4();
                    if (code >= 0xD800U && code < 0xDC00U && text_.compare(pos_, 2, "\\u") == 0) {
                        pos_ += 2;
                        const std::uint32_t low = parse_hex4();
                        if (low >= 0xDC00U && low < 0xE000U) {
                            code = 0x10000U + ((code - 0xD800U) << 10U) + (low - 0xDC00U);
                        } else {
                            fail("bad surrogate pair");
                        }
                    }
                    append_utf8(out, code);
                    break;
                }
                default: fail("bad escape");
            }
        }
        fail("unterminated string");
    }

    const std::string& text_;
    std::size_t pos_ = 0;
};

const std::string& require_string(const JsonValue& object, const std::string& key, std::size_t index) {
    const JsonValue* value = object.find(key);
    if (value == nullptr || value->kind != JsonValue::Kind::String || value->text.empty()) {
        throw ValueError("model index: entry " + std::to_string(index) + " needs a non-empty string '" +
                         key + "'");
    }
    return value->text;
}

/// A name that is safe to use as one path component.
bool plain_component(const std::string& text) {
    if (text.empty() || text == "." || text == "..") {
        return false;
    }
    return std::all_of(text.begin(), text.end(), [](char c) {
        return c != '/' && c != '\\' && c != ':' && c != '\0';
    });
}

bool known_url_scheme(const std::string& url) {
    return url.compare(0, 7, "http://") == 0 || url.compare(0, 8, "https://") == 0 ||
           url.compare(0, 7, "file://") == 0;
}

// ---- file helpers (UTF-8 paths, no throwing overloads) ----

fs::path to_path(const std::string& utf8) { return platform::path_from_utf8(utf8); }

bool is_file(const std::string& path) {
    std::error_code ec;
    return fs::is_regular_file(to_path(path), ec);
}

std::uint64_t size_of(const std::string& path) {
    std::error_code ec;
    const std::uintmax_t size = fs::file_size(to_path(path), ec);
    return ec ? 0U : static_cast<std::uint64_t>(size);
}

bool remove_file(const std::string& path) {
    std::error_code ec;
    return fs::remove(to_path(path), ec) && !ec;
}

std::string join(const std::string& a, const std::string& b) {
    return platform::path_to_utf8(to_path(a) / to_path(b));
}

// ---- downloads currently running in this process ----

std::mutex& active_mutex() {
    static std::mutex mutex;
    return mutex;
}

std::set<std::string>& active_downloads() {
    static std::set<std::string> active;
    return active;
}

class ActiveGuard {
public:
    explicit ActiveGuard(std::string key) : key_(std::move(key)) {
        std::lock_guard<std::mutex> lock(active_mutex());
        active_downloads().insert(key_);
    }
    ~ActiveGuard() {
        std::lock_guard<std::mutex> lock(active_mutex());
        active_downloads().erase(key_);
    }
    ActiveGuard(const ActiveGuard&) = delete;
    ActiveGuard& operator=(const ActiveGuard&) = delete;

private:
    std::string key_;
};

bool download_active(const std::string& key) {
    std::lock_guard<std::mutex> lock(active_mutex());
    return active_downloads().count(key) > 0;
}

std::string lower_hex(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](char c) { return (c >= 'A' && c <= 'F') ? static_cast<char>(c - 'A' + 'a') : c; });
    return text;
}

Error integrity_error(const ModelEntry& entry, const std::string& path, std::uint64_t size,
                      const std::string& digest, const char* outcome) {
    std::ostringstream message;
    message << "File integrity is broken: " << path << " is " << size << " bytes with sha256 " << digest
            << "; the index pins " << entry.bytes << " bytes with sha256 " << entry.sha256 << ". "
            << outcome;
    return Error(message.str());
}

std::string settings_dir() {
#if defined(_WIN32)
    const std::string base = platform::get_env("LOCALAPPDATA");
    if (!base.empty()) {
        return join(base, "alphashape");
    }
#elif defined(__APPLE__)
    const std::string home = platform::get_env("HOME");
    if (!home.empty()) {
        return join(join(join(home, "Library"), "Application Support"), "alphashape");
    }
#else
    const std::string data = platform::get_env("XDG_DATA_HOME");
    if (!data.empty()) {
        return join(data, "alphashape");
    }
    const std::string home = platform::get_env("HOME");
    if (!home.empty()) {
        return join(join(join(home, ".local"), "share"), "alphashape");
    }
#endif
    throw Error("model manager: cannot locate a settings directory; set ALPHASHAPE_MODEL_DIR");
}

}  // namespace

bool ModelEntry::pinned() const {
    return std::any_of(sha256.begin(), sha256.end(), [](char c) { return c != '0'; });
}

const char* to_string(ModelStatus status) {
    switch (status) {
        case ModelStatus::NotDownloaded: return "NotDownloaded";
        case ModelStatus::Downloading: return "Downloading";
        case ModelStatus::Ready: return "Ready";
        case ModelStatus::Corrupt: return "Corrupt";
    }
    return "NotDownloaded";
}

std::vector<ModelEntry> parse_model_index(const std::string& json) {
    JsonReader reader(json);
    const JsonValue document = reader.parse_document();
    if (document.kind != JsonValue::Kind::Object) {
        throw ValueError("model index: the document must be an object");
    }
    const JsonValue* schema = document.find("schema");
    if (schema == nullptr || schema->kind != JsonValue::Kind::Number || schema->text != "1") {
        throw ValueError("model index: unsupported or missing schema (expected 1)");
    }
    const JsonValue* models = document.find("models");
    if (models == nullptr || models->kind != JsonValue::Kind::Array) {
        throw ValueError("model index: 'models' must be an array");
    }
    std::vector<ModelEntry> entries;
    entries.reserve(models->items.size());
    std::size_t index = 0;
    for (const JsonValue& item : models->items) {
        if (item.kind != JsonValue::Kind::Object) {
            throw ValueError("model index: entry " + std::to_string(index) + " must be an object");
        }
        ModelEntry entry;
        entry.name = require_string(item, "name", index);
        entry.task = require_string(item, "task", index);
        entry.arch = require_string(item, "arch", index);
        entry.file = require_string(item, "file", index);
        entry.sha256 = lower_hex(require_string(item, "sha256", index));
        entry.url = require_string(item, "url", index);
        entry.licence = require_string(item, "licence", index);
        entry.source_page = require_string(item, "source_page", index);
        if (const JsonValue* notes = item.find("notes");
            notes != nullptr && notes->kind == JsonValue::Kind::String) {
            entry.notes = notes->text;
        }
        const JsonValue* bytes = item.find("bytes");
        if (bytes == nullptr || bytes->kind != JsonValue::Kind::Number || bytes->text.empty() ||
            bytes->text.size() > 18 ||
            !std::all_of(bytes->text.begin(), bytes->text.end(), [](char c) { return c >= '0' && c <= '9'; })) {
            throw ValueError("model index: entry " + std::to_string(index) +
                             " needs 'bytes' as a non-negative integer");
        }
        entry.bytes = std::stoull(bytes->text);
        if (!plain_component(entry.name) || !plain_component(entry.task) || !plain_component(entry.file)) {
            throw ValueError("model index: entry " + std::to_string(index) +
                             " has a name, task or file that is not a plain path component");
        }
        if (!is_sha256_hex(entry.sha256)) {
            throw ValueError("model index: entry '" + entry.name + "' needs a 64-character hex sha256");
        }
        if (!known_url_scheme(entry.url)) {
            throw ValueError("model index: entry '" + entry.name + "' has an unsupported URL scheme");
        }
        for (const ModelEntry& other : entries) {
            if (other.name == entry.name) {
                throw ValueError("model index: duplicate model '" + entry.name + "'");
            }
        }
        entries.push_back(std::move(entry));
        ++index;
    }
    return entries;
}

const std::vector<ModelEntry>& bundled_model_index() {
    static const std::vector<ModelEntry> index = parse_model_index(bundled_model_index_data());
    return index;
}

// ---- ModelManager ----

std::string ModelManager::default_model_dir() {
    const std::string from_env = platform::get_env("ALPHASHAPE_MODEL_DIR");
    if (!from_env.empty()) {
        return from_env;
    }
    return join(settings_dir(), "models");
}

ModelManager::ModelManager(ModelManagerOptions options)
    : index_(std::move(options.index)),
      model_dir_(std::move(options.model_dir)),
      licence_dir_(std::move(options.licence_dir)),
      url_base_(std::move(options.url_base)),
      fetcher_(std::move(options.fetcher)),
      timeout_ms_(options.timeout_ms) {
    if (index_.empty()) {
        index_ = bundled_model_index();
    }
    if (!fetcher_) {
        fetcher_ = [](const std::string& url, const HttpGetOptions& request) {
            return http_get(url, request);
        };
    }
    const bool store_overridden = !model_dir_.empty() || !platform::get_env("ALPHASHAPE_MODEL_DIR").empty();
    if (model_dir_.empty()) {
        model_dir_ = default_model_dir();
    }
    if (licence_dir_.empty()) {
        const std::string root = store_overridden ? model_dir_ : settings_dir();
        licence_dir_ = join(join(join(root, "ml"), "licence"), "accepted");
    }
    while (!url_base_.empty() && url_base_.back() == '/') {
        url_base_.pop_back();
    }
}

std::vector<ModelEntry> ModelManager::list(const std::string& task) const {
    std::vector<ModelEntry> out;
    for (const ModelEntry& candidate : index_) {
        if (task.empty() || candidate.task == task) {
            out.push_back(candidate);
        }
    }
    return out;
}

const ModelEntry& ModelManager::entry(const std::string& name) const {
    for (const ModelEntry& candidate : index_) {
        if (candidate.name == name) {
            return candidate;
        }
    }
    throw ValueError("unknown model '" + name + "'");
}

std::string ModelManager::model_path(const std::string& name) const {
    const ModelEntry& e = entry(name);
    return join(join(model_dir_, e.task), e.file);
}

std::string ModelManager::url_for(const ModelEntry& e) const {
    return url_base_.empty() ? e.url : url_base_ + "/" + e.file;
}

std::string ModelManager::existing_path(const ModelEntry& e) const {
    const std::string primary = join(join(model_dir_, e.task), e.file);
    if (is_file(primary)) {
        return primary;
    }
    // A file placed by hand directly in the store directory is accepted too.
    const std::string flat = join(model_dir_, e.file);
    return is_file(flat) ? flat : std::string();
}

ModelStatus ModelManager::status(const std::string& name) const {
    const ModelEntry& e = entry(name);
    if (download_active(model_path(name))) {
        return ModelStatus::Downloading;
    }
    const std::string path = existing_path(e);
    if (path.empty()) {
        return ModelStatus::NotDownloaded;
    }
    if (!e.pinned() || size_of(path) != e.bytes) {
        return ModelStatus::Corrupt;
    }
    return sha256_file_hex(path) == e.sha256 ? ModelStatus::Ready : ModelStatus::Corrupt;
}

bool ModelManager::licence_accepted(const std::string& name) const {
    const ModelEntry& e = entry(name);
    std::ifstream in(to_path(join(licence_dir_, e.name)), std::ios::binary);
    if (!in) {
        return false;
    }
    std::string recorded;
    in >> recorded;
    return lower_hex(recorded) == e.sha256;
}

void ModelManager::accept_licence(const std::string& name) {
    const ModelEntry& e = entry(name);
    std::error_code ec;
    fs::create_directories(to_path(licence_dir_), ec);
    std::ofstream out(to_path(join(licence_dir_, e.name)), std::ios::binary | std::ios::trunc);
    out << e.sha256 << "\n";
    out.flush();
    if (!out) {
        throw Error("model manager: cannot record the licence acceptance in " + licence_dir_);
    }
}

void ModelManager::revoke_licence(const std::string& name) {
    remove_file(join(licence_dir_, entry(name).name));
}

void ModelManager::require_licence(const ModelEntry& e) const {
    if (!licence_accepted(e.name)) {
        throw Error("licence not accepted: model '" + e.name + "' is licensed " + e.licence + " (" +
                    e.source_page + "); accept it before it is downloaded or used");
    }
}

void ModelManager::require_pinned(const ModelEntry& e) const {
    if (!e.pinned()) {
        throw Error("model '" + e.name +
                    "' has no pinned digest in the model index yet (the mirror release is not "
                    "published), so it cannot be fetched or verified");
    }
}

void ModelManager::verify_or_remove(const ModelEntry& e, const std::string& path) const {
    std::uint64_t size = 0;
    const std::string digest = sha256_file_hex(path, &size);
    if (size == e.bytes && digest == e.sha256) {
        return;
    }
    const bool removed = remove_file(path);
    throw integrity_error(e, path, size, digest,
                          removed ? "The file was removed." : "The file could not be removed.");
}

void ModelManager::fetch_into_part(const ModelEntry& e, const std::string& part_path,
                                   const Progress& progress) const {
    const std::string url = url_for(e);
    for (int attempt = 0; attempt < 2; ++attempt) {
        std::uint64_t have = size_of(part_path);
        if (have > e.bytes) {
            remove_file(part_path);
            have = 0;
        }
        if (have == e.bytes) {
            return;  // already complete; the caller verifies it
        }
        std::ofstream out;
        std::uint64_t offset = 0;
        HttpGetOptions request;
        request.range_start = have;
        request.timeout_ms = timeout_ms_;
        request.on_headers = [&](const HttpResponseInfo& info) {
            if (info.partial && info.body_start != have) {
                throw Error("server resumed at byte " + std::to_string(info.body_start) +
                            " but byte " + std::to_string(have) + " was requested");
            }
            offset = info.partial ? info.body_start : 0;
            out.open(to_path(part_path),
                     std::ios::binary | (info.partial ? std::ios::app : std::ios::trunc));
            if (!out) {
                throw Error("cannot write " + part_path);
            }
        };
        request.on_data = [&](const char* data, std::size_t size) {
            offset += static_cast<std::uint64_t>(size);
            if (offset > e.bytes) {
                throw Error("the server sent more than the expected " + std::to_string(e.bytes) +
                            " bytes");
            }
            out.write(data, static_cast<std::streamsize>(size));
            if (!out) {
                throw Error("cannot write " + part_path);
            }
            progress.update("download", static_cast<double>(offset) / static_cast<double>(e.bytes));
            return !progress.is_cancelled();
        };
        const HttpResponseInfo info = fetcher_(url, request);
        out.close();
        if (info.aborted) {
            throw CancelledError("download of model '" + e.name + "' was cancelled");
        }
        if (info.status == 416) {
            // The part file is not a prefix of the resource any more: start over.
            remove_file(part_path);
            if (attempt == 0) {
                continue;
            }
            throw Error("the server rejected the range request for " + url);
        }
        return;
    }
}

void ModelManager::download(const std::string& name, const Progress& progress) {
    const ModelEntry& e = entry(name);
    require_licence(e);
    require_pinned(e);

    const std::string existing = existing_path(e);
    if (!existing.empty()) {
        std::uint64_t size = 0;
        if (sha256_file_hex(existing, &size) == e.sha256 && size == e.bytes) {
            progress.update("download", 1.0);
            return;
        }
        remove_file(existing);  // a stale or corrupt copy: replace it
    }

    const std::string target = model_path(name);
    std::error_code ec;
    fs::create_directories(to_path(target).parent_path(), ec);
    if (ec) {
        throw Error("model manager: cannot create " + platform::path_to_utf8(to_path(target).parent_path()) +
                    ": " + ec.message());
    }
    const std::string part = target + ".part";
    const ActiveGuard guard(target);

    for (int attempt = 0; attempt < 2; ++attempt) {
        const bool resumed = size_of(part) > 0;
        try {
            fetch_into_part(e, part, progress);
        } catch (const CancelledError&) {
            throw;
        } catch (const Error& failure) {
            throw Error("download of model '" + name + "' failed: " + failure.what() +
                        ". To install it manually, fetch " + e.source_page + " and place " + e.file +
                        " at " + target + " (or set ALPHASHAPE_MODEL_DIR)");
        }
        progress.update("verify", 0.0);
        std::uint64_t size = 0;
        const std::string digest = sha256_file_hex(part, &size);
        if (size == e.bytes && digest == e.sha256) {
            remove_file(target);
            std::error_code rename_ec;
            fs::rename(to_path(part), to_path(target), rename_ec);
            if (rename_ec) {
                throw Error("model manager: cannot install " + target + ": " + rename_ec.message());
            }
            progress.update("verify", 1.0);
            return;
        }
        remove_file(part);
        if (!resumed || attempt == 1) {
            throw integrity_error(e, part, size, digest, "The download was discarded.");
        }
        // A resumed transfer that fails the digest may have started from a bad
        // prefix: retry once from byte 0.
    }
}

std::string ModelManager::ensure(const std::string& name, const Progress& progress) {
    const ModelEntry& e = entry(name);
    require_licence(e);
    require_pinned(e);
    std::string path = existing_path(e);
    if (path.empty()) {
        download(name, progress);
        path = existing_path(e);
        if (path.empty()) {
            throw Error("model manager: '" + name + "' is missing after download");
        }
    } else {
        progress.update("verify", 0.0);
        verify_or_remove(e, path);
        progress.update("verify", 1.0);
    }
    std::error_code ec;
    const fs::path absolute = fs::absolute(to_path(path), ec);
    return ec ? path : platform::path_to_utf8(absolute.lexically_normal());
}

bool ModelManager::remove(const std::string& name) {
    const ModelEntry& e = entry(name);
    bool removed = false;
    const std::string target = model_path(name);
    removed = remove_file(target) || removed;
    removed = remove_file(target + ".part") || removed;
    const std::string flat = join(model_dir_, e.file);
    removed = remove_file(flat) || removed;
    return removed;
}

}  // namespace alphashape::ml
