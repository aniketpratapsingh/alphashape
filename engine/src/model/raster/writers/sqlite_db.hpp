#pragma once

/// @file sqlite_db.hpp
/// @brief A minimal RAII wrapper over SQLite for the GeoPackage and MBTiles
/// writers. Only compiled into builds that found SQLite3
/// (ALPHASHAPE_USE_SQLITE3).

#if defined(ALPHASHAPE_USE_SQLITE3)

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <sqlite3.h>

#include "base/utils/error.hpp"

namespace alphashape {

class SqliteDb {
public:
    /// Creates a fresh database at `path`; an existing file is replaced.
    explicit SqliteDb(const std::string& path) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        if (sqlite3_open_v2(path.c_str(), &db_, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE,
                            nullptr) != SQLITE_OK) {
            const std::string why = db_ != nullptr ? sqlite3_errmsg(db_) : "out of memory";
            if (db_ != nullptr) {
                sqlite3_close(db_);
                db_ = nullptr;
            }
            throw ProjectIOError("cannot create SQLite database '" + path + "': " + why);
        }
    }
    ~SqliteDb() {
        if (db_ != nullptr) {
            sqlite3_close(db_);
        }
    }
    SqliteDb(const SqliteDb&) = delete;
    SqliteDb& operator=(const SqliteDb&) = delete;

    void exec(const std::string& sql) {
        char* message = nullptr;
        if (sqlite3_exec(db_, sql.c_str(), nullptr, nullptr, &message) != SQLITE_OK) {
            const std::string why = message != nullptr ? message : "unknown error";
            sqlite3_free(message);
            throw ProjectIOError("SQLite: " + why);
        }
    }

    /// A prepared statement; bind values 1-based, step() until it returns false.
    class Statement {
    public:
        Statement(SqliteDb& owner, const std::string& sql) : db_(owner.db_) {
            if (sqlite3_prepare_v2(db_, sql.c_str(), -1, &stmt_, nullptr) != SQLITE_OK) {
                throw ProjectIOError(std::string("SQLite: ") + sqlite3_errmsg(db_));
            }
        }
        ~Statement() {
            if (stmt_ != nullptr) {
                sqlite3_finalize(stmt_);
            }
        }
        Statement(const Statement&) = delete;
        Statement& operator=(const Statement&) = delete;

        void bind(int index, std::int64_t value) {
            check(sqlite3_bind_int64(stmt_, index, value));
        }
        void bind(int index, double value) { check(sqlite3_bind_double(stmt_, index, value)); }
        void bind(int index, const std::string& value) {
            check(sqlite3_bind_text(stmt_, index, value.c_str(), static_cast<int>(value.size()),
                                    SQLITE_TRANSIENT));
        }
        void bind_blob(int index, const std::vector<std::uint8_t>& bytes) {
            check(sqlite3_bind_blob(stmt_, index, bytes.data(), static_cast<int>(bytes.size()),
                                    SQLITE_TRANSIENT));
        }
        void bind_null(int index) { check(sqlite3_bind_null(stmt_, index)); }

        /// Runs one step. Returns true on a row, false on completion.
        bool step() {
            const int rc = sqlite3_step(stmt_);
            if (rc == SQLITE_ROW) {
                return true;
            }
            if (rc != SQLITE_DONE) {
                throw ProjectIOError(std::string("SQLite: ") + sqlite3_errmsg(db_));
            }
            return false;
        }
        /// Runs the statement to completion and rewinds it for the next row.
        void run() {
            step();
            sqlite3_reset(stmt_);
            sqlite3_clear_bindings(stmt_);
        }

    private:
        void check(int rc) {
            if (rc != SQLITE_OK) {
                throw ProjectIOError(std::string("SQLite: ") + sqlite3_errmsg(db_));
            }
        }
        sqlite3* db_ = nullptr;
        sqlite3_stmt* stmt_ = nullptr;
    };

private:
    sqlite3* db_ = nullptr;
};

}  // namespace alphashape

#endif  // ALPHASHAPE_USE_SQLITE3
