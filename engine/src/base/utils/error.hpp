#pragma once

// Foundation layer: no photogrammetry concepts.

#include <stdexcept>
#include <string>

namespace alphashape {

/// Base class for all engine errors, so callers can catch one type.
class Error : public std::runtime_error {
public:
    explicit Error(const std::string& what) : std::runtime_error(what) {}
};

/// A requested task name is not in the registry.
/// Message: "Unsupported task: <name>".
class UnsupportedTaskError : public Error {
public:
    explicit UnsupportedTaskError(const std::string& task);
};

/// A parameter key was supplied that the task does not declare.
/// Message: "Invalid argument name: <name>".
class InvalidArgumentError : public Error {
public:
    explicit InvalidArgumentError(const std::string& name);
};

/// A value could not be parsed or is out of range for its declared type.
class ValueError : public Error {
public:
    explicit ValueError(const std::string& what) : Error(what) {}
};

/// A task stopped because Progress::cancelled asked it to. The one exception type front ends
/// treat as "cancelled" rather than "failed".
class CancelledError : public Error {
public:
    explicit CancelledError(const std::string& what) : Error(what) {}
};

/// A memory request cannot be met within the budget that was given for it. Raised by
/// stores that refuse to materialise more than their caller allowed.
class BudgetError : public Error {
public:
    explicit BudgetError(const std::string& what) : Error(what) {}
    /// Carries the numbers behind the message so a front end can show them without parsing
    /// text: the bytes the request needed and the budget it was measured against.
    BudgetError(const std::string& what, unsigned long long need_bytes,
                unsigned long long budget_bytes)
        : Error(what), need_bytes_(need_bytes), budget_bytes_(budget_bytes) {}

    /// Bytes the failed request needed, or 0 when the thrower did not say.
    unsigned long long need_bytes() const { return need_bytes_; }
    /// The budget the request was measured against, or 0 when not given (or unlimited).
    unsigned long long budget_bytes() const { return budget_bytes_; }

private:
    unsigned long long need_bytes_ = 0;
    unsigned long long budget_bytes_ = 0;
};

/// Project file IO failed (bad container, missing doc.xml, corrupt zip).
class ProjectIOError : public Error {
public:
    explicit ProjectIOError(const std::string& what) : Error(what) {}
};

/// The project container cannot be made writable: its lock directory or the
/// lock file could not be created because of permissions or a read-only
/// filesystem. Distinct from a live writer holding the lock.
class ProjectReadOnlyError : public ProjectIOError {
public:
    explicit ProjectReadOnlyError(const std::string& what) : ProjectIOError(what) {}
};

}  // namespace alphashape
