#pragma once

/// @file sha256.hpp
/// @brief SHA-256 (FIPS 180-4) for model integrity checks (WP-15.7).
///
/// A small streaming implementation written from the standard's description.
/// It is used to verify downloaded model files, so correctness matters more
/// than speed, but it still hashes a 176 MB file in well under a second.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace alphashape::ml {

class Sha256 {
public:
    Sha256();

    /// Feed more data. May be called any number of times before finish().
    void update(const void* data, std::size_t size);

    /// Completes the hash. The object must not be updated afterwards.
    std::array<std::uint8_t, 32> finish();

    /// finish(), as 64 lowercase hex characters.
    std::string finish_hex();

private:
    void process_block(const std::uint8_t* block);

    std::array<std::uint32_t, 8> state_{};
    std::array<std::uint8_t, 64> buffer_{};
    std::size_t buffered_ = 0;
    std::uint64_t total_bytes_ = 0;
};

/// Lowercase hex digest of a memory block.
std::string sha256_hex(const void* data, std::size_t size);
std::string sha256_hex(const std::string& bytes);

/// Lowercase hex digest of a file (path is UTF-8). Throws Error when the file
/// cannot be opened or read. `bytes_read`, when given, receives the file size.
std::string sha256_file_hex(const std::string& path, std::uint64_t* bytes_read = nullptr);

/// True for exactly 64 hexadecimal characters (either case).
bool is_sha256_hex(const std::string& text);

}  // namespace alphashape::ml
