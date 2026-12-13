#include "model/raster/lzw.hpp"

#include <array>

#include "base/utils/error.hpp"

namespace alphashape::lzw {

namespace {

constexpr std::uint32_t kClear = 256;
constexpr std::uint32_t kEoi = 257;
constexpr std::uint32_t kFirst = 258;
constexpr int kMinWidth = 9;
constexpr int kMaxWidth = 12;
/// The encoder clears the table once the next free code reaches this value, so
/// every code it emits fits 12 bits and the decoder (one entry behind) never
/// needs a 13th bit.
constexpr std::uint32_t kTableFull = 4094;

/// Packs codes most-significant bit first.
class BitWriter {
public:
    explicit BitWriter(std::vector<std::uint8_t>& out) : out_(out) {}

    void put(std::uint32_t code, int width) {
        acc_ = (acc_ << width) | code;
        bits_ += width;
        while (bits_ >= 8) {
            out_.push_back(static_cast<std::uint8_t>((acc_ >> (bits_ - 8)) & 0xFFU));
            bits_ -= 8;
        }
        acc_ &= (std::uint32_t{1} << bits_) - 1U;
    }

    void flush() {
        if (bits_ > 0) {
            out_.push_back(static_cast<std::uint8_t>((acc_ << (8 - bits_)) & 0xFFU));
            bits_ = 0;
            acc_ = 0;
        }
    }

private:
    std::vector<std::uint8_t>& out_;
    std::uint32_t acc_ = 0;
    int bits_ = 0;
};

/// Open-addressing map from (prefix code, next byte) to the code of that string.
class EncoderTable {
public:
    EncoderTable() { reset(); }

    void reset() { keys_.fill(kEmpty); }

    /// The code for (prefix, byte), or -1 when the string is not in the table.
    std::int32_t find(std::uint32_t prefix, std::uint8_t byte) const {
        const std::uint32_t key = (prefix << 8) | byte;
        std::size_t slot = slot_of(key);
        while (keys_[slot] != kEmpty) {
            if (keys_[slot] == key) {
                return static_cast<std::int32_t>(values_[slot]);
            }
            slot = (slot + 1U) & (kSlots - 1U);
        }
        return -1;
    }

    void insert(std::uint32_t prefix, std::uint8_t byte, std::uint32_t code) {
        const std::uint32_t key = (prefix << 8) | byte;
        std::size_t slot = slot_of(key);
        while (keys_[slot] != kEmpty) {
            slot = (slot + 1U) & (kSlots - 1U);
        }
        keys_[slot] = key;
        values_[slot] = static_cast<std::uint16_t>(code);
    }

private:
    static constexpr std::size_t kSlots = 16384;  // 4x the largest table: probes stay short
    static constexpr std::uint32_t kEmpty = 0xFFFFFFFFU;

    static std::size_t slot_of(std::uint32_t key) {
        return static_cast<std::size_t>((key * 2654435761U) >> 18U);  // top 14 bits
    }

    std::array<std::uint32_t, kSlots> keys_{};
    std::array<std::uint16_t, kSlots> values_{};
};

/// Reads codes most-significant bit first.
class BitReader {
public:
    BitReader(const std::uint8_t* data, std::size_t size) : data_(data), size_(size) {}

    /// The next `width`-bit code, or -1 when the data ends first.
    std::int32_t get(int width) {
        while (bits_ < width) {
            if (pos_ >= size_) {
                return -1;
            }
            acc_ = (acc_ << 8) | data_[pos_++];
            bits_ += 8;
        }
        const std::uint32_t code = (acc_ >> (bits_ - width)) & ((std::uint32_t{1} << width) - 1U);
        bits_ -= width;
        acc_ &= (std::uint32_t{1} << bits_) - 1U;
        return static_cast<std::int32_t>(code);
    }

private:
    const std::uint8_t* data_;
    std::size_t size_;
    std::size_t pos_ = 0;
    std::uint32_t acc_ = 0;
    int bits_ = 0;
};

}  // namespace

std::vector<std::uint8_t> encode(const std::uint8_t* data, std::size_t size) {
    std::vector<std::uint8_t> out;
    out.reserve(size / 2U + 16U);
    BitWriter writer(out);
    EncoderTable table;
    int width = kMinWidth;
    std::uint32_t next = kFirst;

    writer.put(kClear, width);
    if (size > 0) {
        std::uint32_t prefix = data[0];
        for (std::size_t i = 1; i < size; ++i) {
            const std::uint8_t byte = data[i];
            const std::int32_t hit = table.find(prefix, byte);
            if (hit >= 0) {
                prefix = static_cast<std::uint32_t>(hit);
                continue;
            }
            writer.put(prefix, width);
            table.insert(prefix, byte, next);
            ++next;
            prefix = byte;
            if (next == kTableFull) {
                writer.put(kClear, width);
                table.reset();
                width = kMinWidth;
                next = kFirst;
            } else if (next > (std::uint32_t{1} << width) - 1U) {
                ++width;
            }
        }
        // The last string. The decoder adds one more entry when it reads it, so
        // the width of the End code follows the table as the decoder sees it.
        writer.put(prefix, width);
        ++next;
        if (next == kTableFull) {
            writer.put(kClear, width);
            width = kMinWidth;
        } else if (next > (std::uint32_t{1} << width) - 1U) {
            ++width;
        }
    }
    writer.put(kEoi, width);
    writer.flush();
    return out;
}

std::vector<std::uint8_t> decode(const std::uint8_t* data, std::size_t size,
                                 std::size_t expected_size) {
    std::vector<std::uint8_t> out;
    if (expected_size > 0) {
        out.reserve(expected_size);
    }
    // Entry n >= 258 is the string of entry prefix[n] followed by suffix[n].
    std::array<std::uint16_t, 4096> prefix{};
    std::array<std::uint8_t, 4096> suffix{};
    std::array<std::uint8_t, 4096> first{};
    std::array<std::uint32_t, 4096> length{};
    for (std::uint32_t c = 0; c < 256; ++c) {
        first[c] = static_cast<std::uint8_t>(c);
        length[c] = 1;
    }

    BitReader reader(data, size);
    int width = kMinWidth;
    std::uint32_t next = kFirst;
    std::int32_t previous = -1;

    const auto append = [&](std::uint32_t code) {
        const std::uint32_t len = length[code];
        const std::size_t start = out.size();
        out.resize(start + len);
        std::uint32_t at = code;
        for (std::uint32_t i = len; i > 1; --i) {
            out[start + i - 1U] = suffix[at];
            at = prefix[at];
        }
        out[start] = static_cast<std::uint8_t>(at);
    };

    while (expected_size == 0 || out.size() < expected_size) {
        const std::int32_t raw = reader.get(width);
        if (raw < 0 || static_cast<std::uint32_t>(raw) == kEoi) {
            break;
        }
        const auto code = static_cast<std::uint32_t>(raw);
        if (code == kClear) {
            width = kMinWidth;
            next = kFirst;
            previous = -1;
            continue;
        }
        if (previous < 0) {
            if (code > 255) {
                throw ProjectIOError("LZW: the first code after a clear is not a literal");
            }
            out.push_back(static_cast<std::uint8_t>(code));
            previous = static_cast<std::int32_t>(code);
            continue;
        }
        const auto prev = static_cast<std::uint32_t>(previous);
        if (code > next || (code == next && next >= 4096U)) {
            throw ProjectIOError("LZW: code outside the string table");
        }
        // The entry the encoder added after `prev`: prev + first byte of the
        // string `code` stands for (for the KwKwK case that string is prev's own).
        const std::uint8_t lead = code < next ? first[code] : first[prev];
        if (next < 4096U) {
            prefix[next] = static_cast<std::uint16_t>(prev);
            suffix[next] = lead;
            first[next] = first[prev];
            length[next] = length[prev] + 1U;
            ++next;
        }
        append(code);
        previous = static_cast<std::int32_t>(code);
        if (width < kMaxWidth && next > (std::uint32_t{1} << width) - 2U) {
            ++width;
        }
    }
    if (expected_size > 0) {
        if (out.size() < expected_size) {
            throw ProjectIOError("LZW: the stream ends before the strip is full");
        }
        out.resize(expected_size);
    }
    return out;
}

}  // namespace alphashape::lzw
