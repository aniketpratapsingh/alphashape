#pragma once

// A zlib-backed streaming ZIP reader/writer.
//
// We do not write our own zip: the format is standard, so this wraps zlib and the
// documented local-file-header / central-directory layout. Scope: store and
// deflate entries, no encryption. Zip64 (PKWARE APPNOTE 4.5.3) is emitted only
// when a size, offset or entry count does not fit the classic 32/16-bit fields,
// so an ordinary archive stays byte-for-byte what it was before Zip64 existed.
//
// Two ways to write:
//   * ZipArchive holds every entry in memory and serialise()s them. This is the
//     small container (tests, imports); it allocates the whole archive twice.
//   * ZipStreamWriter writes entries straight to an open file, so the peak
//     memory is one entry's chunk buffers rather than the whole project. A
//     large orthomosaic, depth-map set or cloud never has its bytes alive a
//     second time.
//
// Two ways to read:
//   * ZipArchive::parse(bytes) inflates a whole archive that is already in
//     memory.
//   * ZipFileReader parses only the central directory of a file and streams a
//     single entry when it is asked for, so loading a large project never holds
//     the archive twice.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <fstream>
#include <string>
#include <vector>

namespace alphashape {

class ZipSource;

struct ZipEntry {
    std::string name;
    std::vector<std::uint8_t> data;
};

/// Writer knobs. The defaults produce the classic archive; nothing below changes
/// the output unless a value actually overflows its 32/16-bit field.
struct ZipWriteOptions {
    /// Emit the Zip64 extended-information extra field for every entry and the
    /// Zip64 end-of-central-directory records, even when the archive would fit
    /// the classic fields. Tests use this to exercise the Zip64 paths without
    /// allocating a 4 GiB entry; applications never set it.
    bool force_zip64 = false;
};

/// Something a document writer can put entries into. Both the in-memory
/// ZipArchive (tests, existing callers) and the on-disk ZipStreamWriter
/// implement it, so the document writer never has to know which it holds.
class ZipSink {
public:
    virtual ~ZipSink() = default;

    /// Add or replace an entry from bytes already in memory.
    virtual void add(std::string name, const std::vector<std::uint8_t>& data) = 0;
    virtual void add(std::string name, const std::string& text) = 0;

    /// Stream a file in chunks. `store_only` skips deflate for data that is
    /// already compressed (the GeoTIFF sidecars). A sink that keeps entries in
    /// memory may simply read the file whole.
    virtual void add_file(std::string name, const std::string& path,
                          bool store_only) = 0;

    /// Pull chunks from `producer` (fill up to the given capacity, return the
    /// number of bytes written, 0 at the end) until it returns 0.
    virtual void add_stream(std::string name,
                            std::function<std::size_t(std::uint8_t*, std::size_t)>
                                producer) = 0;

    virtual bool contains(const std::string& name) const = 0;

    /// Add an entry named `name` whose content is the entry `source_name` of
    /// `source`. The default reads the entry whole; a streaming writer fed by a
    /// file-backed reader copies the entry's stored (still compressed) bytes
    /// without inflating or re-deflating them.
    virtual void add_copy(std::string name, const ZipSource& source,
                          const std::string& source_name);
};

/// Something a document reader can pull entries from. ZipArchive (in memory)
/// and ZipFileReader (lazy, file-backed) both implement it.
class ZipSource {
public:
    virtual ~ZipSource() = default;

    virtual bool contains(const std::string& name) const = 0;
    /// The uncompressed size of an entry, from the central directory, without
    /// inflating it. Lets a caller decide whether to stream it to a file.
    virtual std::uint64_t entry_size(const std::string& name) const = 0;
    /// The whole uncompressed entry. For small entries only; a big sidecar
    /// should use extract_to_file or for_each_chunk so it is never held twice.
    virtual std::vector<std::uint8_t> read(const std::string& name) const = 0;
    virtual std::string read_text(const std::string& name) const = 0;

    /// Inflate an entry straight to `path`, in chunks.
    virtual void extract_to_file(const std::string& name,
                                 const std::string& path) const = 0;

    /// Inflate an entry in chunks, handing each uncompressed chunk to
    /// `on_chunk`. The callback must consume it before returning.
    virtual void for_each_chunk(
        const std::string& name,
        const std::function<void(const std::uint8_t*, std::size_t)>& on_chunk)
        const = 0;
};

/// A zip archive held in memory. The project container is written whole, so
/// streaming to disk incrementally buys nothing at v0 scale.
class ZipArchive : public ZipSink, public ZipSource {
public:
    ZipArchive() = default;

    /// Add or replace an entry.
    void add(std::string name, const std::vector<std::uint8_t>& data) override;
    void add(std::string name, const std::string& text) override;

    /// In-memory equivalents: read the file/collect the stream into an entry.
    void add_file(std::string name, const std::string& path,
                  bool store_only) override;
    void add_stream(std::string name,
                    std::function<std::size_t(std::uint8_t*, std::size_t)>
                        producer) override;

    bool contains(const std::string& name) const override;
    std::uint64_t entry_size(const std::string& name) const override;
    const std::vector<std::uint8_t>& get(const std::string& name) const;
    std::string get_text(const std::string& name) const;

    std::vector<std::uint8_t> read(const std::string& name) const override;
    std::string read_text(const std::string& name) const override;
    void extract_to_file(const std::string& name,
                         const std::string& path) const override;
    void for_each_chunk(
        const std::string& name,
        const std::function<void(const std::uint8_t*, std::size_t)>& on_chunk)
        const override;

    const std::vector<ZipEntry>& entries() const { return entries_; }

    /// Serialise to zip bytes (deflate compression). Zip64 structures are added
    /// only where a field overflows, unless `options.force_zip64` asks for them.
    std::vector<std::uint8_t> serialise(const ZipWriteOptions& options = {}) const;

    /// Parse zip bytes. Throws ProjectIOError on a malformed archive.
    static ZipArchive parse(const std::vector<std::uint8_t>& bytes);

private:
    std::vector<ZipEntry> entries_;
};

/// A zip writer that streams entries straight to an open file. Every entry's
/// local header is written with a reserved Zip64 extra field and sentinel
/// sizes, the data is streamed, then the header is patched with the real CRC
/// and sizes. Seeking is fine on a regular file, so no data descriptor (and no
/// reader support for bit 3) is needed.
///
/// The file is written with std::fstream in binary mode. Call finish() to write
/// the central directory; the destructor calls it if it was not called (and
/// swallows the error, since destructors must not throw), then closes the file.
class ZipStreamWriter : public ZipSink {
public:
    explicit ZipStreamWriter(std::string path,
                             ZipWriteOptions options = ZipWriteOptions{});
    ~ZipStreamWriter() override;

    ZipStreamWriter(const ZipStreamWriter&) = delete;
    ZipStreamWriter& operator=(const ZipStreamWriter&) = delete;

    void add(std::string name, const std::vector<std::uint8_t>& data) override;
    void add(std::string name, const std::string& text) override;
    void add_file(std::string name, const std::string& path,
                  bool store_only) override;
    void add_stream(std::string name,
                    std::function<std::size_t(std::uint8_t*, std::size_t)>
                        producer) override;
    /// Copy an entry's stored bytes without inflating or re-deflating them. The
    /// local header is checked against the central directory first (same name,
    /// method and, when the header records them, the same sizes), and the copy
    /// verifies the entry's CRC-32 when verifies_raw_copies() is true.
    void add_copy(std::string name, const ZipSource& source,
                  const std::string& source_name) override;

    /// Whether add_copy() inflates a copied entry to a null sink to check its
    /// CRC-32 and sizes before copying it (see the cost note in zip.cpp).
    static bool verifies_raw_copies();

    bool contains(const std::string& name) const override;

    /// Write the central directory and close the file. Safe to call twice.
    void finish();

    /// The largest single buffer the writer allocated for streaming (the chunk
    /// buffer and the deflate output buffer), for the memory test.
    std::uint64_t peak_buffer_bytes() const { return peak_buffer_; }

private:
    struct Entry {
        std::string name;
        std::uint16_t method = 0;
        std::uint32_t crc = 0;
        std::uint64_t compressed = 0;
        std::uint64_t uncompressed = 0;
        std::uint64_t offset = 0;
        bool size_zip64 = false;    ///< sizes live in the Zip64 extra
        bool offset_zip64 = false;  ///< local offset lives in the Zip64 extra
    };
    /// An entry whose local header is down and whose data is being streamed.
    struct OpenEntry {
        std::uint64_t crc_pos = 0;      ///< classic CRC field in the local header
        std::uint64_t usize_pos = 0;    ///< uncompressed size in the Zip64 extra
        std::uint64_t csize_pos = 0;    ///< compressed size in the Zip64 extra
        std::uint64_t offset = 0;       ///< local header offset
        std::uint32_t crc = 0;
        std::uint64_t uncompressed = 0;
        std::uint64_t compressed = 0;
        std::uint16_t method = 0;
        std::string name;
    };

    OpenEntry begin_entry(const std::string& name, std::uint16_t method);
    void end_entry(OpenEntry& entry);
    void add_stream_impl(std::string name,
                         std::function<std::size_t(std::uint8_t*, std::size_t)>
                             producer,
                         std::uint16_t method);
    void stream_store(const std::function<std::size_t(std::uint8_t*, std::size_t)>&
                          producer,
                      OpenEntry& entry);
    void stream_deflate(const std::function<std::size_t(std::uint8_t*, std::size_t)>&
                            producer,
                        OpenEntry& entry);

    void write_bytes(const void* data, std::size_t size);
    void write_u16(std::uint16_t v);
    void write_u32(std::uint32_t v);
    void write_u64(std::uint64_t v);
    void patch_u32(std::uint64_t at, std::uint32_t v);
    void patch_u64(std::uint64_t at, std::uint64_t v);
    void write_central_directory();

    std::string path_;
    ZipWriteOptions options_;
    std::fstream file_;
    std::uint64_t pos_ = 0;
    std::vector<Entry> entries_;
    std::vector<std::uint8_t> copy_buffer_;
    std::uint64_t peak_buffer_ = 0;
    bool finished_ = false;
};

/// A zip reader that opens a file and parses only its central directory.
/// Entries are inflated on demand, one at a time, so loading a large project
/// never materialises the whole archive.
class ZipFileReader : public ZipSource {
public:
    /// Open `path` and parse its central directory. Throws ProjectIOError on a
    /// missing or malformed archive.
    explicit ZipFileReader(const std::string& path);
    ~ZipFileReader() override;

    ZipFileReader(const ZipFileReader&) = delete;
    ZipFileReader& operator=(const ZipFileReader&) = delete;

    bool contains(const std::string& name) const override;
    std::uint64_t entry_size(const std::string& name) const override;
    std::vector<std::uint8_t> read(const std::string& name) const override;
    std::string read_text(const std::string& name) const override;
    void extract_to_file(const std::string& name,
                         const std::string& path) const override;
    void for_each_chunk(
        const std::string& name,
        const std::function<void(const std::uint8_t*, std::size_t)>& on_chunk)
        const override;

    const std::vector<std::string>& names() const { return names_; }

    /// How an entry is stored, from the central directory.
    struct RawInfo {
        std::uint16_t method = 0;       ///< 0 = stored, 8 = deflate
        std::uint32_t crc = 0;          ///< CRC-32 of the uncompressed bytes
        std::uint64_t compressed = 0;
        std::uint64_t uncompressed = 0;
    };
    RawInfo raw_info(const std::string& name) const;

    /// Check the entry end to end without keeping its bytes: inflate it to a
    /// null sink, comparing the CRC-32 and the uncompressed size with the
    /// central directory. Throws ProjectIOError on a mismatch or a corrupt
    /// stream.
    void verify(const std::string& name) const;

    /// Hand the entry's stored bytes (compressed as they sit in the archive) to
    /// `on_chunk`, without inflating them or checking the CRC.
    void for_each_raw_chunk(
        const std::string& name,
        const std::function<void(const std::uint8_t*, std::size_t)>& on_chunk)
        const;

private:
    struct Entry {
        std::string name;
        std::uint16_t method = 0;
        std::uint32_t crc = 0;
        std::uint64_t compressed = 0;
        std::uint64_t uncompressed = 0;
        std::uint64_t offset = 0;
    };

    void parse_central_directory();
    const Entry& find(const std::string& name) const;
    std::uint64_t data_offset(const Entry& entry) const;
    /// Cross-check `entry`'s local header with its central directory record.
    void check_local_header(const Entry& entry) const;
    /// Stream `entry`'s uncompressed bytes to `on_chunk`, verifying the CRC and
    /// the uncompressed size.
    void stream_entry(
        const Entry& entry,
        const std::function<void(const std::uint8_t*, std::size_t)>& on_chunk)
        const;

    std::string path_;
    mutable std::ifstream file_;
    std::vector<Entry> entries_;
    std::vector<std::string> names_;
};

}  // namespace alphashape
