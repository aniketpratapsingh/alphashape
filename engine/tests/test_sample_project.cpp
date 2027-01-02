// The sample project: safe zip extraction, SHA256SUMS verification and the fetch flow, all
// against a local zip and a file:// "release" directory. No test here opens a socket.

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "base/io/zip.hpp"
#include "base/platform/env.hpp"
#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "common/sample/sample_project.hpp"
#include "common/update/checksum.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;
using sample::kFolderName;

class TempDir {
public:
    TempDir() : path_(platform::path_from_utf8(platform::unique_temp_path("alphashape_sample_", ""))) {
        std::error_code ec;
        fs::create_directories(path_, ec);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path_, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    const fs::path& path() const { return path_; }

private:
    fs::path path_;
};

std::string folder_entry(const std::string& leaf) { return std::string(kFolderName) + "/" + leaf; }

void write_bytes(const fs::path& path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
}

void write_text(const fs::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << text;
}

/// A well-formed sample archive: three photographs, a licence and a readme.
ZipArchive good_archive() {
    ZipArchive zip;
    zip.add(std::string(kFolderName) + "/", std::string());
    zip.add(folder_entry("images/DJI_0001.JPG"), std::string("jpeg bytes one"));
    zip.add(folder_entry("images/DJI_0002.JPG"), std::string("jpeg bytes two"));
    zip.add(folder_entry("images/DJI_0003.jpeg"), std::string("jpeg bytes three"));
    zip.add(folder_entry("LICENSE.txt"), std::string("BSD 2-Clause"));
    zip.add(folder_entry("README.txt"), std::string("credits"));
    return zip;
}

fs::path write_zip(const ZipArchive& zip, const fs::path& path) {
    write_bytes(path, zip.serialise());
    return path;
}

std::string file_url(const fs::path& dir) {
    const std::string text = platform::path_to_utf8(dir);
    return "file://" + std::string(text.front() == '/' ? "" : "/") + text + "/";
}

std::string read_text(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

/// A local stand-in for releases/latest/download/: the zip and its SHA256SUMS.
struct FakeRelease {
    TempDir dir;
    explicit FakeRelease(const ZipArchive& zip, bool list_asset = true, bool corrupt_sum = false) {
        const fs::path zip_path = write_zip(zip, dir.path() / sample::kAssetName);
        std::string sum = *update::sha256_hex_file(zip_path);
        if (corrupt_sum) {
            sum[0] = sum[0] == '0' ? '1' : '0';
        }
        std::string sums = std::string(64, 'a') + "  alphashape-linux-amd64.deb\n";
        if (list_asset) {
            sums += sum + "  " + sample::kAssetName + "\n";
        }
        write_text(dir.path() / "SHA256SUMS", sums);
    }
    sample::FetchOptions options() const {
        sample::FetchOptions options;
        options.base_url = file_url(dir.path());
        return options;
    }
};

TEST(SampleProject, EntryNamePolicy) {
    EXPECT_TRUE(sample::is_safe_entry_name("alphashape-sample-brighton-beach/images/a.JPG"));
    EXPECT_TRUE(sample::is_safe_entry_name("alphashape-sample-brighton-beach/"));
    EXPECT_TRUE(sample::is_safe_entry_name("file.txt"));
    for (const char* bad : {"", "/etc/passwd", "../x", "a/../x", "a/./x", "a//b", "./a", "a/..",
                            "C:/x", "c:x", "a\\b", "..\\x", "a/b\tc", "//server/share"}) {
        EXPECT_FALSE(sample::is_safe_entry_name(bad)) << bad;
    }
    EXPECT_FALSE(sample::is_safe_entry_name(std::string("a\0b", 3)));
    EXPECT_FALSE(sample::is_safe_entry_name(std::string(600, 'a')));
}

TEST(SampleProject, PhotoNames) {
    EXPECT_TRUE(sample::is_photo_name("x/DJI_0001.JPG"));
    EXPECT_TRUE(sample::is_photo_name("x/a.jpeg"));
    EXPECT_TRUE(sample::is_photo_name("x/a.Jpg"));
    EXPECT_FALSE(sample::is_photo_name("x/LICENSE.txt"));
    EXPECT_FALSE(sample::is_photo_name(".jpg"));
    EXPECT_FALSE(sample::is_photo_name("x/a.png"));
}

TEST(SampleProject, ExtractsAGoodArchive) {
    TempDir dir;
    const fs::path zip = write_zip(good_archive(), dir.path() / "s.zip");
    const fs::path dest = dir.path() / "out";
    const sample::Extracted result = sample::extract_sample_zip(zip, dest);

    EXPECT_EQ(result.root, dest / kFolderName);
    ASSERT_EQ(result.photos.size(), 3U);
    EXPECT_EQ(result.photos[0].filename(), "DJI_0001.JPG");
    EXPECT_EQ(result.photos[2].filename(), "DJI_0003.jpeg");
    EXPECT_EQ(read_text(result.photos[1]), "jpeg bytes two");
    EXPECT_EQ(read_text(result.root / "LICENSE.txt"), "BSD 2-Clause");
    EXPECT_EQ(read_text(result.root / "README.txt"), "credits");

    // Running it again over the same folder is harmless.
    EXPECT_NO_THROW(sample::extract_sample_zip(zip, dest));
}

TEST(SampleProject, RefusesTraversalAndWritesNothing) {
    TempDir dir;
    for (const std::string& bad : {std::string("../evil.txt"), folder_entry("../../evil.txt"),
                                   std::string("/abs/evil.txt"), folder_entry("a\\b.txt"),
                                   std::string("C:/evil.txt")}) {
        ZipArchive zip = good_archive();
        zip.add(bad, std::string("x"));
        const fs::path path = write_zip(zip, dir.path() / "bad.zip");
        const fs::path dest = dir.path() / "out";
        try {
            sample::extract_sample_zip(path, dest);
            FAIL() << "accepted " << bad;
        } catch (const Error& error) {
            EXPECT_NE(std::string(error.what()).find("refusing"), std::string::npos) << bad;
        }
        // Validation happens before any file is written.
        EXPECT_FALSE(fs::exists(dest / kFolderName)) << bad;
        EXPECT_FALSE(fs::exists(dir.path() / "evil.txt")) << bad;
    }
}

TEST(SampleProject, RefusesEntriesOutsideTheSampleFolder) {
    TempDir dir;
    ZipArchive zip = good_archive();
    zip.add("other/readme.txt", std::string("x"));
    const fs::path path = write_zip(zip, dir.path() / "s.zip");
    EXPECT_THROW(sample::extract_sample_zip(path, dir.path() / "out"), Error);
}

TEST(SampleProject, RefusesAnArchiveWithoutPhotos) {
    TempDir dir;
    ZipArchive zip;
    zip.add(folder_entry("README.txt"), std::string("no photos here"));
    const fs::path path = write_zip(zip, dir.path() / "s.zip");
    try {
        sample::extract_sample_zip(path, dir.path() / "out");
        FAIL();
    } catch (const Error& error) {
        EXPECT_NE(std::string(error.what()).find("no photographs"), std::string::npos);
    }
}

TEST(SampleProject, RefusesNonZipAndMissingFiles) {
    TempDir dir;
    write_text(dir.path() / "junk.zip", "this is not a zip archive at all, just text");
    EXPECT_THROW(sample::extract_sample_zip(dir.path() / "junk.zip", dir.path() / "out"), Error);
    EXPECT_THROW(sample::extract_sample_zip(dir.path() / "missing.zip", dir.path() / "out"),
                 Error);
}

TEST(SampleProject, FetchVerifiesAndExtracts) {
    const FakeRelease release(good_archive());
    TempDir dest;
    const sample::Extracted result = sample::fetch_sample(dest.path(), release.options());
    EXPECT_EQ(result.photos.size(), 3U);
    EXPECT_TRUE(fs::exists(result.root / "LICENSE.txt"));
    // The downloaded zip is not kept beside the photographs.
    EXPECT_FALSE(fs::exists(dest.path() / (std::string(sample::kAssetName) + ".part")));
}

TEST(SampleProject, FetchReportsProgress) {
    const FakeRelease release(good_archive());
    TempDir dest;
    sample::FetchOptions options = release.options();
    std::uint64_t last = 0;
    int calls = 0;
    options.progress = [&](std::uint64_t received, std::uint64_t) {
        EXPECT_GE(received, last);
        last = received;
        ++calls;
    };
    sample::fetch_sample(dest.path(), options);
    EXPECT_GT(calls, 0);
    EXPECT_GT(last, 0U);
}

TEST(SampleProject, FetchRefusesAChecksumMismatch) {
    const FakeRelease release(good_archive(), true, /*corrupt_sum=*/true);
    TempDir dest;
    try {
        sample::fetch_sample(dest.path(), release.options());
        FAIL() << "a zip that does not match SHA256SUMS was accepted";
    } catch (const Error& error) {
        EXPECT_NE(std::string(error.what()).find("does not match"), std::string::npos)
            << error.what();
    }
    EXPECT_FALSE(fs::exists(dest.path() / kFolderName));
    EXPECT_FALSE(fs::exists(dest.path() / (std::string(sample::kAssetName) + ".part")));
}

TEST(SampleProject, FetchRefusesAnAssetNotListedInSha256sums) {
    const FakeRelease release(good_archive(), /*list_asset=*/false);
    TempDir dest;
    try {
        sample::fetch_sample(dest.path(), release.options());
        FAIL();
    } catch (const Error& error) {
        EXPECT_NE(std::string(error.what()).find("SHA256SUMS"), std::string::npos);
    }
    EXPECT_FALSE(fs::exists(dest.path() / kFolderName));
}

TEST(SampleProject, FetchWithoutAReleaseSaysWhatToDo) {
    TempDir empty;
    TempDir dest;
    sample::FetchOptions options;
    options.base_url = file_url(empty.path());
    try {
        sample::fetch_sample(dest.path(), options);
        FAIL();
    } catch (const Error& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("could not download the sample project"), std::string::npos)
            << message;
        EXPECT_NE(message.find("internet connection"), std::string::npos) << message;
        EXPECT_NE(message.find(sample::kReleasesPageUrl), std::string::npos) << message;
    }
}

TEST(SampleProject, FetchCanBeCancelled) {
    const FakeRelease release(good_archive());
    TempDir dest;
    sample::FetchOptions options = release.options();
    options.cancelled = []() { return true; };
    EXPECT_THROW(sample::fetch_sample(dest.path(), options), CancelledError);
    EXPECT_FALSE(fs::exists(dest.path() / kFolderName));
    EXPECT_FALSE(fs::exists(dest.path() / (std::string(sample::kAssetName) + ".part")));
}

TEST(SampleProject, BaseUrlWithoutTrailingSlashIsAccepted) {
    const FakeRelease release(good_archive());
    TempDir dest;
    sample::FetchOptions options = release.options();
    options.base_url.pop_back();
    EXPECT_EQ(sample::fetch_sample(dest.path(), options).photos.size(), 3U);
}

TEST(SampleProject, ChecksumListParsing) {
    // The same parser the updater uses reads the release's SHA256SUMS: two spaces, a "*" marker,
    // CRLF line ends, and a versioned name next to the version-less one.
    const std::string hash_a(64, 'a');
    const std::string hash_b(64, 'B');
    const std::string text = hash_a + "  alphashape-v1.0.0-sample-brighton-beach.zip\r\n" + hash_b +
                             " *alphashape-sample-brighton-beach.zip\r\nnot a checksum line\n";
    const auto entries = update::parse_sha256sums(text);
    ASSERT_EQ(entries.size(), 2U);
    const auto* plain = update::find_checksum(entries, sample::kAssetName);
    ASSERT_NE(plain, nullptr);
    EXPECT_EQ(plain->sha256, std::string(64, 'b'));
    EXPECT_EQ(update::find_checksum(entries, "alphashape-sample.zip"), nullptr);
}

ZipArchive archive_with_photos(int count) {
    ZipArchive zip;
    for (int i = 0; i < count; ++i) {
        zip.add(folder_entry("images/DJI_000" + std::to_string(i) + ".JPG"),
                std::string("jpeg bytes ") + std::to_string(i));
    }
    zip.add(folder_entry("LICENSE.txt"), std::string("BSD 2-Clause"));
    return zip;
}

TEST(SampleProject, OwnReleaseUrlKeepsTheRepositoryFixed) {
    EXPECT_EQ(sample::own_release_base_url("0.10.0"),
              "https://github.com/aniketpratapsingh/alphashape/releases/download/v0.10.0/");
    EXPECT_EQ(sample::own_release_base_url("0.11.0-rc.2"),
              "https://github.com/aniketpratapsingh/alphashape/releases/download/v0.11.0-rc.2/");
    for (const char* bad : {"", "1.0/../../x", "1.0 0", "1.0?x=1", "a\\b", "1.0#", "http://evil/",
                            "1.0%2f"}) {
        EXPECT_EQ(sample::own_release_base_url(bad), "") << bad;
    }
    EXPECT_EQ(sample::own_release_base_url(std::string(100, '1')), "");
}

TEST(SampleProject, TheOwnReleaseIsUsedWhenItHasTheSample) {
    const FakeRelease own(archive_with_photos(2));
    const FakeRelease latest(archive_with_photos(5));
    TempDir dest;
    sample::FetchOptions options;
    options.own_base_url = file_url(own.dir.path());
    options.base_url = file_url(latest.dir.path());
    EXPECT_EQ(sample::fetch_sample(dest.path(), options).photos.size(), 2U);
}

TEST(SampleProject, AMissingOwnReleaseFallsBackToTheLatestOne) {
    TempDir no_such_tag;  // an empty directory: no SHA256SUMS, as for a tag that does not exist
    const FakeRelease latest(archive_with_photos(5));
    TempDir dest;
    sample::FetchOptions options;
    options.own_base_url = file_url(no_such_tag.path());
    options.base_url = file_url(latest.dir.path());
    EXPECT_EQ(sample::fetch_sample(dest.path(), options).photos.size(), 5U);
}

TEST(SampleProject, AnOwnReleaseWithoutTheSampleFallsBackToo) {
    const FakeRelease older(archive_with_photos(2), /*list_asset=*/false);
    const FakeRelease latest(archive_with_photos(5));
    TempDir dest;
    sample::FetchOptions options;
    options.own_base_url = file_url(older.dir.path());
    options.base_url = file_url(latest.dir.path());
    EXPECT_EQ(sample::fetch_sample(dest.path(), options).photos.size(), 5U);
}

TEST(SampleProject, ChecksumsComeFromTheReleaseThatServedTheZip) {
    // The own release is sound; the latest one has a corrupt checksum. The own zip must verify
    // against its own list and never be checked against the other release's.
    const FakeRelease own(archive_with_photos(2));
    const FakeRelease latest(archive_with_photos(5), true, /*corrupt_sum=*/true);
    TempDir dest;
    sample::FetchOptions options;
    options.own_base_url = file_url(own.dir.path());
    options.base_url = file_url(latest.dir.path());
    EXPECT_EQ(sample::fetch_sample(dest.path(), options).photos.size(), 2U);
}

TEST(SampleProject, ACorruptOwnReleaseIsNotHiddenByTheFallback) {
    const FakeRelease own(archive_with_photos(2), true, /*corrupt_sum=*/true);
    const FakeRelease latest(archive_with_photos(5));
    TempDir dest;
    sample::FetchOptions options;
    options.own_base_url = file_url(own.dir.path());
    options.base_url = file_url(latest.dir.path());
    try {
        sample::fetch_sample(dest.path(), options);
        FAIL() << "a checksum mismatch must not fall back to another release";
    } catch (const Error& error) {
        EXPECT_NE(std::string(error.what()).find("does not match"), std::string::npos);
    }
    EXPECT_FALSE(fs::exists(dest.path() / kFolderName));
}

TEST(SampleProject, BothReleasesMissingSaysWhatToDo) {
    TempDir none_a;
    TempDir none_b;
    TempDir dest;
    sample::FetchOptions options;
    options.own_base_url = file_url(none_a.path());
    options.base_url = file_url(none_b.path());
    try {
        sample::fetch_sample(dest.path(), options);
        FAIL();
    } catch (const Error& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("could not download the sample project"), std::string::npos)
            << message;
        EXPECT_NE(message.find("internet connection"), std::string::npos) << message;
        EXPECT_NE(message.find(sample::kReleasesPageUrl), std::string::npos) << message;
    }
    EXPECT_FALSE(fs::exists(dest.path() / (std::string(sample::kAssetName) + ".part")));
}

TEST(SampleProject, NextStepsListThePhotosWhereTheShellDoesNotExpandGlobs) {
    sample::Extracted extracted;
    extracted.root = fs::path("out") / kFolderName;
    extracted.photos = {extracted.root / "images" / "a.JPG", extracted.root / "images" / "b.JPG"};
    const std::string listed = sample::next_steps_text(extracted, "p.psx", false);
    EXPECT_EQ(listed.find("/*"), std::string::npos) << listed;
    EXPECT_NE(listed.find("a.JPG\" \""), std::string::npos) << listed;
    EXPECT_NE(listed.find("b.JPG\"\n"), std::string::npos) << listed;
    const std::string globbed = sample::next_steps_text(extracted, "p.psx", true);
    EXPECT_NE(globbed.find("/*"), std::string::npos) << globbed;
    EXPECT_EQ(globbed.find("a.JPG"), std::string::npos) << globbed;
}

TEST(SampleProject, NextStepsNameTheCommands) {
    sample::Extracted extracted;
    extracted.root = fs::path("out") / kFolderName;
    extracted.photos = {extracted.root / "images" / "a.JPG", extracted.root / "images" / "b.JPG"};
    const std::string text = sample::next_steps_text(extracted, "out/brighton.psx", true);
    EXPECT_NE(text.find("2 photographs"), std::string::npos);
    EXPECT_NE(text.find("--new \"out/brighton.psx\" --add-images"), std::string::npos);
    EXPECT_NE(text.find("--task MatchPhotos"), std::string::npos);
    EXPECT_NE(text.find("--task AlignCameras"), std::string::npos);
}

}  // namespace
}  // namespace alphashape
