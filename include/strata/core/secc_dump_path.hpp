#pragma once
// --dump-per-boot: one set of trace files per engine start.
//
// --dump-routing opens its stream with fopen("wb"), so every engine start that reuses a PATH (a restart after a crash or
// an out-of-memory kill) truncates the earlier start's routing trace and its .windows / .hidden sidecars.  With
// --dump-per-boot the PATH gets a tag with the start time before its ".routing" extension (or at its end), resolved once
// at startup; the sidecars follow because they are derived from that path.
#include <ctime>
#include <filesystem>
#include <string>
#include <system_error>

namespace strata::core {

/// "dir/live_X.routing" + "boot-20260102-030405" -> "dir/live_X.boot-20260102-030405.routing".
/// A file name without a ".routing" extension gets ".<tag>" appended ("trace.bin" -> "trace.bin.<tag>").
/// Only the file name is inspected: a ".routing" in a directory name does not count.
inline std::string secc_tag_dump_path(const std::string& path, const std::string& tag) {
    static const std::string ext = ".routing";
    const size_t slash = path.find_last_of("/\\");
    const size_t name_at = slash == std::string::npos ? 0 : slash + 1;
    const bool has_ext = path.size() >= name_at + ext.size() + 1 &&
                         path.compare(path.size() - ext.size(), ext.size(), ext) == 0;
    if (has_ext) return path.substr(0, path.size() - ext.size()) + "." + tag + ext;
    return path + "." + tag;
}

/// The path this engine start writes: a local-time boot tag at second resolution ("boot-YYYYmmdd-HHMMSS"),
/// with "-2", "-3", ... added while the tagged file or one of its sidecars already exists, so two starts in
/// the same second (or a clock step backwards) still never truncate an earlier boot's files.
inline std::string secc_per_boot_dump_path(const std::string& path, std::time_t now) {
    std::tm tmv{};
#if defined(_WIN32)
    localtime_s(&tmv, &now);
#else
    localtime_r(&now, &tmv);
#endif
    char buf[40];
    if (std::strftime(buf, sizeof buf, "boot-%Y%m%d-%H%M%S", &tmv) == 0) buf[0] = '\0';
    const std::string base = buf[0] != '\0' ? std::string(buf) : std::string("boot-") + std::to_string((long long) now);
    std::error_code ec;
    auto taken = [&](const std::string& p) {
        return std::filesystem::exists(p, ec) || std::filesystem::exists(p + ".windows", ec) ||
               std::filesystem::exists(p + ".hidden", ec);
    };
    for (int n = 1; n <= 999; ++n) {
        const std::string p = secc_tag_dump_path(path, n == 1 ? base : base + "-" + std::to_string(n));
        if (!taken(p)) return p;
    }
    return secc_tag_dump_path(path, base + "-" + std::to_string((long long) std::time(nullptr)) + "-x");
}

}   // namespace strata::core
