// --dump-per-boot unit test: the per-start dump file naming (secc_dump_path.hpp).  Pure host: no model, no GPU.
#include "strata/core/secc_dump_path.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <regex>
#include <string>

using namespace strata::core;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
    if (!ok) { ++g_fail; std::printf("FAIL: %s\n", what.c_str()); } else std::printf("ok: %s\n", what.c_str());
}

int main() {
    // naming
    check(secc_tag_dump_path("/a/b/live_X.routing", "boot-1") == "/a/b/live_X.boot-1.routing",
          "tag goes before the .routing extension");
    check(secc_tag_dump_path("live_X.routing", "boot-1") == "live_X.boot-1.routing", "relative path");
    check(secc_tag_dump_path("/a/trace.bin", "boot-1") == "/a/trace.bin.boot-1", "no .routing: tag appended");
    check(secc_tag_dump_path("/x.routing/trace", "boot-1") == "/x.routing/trace.boot-1",
          ".routing in a directory name does not count");
    check(secc_tag_dump_path("/d/.routing", "boot-1") == "/d/.routing.boot-1", "a bare .routing name is not an extension");
    check(secc_tag_dump_path("/d/a.routing.bak", "boot-1") == "/d/a.routing.bak.boot-1", "only a trailing .routing counts");

    // per-boot resolution against a real directory
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("secc_dump_path_test_" + std::to_string((long long) std::time(nullptr)));
    fs::create_directories(dir);
    const std::string base = (dir / "live_T.routing").string();
    const std::time_t t = 1764856557;   // any fixed instant: the format, not the zone, is checked
    const std::string p1 = secc_per_boot_dump_path(base, t);
    const std::regex shape(".*[/\\\\]live_T\\.boot-[0-9]{8}-[0-9]{6}\\.routing$");
    check(std::regex_match(p1, shape), "tag shape boot-YYYYmmdd-HHMMSS before .routing: " + p1);
    check(secc_per_boot_dump_path(base, t) == p1, "nothing written yet: the same instant gives the same path");

    std::ofstream(p1) << "x";
    const std::string p2 = secc_per_boot_dump_path(base, t);
    check(p2 != p1 && p2.find(".routing") == p2.size() - 8 && p2.find("-2.routing") != std::string::npos,
          "an existing trace for the same second gets -2: " + p2);

    std::ofstream(p2 + ".windows") << "x";   // only a sidecar exists for -2
    const std::string p3 = secc_per_boot_dump_path(base, t);
    check(p3.find("-3.routing") != std::string::npos, "an existing sidecar also counts as taken: " + p3);

    std::ofstream(p3 + ".hidden") << "x";
    const std::string p4 = secc_per_boot_dump_path(base, t);
    check(p4.find("-4.routing") != std::string::npos, "an existing .hidden also counts as taken: " + p4);

    check(secc_per_boot_dump_path(base, t + 1) != p1, "the next second gets a fresh tag");
    check(fs::exists(base) == false, "the untagged PATH itself is never created by the resolver");

    std::error_code ec;
    fs::remove_all(dir, ec);
    std::printf("%s (%d failure%s)\n", g_fail ? "FAILED" : "PASSED", g_fail, g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
