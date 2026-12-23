// tests/core/fs_prepass_test.cpp - the planner's miss accounting beside a swap space (fs_prepass, foresight_swap.hpp).
// Experts the swap space serves are not misses, and the PCIe rank rule must be given the misses that remain: counted with
// the served ones, it sends fewer experts over PCIe than the share asks for.  Pure host.
#include "strata/core/foresight_swap.hpp"

#include <cstdint>
#include <cstdio>
#include <string>

using namespace strata::core;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
    if (!ok) { ++g_fail; std::printf("FAIL: %s\n", what.c_str()); } else std::printf("ok: %s\n", what.c_str());
}

// The rule of expert_pool_dispatch_multi: of nmiss misses in routing order the last m go over PCIe
// (`miss_rank >= nmiss - m`), and miss_rank advances only for the `walked` experts the swap space did not serve.
static int pcie_picks(int nmiss, int m, int walked) {
    int picks = 0;
    for (int miss_rank = 0; miss_rank < walked; ++miss_rank) picks += miss_rank >= nmiss - m ? 1 : 0;
    return picks;
}

int main() {
    const int nd = 8;
    const uint8_t miss[nd] = {1, 1, 1, 0, 1, 1, 1, 0};    // 6 misses, 2 resident
    const int in_swap[nd] = {0, 1, 0, 0, 0, 1, 0, 0};     // the swap space holds experts 1 and 5
    uint8_t hit[nd];
    unsigned long long ptr[nd] = {};
    int takes = 0;
    const int served = fs_prepass(nd, miss, [&](int q, unsigned long long& p) { ++takes; p = 1000 + q; return in_swap[q] != 0; },
                                  hit, ptr);
    check(served == 2 && hit[1] && hit[5] && !hit[0] && !hit[3] && ptr[1] == 1001 && ptr[5] == 1005,
          "exactly the served misses are marked, with their pointers");
    check(takes == 6, "the swap space is asked about misses only");

    const int share = 128;                                // half of the misses, in 1/256
    const int all = 6, left = all - served;
    const int m_all = (all * share) >> 8, m_left = (left * share) >> 8;
    check(m_all == 3 && pcie_picks(all, m_all, left) == 1, "counting the served experts as misses: a share of 3 sends only 1");
    check(m_left == 2 && pcie_picks(left, m_left, left) == 2, "counting the misses that remain: the share is what is sent");
    return g_fail;
}
