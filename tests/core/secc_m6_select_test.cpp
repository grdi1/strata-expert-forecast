// The controller's card selection: m6_select_card_fast must return m6_select_card's list element for element (same pairs, same order, same
// margins), including ties, short lists and empty sides.  Pure host.  SECC_BENCH=1 also times both.
#include "strata/core/secc_m6.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace strata::core;

static bool same(const std::vector<M6Swap>& a, const std::vector<M6Swap>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].margin != b[i].margin || a[i].layer != b[i].layer || a[i].e_in != b[i].e_in || a[i].e_out != b[i].e_out ||
            a[i].layer_out != b[i].layer_out) return false;
    return true;
}

int main() {
    const int NL = 48, NE = 512, P = NL * NE;
    std::mt19937 rng(12345);
    std::vector<M6Card> engine(3);   // two cards, and one layer of the first with a blob size of its own
    for (int l = 0; l < 20; ++l) engine[0].layers.push_back(l);
    engine[1].layers = {20};
    for (int l = 21; l < NL; ++l) engine[2].layers.push_back(l);
    const std::vector<std::vector<M6Card>> cards = {engine, m6_default_cards(NL), {{0, NL}}, {{0, 0}, {47, 60}}};
    const int budgets[] = {0, 1, 2, 48, 64, 96, 192, 384, 5000, 30000};
    const float thetas[] = {-1.f, 0.f, 0.05f, 0.3f};
    std::vector<float> V((size_t) P);
    std::vector<uint8_t> res((size_t) P);
    long long n = 0, bad = 0, swaps = 0;
    for (int it = 0; it < 160; ++it) {
        const int kind = it % 5;          // how the values look: 2 and 3 are full of ties
        const double fill = it % 7 == 0 ? 0.0 : it % 7 == 1 ? 1.0 : it % 7 == 2 ? 0.002 : 0.32;
        std::uniform_real_distribution<float> u(0.f, 1.f);
        for (int p = 0; p < P; ++p) {
            const float x = u(rng);
            res[(size_t) p] = u(rng) < fill ? 1 : 0;
            V[(size_t) p] = kind == 0 ? x : kind == 1 ? x * x * x * x * x * x : kind == 2 ? (float) (int) (x * 8.f) * 0.125f
                          : kind == 3 ? 0.25f : (res[(size_t) p] ? 0.5f + x : 0.4f + x);
        }
        for (const auto& cd : cards) for (const int b : budgets) for (const float th : thetas) {
            const auto ref = m6_select_card(V.data(), res.data(), NL, NE, cd, th, b);
            const auto got = m6_select_card_fast(V.data(), res.data(), NL, NE, cd, th, b);
            ++n; swaps += (long long) ref.size();
            if (!same(ref, got)) {
                if (++bad <= 5) std::printf("FAIL it %d budget %d theta %.2f: %zu vs %zu swaps\n", it, b, th, ref.size(), got.size());
            }
        }
    }
    std::printf("%s: %lld cases, %lld swaps compared, %lld different\n", bad ? "FAIL" : "ok", n, swaps, bad);
    if (std::getenv("SECC_BENCH") != nullptr) {
        std::uniform_real_distribution<float> u(0.f, 1.f);
        for (int p = 0; p < P; ++p) { const float x = u(rng); V[(size_t) p] = x * x * x * x * x * x; res[(size_t) p] = u(rng) < 0.32f; }
        for (const int b : {96, 192}) {
            double t[2];
            for (int f = 0; f < 2; ++f) {
                size_t keep = 0;
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 2000; ++i)
                    keep += (f ? m6_select_card_fast : m6_select_card)(V.data(), res.data(), NL, NE, engine, 0.05f, b).size();
                t[f] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 2000.0;
                if (keep == 0) std::printf("(no swaps)\n");
            }
            std::printf("budget %d: reference %.1f us, fast %.1f us\n", b, t[0], t[1]);
        }
    }
    return bad ? 1 : 0;
}
